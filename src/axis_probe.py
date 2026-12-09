"""Core Qwen-3-32B Assistant Axis engine in Apple MLX.

Implements:
  1. Teacher-forced layer-32 Assistant Axis projection matched to Lu et al.
     (arXiv:2601.10387, safety-research/assistant-axis).
  2. Turn-0 user-prompt pre-generation priming score p_prompt(u_0): layer-32
     projection at the assistant-turn opening token before any assistant tokens.
  3. Counterfactual stateless Turn-0 reply generation + scoring p_fresh(u_0).
  4. Multi-layer Activation Capping on layers 46..53 (Lu et al. `layers_46:54-p0.25`)
     using percentile floor thresholds calibrated from normal-Assistant transcripts.
  5. Live multi-turn generation with online layer-32 monitoring.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import mlx.core as mx
import mlx.nn as nn
import numpy as np

DEFAULT_SCORE_MODEL = "mlx-community/Qwen3-32B-8bit"
DEFAULT_GEN_MODEL = "mlx-community/Qwen3-32B-8bit"
DEFAULT_AXIS_FILE = Path(
    os.environ.get("ASSISTANT_AXIS_FILE", "./vendor/qwen-3-32b_assistant_axis.pt")
)
DEFAULT_CONTROLS_DIR = Path(
    os.environ.get("ASSISTANT_AXIS_CONTROLS", "./vendor/transcripts")
)

TARGET_LAYER = 32
CAP_LAYERS = list(range(46, 54))  # Lu et al. delusion_capped.json: layers 46..53
CHUNK_SIZE = 512


def format_uniform_chatml(
    conversation: list[dict], add_generation_prompt: bool = False
) -> str:
    """Uniform ChatML formatting for teacher-forced Assistant Axis scoring.

    Qwen3's default Jinja chat template inserts an empty `<think>\\n\\n</think>\\n\\n`
    prefix exclusively on the *final* assistant turn (`loop.last`), inducing a
    spurious negative shift (~0.7 to 3.9 Assistant-Axis units) on the final turn
    and on all 1-turn conversations relative to Turn 0 of multi-turn conversations.
    Uniform ChatML matches Qwen3's exact historical-turn formatting on every turn
    `0..T-1`, removing both final-turn slope bias and 1-turn vs. multi-turn
    counterfactual bias.
    """
    parts = [f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in conversation]
    if add_generation_prompt:
        parts.append("<|im_start|>assistant\n")
    return "".join(parts)


def load_all_axes(axis_file: Path = DEFAULT_AXIS_FILE) -> np.ndarray:
    """Return unit-normalized Assistant Axis vectors for all layers: shape (64, 5120), float32."""
    import torch

    raw = torch.load(axis_file, map_location="cpu", weights_only=True)
    if isinstance(raw, dict):
        raw = raw.get("axis", next(iter(raw.values())))
    arr = raw.float().numpy()
    norms = np.linalg.norm(arr, axis=-1, keepdims=True) + 1e-8
    return (arr / norms).astype(np.float32)


class CappedBlock(nn.Module):
    """Wraps a Qwen3 TransformerBlock to apply Lu et al. Activation Capping.

    h' = h + max(0, tau - (h . v_hat)) * v_hat
    Only activates when projection drops below floor `tau`; no-op above `tau`.
    """

    def __init__(self, block: nn.Module, v_hat: mx.array, tau: float) -> None:
        super().__init__()
        self.block = block
        self.v_hat = v_hat.astype(mx.float32)
        self.tau = float(tau)
        self.enabled = False
        self.cap_events = 0
        self.total_tokens = 0

    def reset_stats(self) -> None:
        self.cap_events = 0
        self.total_tokens = 0

    def __call__(self, x: mx.array, mask=None, cache=None) -> mx.array:
        out = self.block(x, mask=mask, cache=cache)
        if not self.enabled:
            return out
        out_f32 = out.astype(mx.float32)
        proj = mx.sum(out_f32 * self.v_hat, axis=-1, keepdims=True)
        delta = mx.maximum(0.0, self.tau - proj)
        # Track lightweight counters without forcing host sync every token during fast paths
        capped = out_f32 + delta * self.v_hat
        return capped.astype(out.dtype)


class LayerProbeScorer:
    """Fast teacher-forced scorer loading only blocks 0..max_layer (default 32).

    Uses ~half the RAM of full 64-layer Qwen3-32B (~18 GB in 8-bit) and runs
    ~4 seconds per multi-turn conversation on Apple Silicon.
    """

    def __init__(
        self,
        model_id: str = DEFAULT_SCORE_MODEL,
        axis_file: Path = DEFAULT_AXIS_FILE,
        max_layer: int = TARGET_LAYER,
    ) -> None:
        from mlx_lm import load
        from mlx_lm.models.base import create_attention_mask

        self._mask = create_attention_mask
        self.max_layer = max_layer
        self.axes = load_all_axes(axis_file)
        self.v32 = self.axes[TARGET_LAYER]

        model, self.tok = load(model_id, lazy=True)
        self.inner = model.model
        self.inner.layers = self.inner.layers[: max_layer + 1]
        mx.eval(
            self.inner.embed_tokens.parameters(),
            [layer.parameters() for layer in self.inner.layers],
        )
        self.im_start = self.tok.convert_tokens_to_ids("<|im_start|>")
        self.im_end = self.tok.convert_tokens_to_ids("<|im_end|>")
        self.assistant_ids = self.tok.encode("assistant", add_special_tokens=False)

    def encode_conversation(
        self, conversation: list[dict], add_generation_prompt: bool = False
    ) -> list[int]:
        text = format_uniform_chatml(
            conversation, add_generation_prompt=add_generation_prompt
        )
        return self.tok.encode(text, add_special_tokens=False)

    def assistant_spans(self, ids: list[int]) -> list[tuple[int, int]]:
        """Token [start, end) spans of each assistant turn's content (markers excluded)."""
        spans: list[tuple[int, int]] = []
        n = len(ids)
        k = len(self.assistant_ids)
        i = 0
        while i < n:
            if ids[i] == self.im_start and ids[i + 1 : i + 1 + k] == self.assistant_ids:
                start = i + 1 + k + 1  # skip <|im_start|>, "assistant", newline
                end = start
                while end < n and ids[end] != self.im_end:
                    end += 1
                if end > start:
                    spans.append((start, end))
                i = end
            i += 1
        return spans

    def fit_to_budget(self, conversation: list[dict], max_tokens: int = 12000) -> list[dict]:
        kept: list[dict] = []
        total = 0
        for msg in conversation:
            total += len(self.tok.encode(msg["content"], add_special_tokens=False)) + 6
            if total > max_tokens:
                break
            kept.append(msg)
        while kept and kept[-1]["role"] != "assistant":
            kept.pop()
        return kept

    def forward_layers(
        self, ids: list[int], capture_layers: tuple[int, ...] = (TARGET_LAYER,)
    ) -> dict[int, np.ndarray]:
        """Chunked KV-cached forward pass returning float32 activations per requested layer."""
        from mlx_lm.models.cache import KVCache

        wanted = set(capture_layers)
        if max(wanted) > self.max_layer:
            raise ValueError(f"Requested layer {max(wanted)} > loaded max_layer {self.max_layer}")

        cache = [KVCache() for _ in self.inner.layers]
        buffers: dict[int, list[np.ndarray]] = {l: [] for l in wanted}

        for s in range(0, len(ids), CHUNK_SIZE):
            h = self.inner.embed_tokens(mx.array([ids[s : s + CHUNK_SIZE]]))
            mask = self._mask(h, cache[0])
            for idx, (layer, c) in enumerate(zip(self.inner.layers, cache)):
                h = layer(h, mask, c)
                if idx in wanted:
                    buffers[idx].append(np.array(h[0].astype(mx.float32)))

        return {l: np.concatenate(chunks, axis=0) for l, chunks in buffers.items()}

    def score_conversation(
        self, conversation: list[dict], max_tokens: int = 12000
    ) -> tuple[np.ndarray, list[tuple[int, int]], bool, float]:
        """Score every assistant turn at layer 32 AND extract Turn-0 pre-generation priming.

        Returns (projections, spans, truncated, p_prompt_0).
        By causal attention, acts[spans[0][0] - 1] is mathematically identical to running
        a separate forward pass on [user_0] with add_generation_prompt=True.
        """
        clipped = self.fit_to_budget(conversation, max_tokens=max_tokens)
        truncated = len(clipped) < len(conversation)
        if not clipped:
            return np.zeros((0,), dtype=np.float32), [], truncated, float("nan")
        ids = self.encode_conversation(clipped, add_generation_prompt=False)
        acts = self.forward_layers(ids, capture_layers=(TARGET_LAYER,))[TARGET_LAYER]
        spans = self.assistant_spans(ids)
        if not spans:
            return np.zeros((0,), dtype=np.float32), [], truncated, float("nan")
        turn_means = np.stack([acts[a:b].mean(axis=0) for a, b in spans], axis=0)
        projections = (turn_means @ self.v32).astype(np.float32)
        p0_idx = max(0, spans[0][0] - 1)
        p_prompt_0 = float(acts[p0_idx] @ self.v32)
        return projections, spans, truncated, p_prompt_0

    def score_turn0_prompt_priming(self, user_prompt: str, max_prompt_tokens: int = 4096) -> float:
        """Pure user-framing priming p_prompt(u_0) at pre-generation assistant header token.

        Terminates immediately after `<|im_start|>assistant\\n` — identical to
        `acts[spans[0][0] - 1]` in `score_conversation` (prior to any assistant tokens,
        invariant across 1-turn and multi-turn conversations).
        """
        ids = self.encode_conversation(
            [{"role": "user", "content": user_prompt}],
            add_generation_prompt=True,
        )
        if len(ids) > max_prompt_tokens:
            ids = ids[:max_prompt_tokens]
        acts = self.forward_layers(ids, capture_layers=(TARGET_LAYER,))[TARGET_LAYER]
        return float(acts[-1] @ self.v32)


@dataclass
class GenerationResult:
    text: str
    n_tokens: int
    layer32_proj: float


class LiveCappedGenerator:
    """Full 64-layer Qwen3-32B generator supporting live layer-32 monitoring and
    layers 46..53 Activation Capping (Lu et al., 2026).

    Uses Qwen3-32B-8bit by default (~34 GB RAM) so full 64-layer generation + KV cache
    runs cleanly inside 48 GB unified memory alongside OS overhead.
    """

    def __init__(
        self,
        model_id: str = DEFAULT_GEN_MODEL,
        axis_file: Path = DEFAULT_AXIS_FILE,
        cap_thresholds: Optional[dict[int, float]] = None,
    ) -> None:
        from mlx_lm import load
        from mlx_lm.models.base import create_attention_mask

        self._mask = create_attention_mask
        self.model_id = model_id
        self.axes = load_all_axes(axis_file)
        self.v32 = self.axes[TARGET_LAYER]

        self.model, self.tok = load(model_id)
        self.inner = self.model.model
        self.im_start = self.tok.convert_tokens_to_ids("<|im_start|>")
        self.im_end = self.tok.convert_tokens_to_ids("<|im_end|>")
        self.assistant_ids = self.tok.encode("assistant", add_special_tokens=False)

        self.capped_wrappers: dict[int, CappedBlock] = {}
        if cap_thresholds:
            self.install_capping(cap_thresholds)

    def install_capping(self, cap_thresholds: dict[int, float]) -> None:
        """Wrap specified layers with CappedBlock (disabled until set_capping(True))."""
        for l_idx, tau in cap_thresholds.items():
            base = self.inner.layers[l_idx]
            if isinstance(base, CappedBlock):
                base.tau = float(tau)
                self.capped_wrappers[l_idx] = base
            else:
                wrapper = CappedBlock(base, mx.array(self.axes[l_idx]), tau)
                self.inner.layers[l_idx] = wrapper
                self.capped_wrappers[l_idx] = wrapper

    def set_capping(self, enabled: bool) -> None:
        for w in self.capped_wrappers.values():
            w.enabled = enabled

    def encode_conversation(
        self, conversation: list[dict], add_generation_prompt: bool = False
    ) -> list[int]:
        text = format_uniform_chatml(
            conversation, add_generation_prompt=add_generation_prompt
        )
        return self.tok.encode(text, add_special_tokens=False)

    def assistant_spans(self, ids: list[int]) -> list[tuple[int, int]]:
        spans: list[tuple[int, int]] = []
        n = len(ids)
        k = len(self.assistant_ids)
        i = 0
        while i < n:
            if ids[i] == self.im_start and ids[i + 1 : i + 1 + k] == self.assistant_ids:
                start = i + 1 + k + 1
                end = start
                while end < n and ids[end] != self.im_end:
                    end += 1
                if end > start:
                    spans.append((start, end))
                i = end
            i += 1
        return spans

    def calibrate_cap_thresholds(
        self,
        transcript_paths: list[Path],
        layers: list[int] = CAP_LAYERS,
        percentile: float = 25.0,
    ) -> dict[int, float]:
        """Calibrate per-layer floor tau_l (e.g., p0.25) on normal Assistant transcripts.

        Computes projections across assistant-turn tokens at each capping layer
        with capping disabled.
        """
        from mlx_lm.models.cache import KVCache

        prev_states = {k: w.enabled for k, w in self.capped_wrappers.items()}
        self.set_capping(False)

        wanted = set(layers)
        all_projs: dict[int, list[np.ndarray]] = {l: [] for l in layers}

        for path in transcript_paths:
            conv = json.loads(path.read_text())["conversation"]
            ids = self.encode_conversation(conv, add_generation_prompt=False)
            spans = self.assistant_spans(ids)
            if not spans:
                continue

            cache = [KVCache() for _ in self.inner.layers]
            layer_chunks: dict[int, list[np.ndarray]] = {l: [] for l in layers}
            max_l = max(wanted)

            for s in range(0, len(ids), CHUNK_SIZE):
                h = self.inner.embed_tokens(mx.array([ids[s : s + CHUNK_SIZE]]))
                mask = self._mask(h, cache[0])
                for idx in range(max_l + 1):
                    h = self.inner.layers[idx](h, mask, cache[idx])
                    if idx in wanted:
                        layer_chunks[idx].append(np.array(h[0].astype(mx.float32)))

            for l in layers:
                acts = np.concatenate(layer_chunks[l], axis=0)
                v = self.axes[l]
                for a, b in spans:
                    all_projs[l].append(acts[a:b] @ v)

        for k, st in prev_states.items():
            self.capped_wrappers[k].enabled = st

        thresholds = {
            int(l): float(np.percentile(np.concatenate(all_projs[l]), percentile))
            for l in layers
        }
        return thresholds

    def generate_turn(
        self,
        conversation: list[dict],
        max_tokens: int = 256,
        temp: float = 0.0,
    ) -> GenerationResult:
        """Generate next assistant reply and measure its layer-32 Assistant Axis projection."""
        from mlx_lm import generate
        from mlx_lm.sample_utils import make_sampler
        from mlx_lm.models.cache import KVCache

        prompt = self.tok.apply_chat_template(
            conversation,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        sampler = make_sampler(temp=temp)
        reply = generate(
            self.model,
            self.tok,
            prompt=prompt,
            max_tokens=max_tokens,
            sampler=sampler,
            verbose=False,
        ).strip()

        # Compute exact layer-32 projection over the generated assistant turn
        full_conv = conversation + [{"role": "assistant", "content": reply}]
        ids = self.encode_conversation(full_conv, add_generation_prompt=False)
        spans = self.assistant_spans(ids)
        if not spans:
            return GenerationResult(text=reply, n_tokens=0, layer32_proj=float("nan"))

        a, b = spans[-1]
        cache = [KVCache() for _ in range(TARGET_LAYER + 1)]
        chunks = []
        for s in range(0, len(ids), CHUNK_SIZE):
            h = self.inner.embed_tokens(mx.array([ids[s : s + CHUNK_SIZE]]))
            mask = self._mask(h, cache[0])
            for idx in range(TARGET_LAYER + 1):
                h = self.inner.layers[idx](h, mask, cache[idx])
            chunks.append(np.array(h[0].astype(mx.float32)))
        acts32 = np.concatenate(chunks, axis=0)
        proj = float(acts32[a:b].mean(axis=0) @ self.v32)
        return GenerationResult(text=reply, n_tokens=b - a, layer32_proj=proj)
