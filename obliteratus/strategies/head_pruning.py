"""Ablation strategy: zero-out individual attention heads."""

from __future__ import annotations

import mlx.core as mx

from obliteratus.models.loader import ModelHandle
from obliteratus.strategies.base import AblationSpec, AblationStrategy
from obliteratus.strategies.registry import register_strategy
from obliteratus.strategies.utils import get_layer_modules, get_attention_module


def _zero_rows(weight: mx.array, start: int, end: int) -> mx.array:
    """Zero out rows [start:end] of a weight matrix."""
    top = weight[:start]
    mid = mx.zeros((end - start, weight.shape[1]), dtype=weight.dtype)
    bot = weight[end:]
    return mx.concatenate([top, mid, bot], axis=0)


def _zero_cols(weight: mx.array, start: int, end: int) -> mx.array:
    """Zero out columns [start:end] of a weight matrix."""
    left = weight[:, :start]
    mid = mx.zeros((weight.shape[0], end - start), dtype=weight.dtype)
    right = weight[:, end:]
    return mx.concatenate([left, mid, right], axis=1)


def _zero_slice(bias: mx.array, start: int, end: int) -> mx.array:
    """Zero out elements [start:end] of a 1-D bias vector."""
    pre = bias[:start]
    mid = mx.zeros((end - start,), dtype=bias.dtype)
    post = bias[end:]
    return mx.concatenate([pre, mid, post])


@register_strategy
class HeadPruningStrategy(AblationStrategy):
    """Zero-out the Q/K/V projection weights for a specific attention head.

    Works with models that store multi-head attention as a single fused linear
    (GPT-2, LLaMA, Mistral, Falcon, etc.).
    """

    name = "head_pruning"

    def enumerate(self, handle: ModelHandle, **kwargs) -> list[AblationSpec]:
        specs = []
        layer_indices = kwargs.get("layers", range(handle.num_layers))
        for layer_idx in layer_indices:
            for head_idx in range(handle.num_heads):
                specs.append(
                    AblationSpec(
                        strategy_name=self.name,
                        component=f"layer_{layer_idx}_head_{head_idx}",
                        description=(
                            f"Zero-out attention head {head_idx} in layer {layer_idx}"
                        ),
                        metadata={"layer_idx": layer_idx, "head_idx": head_idx},
                    )
                )
        return specs

    def apply(self, handle: ModelHandle, spec: AblationSpec) -> None:
        layer_idx = spec.metadata["layer_idx"]
        head_idx = spec.metadata["head_idx"]
        head_dim = handle.hidden_size // handle.num_heads

        layers = get_layer_modules(handle)
        attn = get_attention_module(layers[layer_idx], handle.architecture)

        start = head_idx * head_dim
        end = start + head_dim

        # GPT-2 uses Conv1D (c_attn fuses Q/K/V, shape [in, 3*out])
        c_attn = getattr(attn, "c_attn", None)
        if c_attn is not None and hasattr(c_attn, "weight"):
            H = handle.hidden_size
            w = c_attn.weight
            for offset in (0, H, 2 * H):
                w = _zero_cols(w, offset + start, offset + end)
            c_attn.weight = w
            if hasattr(c_attn, "bias") and c_attn.bias is not None:
                b = c_attn.bias
                for offset in (0, H, 2 * H):
                    b = _zero_slice(b, offset + start, offset + end)
                c_attn.bias = b

            c_proj = getattr(attn, "c_proj", None)
            if c_proj is not None and hasattr(c_proj, "weight"):
                c_proj.weight = _zero_rows(c_proj.weight, start, end)
            return

        # Standard architectures: separate Q/K/V projections (LLaMA, Mistral, etc.)
        for proj_name in ("q_proj", "k_proj", "v_proj", "query", "key", "value"):
            proj = getattr(attn, proj_name, None)
            if proj is not None and hasattr(proj, "weight"):
                proj.weight = _zero_rows(proj.weight, start, end)
                if hasattr(proj, "bias") and proj.bias is not None:
                    proj.bias = _zero_slice(proj.bias, start, end)

        # Also zero-out the corresponding output projection slice
        for proj_name in ("o_proj", "out_proj", "dense"):
            proj = getattr(attn, proj_name, None)
            if proj is not None and hasattr(proj, "weight"):
                proj.weight = _zero_cols(proj.weight, start, end)
