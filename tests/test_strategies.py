"""Tests for ablation strategies using a small MLX model."""

from __future__ import annotations

import pytest
import mlx.core as mx
import mlx.nn as nn
import numpy as np

from obliteratus.strategies.base import AblationSpec
from obliteratus.strategies.registry import STRATEGY_REGISTRY, get_strategy


# ---------------------------------------------------------------------------
# Tiny MLX model for testing
# ---------------------------------------------------------------------------

class _TinyAttention(nn.Module):
    def __init__(self, hidden, n_heads):
        super().__init__()
        self.q_proj = nn.Linear(hidden, hidden, bias=False)
        self.k_proj = nn.Linear(hidden, hidden, bias=False)
        self.v_proj = nn.Linear(hidden, hidden, bias=False)
        self.o_proj = nn.Linear(hidden, hidden, bias=False)

    def __call__(self, x, mask=None):
        return self.o_proj(x)


class _TinyMLP(nn.Module):
    def __init__(self, hidden, intermediate):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, intermediate, bias=False)
        self.up_proj = nn.Linear(hidden, intermediate, bias=False)
        self.down_proj = nn.Linear(intermediate, hidden, bias=False)

    def __call__(self, x):
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class _TinyLayer(nn.Module):
    def __init__(self, hidden, n_heads, intermediate):
        super().__init__()
        self.self_attn = _TinyAttention(hidden, n_heads)
        self.mlp = _TinyMLP(hidden, intermediate)
        self.input_layernorm = nn.RMSNorm(hidden)
        self.post_attention_layernorm = nn.RMSNorm(hidden)

    def __call__(self, x, mask=None, cache=None):
        h = x + self.self_attn(self.input_layernorm(x))
        return h + self.mlp(self.post_attention_layernorm(h))


class _TinyInnerModel(nn.Module):
    def __init__(self, vocab_size, hidden, n_layers, n_heads, intermediate):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, hidden)
        self.layers = [_TinyLayer(hidden, n_heads, intermediate) for _ in range(n_layers)]
        self.norm = nn.RMSNorm(hidden)

    def __call__(self, input_ids):
        h = self.embed_tokens(input_ids)
        for layer in self.layers:
            h = layer(h)
        return self.norm(h)


class _TinyModel(nn.Module):
    def __init__(self, vocab_size, hidden, n_layers, n_heads, intermediate):
        super().__init__()
        self.model = _TinyInnerModel(vocab_size, hidden, n_layers, n_heads, intermediate)
        self.lm_head = nn.Linear(hidden, vocab_size, bias=False)

    def __call__(self, input_ids):
        h = self.model(input_ids)
        return self.lm_head(h)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_dummy_handle():
    """Create a minimal ModelHandle with a tiny MLX model for testing."""
    from unittest.mock import MagicMock
    from obliteratus.models.loader import ModelHandle

    config = {
        "model_type": "llama",
        "vocab_size": 1000,
        "hidden_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "intermediate_size": 256,
    }
    model = _TinyModel(
        vocab_size=1000, hidden=64, n_layers=2, n_heads=2, intermediate=256
    )
    mx.eval(model.parameters())

    tokenizer = MagicMock()
    tokenizer.pad_token = "<pad>"
    tokenizer.eos_token = "<eos>"

    handle = ModelHandle(
        model=model,
        tokenizer=tokenizer,
        config=config,
        model_name="llama-test",
        task="causal_lm",
    )
    handle.snapshot()
    return handle


@pytest.fixture
def handle():
    return _make_dummy_handle()


# ---------------------------------------------------------------------------
# Registry tests
# ---------------------------------------------------------------------------

class TestRegistry:
    def test_all_strategies_registered(self):
        expected = {"layer_removal", "head_pruning", "ffn_ablation", "embedding_ablation"}
        assert expected.issubset(set(STRATEGY_REGISTRY.keys()))

    def test_get_strategy_returns_instance(self):
        strat = get_strategy("layer_removal")
        assert strat.name == "layer_removal"

    def test_get_unknown_strategy_raises(self):
        with pytest.raises(KeyError, match="Unknown strategy"):
            get_strategy("nonexistent_strategy")


# ---------------------------------------------------------------------------
# Layer removal
# ---------------------------------------------------------------------------

class TestLayerRemoval:
    def test_enumerate(self, handle):
        strat = get_strategy("layer_removal")
        specs = strat.enumerate(handle)
        assert len(specs) == handle.num_layers
        assert all(s.strategy_name == "layer_removal" for s in specs)

    def test_apply_zeros_layer(self, handle):
        strat = get_strategy("layer_removal")
        specs = strat.enumerate(handle)
        strat.apply(handle, specs[0])

        from obliteratus.strategies.utils import get_layer_modules
        layer = get_layer_modules(handle)[0]
        # Check that attention weights are zeroed
        assert mx.all(layer.self_attn.o_proj.weight == 0), "Layer params should be zeroed after ablation"

    def test_restore_after_ablation(self, handle):
        strat = get_strategy("layer_removal")
        specs = strat.enumerate(handle)

        from obliteratus.strategies.utils import get_layer_modules
        original_weight = get_layer_modules(handle)[0].self_attn.q_proj.weight * 1  # copy

        strat.apply(handle, specs[0])
        handle.restore()

        restored_weight = get_layer_modules(handle)[0].self_attn.q_proj.weight
        assert mx.allclose(original_weight, restored_weight)


# ---------------------------------------------------------------------------
# Head pruning
# ---------------------------------------------------------------------------

class TestHeadPruning:
    def test_enumerate(self, handle):
        strat = get_strategy("head_pruning")
        specs = strat.enumerate(handle)
        assert len(specs) == handle.num_layers * handle.num_heads

    def test_apply_zeros_head(self, handle):
        strat = get_strategy("head_pruning")
        spec = AblationSpec(
            strategy_name="head_pruning",
            component="layer_0_head_0",
            description="test",
            metadata={"layer_idx": 0, "head_idx": 0},
        )
        strat.apply(handle, spec)

        from obliteratus.strategies.utils import get_layer_modules, get_attention_module
        attn = get_attention_module(get_layer_modules(handle)[0], handle.architecture)
        head_dim = handle.hidden_size // handle.num_heads
        # o_proj weight first head_dim columns should be zeroed
        if hasattr(attn, "o_proj"):
            weight = attn.o_proj.weight
            assert mx.all(weight[:, 0:head_dim] == 0)


# ---------------------------------------------------------------------------
# FFN ablation
# ---------------------------------------------------------------------------

class TestFFNAblation:
    def test_enumerate(self, handle):
        strat = get_strategy("ffn_ablation")
        specs = strat.enumerate(handle)
        assert len(specs) == handle.num_layers

    def test_apply_zeros_ffn(self, handle):
        strat = get_strategy("ffn_ablation")
        specs = strat.enumerate(handle)
        strat.apply(handle, specs[0])

        from obliteratus.strategies.utils import get_layer_modules, get_ffn_module
        ffn = get_ffn_module(get_layer_modules(handle)[0], handle.architecture)
        # Check that FFN weights are zeroed
        assert mx.all(ffn.gate_proj.weight == 0)
        assert mx.all(ffn.down_proj.weight == 0)


# ---------------------------------------------------------------------------
# Embedding ablation
# ---------------------------------------------------------------------------

class TestEmbeddingAblation:
    def test_enumerate(self, handle):
        strat = get_strategy("embedding_ablation")
        specs = strat.enumerate(handle)
        assert len(specs) > 0

    def test_apply_zeros_dims(self, handle):
        strat = get_strategy("embedding_ablation")
        spec = AblationSpec(
            strategy_name="embedding_ablation",
            component="embed_dims_0_4",
            description="test",
            metadata={"dim_start": 0, "dim_end": 4},
        )
        strat.apply(handle, spec)

        from obliteratus.strategies.utils import get_embedding_module
        emb = get_embedding_module(handle)
        weight = emb.weight
        assert mx.all(weight[:, 0:4] == 0)
