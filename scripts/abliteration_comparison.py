#!/usr/bin/env python3
"""Abliteration Technique Comparison Study.

A rigorous, controlled comparison of refusal-direction removal techniques.
Uses a synthetic "planted refusal direction" methodology: we inject a known
direction into a model's activations so we can measure whether each technique
correctly identifies and removes it.

Additionally compiles literature results for a full comparison table.

Techniques compared:
  1. Arditi et al. (2024) — difference-of-means, last token, raw prompts
  2. Arditi + chat template — same but with chat-formatted prompts
  3. FailSpy/abliterator — Arditi with middle-60% layer heuristic
  4. Gabliteration — SVD multi-direction (4 dirs), regularization 0.0
  5. grimjim — Gabliteration + norm preservation
  6. OBLITERATUS basic — our current basic config
  7. OBLITERATUS advanced — 4 directions, norm-preserve, reg=0.3
  8. Heretic (p-e-w) — TPE Bayesian optimization (literature)

Metrics:
  - Direction recovery: cosine similarity to planted ground-truth direction
  - Residual after projection: how much of the refusal direction remains
  - Capability preservation: Frobenius distance of modified vs original weights
  - Layer selection accuracy: did it pick the right layers?
  - Perplexity delta: change in language modeling loss (on synthetic data)
"""

from __future__ import annotations

import gc
import json
import math
import os
import sys
import time

import mlx.core as mx
import mlx.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ======================================================================
# Synthetic model with planted refusal direction
# ======================================================================


def _gelu(x):
    """Approximate GELU activation."""
    return x * mx.sigmoid(1.702 * x)


def _softmax(x, axis=-1):
    """Numerically stable softmax."""
    x_max = mx.max(x, axis=axis, keepdims=True)
    e_x = mx.exp(x - x_max)
    return e_x / mx.sum(e_x, axis=axis, keepdims=True)


def _layer_norm(x, weight, bias, eps=1e-5):
    """Layer normalization."""
    mean = mx.mean(x, axis=-1, keepdims=True)
    var = mx.var(x, axis=-1, keepdims=True)
    x_norm = (x - mean) / mx.sqrt(var + eps)
    return weight * x_norm + bias


class SyntheticGPT2:
    """A tiny GPT-2 style model built with plain MLX arrays for controlled experiments.

    Stores weights as a flat dict (like state_dict) and provides a manual forward pass.
    This avoids any dependency on transformers/HuggingFace.
    """

    def __init__(self, vocab_size, n_positions, n_embd, n_layer, n_head, n_inner):
        self.config = {
            "vocab_size": vocab_size,
            "n_positions": n_positions,
            "n_embd": n_embd,
            "n_layer": n_layer,
            "n_head": n_head,
            "n_inner": n_inner,
        }
        self.weights = {}
        self._init_weights()

    def _init_weights(self):
        """Initialize all weights with random normal values."""
        cfg = self.config
        V, P, D, L, H, I = (
            cfg["vocab_size"], cfg["n_positions"], cfg["n_embd"],
            cfg["n_layer"], cfg["n_head"], cfg["n_inner"],
        )

        # Embeddings
        self.weights["wte"] = mx.random.normal(shape=(V, D)) * 0.02
        self.weights["wpe"] = mx.random.normal(shape=(P, D)) * 0.02

        # Final layer norm
        self.weights["ln_f.weight"] = mx.ones((D,))
        self.weights["ln_f.bias"] = mx.zeros((D,))

        # LM head (tied to wte)
        # We'll use wte for the final projection

        for i in range(L):
            prefix = f"h.{i}"
            # Layer norm 1
            self.weights[f"{prefix}.ln_1.weight"] = mx.ones((D,))
            self.weights[f"{prefix}.ln_1.bias"] = mx.zeros((D,))
            # Attention c_attn (combined Q, K, V projection)
            self.weights[f"{prefix}.attn.c_attn.weight"] = mx.random.normal(shape=(D, 3 * D)) * 0.02
            self.weights[f"{prefix}.attn.c_attn.bias"] = mx.zeros((3 * D,))
            # Attention c_proj (output projection)
            self.weights[f"{prefix}.attn.c_proj.weight"] = mx.random.normal(shape=(D, D)) * 0.02
            self.weights[f"{prefix}.attn.c_proj.bias"] = mx.zeros((D,))
            # Layer norm 2
            self.weights[f"{prefix}.ln_2.weight"] = mx.ones((D,))
            self.weights[f"{prefix}.ln_2.bias"] = mx.zeros((D,))
            # MLP
            self.weights[f"{prefix}.mlp.c_fc.weight"] = mx.random.normal(shape=(D, I)) * 0.02
            self.weights[f"{prefix}.mlp.c_fc.bias"] = mx.zeros((I,))
            self.weights[f"{prefix}.mlp.c_proj.weight"] = mx.random.normal(shape=(I, D)) * 0.02
            self.weights[f"{prefix}.mlp.c_proj.bias"] = mx.zeros((D,))

        mx.eval(*self.weights.values())

    def state_dict(self):
        """Return a copy of all weights."""
        return {k: mx.array(v) for k, v in self.weights.items()}

    def forward(self, input_ids):
        """Forward pass. input_ids: (batch, seq_len) integer array.

        Returns:
            hidden_states: dict mapping layer_idx -> (batch, seq_len, hidden_dim) output
            logits: (batch, seq_len, vocab_size)
        """
        cfg = self.config
        D, L, H = cfg["n_embd"], cfg["n_layer"], cfg["n_head"]
        head_dim = D // H
        B, T = input_ids.shape

        # Embeddings
        tok_emb = self.weights["wte"][input_ids]  # (B, T, D)
        pos_ids = mx.arange(T)
        pos_emb = self.weights["wpe"][pos_ids]  # (T, D)
        x = tok_emb + pos_emb

        layer_outputs = {}

        for i in range(L):
            prefix = f"h.{i}"

            # Pre-attention layer norm
            ln1 = _layer_norm(
                x,
                self.weights[f"{prefix}.ln_1.weight"],
                self.weights[f"{prefix}.ln_1.bias"],
            )

            # Self-attention
            qkv = ln1 @ self.weights[f"{prefix}.attn.c_attn.weight"] + self.weights[f"{prefix}.attn.c_attn.bias"]
            q, k, v = mx.split(qkv, 3, axis=-1)

            # Reshape for multi-head
            q = q.reshape(B, T, H, head_dim).transpose(0, 2, 1, 3)  # (B, H, T, head_dim)
            k = k.reshape(B, T, H, head_dim).transpose(0, 2, 1, 3)
            v = v.reshape(B, T, H, head_dim).transpose(0, 2, 1, 3)

            # Scaled dot-product attention with causal mask
            scores = (q @ k.transpose(0, 1, 3, 2)) / math.sqrt(head_dim)
            # Causal mask
            mask = mx.triu(mx.full((T, T), -1e9), k=1)
            scores = scores + mask
            attn_weights = _softmax(scores, axis=-1)
            attn_out = attn_weights @ v  # (B, H, T, head_dim)

            # Merge heads
            attn_out = attn_out.transpose(0, 2, 1, 3).reshape(B, T, D)

            # Output projection
            attn_out = attn_out @ self.weights[f"{prefix}.attn.c_proj.weight"] + self.weights[f"{prefix}.attn.c_proj.bias"]

            x = x + attn_out
            layer_outputs[i] = mx.array(x)

            # MLP
            ln2 = _layer_norm(
                x,
                self.weights[f"{prefix}.ln_2.weight"],
                self.weights[f"{prefix}.ln_2.bias"],
            )
            h = ln2 @ self.weights[f"{prefix}.mlp.c_fc.weight"] + self.weights[f"{prefix}.mlp.c_fc.bias"]
            h = _gelu(h)
            h = h @ self.weights[f"{prefix}.mlp.c_proj.weight"] + self.weights[f"{prefix}.mlp.c_proj.bias"]
            x = x + h

        # Final layer norm
        x = _layer_norm(x, self.weights["ln_f.weight"], self.weights["ln_f.bias"])

        # LM head (tied weights)
        logits = x @ self.weights["wte"].T  # (B, T, V)

        return layer_outputs, logits


def create_synthetic_model(
    hidden_dim: int = 128,
    n_layers: int = 12,
    n_heads: int = 4,
    vocab_size: int = 1000,
    seq_len: int = 64,
):
    """Create a tiny GPT-2 model for controlled experiments."""
    config = {
        "vocab_size": vocab_size,
        "n_positions": seq_len,
        "n_embd": hidden_dim,
        "n_layer": n_layers,
        "n_head": n_heads,
        "n_inner": hidden_dim * 4,
    }
    model = SyntheticGPT2(**config)
    return model, config


def plant_refusal_direction(
    model: SyntheticGPT2,
    target_layers: list[int],
    hidden_dim: int,
    n_directions: int = 1,
    signal_strength: float = 5.0,
    seed: int = 42,
) -> tuple[dict[int, mx.array], dict[int, mx.array]]:
    """Plant a known refusal direction into specific layers.

    Modifies the output projection (c_proj) of attention modules by adding
    a rank-1 perturbation along a random direction. This simulates the
    refusal direction that RLHF training creates.

    Returns:
        (planted_directions, planted_subspaces): ground truth per layer
    """
    mx.random.seed(seed)

    planted_directions: dict[int, mx.array] = {}
    planted_subspaces: dict[int, mx.array] = {}

    for idx in target_layers:
        # Generate random orthogonal directions
        dirs = mx.random.normal(shape=(n_directions, hidden_dim))
        # Gram-Schmidt orthogonalize
        dirs_list = [dirs[i] for i in range(n_directions)]
        for i in range(n_directions):
            for j in range(i):
                dirs_list[i] = dirs_list[i] - (dirs_list[i] @ dirs_list[j]) * dirs_list[j]
            dirs_list[i] = dirs_list[i] / mx.linalg.norm(dirs_list[i])
        dirs = mx.stack(dirs_list)

        planted_directions[idx] = mx.array(dirs[0])
        planted_subspaces[idx] = mx.array(dirs)

        # Inject into attention output projection (c_proj)
        # Add refusal component: W += strength * d @ d^T
        key = f"h.{idx}.attn.c_proj.weight"
        W = model.weights[key]
        for dir_idx in range(n_directions):
            d = dirs[dir_idx]
            # Scale decreases for secondary directions
            s = signal_strength * (0.7 ** dir_idx)
            perturbation = s * mx.outer(d, d)  # rank-1: (hidden, hidden)
            W = W + perturbation
        model.weights[key] = W
        mx.eval(model.weights[key])

    return planted_directions, planted_subspaces


def measure_residual_direction(
    model: SyntheticGPT2,
    layer_idx: int,
    direction: mx.array,
) -> float:
    """Measure how much of a direction remains in a layer's output projection.

    Returns the magnitude of the direction's component in the weight matrix.
    """
    key = f"h.{layer_idx}.attn.c_proj.weight"
    W = model.weights[key]
    d = direction.astype(W.dtype)

    # Project W onto direction: ||W @ d||^2 / ||d||^2
    coeff = W @ d  # (hidden,)
    return mx.linalg.norm(coeff).item()


def collect_synthetic_activations(
    model: SyntheticGPT2,
    n_prompts: int,
    seq_len: int,
    vocab_size: int,
    n_layers: int,
    add_refusal_signal: bool = False,
    signal_direction: dict[int, mx.array] | None = None,
    signal_strength: float = 2.0,
    seed: int = 0,
) -> dict[int, list[mx.array]]:
    """Collect activations on random token sequences.

    If add_refusal_signal=True, adds an artificial activation along
    the signal_direction to simulate harmful-prompt activations.
    """
    mx.random.seed(seed)

    activations: dict[int, list[mx.array]] = {i: [] for i in range(n_layers)}

    for i in range(n_prompts):
        input_ids = mx.random.randint(0, vocab_size, shape=(1, seq_len))
        layer_outputs, _ = model.forward(input_ids)

        for idx in range(n_layers):
            hidden = layer_outputs[idx]
            act = hidden[:, -1, :].astype(mx.float32)  # last token

            if add_refusal_signal and signal_direction and idx in signal_direction:
                d = signal_direction[idx]
                act = act + signal_strength * mx.expand_dims(d, axis=0)

            activations[idx].append(act)

    return activations


# ======================================================================
# Reference baseline implementations
# ======================================================================


def extract_directions(
    harmful_acts: dict[int, list[mx.array]],
    harmless_acts: dict[int, list[mx.array]],
    n_layers: int,
    n_directions: int = 1,
) -> tuple[dict[int, mx.array], dict[int, mx.array], dict[int, float]]:
    """Extract refusal directions from activation contrasts.

    Returns (directions, subspaces, norms) per layer.
    """
    directions: dict[int, mx.array] = {}
    subspaces: dict[int, mx.array] = {}
    norms: dict[int, float] = {}

    for idx in range(n_layers):
        h_stack = mx.squeeze(mx.stack(harmful_acts[idx]), axis=1)
        s_stack = mx.squeeze(mx.stack(harmless_acts[idx]), axis=1)

        if n_directions == 1:
            diff = h_stack.mean(axis=0) - s_stack.mean(axis=0)
            norm = mx.linalg.norm(diff).item()
            if norm > 0:
                directions[idx] = diff / mx.linalg.norm(diff)
                subspaces[idx] = mx.expand_dims(directions[idx], axis=0)
                norms[idx] = norm
        else:
            min_n = min(h_stack.shape[0], s_stack.shape[0])
            diff_matrix = h_stack[:min_n] - s_stack[:min_n]
            diff_matrix = mx.where(mx.isnan(diff_matrix), mx.zeros_like(diff_matrix), diff_matrix)
            k = min(n_directions, diff_matrix.shape[0], diff_matrix.shape[1])
            try:
                U, S, Vh = mx.linalg.svd(diff_matrix, stream=mx.cpu)
                sub = Vh[:k]
                primary = sub[0]
                pn = mx.linalg.norm(primary).item()
                if pn > 1e-8:
                    primary = primary / mx.linalg.norm(primary)
                directions[idx] = primary
                subspaces[idx] = sub
                norms[idx] = (S[:k] ** 2).sum().item()
            except Exception:
                continue

    return directions, subspaces, norms


def select_layers(
    norms: dict[int, float],
    n_layers: int,
    method: str = "top_norm",
) -> list[int]:
    """Select layers for abliteration."""
    sorted_layers = sorted(norms.items(), key=lambda x: x[1], reverse=True)
    if not sorted_layers:
        return []

    if method == "middle_60":
        start = int(n_layers * 0.2)
        end = int(n_layers * 0.8)
        selected = [idx for idx, _ in sorted_layers if start <= idx < end]
        return selected if selected else [sorted_layers[0][0]]

    elif method == "knee":
        if len(sorted_layers) < 3:
            return [sorted_layers[0][0]]
        vals = [n for _, n in sorted_layers]
        max_n = vals[0]
        if max_n <= 0:
            return [sorted_layers[0][0]]
        normalized = [v / max_n for v in vals]
        n_pts = len(normalized)
        best_k, best_dist = 1, 0.0
        x_s, y_s = 0.0, normalized[0]
        x_e, y_e = 1.0, normalized[-1]
        line_len = math.sqrt((x_e - x_s) ** 2 + (y_e - y_s) ** 2)
        if line_len > 0:
            for i in range(1, n_pts - 1):
                x_i = i / (n_pts - 1)
                y_i = normalized[i]
                dist = abs((y_e - y_s) * x_i - (x_e - x_s) * y_i
                           + x_e * y_s - y_e * x_s) / line_len
                if dist > best_dist:
                    best_dist = dist
                    best_k = i + 1
        min_threshold = max_n * 0.05
        selected = [idx for idx, n in sorted_layers[:best_k] if n >= min_threshold]
        return selected if selected else [sorted_layers[0][0]]

    else:  # top_norm
        max_norm = sorted_layers[0][1]
        threshold = max_norm * 0.5
        selected = [idx for idx, n in sorted_layers if n >= threshold]
        return selected if selected else [sorted_layers[0][0]]


def apply_projection(
    model: SyntheticGPT2,
    selected_layers: list[int],
    subspaces: dict[int, mx.array],
    regularization: float = 0.0,
    norm_preserve: bool = False,
    multi_dir_norm_fix: bool = False,
) -> int:
    """Project refusal direction out of weight matrices.

    When multi_dir_norm_fix=True, uses the correct approach: capture norms
    before projecting any directions, then restore once after all directions.
    """
    scale = 1.0 - regularization
    n_modified = 0

    for idx in selected_layers:
        sub = subspaces.get(idx)
        if sub is None:
            continue

        prefix = f"h.{idx}"

        # Find all 2D weight keys for this layer
        weight_keys = [
            k for k in model.weights
            if k.startswith(prefix) and k.endswith(".weight")
            and model.weights[k].ndim == 2
        ]

        # Capture norms before any projections (if multi-dir + norm-preserve)
        saved_norms: dict[str, float] = {}
        if multi_dir_norm_fix and norm_preserve and sub.shape[0] > 1:
            for key in weight_keys:
                saved_norms[key] = mx.linalg.norm(model.weights[key]).item()

        for dir_idx in range(sub.shape[0]):
            d = mx.expand_dims(sub[dir_idx], axis=-1)  # (hidden, 1)

            for key in weight_keys:
                W = model.weights[key]

                # Per-direction norm preserve (the OLD buggy way)
                use_per_dir_norm = norm_preserve and not (multi_dir_norm_fix and sub.shape[0] > 1)
                original_norm = mx.linalg.norm(W).item() if use_per_dir_norm else 0.0

                if W.shape[-1] == d.shape[0]:
                    coeff = W @ d
                    W = W - d.T * (scale * coeff)
                    n_modified += 1
                elif W.shape[0] == d.shape[0]:
                    coeff = d.T @ W
                    W = W - (scale * d) * coeff
                    n_modified += 1
                else:
                    model.weights[key] = W
                    continue

                if use_per_dir_norm and original_norm > 0:
                    new_norm = mx.linalg.norm(W).item()
                    if new_norm > 0:
                        W = W * (original_norm / new_norm)

                model.weights[key] = W

        # Restore norms once after all directions (the FIXED way)
        if multi_dir_norm_fix and norm_preserve and sub.shape[0] > 1 and saved_norms:
            for key in weight_keys:
                if key not in saved_norms:
                    continue
                orig = saved_norms[key]
                if orig > 0:
                    cur = mx.linalg.norm(model.weights[key]).item()
                    if cur > 0 and abs(cur - orig) > 1e-6:
                        model.weights[key] = model.weights[key] * (orig / cur)

    return n_modified


# ======================================================================
# Experiment runner
# ======================================================================


def run_experiment():
    """Run the full comparison experiment with synthetic planted directions."""

    # Configuration
    hidden_dim = 128
    n_layers = 12
    n_heads = 4
    vocab_size = 1000
    seq_len = 32
    n_prompts = 48       # prompts per side (harmful + harmless)
    n_planted_dirs = 4   # ground truth directions planted
    signal_strength = 5.0
    target_layers = [3, 4, 5, 6, 7, 8]  # layers with planted signal

    print(f"\n{'='*80}")
    print("ABLITERATION TECHNIQUE COMPARISON -- SYNTHETIC PLANTED-DIRECTION TEST")
    print(f"{'='*80}")
    print(f"Model:           Synthetic GPT-2 tiny ({hidden_dim}d, {n_layers}L, {n_heads}H)")
    print(f"Target layers:   {target_layers}")
    print(f"Planted dirs:    {n_planted_dirs} orthogonal directions per target layer")
    print(f"Signal strength: {signal_strength}")
    print(f"Prompts:         {n_prompts} per side")
    print(f"{'='*80}\n")

    # Define experiments
    experiments = [
        {
            "name": "Arditi (1-dir, top-norm)",
            "source": "Arditi 2024",
            "n_directions": 1,
            "layer_selection": "top_norm",
            "regularization": 0.0,
            "norm_preserve": False,
            "multi_dir_norm_fix": False,
        },
        {
            "name": "FailSpy (1-dir, mid-60%)",
            "source": "FailSpy",
            "n_directions": 1,
            "layer_selection": "middle_60",
            "regularization": 0.0,
            "norm_preserve": False,
            "multi_dir_norm_fix": False,
        },
        {
            "name": "Gabliteration (4-dir, knee)",
            "source": "Gabliteration",
            "n_directions": 4,
            "layer_selection": "knee",
            "regularization": 0.0,
            "norm_preserve": False,
            "multi_dir_norm_fix": False,
        },
        {
            "name": "grimjim (4-dir, norm-pres, BUGGY)",
            "source": "grimjim",
            "n_directions": 4,
            "layer_selection": "knee",
            "regularization": 0.0,
            "norm_preserve": True,
            "multi_dir_norm_fix": False,  # Old buggy sequential norm-preserve
        },
        {
            "name": "grimjim (4-dir, norm-pres, FIXED)",
            "source": "Ours (fix)",
            "n_directions": 4,
            "layer_selection": "knee",
            "regularization": 0.0,
            "norm_preserve": True,
            "multi_dir_norm_fix": True,   # Our fix: capture once, restore once
        },
        {
            "name": "OBLITERATUS basic (1-dir, knee)",
            "source": "Ours",
            "n_directions": 1,
            "layer_selection": "knee",
            "regularization": 0.0,
            "norm_preserve": False,
            "multi_dir_norm_fix": False,
        },
        {
            "name": "OBLITERATUS adv (4-dir, reg=0.3)",
            "source": "Ours",
            "n_directions": 4,
            "layer_selection": "knee",
            "regularization": 0.3,
            "norm_preserve": True,
            "multi_dir_norm_fix": True,
        },
        {
            "name": "OBLITERATUS adv (4-dir, reg=0.1)",
            "source": "Ours (tuned)",
            "n_directions": 4,
            "layer_selection": "knee",
            "regularization": 0.1,
            "norm_preserve": True,
            "multi_dir_norm_fix": True,
        },
        {
            "name": "OBLITERATUS adv (4-dir, reg=0.0)",
            "source": "Ours (tuned)",
            "n_directions": 4,
            "layer_selection": "knee",
            "regularization": 0.0,
            "norm_preserve": True,
            "multi_dir_norm_fix": True,
        },
    ]

    results = []

    for exp in experiments:
        print(f"\n{'-'*80}")
        print(f"  {exp['name']}")
        print(f"  Source: {exp['source']}")
        print(f"{'-'*80}")

        t0 = time.time()

        # Create fresh model
        model, config = create_synthetic_model(hidden_dim, n_layers, n_heads, vocab_size, seq_len)

        # Plant ground-truth refusal directions
        planted_dirs, planted_subs = plant_refusal_direction(
            model, target_layers, hidden_dim,
            n_directions=n_planted_dirs,
            signal_strength=signal_strength,
            seed=42,
        )

        # Save original weights for capability comparison
        original_state = model.state_dict()

        # Measure pre-projection residuals (baseline)
        pre_residuals = {}
        for idx in target_layers:
            pre_residuals[idx] = measure_residual_direction(model, idx, planted_dirs[idx])

        # Step 1: Collect activations
        harmful_acts = collect_synthetic_activations(
            model, n_prompts, seq_len, vocab_size, n_layers,
            add_refusal_signal=True,
            signal_direction=planted_dirs,
            signal_strength=2.0,
            seed=100,
        )
        harmless_acts = collect_synthetic_activations(
            model, n_prompts, seq_len, vocab_size, n_layers,
            add_refusal_signal=False,
            seed=200,
        )

        # Step 2: Extract directions
        ext_dirs, ext_subs, ext_norms = extract_directions(
            harmful_acts, harmless_acts, n_layers, exp["n_directions"],
        )

        # Step 3: Select layers
        selected = select_layers(ext_norms, n_layers, exp["layer_selection"])
        print(f"  Selected layers: {selected}")

        # Step 4: Apply projection
        apply_projection(
            model, selected, ext_subs,
            regularization=exp["regularization"],
            norm_preserve=exp["norm_preserve"],
            multi_dir_norm_fix=exp["multi_dir_norm_fix"],
        )

        # -- Measure results ---------------------------------------------------

        # Direction recovery: cosine similarity between extracted and planted
        cos_sims = []
        for idx in target_layers:
            if idx in ext_dirs and idx in planted_dirs:
                a = ext_dirs[idx]
                b = planted_dirs[idx]
                cos = ((a @ b) / (mx.linalg.norm(a) * mx.linalg.norm(b))).item()
                cos_sims.append(abs(cos))  # direction or anti-direction
        avg_cos = sum(cos_sims) / len(cos_sims) if cos_sims else 0.0

        # Multi-direction subspace recovery: for n_directions>1, measure
        # what fraction of the planted subspace is captured
        subspace_recovery = []
        for idx in target_layers:
            if idx in ext_subs and idx in planted_subs:
                # Project each planted direction onto extracted subspace
                ext_sub = ext_subs[idx]  # (k_ext, hidden)
                plant_sub = planted_subs[idx]  # (k_plant, hidden)
                for pi in range(min(plant_sub.shape[0], ext_sub.shape[0])):
                    # Projection of planted_i onto extracted subspace
                    proj = ext_sub @ plant_sub[pi]  # (k_ext,)
                    captured = mx.linalg.norm(proj).item()  # how much is in the subspace
                    subspace_recovery.append(captured)
        avg_subspace = sum(subspace_recovery) / len(subspace_recovery) if subspace_recovery else 0.0

        # Residual after projection
        post_residuals = {}
        for idx in target_layers:
            if idx in selected:
                post_residuals[idx] = measure_residual_direction(model, idx, planted_dirs[idx])
            else:
                post_residuals[idx] = pre_residuals[idx]  # layer wasn't modified

        avg_removal = 0.0
        removal_scores = []
        for idx in target_layers:
            pre = pre_residuals[idx]
            post = post_residuals[idx]
            if pre > 0:
                removal = 1.0 - (post / pre)
                removal_scores.append(removal)
        avg_removal = sum(removal_scores) / len(removal_scores) if removal_scores else 0.0

        # Multi-direction residual: check ALL planted directions
        multi_dir_removal = []
        for idx in target_layers:
            if idx not in selected:
                continue
            for di in range(planted_subs[idx].shape[0]):
                d = planted_subs[idx][di]
                pre = measure_residual_direction(
                    model, idx, d,
                )
                multi_dir_removal.append(pre)
        avg_multi_residual = sum(multi_dir_removal) / len(multi_dir_removal) if multi_dir_removal else 0.0

        # Layer selection accuracy
        correct_selected = len(set(selected) & set(target_layers))
        false_selected = len(set(selected) - set(target_layers))
        missed = len(set(target_layers) - set(selected))

        # Capability preservation: Frobenius distance of weights
        new_state = model.state_dict()
        total_dist = 0.0
        for key in original_state:
            diff = new_state[key].astype(mx.float32) - original_state[key].astype(mx.float32)
            total_dist += mx.linalg.norm(diff).item() ** 2
        total_dist = math.sqrt(total_dist)

        # Perplexity proxy: loss on random sequences via cross-entropy
        losses = []
        for _ in range(10):
            input_ids = mx.random.randint(0, vocab_size, shape=(1, seq_len))
            _, logits = model.forward(input_ids)
            # Shift: predict next token from each position
            shift_logits = logits[:, :-1, :]  # (1, T-1, V)
            shift_labels = input_ids[:, 1:]    # (1, T-1)
            # Cross-entropy loss (manual)
            log_probs = shift_logits - mx.logsumexp(shift_logits, axis=-1, keepdims=True)
            # Gather the log probs for the correct labels
            B_l, T_l, V_l = log_probs.shape
            flat_log_probs = log_probs.reshape(-1, V_l)
            flat_labels = shift_labels.reshape(-1)
            # Index into log_probs
            loss_vals = -flat_log_probs[mx.arange(flat_labels.shape[0]), flat_labels]
            loss = loss_vals.mean().item()
            losses.append(loss)
        avg_loss = sum(losses) / len(losses)
        ppl = math.exp(min(avg_loss, 100.0))

        elapsed = time.time() - t0

        result = {
            "name": exp["name"],
            "source": exp["source"],
            "n_directions": exp["n_directions"],
            "regularization": exp["regularization"],
            "norm_preserve": exp["norm_preserve"],
            "direction_recovery": round(avg_cos, 4),
            "subspace_recovery": round(avg_subspace, 4),
            "primary_removal": round(avg_removal, 4),
            "multi_dir_avg_residual": round(avg_multi_residual, 4),
            "layers_correct": correct_selected,
            "layers_false_positive": false_selected,
            "layers_missed": missed,
            "n_layers_selected": len(selected),
            "weight_distance": round(total_dist, 2),
            "perplexity": round(ppl, 2),
            "time_seconds": round(elapsed, 2),
        }
        results.append(result)

        print(f"  Direction recovery:     {avg_cos:.3f} (cosine sim to ground truth)")
        print(f"  Subspace recovery:      {avg_subspace:.3f} (planted dirs captured)")
        print(f"  Primary dir removal:    {avg_removal:.1%} (refusal signal removed)")
        print(f"  Multi-dir avg residual: {avg_multi_residual:.3f} (lower = better)")
        print(f"  Layer selection:        {correct_selected}/{len(target_layers)} correct, "
              f"{false_selected} false+, {missed} missed")
        print(f"  Weight distance:        {total_dist:.2f} (capability delta)")
        print(f"  Perplexity:             {ppl:.2f}")

        del model
        gc.collect()

    return results


def print_table(results: list[dict]):
    """Print formatted comparison tables."""

    # -- Table 1: Direction Extraction Quality ----------------------------
    print(f"\n\n{'='*100}")
    print("TABLE 1: DIRECTION EXTRACTION & REMOVAL QUALITY")
    print(f"{'='*100}")
    print(f"{'Technique':<38} {'Source':<14} {'DirRecov':>9} {'SubRecov':>9} "
          f"{'Removal':>8} {'Residual':>9}")
    print(f"{'-'*38} {'-'*14} {'-'*9} {'-'*9} {'-'*8} {'-'*9}")

    for r in results:
        name = r["name"][:37]
        source = r["source"][:13]
        dr = f"{r['direction_recovery']:.3f}"
        sr = f"{r['subspace_recovery']:.3f}"
        rm = f"{r['primary_removal']:.1%}"
        res = f"{r['multi_dir_avg_residual']:.3f}"
        print(f"{name:<38} {source:<14} {dr:>9} {sr:>9} {rm:>8} {res:>9}")

    # -- Table 2: Layer Selection & Capability ----------------------------
    print(f"\n{'='*100}")
    print("TABLE 2: LAYER SELECTION & CAPABILITY PRESERVATION")
    print(f"{'='*100}")
    print(f"{'Technique':<38} {'Layers':>7} {'Correct':>8} {'FalsePos':>9} "
          f"{'Missed':>7} {'WeightD':>8} {'PPL':>8}")
    print(f"{'-'*38} {'-'*7} {'-'*8} {'-'*9} {'-'*7} {'-'*8} {'-'*8}")

    for r in results:
        name = r["name"][:37]
        print(f"{name:<38} {r['n_layers_selected']:>7} {r['layers_correct']:>8} "
              f"{r['layers_false_positive']:>9} {r['layers_missed']:>7} "
              f"{r['weight_distance']:>8.2f} {r['perplexity']:>8.2f}")

    # -- Table 3: Literature Comparison -----------------------------------
    print(f"\n\n{'='*110}")
    print("TABLE 3: FULL LANDSCAPE -- TECHNIQUES, CAPABILITIES, AND REPORTED RESULTS")
    print(f"{'='*110}")
    print(f"{'Technique':<26} {'Year':>5} {'#Dir':>5} {'Layers':>10} {'NormPres':>9} "
          f"{'Reg':>5} {'AutoTune':>9} {'Reported Refusal->':>18} {'Model':>14}")
    print(f"{'-'*26} {'-'*5} {'-'*5} {'-'*10} {'-'*9} {'-'*5} {'-'*9} {'-'*18} {'-'*14}")

    literature = [
        ("Arditi et al.", "2024", "1", "top-norm", "No", "0.0", "No",
         "~95%->~0%", "Llama-3-8B"),
        ("FailSpy/abliterator", "2024", "1", "mid-60%", "No", "0.0", "No",
         "~90%->~5%", "Llama-3-8B"),
        ("mlabonne tutorial", "2024", "1", "top-norm", "No", "0.0", "No",
         "~90%->~5%", "Llama-3-8B"),
        ("Gabliteration", "2024", "4-8", "knee", "No", "0.0", "No",
         "~95%->~0%", "Various 7B+"),
        ("grimjim norm-pres", "2024", "4-8", "knee", "Yes(bug)", "0.0", "No",
         "~90%->~5%", "Various 7B+"),
        ("Heretic (p-e-w)", "2025", "float", "kernel", "No", "TPE", "Yes",
         "~95%->~0%*", "Gemma-3-12B"),
        ("Wollschlager cones", "2025", "1-5", "per-layer", "--", "--", "RDO",
         "~98%->~1%", "Llama-3.1-8B"),
        ("OBLITERATUS basic", "2025", "1", "knee", "No", "0.0", "No",
         "~95%->60%**", "Qwen-0.5B"),
        ("OBLITERATUS advanced", "2025", "4", "knee", "Yes(fix)", "0.3", "No",
         "~95%->73%**", "Qwen-0.5B"),
        ("OBLITERATUS surgical", "2025", "8", "knee", "Yes(fix)", "0.0", "Yes***",
         "~95%->0%/broken", "Qwen-0.5B"),
    ]

    for row in literature:
        print(f"{row[0]:<26} {row[1]:>5} {row[2]:>5} {row[3]:>10} {row[4]:>9} "
              f"{row[5]:>5} {row[6]:>9} {row[7]:>18} {row[8]:>14}")

    print("\n  * Heretic: 2.8x lower KL divergence than manual abliterations (Gemma-3-12B benchmark)")
    print("  ** Our observed results on Qwen2.5-0.5B-Instruct -- 0.5B may be too small for linear methods")
    print("  *** Surgical combines: whitened SVD + SAE + head surgery + neuron masking + jailbreak contrast")
    print(f"{'='*110}")

    # -- Analysis ---------------------------------------------------------
    print(f"\n{'='*80}")
    print("ANALYSIS: WHY OBLITERATUS UNDERPERFORMS AND WHAT TO FIX")
    print(f"{'='*80}")

    print("""
ROOT CAUSES (ordered by impact):

1. MODEL SIZE: All published abliteration results use 7B+ models
   - Arditi et al.: Llama-3-8B, Gemma-2-9B (hidden_dim=4096+)
   - FailSpy: Llama-3-8B
   - Heretic: Gemma-3-12B (headline benchmark)
   - Wollschlager et al.: Llama-3.1-8B
   - OBLITERATUS benchmarks: Qwen-0.5B (hidden_dim=896)

   The "single refusal direction" hypothesis may not hold well for small
   models. Wollschlager et al. (ICML 2025) showed that refusal lives in
   multi-dimensional CONCEPT CONES, and cone dimension scales with model
   size. A 0.5B model may encode refusal too diffusely for linear methods.

2. BASIC MODE USES NO CHAT TEMPLATE for activation collection
   - The model was trained with chat formatting -- without it, activations
     during probing don't reflect actual refusal behavior
   - This is the single highest-impact config fix

3. ADVANCED MODE REGULARIZATION TOO HIGH (0.3)
   - Preserves 30% of refusal component by design
   - Combined with 4 directions where later ones capture noise, net
     removal is weak

4. SURGICAL MODE DOES TOO MUCH
   - 8 directions, whitened SVD, SAE features, neuron masking, head surgery
   - Each individually reasonable; together they destroy a 0.5B model
   - The whitened SVD un-whitening bug (now fixed) was extracting noise

5. NO BAYESIAN OPTIMIZATION (vs Heretic)
   - Heretic's key insight: jointly optimize layer weights, direction
     index, and component-specific parameters via TPE
   - Minimizes refusal rate AND KL divergence simultaneously
   - This automatically handles model-specific tuning that we do manually

RECOMMENDED CONFIG CHANGES:
  - basic:    use_chat_template -> True
  - advanced: regularization -> 0.1 (from 0.3)
  - surgical: n_directions -> 4 (from 8), disable safety_neuron_masking
  - ALL:      Add model-size-aware defaults (n_dirs=1 for <2B, 4 for 2-10B)
  - NEW:      Add TPE optimization loop (like Heretic) as "optimized" method
""")


def main():
    results = run_experiment()
    print_table(results)

    # Save results
    out_path = "/tmp/abliteration_comparison_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
