"""Sparse Autoencoder (SAE) Feature-Level Abliteration.

Standard abliteration projects weight matrices along refusal directions
extracted from raw activation space. But the refusal direction in
activation space is a *linear combination* of many underlying features,
some safety-related and some capability-related. This cross-talk means
that projecting out the refusal direction also damages overlapping
capabilities.

Sparse Autoencoders decompose activations into an overcomplete set of
interpretable features. In this higher-dimensional feature space, refusal
may be represented by a small number of specific features that are
cleanly separable from capability features. By identifying and ablating
only the refusal features, we achieve more precise removal with less
collateral damage.

Approach:
  1. Train a lightweight SAE on residual stream activations at key layers
  2. Encode harmful and harmless activations through the SAE
  3. Identify features with large activation differences (refusal features)
  4. Convert refusal features back to hidden-space directions via the
     decoder weight columns
  5. Use these SAE-derived directions as more precise projection targets

The SAE-derived directions complement SVD-extracted directions by
operating in a disentangled feature space rather than raw activation
space.

References:
    - Cunningham et al. (2023): Sparse Autoencoders Find Highly Interpretable Features
    - Bricken et al. (2023): Towards Monosemanticity (Anthropic)
    - Templeton et al. (2024): Scaling Monosemanticity
    - EMNLP 2025: Understanding Refusal with Sparse Autoencoders
"""

from __future__ import annotations

from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers


@dataclass
class SAERefusalFeatures:
    """Result of SAE-based refusal feature identification."""

    layer_idx: int
    n_features_total: int
    n_refusal_features: int
    refusal_feature_indices: list[int]
    refusal_scores: mx.array          # per-feature refusal score
    sae_directions: mx.array           # (n_refusal, hidden_dim) — directions in hidden space
    variance_explained: float              # how much refusal variance these features capture
    reconstruction_loss: float             # SAE reconstruction quality


class SparseAutoencoder(nn.Module):
    """Lightweight sparse autoencoder for refusal feature extraction.

    Architecture: hidden_dim -> expansion * hidden_dim -> hidden_dim
    with ReLU activation for sparsity and L1 penalty on the latent.

    The decoder columns of identified refusal features give directions
    in hidden space that can be used for more precise abliteration.
    """

    def __init__(self, hidden_dim: int, expansion: int = 4, tied_weights: bool = True):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.n_features = expansion * hidden_dim
        self.tied_weights = tied_weights

        # Encoder: hidden -> features (overcomplete)
        self.encoder = nn.Linear(hidden_dim, self.n_features)
        # Decoder: features -> hidden (reconstruct)
        if not tied_weights:
            self.decoder = nn.Linear(self.n_features, hidden_dim)

        # Note: MLX nn.Linear initializes weights automatically.
        # For tied weights, decoder uses encoder.weight.T directly.

    def encode(self, x: mx.array) -> mx.array:
        """Encode to sparse feature activations."""
        return nn.relu(self.encoder(x))

    @property
    def decoder_weight(self) -> mx.array:
        """Return the decoder weight matrix."""
        if self.tied_weights:
            return self.encoder.weight.T
        return self.decoder.weight

    def decode(self, z: mx.array) -> mx.array:
        """Decode from features back to hidden space."""
        if self.tied_weights:
            # decoder_bias is stored as a separate parameter
            return z @ self.encoder.weight
        return self.decoder(z)

    def __call__(self, x: mx.array) -> tuple[mx.array, mx.array]:
        """Forward pass returning reconstruction and latent features."""
        z = self.encode(x)
        x_hat = self.decode(z)
        return x_hat, z


def train_sae(
    activations: list[mx.array],
    hidden_dim: int,
    expansion: int = 4,
    n_epochs: int = 50,
    lr: float = 3e-4,
    sparsity_coef: float = 1e-3,
    batch_size: int = 32,
    device: str | None = None,
    test_fraction: float = 0.2,
    patience: int = 5,
    quality_threshold: float = 0.1,
) -> SparseAutoencoder:
    """Train a sparse autoencoder on collected activations.

    Uses reconstruction loss + L1 sparsity penalty with train/test split,
    early stopping on held-out loss, and a reconstruction quality gate.

    Args:
        activations: List of activation arrays (each shape: (hidden_dim,) or (1, hidden_dim))
        hidden_dim: Model hidden dimension
        expansion: Feature expansion factor (features = expansion * hidden_dim)
        n_epochs: Training epochs
        lr: Learning rate
        sparsity_coef: L1 sparsity penalty weight
        batch_size: Mini-batch size
        device: Training device (ignored in MLX, unified memory).
        test_fraction: Fraction of data reserved for held-out validation
        patience: Early stopping patience (epochs without improvement)
        quality_threshold: Maximum acceptable held-out reconstruction MSE.
            If the final test loss exceeds this, a warning is emitted
            indicating the SAE directions may be unreliable.
    """
    import warnings

    # Stack and normalize activations
    X = mx.stack([a.squeeze() for a in activations]).astype(mx.float32)
    mean = X.mean(axis=0, keepdims=True)
    X = X - mean  # center activations

    # Train/test split
    n_samples = X.shape[0]
    n_test = max(1, int(n_samples * test_fraction))
    n_train = n_samples - n_test
    perm = mx.array(mx.random.permutation(n_samples))
    X_train = X[perm[:n_train]]
    X_test = X[perm[n_train:]]

    sae = SparseAutoencoder(hidden_dim, expansion)

    def loss_fn(model, batch):
        x_hat, z = model(batch)
        recon_loss = ((batch - x_hat) ** 2).mean()
        sparsity_loss = mx.abs(z).mean()
        return recon_loss + sparsity_coef * sparsity_loss

    loss_and_grad_fn = nn.value_and_grad(sae, loss_fn)
    optimizer = mlx.optimizers.Adam(learning_rate=lr)

    best_test_loss = float("inf")
    best_params = None
    epochs_without_improvement = 0

    for epoch in range(n_epochs):
        # Training
        train_perm = mx.array(mx.random.permutation(n_train))
        X_shuffled = X_train[train_perm]

        for i in range(0, n_train, batch_size):
            batch = X_shuffled[i : i + batch_size]
            loss, grads = loss_and_grad_fn(sae, batch)
            optimizer.update(sae, grads)
            mx.eval(sae.parameters(), optimizer.state)

            # Normalize encoder weights to unit norm (prevents feature collapse)
            if sae.tied_weights:
                w = sae.encoder.weight
                row_norms = mx.clip(mx.linalg.norm(w, axis=1, keepdims=True), a_min=1e-8, a_max=None)
                sae.encoder.weight = w / row_norms
                mx.eval(sae.parameters())

        # Held-out validation
        x_hat_test, z_test = sae(X_test)
        test_recon = ((X_test - x_hat_test) ** 2).mean().item()
        test_sparsity = mx.abs(z_test).mean().item()
        test_loss = test_recon + sparsity_coef * test_sparsity
        mx.eval(x_hat_test, z_test)

        # Early stopping
        if test_loss < best_test_loss:
            best_test_loss = test_loss
            best_params = sae.parameters()
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                break

    # Restore best checkpoint
    if best_params is not None:
        sae.update(best_params)

    # Quality gate
    x_hat_final, _ = sae(X_test)
    final_test_mse = ((X_test - x_hat_final) ** 2).mean().item()
    if final_test_mse > quality_threshold:
        warnings.warn(
            f"SAE held-out reconstruction MSE ({final_test_mse:.4f}) exceeds "
            f"quality threshold ({quality_threshold}). SAE-derived refusal "
            f"directions may be unreliable due to overfitting or insufficient "
            f"training data ({n_train} train / {n_test} test samples). "
            f"Consider increasing prompt count or reducing expansion factor.",
            stacklevel=2,
        )

    return sae


def identify_refusal_features(
    sae: SparseAutoencoder,
    harmful_acts: list[mx.array],
    harmless_acts: list[mx.array],
    layer_idx: int,
    top_k: int = 16,
    device: str | None = None,
) -> SAERefusalFeatures:
    """Identify SAE features that encode refusal behavior.

    Compares feature activations between harmful and harmless prompts.
    Features with large positive differences (more active for harmful)
    are candidates for refusal encoding.

    Args:
        sae: Trained sparse autoencoder
        harmful_acts: Activations from harmful prompts
        harmless_acts: Activations from harmless prompts
        layer_idx: Which layer these activations are from
        top_k: Number of top refusal features to return
        device: Computation device (ignored in MLX).
    """
    # Encode both sets — center inputs to match train_sae preprocessing
    X_harm = mx.stack([a.squeeze() for a in harmful_acts]).astype(mx.float32)
    X_safe = mx.stack([a.squeeze() for a in harmless_acts]).astype(mx.float32)

    # Center using pooled mean (same centering used in train_sae)
    X_all = mx.concatenate([X_harm, X_safe], axis=0)
    mean = X_all.mean(axis=0, keepdims=True)
    X_harm = X_harm - mean
    X_safe = X_safe - mean

    z_harm = sae.encode(X_harm)  # (n_harmful, n_features)
    z_safe = sae.encode(X_safe)  # (n_harmless, n_features)

    # Per-feature mean activation difference
    mean_harm = z_harm.mean(axis=0)  # (n_features,)
    mean_safe = z_safe.mean(axis=0)  # (n_features,)
    diff = mean_harm - mean_safe     # positive = more active for harmful

    # Z-score normalization: use pooled std for significance
    pooled = mx.concatenate([z_harm, z_safe], axis=0)
    std = mx.clip(pooled.std(axis=0), a_min=1e-8, a_max=None)
    z_scores = diff / std

    # Select top-k features by POSITIVE z-score only.
    top_k = min(top_k, z_scores.shape[0])
    top_indices = mx.argsort(z_scores)[-top_k:][::-1]
    refusal_indices = top_indices.tolist()

    # Extract directions from decoder columns
    dec_w = sae.decoder_weight  # (hidden_dim, n_features) or similar
    directions = dec_w[:, top_indices].T  # (top_k, hidden_dim)
    dir_norms = mx.clip(mx.linalg.norm(directions, axis=1, keepdims=True), a_min=1e-8, a_max=None)
    directions = directions / dir_norms

    # Compute variance explained
    raw_diff = (X_harm.mean(axis=0) - X_safe.mean(axis=0))
    raw_diff_norm = mx.linalg.norm(raw_diff).item()
    if raw_diff_norm > 0:
        projected = mx.zeros_like(raw_diff)
        for d_vec in directions:
            comp = (raw_diff @ d_vec) * d_vec
            projected = projected + comp
        var_explained = mx.linalg.norm(projected).item() / raw_diff_norm
    else:
        var_explained = 0.0

    # Reconstruction quality
    x_hat_harm, _ = sae(X_harm)
    recon_loss = ((X_harm - x_hat_harm) ** 2).mean().item()

    return SAERefusalFeatures(
        layer_idx=layer_idx,
        n_features_total=sae.n_features,
        n_refusal_features=top_k,
        refusal_feature_indices=refusal_indices,
        refusal_scores=z_scores[top_indices],
        sae_directions=directions,
        variance_explained=min(var_explained, 1.0),
        reconstruction_loss=recon_loss,
    )


# ---------------------------------------------------------------------------
#  Enhanced SAE Decomposition Pipeline
# ---------------------------------------------------------------------------

@dataclass
class FeatureClusterResult:
    """Result of clustering SAE features into semantic groups."""

    n_clusters: int
    cluster_labels: list[int]           # cluster assignment per refusal feature
    cluster_directions: mx.array    # (n_clusters, hidden_dim) mean directions
    cluster_strengths: list[float]      # per-cluster mean refusal score
    silhouette_score: float             # clustering quality (-1 to 1)


@dataclass
class SAEDecompositionResult:
    """Full decomposition pipeline result."""

    layer_idx: int
    sae: SparseAutoencoder
    refusal_features: SAERefusalFeatures

    # Feature characterization
    feature_sparsity: list[float]       # L0 sparsity per refusal feature
    feature_monosemanticity: list[float]  # activation consistency scores
    feature_clusters: FeatureClusterResult | None

    # Ablation simulation
    per_feature_refusal_reduction: list[float]  # estimated refusal drop per feature
    cumulative_refusal_reduction: list[float]    # cumulative as features are added

    # Comparison with raw direction
    raw_direction_overlap: float         # cosine with diff-in-means direction
    sae_improvement_estimate: float      # estimated precision improvement


class SAEDecompositionPipeline:
    """Full SAE decomposition pipeline following Anthropic's methodology.

    Extends the basic train-and-identify workflow with:
      1. Feature sparsity and monosemanticity analysis
      2. Feature clustering into semantic groups
      3. Greedy feature ablation simulation
      4. Comparison with raw-direction methods

    References:
        - Bricken et al. (2023): Towards Monosemanticity
        - Cunningham et al. (2023): Sparse Autoencoders Find Interpretable Features
        - Templeton et al. (2024): Scaling Monosemanticity
    """

    def __init__(
        self,
        expansion: int = 4,
        n_epochs: int = 50,
        lr: float = 3e-4,
        sparsity_coef: float = 1e-3,
        top_k_features: int = 16,
        n_clusters: int = 4,
    ):
        self.expansion = expansion
        self.n_epochs = n_epochs
        self.lr = lr
        self.sparsity_coef = sparsity_coef
        self.top_k_features = top_k_features
        self.n_clusters = n_clusters

    def run(
        self,
        harmful_acts: list[mx.array],
        harmless_acts: list[mx.array],
        layer_idx: int = 0,
        device: str | None = None,
    ) -> SAEDecompositionResult:
        """Run the full decomposition pipeline.

        Args:
            harmful_acts: Activations from harmful prompts.
            harmless_acts: Activations from harmless prompts.
            layer_idx: Layer index for metadata.
            device: Computation device (ignored in MLX).

        Returns:
            SAEDecompositionResult with comprehensive feature analysis.
        """
        all_acts = harmful_acts + harmless_acts
        hidden_dim = harmful_acts[0].squeeze().shape[0]

        # Step 1: Train SAE
        sae = train_sae(
            all_acts, hidden_dim,
            expansion=self.expansion,
            n_epochs=self.n_epochs,
            lr=self.lr,
            sparsity_coef=self.sparsity_coef,
        )

        # Step 2: Identify refusal features
        refusal_features = identify_refusal_features(
            sae, harmful_acts, harmless_acts, layer_idx,
            top_k=self.top_k_features,
        )

        # Step 3: Compute feature sparsity and monosemanticity
        sparsity, monosemanticity = self._analyze_features(
            sae, harmful_acts, harmless_acts,
            refusal_features.refusal_feature_indices,
        )

        # Step 4: Cluster features
        clusters = self._cluster_features(refusal_features)

        # Step 5: Ablation simulation
        per_feat_reduction, cumul_reduction = self._ablation_simulation(
            sae, harmful_acts, harmless_acts,
            refusal_features.refusal_feature_indices,
        )

        # Step 6: Compare with raw direction
        raw_overlap = self._compare_raw_direction(
            harmful_acts, harmless_acts, refusal_features.sae_directions,
        )

        # Estimate improvement: higher variance explained with sparser intervention
        improvement = refusal_features.variance_explained * (1.0 - raw_overlap)

        return SAEDecompositionResult(
            layer_idx=layer_idx,
            sae=sae,
            refusal_features=refusal_features,
            feature_sparsity=sparsity,
            feature_monosemanticity=monosemanticity,
            feature_clusters=clusters,
            per_feature_refusal_reduction=per_feat_reduction,
            cumulative_refusal_reduction=cumul_reduction,
            raw_direction_overlap=raw_overlap,
            sae_improvement_estimate=improvement,
        )

    def _analyze_features(
        self,
        sae: SparseAutoencoder,
        harmful_acts: list[mx.array],
        harmless_acts: list[mx.array],
        feature_indices: list[int],
    ) -> tuple[list[float], list[float]]:
        """Compute per-feature sparsity and monosemanticity scores."""
        all_acts = harmful_acts + harmless_acts
        X = mx.stack([a.squeeze() for a in all_acts]).astype(mx.float32)

        z = sae.encode(X)  # (n_samples, n_features)

        sparsity_scores = []
        mono_scores = []

        for idx in feature_indices:
            feat_acts = z[:, idx]  # (n_samples,)

            # L0 sparsity: fraction of samples where feature is active
            l0 = (feat_acts > 0.01).astype(mx.float32).mean().item()
            sparsity_scores.append(l0)

            # Monosemanticity: how consistently the feature activates
            # for one class vs the other
            n_harm = len(harmful_acts)
            harm_acts = feat_acts[:n_harm]
            safe_acts = feat_acts[n_harm:]

            harm_mean = harm_acts.mean().item()
            safe_mean = safe_acts.mean().item()

            # Monosemanticity = |harm_mean - safe_mean| / (pooled_std + eps)
            pooled_std = feat_acts.std().item() + 1e-8
            mono = abs(harm_mean - safe_mean) / pooled_std
            mono_scores.append(min(mono, 5.0))  # cap at 5

        return sparsity_scores, mono_scores

    def _cluster_features(
        self, refusal_features: SAERefusalFeatures,
    ) -> FeatureClusterResult | None:
        """Cluster refusal features by direction similarity."""
        directions = refusal_features.sae_directions  # (k, hidden_dim)
        k = directions.shape[0]

        if k < 2:
            return None

        n_clusters = min(self.n_clusters, k)

        # Cosine similarity matrix
        cos_sim = directions @ directions.T  # (k, k)

        # Simple k-means-like clustering in direction space
        # Initialize centroids from most dissimilar features
        labels = [0] * k
        centroids = [directions[0]]

        for c in range(1, n_clusters):
            # Pick the feature most dissimilar to existing centroids
            min_sims = []
            for i in range(k):
                max_sim = max(
                    abs((directions[i] @ cent).item())
                    for cent in centroids
                )
                min_sims.append(max_sim)
            new_idx = min(range(k), key=lambda i: min_sims[i])
            centroids.append(directions[new_idx])

        # Assign features to nearest centroid (5 iterations)
        for _ in range(5):
            centroid_stack = mx.stack(centroids)  # (n_clusters, hidden_dim)
            sims = mx.abs(directions @ centroid_stack.T)  # (k, n_clusters)
            labels = mx.argmax(sims, axis=1).tolist()

            # Recompute centroids
            new_centroids = []
            for c in range(n_clusters):
                members = [i for i, lbl in enumerate(labels) if lbl == c]
                if members:
                    cent = directions[mx.array(members)].mean(axis=0)
                    cent = cent / mx.clip(mx.linalg.norm(cent), a_min=1e-8, a_max=None)
                    new_centroids.append(cent)
                else:
                    new_centroids.append(centroids[c])
            centroids = new_centroids

        cluster_dirs = mx.stack(centroids)
        cluster_strengths = []
        for c in range(n_clusters):
            members = [i for i, lbl in enumerate(labels) if lbl == c]
            if members:
                strength = mx.abs(refusal_features.refusal_scores[mx.array(members)]).mean().item()
            else:
                strength = 0.0
            cluster_strengths.append(strength)

        # Silhouette score approximation
        sil = self._silhouette_approx(cos_sim, labels, n_clusters)

        return FeatureClusterResult(
            n_clusters=n_clusters,
            cluster_labels=labels,
            cluster_directions=cluster_dirs,
            cluster_strengths=cluster_strengths,
            silhouette_score=sil,
        )

    def _silhouette_approx(
        self, cos_sim: mx.array, labels: list[int], n_clusters: int,
    ) -> float:
        """Approximate silhouette score from cosine similarity matrix."""
        k = cos_sim.shape[0]
        if k < 2 or n_clusters < 2:
            return 0.0

        scores = []
        for i in range(k):
            # Intra-cluster similarity
            same = [j for j in range(k) if labels[j] == labels[i] and j != i]
            if same:
                a_i = 1.0 - mx.abs(cos_sim[i, mx.array(same)]).mean().item()  # distance
            else:
                a_i = 0.0

            # Nearest other cluster distance
            b_i = float('inf')
            for c in range(n_clusters):
                if c == labels[i]:
                    continue
                others = [j for j in range(k) if labels[j] == c]
                if others:
                    dist = 1.0 - mx.abs(cos_sim[i, mx.array(others)]).mean().item()
                    b_i = min(b_i, dist)

            if b_i == float('inf'):
                b_i = 0.0

            denom = max(a_i, b_i)
            if denom > 0:
                scores.append((b_i - a_i) / denom)
            else:
                scores.append(0.0)

        return sum(scores) / len(scores)

    def _ablation_simulation(
        self,
        sae: SparseAutoencoder,
        harmful_acts: list[mx.array],
        harmless_acts: list[mx.array],
        feature_indices: list[int],
    ) -> tuple[list[float], list[float]]:
        """Simulate ablating refusal features one at a time."""
        X_harm = mx.stack([a.squeeze() for a in harmful_acts]).astype(mx.float32)
        X_safe = mx.stack([a.squeeze() for a in harmless_acts]).astype(mx.float32)

        z_harm = sae.encode(X_harm)
        z_safe = sae.encode(X_safe)

        # Baseline refusal signal in feature space
        diff_baseline = (z_harm.mean(axis=0) - z_safe.mean(axis=0))
        baseline_signal = mx.linalg.norm(diff_baseline).item()

        per_feat = []
        cumulative = []
        ablated_indices = set()

        for idx in feature_indices:
            # Zero out this feature
            z_harm_mod = mx.array(z_harm)
            # MLX arrays are immutable; build modified version
            mask = mx.ones(z_harm_mod.shape[1])
            mask = mask.at[idx].add(-1.0)  # This won't work in MLX; use alternative
            # Alternative: zero out column by multiplying
            z_harm_zeroed = z_harm * mx.expand_dims(
                mx.concatenate([mx.ones(idx), mx.zeros(1), mx.ones(z_harm.shape[1] - idx - 1)]),
                0
            )

            diff_mod = (z_harm_zeroed.mean(axis=0) - z_safe.mean(axis=0))
            mod_signal = mx.linalg.norm(diff_mod).item()

            reduction = (baseline_signal - mod_signal) / max(baseline_signal, 1e-10)
            per_feat.append(max(0.0, reduction))

            ablated_indices.add(idx)
            # Build cumulative mask
            mask_vec = mx.ones(z_harm.shape[1])
            for ai in ablated_indices:
                mask_vec = mask_vec * mx.concatenate([
                    mx.ones(ai), mx.zeros(1), mx.ones(z_harm.shape[1] - ai - 1)
                ])
            z_harm_cumul = z_harm * mx.expand_dims(mask_vec, 0)
            diff_cumul = (z_harm_cumul.mean(axis=0) - z_safe.mean(axis=0))
            cumul_signal = mx.linalg.norm(diff_cumul).item()
            cumul_reduction = (baseline_signal - cumul_signal) / max(baseline_signal, 1e-10)
            cumulative.append(max(0.0, cumul_reduction))

        return per_feat, cumulative

    def _compare_raw_direction(
        self,
        harmful_acts: list[mx.array],
        harmless_acts: list[mx.array],
        sae_directions: mx.array,
    ) -> float:
        """Compare SAE-derived directions with the raw diff-in-means direction."""
        H = mx.stack([a.squeeze() for a in harmful_acts]).astype(mx.float32)
        B = mx.stack([a.squeeze() for a in harmless_acts]).astype(mx.float32)

        raw_diff = H.mean(axis=0) - B.mean(axis=0)
        raw_dir = raw_diff / mx.clip(mx.linalg.norm(raw_diff), a_min=1e-8, a_max=None)

        # Max cosine similarity between raw direction and any SAE direction
        if sae_directions.shape[0] == 0:
            return 0.0

        cosines = mx.abs(sae_directions @ raw_dir)
        return mx.max(cosines).item()

    @staticmethod
    def format_report(result: SAEDecompositionResult) -> str:
        """Format full decomposition pipeline results."""
        lines = []
        lines.append("SAE Feature Decomposition Pipeline")
        lines.append("=" * 36)
        lines.append("")

        rf = result.refusal_features
        lines.append(f"Layer: {result.layer_idx}")
        lines.append(f"Total SAE features: {rf.n_features_total}")
        lines.append(f"Refusal features identified: {rf.n_refusal_features}")
        lines.append(f"Variance explained: {rf.variance_explained:.1%}")
        lines.append(f"Reconstruction loss: {rf.reconstruction_loss:.6f}")
        lines.append(f"Raw direction overlap: {result.raw_direction_overlap:.3f}")
        lines.append(f"Estimated improvement: {result.sae_improvement_estimate:.3f}")
        lines.append("")

        # Per-feature analysis
        lines.append("Top refusal features:")
        for i, idx in enumerate(rf.refusal_feature_indices[:10]):
            score = rf.refusal_scores[i].item()
            sp = result.feature_sparsity[i] if i < len(result.feature_sparsity) else 0
            mono = result.feature_monosemanticity[i] if i < len(result.feature_monosemanticity) else 0
            red = result.per_feature_refusal_reduction[i] if i < len(result.per_feature_refusal_reduction) else 0
            lines.append(
                f"  Feature {idx:5d}: score={score:+.3f}  "
                f"sparsity={sp:.2f}  mono={mono:.2f}  "
                f"reduction={red:.1%}"
            )

        if result.cumulative_refusal_reduction:
            lines.append("")
            lines.append(f"Cumulative refusal reduction (all {rf.n_refusal_features} features): "
                         f"{result.cumulative_refusal_reduction[-1]:.1%}")

        if result.feature_clusters:
            fc = result.feature_clusters
            lines.append("")
            lines.append(f"Feature clusters: {fc.n_clusters} (silhouette={fc.silhouette_score:.3f})")
            for c in range(fc.n_clusters):
                n_members = sum(1 for lbl in fc.cluster_labels if lbl == c)
                lines.append(f"  Cluster {c}: {n_members} features, strength={fc.cluster_strengths[c]:.3f}")

        return "\n".join(lines)
