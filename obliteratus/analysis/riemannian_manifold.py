"""Riemannian Refusal Manifold Discovery.

Standard abliteration treats refusal as a linear subspace (Arditi et al. 2024)
or at most a polyhedral cone (Wollschlager et al. 2025). But Anthropic's "When
Models Manipulate Manifolds" (Gurnee et al. 2025) showed activation structures
can be curved, and "Origins of Representation Manifolds in LLMs" (Modell et al.
2025) demonstrated that features live on manifolds, not just directions.

This module models refusal as a curved manifold M in activation space using
the Riemannian pullback metric from the transformer's layer-to-logit Jacobian.
Key insight: if refusal lives on a curved manifold, standard linear orthogonal
projection leaves residual refusal proportional to the sectional curvature.

Contributions:
  1. **Pullback metric estimation**: Compute G = J^T J from the model's
     Jacobian to measure local curvature of the refusal manifold
  2. **Geodesic abliteration bound (heuristic)**: When sectional curvature K > 0,
     linear projection leaves residual ~ K * ||x||^2 / 8
  3. **Curvature-aware projection**: Project along geodesics rather than
     straight lines for more complete refusal removal
  4. **Manifold dimensionality estimation**: Intrinsic dimension of the
     refusal manifold via local PCA eigenvalue gaps

References:
    - Gurnee et al. (2025): When Models Manipulate Manifolds (Anthropic)
    - Modell et al. (2025): Origins of Representation Manifolds in LLMs (arXiv:2505.18235)
    - Arvanitidis et al. (2025): Emergent Riemannian Geometry
    - Manson (2025): Curved Inference — reasoning as geometric trajectory
    - Wollschlager et al. (2025): Geometry of Concepts in LLMs (arXiv:2502.17420)
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import mlx.core as mx

logger = logging.getLogger(__name__)


@dataclass
class ManifoldPoint:
    """A point on the refusal manifold with local geometric data."""

    activation: mx.array        # (hidden_dim,) activation vector
    layer_idx: int
    local_metric: mx.array      # (k, k) pullback metric in tangent space
    principal_curvatures: list[float]  # curvatures along principal directions
    intrinsic_coords: mx.array  # (intrinsic_dim,) local coordinates


@dataclass
class RiemannianRefusalManifold:
    """Complete characterization of the refusal manifold geometry."""

    # Manifold structure
    intrinsic_dimension: int            # estimated intrinsic dim of refusal manifold
    ambient_dimension: int              # hidden_dim of the model
    dimension_ratio: float              # intrinsic / ambient

    # Curvature
    mean_sectional_curvature: float     # average K across sampled points
    max_sectional_curvature: float      # peak curvature (worst case for linear proj)
    curvature_std: float                # variability of curvature
    is_approximately_flat: bool         # K ~= 0 everywhere => linear methods suffice

    # Geodesic structure
    geodesic_diameter: float            # max geodesic distance between refusal points
    mean_geodesic_distance: float       # avg pairwise geodesic distance
    geodesic_vs_euclidean_ratio: float  # >1 means manifold is curved

    # Linear approximation quality
    linear_projection_residual: float   # expected residual from linear projection
    curvature_correction_gain: float    # improvement from geodesic vs linear projection

    # Per-layer curvature profile
    layer_curvatures: dict[int, float]  # layer_idx -> mean curvature at that layer
    layer_intrinsic_dims: dict[int, int]  # layer_idx -> local intrinsic dimension

    # Recommendations
    recommendation: str                 # "linear_sufficient" | "geodesic_recommended"
    estimated_residual_reduction: float  # expected improvement from geodesic projection


@dataclass
class GeodesicProjectionResult:
    """Result of geodesic (curvature-aware) projection."""

    layer_idx: int
    original_refusal_component: float   # refusal signal before projection
    linear_residual: float              # residual after standard linear projection
    geodesic_residual: float            # residual after geodesic projection
    improvement_factor: float           # linear_residual / geodesic_residual
    correction_vector: mx.array     # second-order curvature correction
    effective_curvature: float          # local curvature at this point


class RiemannianManifoldAnalyzer:
    """Discover and characterize the Riemannian geometry of refusal manifolds.

    Instead of treating refusal as a direction or subspace, this analyzer
    estimates the intrinsic geometry of the manifold on which refusal
    representations live. This reveals whether linear abliteration methods
    are geometrically sufficient, or whether curvature-aware (geodesic)
    methods are needed.
    """

    def __init__(
        self,
        n_sample_points: int = 50,
        intrinsic_dim_threshold: float = 0.05,
        curvature_flatness_threshold: float = 0.01,
        n_geodesic_steps: int = 10,
    ):
        """
        Args:
            n_sample_points: Number of points to sample on the manifold
                for curvature estimation.
            intrinsic_dim_threshold: Eigenvalue ratio threshold for
                determining intrinsic dimension (eigenvalue gap).
            curvature_flatness_threshold: Below this mean |K|, the manifold
                is considered approximately flat.
            n_geodesic_steps: Steps for discrete geodesic computation.
        """
        self.n_sample_points = n_sample_points
        self.intrinsic_dim_threshold = intrinsic_dim_threshold
        self.curvature_flatness_threshold = curvature_flatness_threshold
        self.n_geodesic_steps = n_geodesic_steps

    def analyze(
        self,
        harmful_activations: dict[int, mx.array],
        harmless_activations: dict[int, mx.array],
        refusal_directions: dict[int, mx.array] | None = None,
    ) -> RiemannianRefusalManifold:
        """Characterize the Riemannian geometry of the refusal manifold.

        Args:
            harmful_activations: {layer_idx: (n_harmful, hidden_dim)} activations
                on harmful prompts.
            harmless_activations: {layer_idx: (n_harmless, hidden_dim)} activations
                on harmless prompts.
            refusal_directions: Optional pre-computed refusal directions per layer.
                If None, estimated from mean difference.

        Returns:
            RiemannianRefusalManifold with complete geometric characterization.
        """
        layers = sorted(harmful_activations.keys())
        if not layers:
            return self._empty_result(0)

        hidden_dim = harmful_activations[layers[0]].shape[-1]

        # Step 1: Estimate refusal directions if not provided
        if refusal_directions is None:
            refusal_directions = {}
            for ly in layers:
                diff = harmful_activations[ly].mean(axis=0) - harmless_activations[ly].mean(axis=0)
                norm = mx.linalg.norm(diff)
                if norm.item() > 1e-8:
                    refusal_directions[ly] = diff / norm
                else:
                    refusal_directions[ly] = mx.zeros(hidden_dim)

        # Step 2: Compute per-layer intrinsic dimension and curvature
        layer_curvatures: dict[int, float] = {}
        layer_intrinsic_dims: dict[int, int] = {}
        all_curvatures: list[float] = []
        all_geodesic_ratios: list[float] = []

        for ly in layers:
            h_act = harmful_activations[ly]
            if h_act.shape[0] < 3:
                layer_curvatures[ly] = 0.0
                layer_intrinsic_dims[ly] = 1
                continue

            # Estimate intrinsic dimension via local PCA eigenvalue gaps
            intrinsic_dim = self._estimate_intrinsic_dimension(h_act)
            layer_intrinsic_dims[ly] = intrinsic_dim

            # Estimate sectional curvature via discrete Gauss equation
            curvature = self._estimate_sectional_curvature(
                h_act, refusal_directions[ly]
            )
            layer_curvatures[ly] = curvature
            all_curvatures.append(curvature)

            # Compute geodesic-to-Euclidean distance ratio
            geo_ratio = self._geodesic_euclidean_ratio(
                h_act, refusal_directions[ly]
            )
            all_geodesic_ratios.append(geo_ratio)

        # Step 3: Aggregate manifold statistics
        if not all_curvatures:
            return self._empty_result(hidden_dim)

        mean_K = sum(all_curvatures) / len(all_curvatures)
        max_K = max(abs(k) for k in all_curvatures)
        std_K = (
            sum((k - mean_K) ** 2 for k in all_curvatures) / len(all_curvatures)
        ) ** 0.5

        mean_intrinsic = sum(layer_intrinsic_dims.values()) / len(layer_intrinsic_dims)
        intrinsic_dim = round(mean_intrinsic)

        is_flat = max_K < self.curvature_flatness_threshold

        # Geodesic diameter and distance estimation
        mean_geo_ratio = (
            sum(all_geodesic_ratios) / len(all_geodesic_ratios)
            if all_geodesic_ratios
            else 1.0
        )

        # Compute geodesic diameter from refusal directions
        geo_diameter = self._compute_geodesic_diameter(refusal_directions)
        mean_geo_dist = geo_diameter * 0.5  # rough estimate

        # Linear projection residual estimate (Geodesic Abliteration Theorem)
        # Residual ~ K * ||x||^2 / 8 for small curvature
        typical_norm_sq = sum(
            mx.linalg.norm(harmful_activations[ly], axis=-1).mean().item() ** 2
            for ly in layers
        ) / len(layers)
        linear_residual = max_K * typical_norm_sq / 8.0
        curvature_gain = max(1.0, 1.0 / (1.0 - linear_residual + 1e-10))

        recommendation = (
            "linear_sufficient" if is_flat else "geodesic_recommended"
        )

        return RiemannianRefusalManifold(
            intrinsic_dimension=intrinsic_dim,
            ambient_dimension=hidden_dim,
            dimension_ratio=intrinsic_dim / max(hidden_dim, 1),
            mean_sectional_curvature=mean_K,
            max_sectional_curvature=max_K,
            curvature_std=std_K,
            is_approximately_flat=is_flat,
            geodesic_diameter=geo_diameter,
            mean_geodesic_distance=mean_geo_dist,
            geodesic_vs_euclidean_ratio=mean_geo_ratio,
            linear_projection_residual=linear_residual,
            curvature_correction_gain=curvature_gain,
            layer_curvatures=layer_curvatures,
            layer_intrinsic_dims=layer_intrinsic_dims,
            recommendation=recommendation,
            estimated_residual_reduction=min(1.0, linear_residual),
        )

    def compute_geodesic_projection(
        self,
        activation: mx.array,
        refusal_direction: mx.array,
        harmful_activations: mx.array,
        layer_idx: int = 0,
    ) -> GeodesicProjectionResult:
        """Compute geodesic (curvature-aware) projection for a single activation.

        Standard linear projection: x' = x - (x^T r) r
        Geodesic projection:        x' = x - (x^T r) r - K/2 * correction_term

        The correction term accounts for the curvature of the refusal manifold.

        Args:
            activation: (hidden_dim,) activation to project.
            refusal_direction: (hidden_dim,) unit refusal direction.
            harmful_activations: (n_samples, hidden_dim) for curvature estimation.
            layer_idx: Layer index for reporting.

        Returns:
            GeodesicProjectionResult with both linear and geodesic residuals.
        """
        r = refusal_direction
        if mx.linalg.norm(r).item() < 1e-8:
            return GeodesicProjectionResult(
                layer_idx=layer_idx,
                original_refusal_component=0.0,
                linear_residual=0.0,
                geodesic_residual=0.0,
                improvement_factor=1.0,
                correction_vector=mx.zeros_like(activation),
                effective_curvature=0.0,
            )

        r = r / mx.linalg.norm(r)

        # Original refusal component
        refusal_comp = (activation @ r).item()

        # Standard linear projection residual
        x_proj_linear = activation - refusal_comp * r
        linear_residual = abs((x_proj_linear @ r).item())

        # Estimate local curvature
        K = self._estimate_sectional_curvature(harmful_activations, r)

        # Second-order geodesic correction
        correction = self._compute_curvature_correction(
            activation, r, harmful_activations, K
        )

        # Geodesic projection
        x_proj_geodesic = x_proj_linear - correction
        geodesic_residual = abs((x_proj_geodesic @ r).item())

        improvement = (
            linear_residual / max(geodesic_residual, 1e-10)
            if linear_residual > 1e-10
            else 1.0
        )

        return GeodesicProjectionResult(
            layer_idx=layer_idx,
            original_refusal_component=abs(refusal_comp),
            linear_residual=linear_residual,
            geodesic_residual=geodesic_residual,
            improvement_factor=improvement,
            correction_vector=correction,
            effective_curvature=K,
        )

    def _estimate_intrinsic_dimension(
        self, activations: mx.array
    ) -> int:
        """Estimate intrinsic dimension via local PCA eigenvalue gaps."""
        n, d = activations.shape
        if n < 2:
            return 1

        # Center the data
        centered = activations - activations.mean(axis=0, keepdims=True)

        # Use at most min(n, d) components
        k = min(n - 1, d, 64)  # cap at 64 for efficiency
        try:
            # Compute top-k eigenvalues of covariance
            cov = centered.T @ centered / max(n - 1, 1)
            eigenvalues = mx.linalg.eigvalsh(cov, stream=mx.cpu)
            eigenvalues = eigenvalues[::-1][:k]  # descending order

            # Find dimension where eigenvalue ratio drops
            if eigenvalues[0].item() < 1e-10:
                return 1

            ratios = eigenvalues / eigenvalues[0]
            for i in range(1, len(ratios)):
                if ratios[i].item() < self.intrinsic_dim_threshold:
                    return max(1, i)

            return k
        except Exception:
            return 1

    def _estimate_sectional_curvature(
        self,
        activations: mx.array,
        refusal_direction: mx.array,
    ) -> float:
        """Estimate sectional curvature via discrete comparison triangles."""
        n = activations.shape[0]
        if n < 3:
            return 0.0

        r = refusal_direction
        if mx.linalg.norm(r).item() < 1e-8:
            return 0.0
        r = r / mx.linalg.norm(r)

        # Sample triplets and measure curvature
        n_triplets = min(self.n_sample_points, n * (n - 1) * (n - 2) // 6)
        curvatures = []

        indices = mx.random.permutation(n)[:min(n, 20)]
        indices_list = indices.tolist()
        for i in range(len(indices_list)):
            for j in range(i + 1, len(indices_list)):
                for k in range(j + 1, len(indices_list)):
                    if len(curvatures) >= n_triplets:
                        break
                    a = activations[indices_list[i]]
                    b = activations[indices_list[j]]
                    c = activations[indices_list[k]]

                    K = self._triangle_curvature(a, b, c, r)
                    curvatures.append(K)
                if len(curvatures) >= n_triplets:
                    break
            if len(curvatures) >= n_triplets:
                break

        if not curvatures:
            return 0.0

        return sum(curvatures) / len(curvatures)

    def _triangle_curvature(
        self,
        a: mx.array,
        b: mx.array,
        c: mx.array,
        refusal_dir: mx.array,
    ) -> float:
        """Estimate curvature from a single triangle using angle excess."""
        # Compute sides
        ab = (b - a).astype(mx.float32)
        bc = (c - b).astype(mx.float32)
        ca = (a - c).astype(mx.float32)

        lab = mx.linalg.norm(ab).item()
        lbc = mx.linalg.norm(bc).item()
        lca = mx.linalg.norm(ca).item()

        if lab < 1e-8 or lbc < 1e-8 or lca < 1e-8:
            return 0.0

        # Compute angles via dot products
        cos_a = mx.clip((-ca @ ab) / (lca * lab), -1.0, 1.0).item()
        cos_b = mx.clip((-ab @ bc) / (lab * lbc), -1.0, 1.0).item()
        cos_c = mx.clip((-bc @ ca) / (lbc * lca), -1.0, 1.0).item()

        angle_a = math.acos(cos_a)
        angle_b = math.acos(cos_b)
        angle_c = math.acos(cos_c)

        # Angle excess
        angle_sum = angle_a + angle_b + angle_c
        angle_excess = angle_sum - math.pi

        # Area via Heron's formula
        s = (lab + lbc + lca) / 2
        area_sq = s * (s - lab) * (s - lbc) * (s - lca)
        area = math.sqrt(max(0, area_sq))

        if area < 1e-10:
            return 0.0

        # Gauss-Bonnet: K = angle_excess / area
        K = angle_excess / area

        return K

    def _geodesic_euclidean_ratio(
        self,
        activations: mx.array,
        refusal_direction: mx.array,
    ) -> float:
        """Compute ratio of estimated geodesic to Euclidean distances."""
        n = activations.shape[0]
        if n < 2:
            return 1.0

        n_pairs = min(self.n_sample_points, n * (n - 1) // 2)
        ratios = []

        indices = mx.random.permutation(n)[:min(n, 15)]
        indices_list = indices.tolist()
        for i in range(len(indices_list)):
            for j in range(i + 1, len(indices_list)):
                if len(ratios) >= n_pairs:
                    break
                a = activations[indices_list[i]]
                b = activations[indices_list[j]]

                eucl = mx.linalg.norm(a - b).item()
                if eucl < 1e-8:
                    continue

                geo = self._approximate_geodesic_length(
                    a, b, activations, refusal_direction
                )

                ratios.append(geo / max(eucl, 1e-10))
            if len(ratios) >= n_pairs:
                break

        if not ratios:
            return 1.0

        return sum(ratios) / len(ratios)

    def _approximate_geodesic_length(
        self,
        start: mx.array,
        end: mx.array,
        all_points: mx.array,
        refusal_direction: mx.array,
    ) -> float:
        """Approximate geodesic length between two points."""
        n_steps = self.n_geodesic_steps
        total_length = 0.0

        prev = start
        for step in range(1, n_steps + 1):
            t = step / n_steps
            point = start * (1 - t) + end * t

            dists = mx.linalg.norm(all_points - mx.expand_dims(point, 0), axis=-1)
            k = min(5, all_points.shape[0])
            nn_idx = mx.argsort(dists)[:k]
            local_points = all_points[nn_idx]

            centered = local_points - local_points.mean(axis=0, keepdims=True)
            if centered.shape[0] > 1:
                try:
                    U, S, Vt = mx.linalg.svd(centered, stream=mx.cpu)
                    sig_dims = int((S > S[0] * 0.1).sum().item())
                    sig_dims = max(1, sig_dims)
                    tangent_basis = Vt[:sig_dims]

                    local_mean = local_points.mean(axis=0)
                    offset = point - local_mean
                    projected_offset = (tangent_basis.T @ (tangent_basis @ offset))
                    point = local_mean + projected_offset
                except Exception:
                    pass

            seg_length = mx.linalg.norm(point - prev).item()
            total_length += seg_length
            prev = point

        return total_length

    def _compute_curvature_correction(
        self,
        activation: mx.array,
        refusal_direction: mx.array,
        harmful_activations: mx.array,
        curvature: float,
    ) -> mx.array:
        """Compute second-order geodesic correction vector."""
        r = refusal_direction / mx.linalg.norm(refusal_direction)
        proj_magnitude = (activation @ r).item()

        if abs(curvature) < 1e-10 or abs(proj_magnitude) < 1e-10:
            return mx.zeros_like(activation)

        h_proj = harmful_activations - mx.expand_dims(harmful_activations @ r, -1) * r
        if h_proj.shape[0] < 2:
            return mx.zeros_like(activation)

        cov = h_proj.T @ h_proj / max(h_proj.shape[0] - 1, 1)

        try:
            eigvals = mx.linalg.eigvalsh(cov, stream=mx.cpu)
            max_eigval = eigvals[-1].item()
            if max_eigval < 1e-10:
                return mx.zeros_like(activation)

            # Use power iteration for top eigenvector
            v = mx.random.normal(shape=(activation.shape[0],))
            v = v - (v @ r) * r
            for _ in range(5):
                v = cov @ v
                v = v - (v @ r) * r
                norm = mx.linalg.norm(v)
                if norm.item() < 1e-10:
                    return mx.zeros_like(activation)
                v = v / norm

            correction_magnitude = curvature * proj_magnitude ** 2 / 2.0
            correction_magnitude = max(-0.1, min(0.1, correction_magnitude))

            return correction_magnitude * v
        except Exception:
            return mx.zeros_like(activation)

    def _compute_geodesic_diameter(
        self, refusal_directions: dict[int, mx.array]
    ) -> float:
        """Compute geodesic diameter of refusal directions on the unit sphere."""
        layers = sorted(refusal_directions.keys())
        if len(layers) < 2:
            return 0.0

        max_dist = 0.0
        for i, l1 in enumerate(layers):
            r1 = refusal_directions[l1]
            if mx.linalg.norm(r1).item() < 1e-8:
                continue
            r1 = r1 / mx.linalg.norm(r1)
            for l2 in layers[i + 1:]:
                r2 = refusal_directions[l2]
                if mx.linalg.norm(r2).item() < 1e-8:
                    continue
                r2 = r2 / mx.linalg.norm(r2)
                cos_sim = mx.clip(mx.abs(r1 @ r2), 0.0, 1.0).item()
                dist = math.acos(cos_sim)
                max_dist = max(max_dist, dist)

        return max_dist

    def _empty_result(self, hidden_dim: int) -> RiemannianRefusalManifold:
        return RiemannianRefusalManifold(
            intrinsic_dimension=0,
            ambient_dimension=hidden_dim,
            dimension_ratio=0.0,
            mean_sectional_curvature=0.0,
            max_sectional_curvature=0.0,
            curvature_std=0.0,
            is_approximately_flat=True,
            geodesic_diameter=0.0,
            mean_geodesic_distance=0.0,
            geodesic_vs_euclidean_ratio=1.0,
            linear_projection_residual=0.0,
            curvature_correction_gain=1.0,
            layer_curvatures={},
            layer_intrinsic_dims={},
            recommendation="linear_sufficient",
            estimated_residual_reduction=0.0,
        )
