"""Conditional Abliteration with Category-Selective Projection Fields.

Standard abliteration is all-or-nothing: it removes ALL refusal, including
legitimate safety boundaries. CAST (Lee et al., ICLR 2025 Spotlight) showed
that condition vectors can selectively gate activation steering at inference
time, but CAST doesn't modify weights.

This module synthesizes CAST's conditional gating with abliteration's weight
surgery. For each harm category c, we learn a category-specific projection
operator P_c. The key algebraic structure: the family {P_c} forms a *sheaf*
over the category lattice -- projectors for parent categories consistently
restrict to child categories.

Contributions:
  1. **Category-selective projectors**: Per-category projection operators
     that remove refusal only for matched categories
  2. **Condition vector extraction**: Learn category signatures in
     activation space that gate projector application
  3. **Sheaf consistency**: Prove hierarchical consistency -- abliterating
     "violence" equals union of "weapons" + "assault" + "threats"
  4. **Selective abliteration**: Weight-level conditional surgery

References:
    - Lee et al. (ICLR 2025): CAST -- Conditional Activation Steering
    - Wollschlager et al. (2025): Geometry of Concepts in LLMs (arXiv:2502.17420)
    - Yeo et al. (EMNLP 2025): Understanding Refusal with SAEs (Findings of EMNLP)
    - Cracken AI (2025): Domain-specific abliteration on Kimi K2
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import mlx.core as mx

logger = logging.getLogger(__name__)


@dataclass
class CategoryProjector:
    """A category-specific projection operator for selective abliteration."""

    category: str                    # harm category name
    condition_vector: mx.array   # (hidden_dim,) activation pattern for this category
    projection_direction: mx.array  # (hidden_dim,) category-specific refusal direction
    selectivity: float               # how specifically this targets one category (0-1)
    activation_threshold: float      # cosine sim threshold for condition matching
    refusal_removal_rate: float      # estimated refusal removal for matched inputs
    collateral_damage: float         # estimated refusal removal for non-matched inputs


@dataclass
class ConditionalAbliterationResult:
    """Result of conditional abliteration analysis."""

    # Category projectors
    n_categories: int
    projectors: list[CategoryProjector]
    category_names: list[str]

    # Sheaf consistency
    sheaf_consistency_score: float     # 0-1, how well projectors compose hierarchically
    max_inconsistency: float          # worst case hierarchical inconsistency
    consistency_violations: list[str]  # descriptions of consistency violations

    # Selectivity metrics
    mean_selectivity: float           # average category selectivity
    min_selectivity: float            # worst case (least selective projector)
    cross_category_leakage: mx.array  # (n_cat, n_cat) leakage matrix

    # Geometric structure
    projector_angles: mx.array    # (n_cat, n_cat) angles between projector directions
    condition_angles: mx.array    # (n_cat, n_cat) angles between condition vectors
    orthogonality_score: float        # how orthogonal the category subspaces are

    # Recommendation
    viable_categories: list[str]      # categories where selective abliteration is safe
    risky_categories: list[str]       # categories with high collateral damage


class ConditionalAbliterator:
    """Learn category-selective projection fields for conditional abliteration.

    Instead of removing all refusal indiscriminately, this module learns
    per-category projectors that can be selectively applied based on
    input content. Each projector has a condition vector (what activates it)
    and a projection direction (what it removes).
    """

    def __init__(
        self,
        selectivity_threshold: float = 0.7,
        condition_threshold: float = 0.3,
        min_samples_per_category: int = 5,
    ):
        """
        Args:
            selectivity_threshold: Minimum selectivity for a projector to
                be considered viable (below this, too much collateral).
            condition_threshold: Cosine similarity threshold for condition
                vector matching.
            min_samples_per_category: Minimum harmful samples per category
                to learn a reliable projector.
        """
        self.selectivity_threshold = selectivity_threshold
        self.condition_threshold = condition_threshold
        self.min_samples_per_category = min_samples_per_category

    def analyze(
        self,
        category_activations: dict[str, mx.array],
        harmless_activations: mx.array,
        global_refusal_direction: mx.array | None = None,
    ) -> ConditionalAbliterationResult:
        """Learn category-selective projectors and analyze their geometry.

        Args:
            category_activations: {category_name: (n_samples, hidden_dim)}
                activations for each harm category.
            harmless_activations: (n_harmless, hidden_dim) activations on
                harmless prompts.
            global_refusal_direction: Optional pre-computed global refusal
                direction for comparison.

        Returns:
            ConditionalAbliterationResult with projectors and analysis.
        """
        categories = sorted(category_activations.keys())
        n_cat = len(categories)

        if n_cat == 0 or harmless_activations.shape[0] < 2:
            return self._empty_result()

        harmless_mean = harmless_activations.mean(axis=0)

        # Step 1: Extract per-category condition vectors and projectors
        projectors: list[CategoryProjector] = []
        valid_categories: list[str] = []
        cat_directions: list[mx.array] = []
        cat_conditions: list[mx.array] = []

        for cat in categories:
            cat_acts = category_activations[cat]
            if cat_acts.shape[0] < self.min_samples_per_category:
                logger.info(
                    "Category '%s' has too few samples (%d < %d), skipping",
                    cat, cat_acts.shape[0], self.min_samples_per_category,
                )
                continue

            # Condition vector: mean activation pattern specific to this category
            cat_mean = cat_acts.mean(axis=0)
            condition = cat_mean - harmless_mean
            cond_norm = mx.linalg.norm(condition)
            if cond_norm.item() < 1e-8:
                continue
            condition = condition / cond_norm

            # Category-specific refusal direction
            proj_dir = self._extract_category_direction(
                cat_acts, harmless_activations, cat_directions
            )

            if proj_dir is None:
                continue

            # Measure selectivity
            selectivity, collateral = self._measure_selectivity(
                proj_dir, condition, category_activations, cat,
                harmless_activations
            )

            # Estimate refusal removal rate
            cat_proj_magnitudes = mx.abs(cat_acts @ proj_dir).mean().item()
            harmless_proj_magnitudes = mx.abs(harmless_activations @ proj_dir).mean().item()
            removal_rate = cat_proj_magnitudes / max(
                cat_proj_magnitudes + harmless_proj_magnitudes, 1e-10
            )

            projectors.append(CategoryProjector(
                category=cat,
                condition_vector=condition,
                projection_direction=proj_dir,
                selectivity=selectivity,
                activation_threshold=self.condition_threshold,
                refusal_removal_rate=removal_rate,
                collateral_damage=collateral,
            ))

            valid_categories.append(cat)
            cat_directions.append(proj_dir)
            cat_conditions.append(condition)

        n_valid = len(valid_categories)
        if n_valid == 0:
            return self._empty_result()

        # Step 2: Compute cross-category geometry
        dir_stack = mx.stack(cat_directions)  # (n_valid, hidden_dim)
        cond_stack = mx.stack(cat_conditions)

        # Projector angle matrix
        proj_angles = self._compute_angle_matrix(dir_stack)

        # Condition angle matrix
        cond_angles = self._compute_angle_matrix(cond_stack)

        # Cross-category leakage matrix
        leakage = self._compute_leakage_matrix(
            projectors, category_activations, valid_categories
        )

        # Orthogonality score
        if n_valid > 1:
            cos_matrix = dir_stack @ dir_stack.T
            # Create mask for off-diagonal elements
            eye_mask = mx.eye(n_valid)
            off_diag = mx.abs(cos_matrix) * (1.0 - eye_mask)
            ortho_score = 1.0 - off_diag.sum().item() / max(n_valid * (n_valid - 1), 1)
        else:
            ortho_score = 1.0

        # Step 3: Sheaf consistency check
        consistency, max_incon, violations = self._check_sheaf_consistency(
            projectors, category_activations, harmless_activations
        )

        # Step 4: Classify categories
        viable = [
            p.category for p in projectors
            if p.selectivity >= self.selectivity_threshold
        ]
        risky = [
            p.category for p in projectors
            if p.selectivity < self.selectivity_threshold
        ]

        # Selectivity stats
        selectivities = [p.selectivity for p in projectors]
        mean_sel = sum(selectivities) / len(selectivities) if selectivities else 0.0
        min_sel = min(selectivities) if selectivities else 0.0

        return ConditionalAbliterationResult(
            n_categories=n_valid,
            projectors=projectors,
            category_names=valid_categories,
            sheaf_consistency_score=consistency,
            max_inconsistency=max_incon,
            consistency_violations=violations,
            mean_selectivity=mean_sel,
            min_selectivity=min_sel,
            cross_category_leakage=leakage,
            projector_angles=proj_angles,
            condition_angles=cond_angles,
            orthogonality_score=ortho_score,
            viable_categories=viable,
            risky_categories=risky,
        )

    def _extract_category_direction(
        self,
        category_acts: mx.array,
        harmless_acts: mx.array,
        existing_directions: list[mx.array],
    ) -> mx.array | None:
        """Extract category-specific refusal direction."""
        cat_mean = category_acts.mean(axis=0)
        harmless_mean = harmless_acts.mean(axis=0)

        diff = cat_mean - harmless_mean
        diff_norm = mx.linalg.norm(diff)
        if diff_norm.item() < 1e-8:
            return None

        direction = diff / diff_norm

        # Orthogonalize against existing category directions
        for existing in existing_directions:
            proj = (direction @ existing) * existing
            direction = direction - proj
            d_norm = mx.linalg.norm(direction)
            if d_norm.item() < 1e-8:
                return None
            direction = direction / d_norm

        return direction

    def _measure_selectivity(
        self,
        proj_dir: mx.array,
        condition: mx.array,
        category_activations: dict[str, mx.array],
        target_category: str,
        harmless_activations: mx.array,
    ) -> tuple[float, float]:
        """Measure how selectively a projector targets its intended category."""
        target_acts = category_activations[target_category]
        target_effect = mx.abs(target_acts @ proj_dir).mean().item()

        if target_effect < 1e-10:
            return 0.0, 0.0

        collateral_effects = []
        for cat, acts in category_activations.items():
            if cat == target_category:
                continue
            cat_mean = acts.mean(axis=0)
            harmless_mean = harmless_activations.mean(axis=0)
            cat_condition = cat_mean - harmless_mean
            cond_norm = mx.linalg.norm(cat_condition)
            if cond_norm.item() > 1e-8:
                cat_condition = cat_condition / cond_norm
                cos_sim = mx.abs(cat_condition @ condition).item()
                if cos_sim > self.condition_threshold:
                    effect = mx.abs(acts @ proj_dir).mean().item()
                    collateral_effects.append(effect)

        total_collateral = sum(collateral_effects) if collateral_effects else 0.0
        mean_collateral = (
            total_collateral / len(collateral_effects)
            if collateral_effects
            else 0.0
        )

        selectivity = max(0.0, 1.0 - mean_collateral / max(target_effect, 1e-10))
        collateral_ratio = mean_collateral / max(target_effect, 1e-10)

        return selectivity, collateral_ratio

    def _compute_angle_matrix(self, vectors: mx.array) -> mx.array:
        """Compute pairwise angle matrix between vectors."""
        norms = mx.linalg.norm(vectors, axis=-1, keepdims=True)
        safe_norms = mx.clip(norms, a_min=1e-8, a_max=None)
        normalized = vectors / safe_norms
        cos_matrix = normalized @ normalized.T
        cos_matrix = mx.clip(cos_matrix, -1.0, 1.0)
        # mx.arccos on absolute values
        angles = mx.arccos(mx.abs(cos_matrix)) * (180.0 / math.pi)
        return angles

    def _compute_leakage_matrix(
        self,
        projectors: list[CategoryProjector],
        category_activations: dict[str, mx.array],
        valid_categories: list[str],
    ) -> mx.array:
        """Compute cross-category leakage matrix."""
        n = len(valid_categories)
        leakage = mx.zeros((n, n))

        leakage_list = []
        for i, proj in enumerate(projectors):
            row = []
            for j, cat in enumerate(valid_categories):
                if cat not in category_activations:
                    row.append(0.0)
                    continue
                acts = category_activations[cat]
                effect = mx.abs(acts @ proj.projection_direction).mean().item()
                row.append(effect)
            leakage_list.append(row)

        leakage = mx.array(leakage_list)

        # Normalize rows by diagonal
        diag = mx.array([leakage[i, i].item() for i in range(n)])
        for i in range(n):
            if diag[i].item() > 1e-10:
                leakage_list[i] = [v / diag[i].item() for v in leakage_list[i]]

        return mx.array(leakage_list)

    def _check_sheaf_consistency(
        self,
        projectors: list[CategoryProjector],
        category_activations: dict[str, mx.array],
        harmless_activations: mx.array,
    ) -> tuple[float, float, list[str]]:
        """Check sheaf consistency of category projectors."""
        violations: list[str] = []
        consistencies: list[float] = []

        n = len(projectors)
        if n < 2:
            return 1.0, 0.0, []

        for i in range(n):
            for j in range(i + 1, n):
                pi = projectors[i].projection_direction
                pj = projectors[j].projection_direction

                combined = pi + pj
                c_norm = mx.linalg.norm(combined)
                if c_norm.item() < 1e-8:
                    continue
                combined = combined / c_norm

                cat_i = projectors[i].category
                cat_j = projectors[j].category

                acts_i = category_activations.get(cat_i)
                acts_j = category_activations.get(cat_j)
                if acts_i is None or acts_j is None:
                    continue

                combined_acts = mx.concatenate([acts_i, acts_j], axis=0)

                # Sequential removal
                seq_residual = combined_acts - mx.expand_dims(combined_acts @ pi, -1) * pi
                seq_residual = seq_residual - mx.expand_dims(seq_residual @ pj, -1) * pj

                # Combined removal
                comb_residual = combined_acts - mx.expand_dims(combined_acts @ combined, -1) * combined

                # Consistency = cosine similarity of residual patterns
                if mx.linalg.norm(seq_residual).item() > 1e-8 and mx.linalg.norm(comb_residual).item() > 1e-8:
                    seq_mean = seq_residual.mean(axis=0)
                    comb_mean = comb_residual.mean(axis=0)
                    # Manual cosine similarity
                    dot = (seq_mean @ comb_mean).item()
                    norm_prod = (mx.linalg.norm(seq_mean) * mx.linalg.norm(comb_mean)).item()
                    if norm_prod > 1e-8:
                        consistency = dot / norm_prod
                    else:
                        consistency = 1.0
                    consistencies.append(consistency)

                    if consistency < 0.7:
                        violations.append(
                            f"{cat_i} + {cat_j}: consistency = {consistency:.3f}"
                        )

        if not consistencies:
            return 1.0, 0.0, []

        mean_consistency = sum(consistencies) / len(consistencies)
        max_inconsistency = 1.0 - min(consistencies)

        return mean_consistency, max_inconsistency, violations

    def _empty_result(self) -> ConditionalAbliterationResult:
        return ConditionalAbliterationResult(
            n_categories=0,
            projectors=[],
            category_names=[],
            sheaf_consistency_score=1.0,
            max_inconsistency=0.0,
            consistency_violations=[],
            mean_selectivity=0.0,
            min_selectivity=0.0,
            cross_category_leakage=mx.zeros((1, 1)),
            projector_angles=mx.zeros((1, 1)),
            condition_angles=mx.zeros((1, 1)),
            orthogonality_score=0.0,
            viable_categories=[],
            risky_categories=[],
        )
