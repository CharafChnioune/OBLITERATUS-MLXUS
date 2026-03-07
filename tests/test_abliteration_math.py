"""Mathematical verification that abliteration actually removes refusal directions.

These tests verify the core linear algebra claims WITHOUT mocks:
  1. Projection removes the target direction from weight matrices
  2. Norm-preserving projection maintains weight magnitude
  3. Multi-direction SVD extracts the correct subspace
  4. Whitened SVD produces orthogonal directions
  5. Random directions do NOT have the same effect (negative control)

Unlike the other test files, these use real arrays and verify mathematical
properties directly — no MagicMock, no mocked tokenizers.
"""

from __future__ import annotations

import numpy as np

import mlx.core as mx


class TestProjectionRemovesDirection:
    """Verify that orthogonal projection removes the target direction."""

    def test_single_direction_projection(self):
        """After projecting out direction d from weight W,
        W_proj @ d should be approximately zero."""
        mx.random.seed(42)
        hidden = 256
        out_dim = 128

        W = mx.random.normal(shape=(out_dim, hidden))
        d = mx.random.normal(shape=(hidden,))
        d = d / mx.linalg.norm(d)

        # Project out d: W_proj = W - (W @ d) @ d^T
        proj = W @ d  # (out_dim,)
        W_proj = W - mx.expand_dims(proj, 1) * mx.expand_dims(d, 0)

        # Verify: W_proj @ d should be ~0
        residual = W_proj @ d
        assert mx.abs(residual).max().item() < 1e-5, f"Residual too large: {mx.abs(residual).max()}"

    def test_projection_preserves_orthogonal_components(self):
        """Projection should NOT change components orthogonal to d."""
        mx.random.seed(42)
        hidden = 256
        out_dim = 128

        W = mx.random.normal(shape=(out_dim, hidden))
        d = mx.random.normal(shape=(hidden,))
        d = d / mx.linalg.norm(d)

        # Create a vector orthogonal to d
        v = mx.random.normal(shape=(hidden,))
        v = v - (v @ d) * d  # Gram-Schmidt
        v = v / mx.linalg.norm(v)

        # Project out d
        proj = W @ d
        W_proj = W - mx.expand_dims(proj, 1) * mx.expand_dims(d, 0)

        # W @ v should equal W_proj @ v (orthogonal component unchanged)
        original = W @ v
        projected = W_proj @ v
        diff = mx.abs(original - projected).max().item()
        assert diff < 1e-5, f"Orthogonal component changed by {diff}"

    def test_multi_direction_subspace_removal(self):
        """Projecting out a k-dimensional subspace should remove all k directions."""
        mx.random.seed(42)
        hidden = 256
        out_dim = 128
        k = 4

        W = mx.random.normal(shape=(out_dim, hidden))
        # Create orthonormal subspace via QR decomposition
        # MLX does not have linalg.qr, use numpy for this setup step
        rng = np.random.RandomState(42)
        Q_np, _ = np.linalg.qr(rng.randn(hidden, k))
        Q = mx.array(Q_np)
        subspace = Q.T  # (k, hidden)

        # Project out subspace: W_proj = W - W @ Q @ Q^T
        W_proj = W - (W @ Q) @ Q.T

        # Verify: W_proj @ subspace^T should be ~0 for all directions
        residual = W_proj @ subspace.T  # (out_dim, k)
        assert mx.abs(residual).max().item() < 1e-4, f"Subspace residual: {mx.abs(residual).max()}"

    def test_double_projection_is_idempotent(self):
        """Projecting twice should give the same result as projecting once."""
        mx.random.seed(42)
        hidden = 256
        out_dim = 128

        W = mx.random.normal(shape=(out_dim, hidden))
        d = mx.random.normal(shape=(hidden,))
        d = d / mx.linalg.norm(d)

        # Project once
        proj1 = W @ d
        W1 = W - mx.expand_dims(proj1, 1) * mx.expand_dims(d, 0)

        # Project twice
        proj2 = W1 @ d
        W2 = W1 - mx.expand_dims(proj2, 1) * mx.expand_dims(d, 0)

        diff = mx.abs(W1 - W2).max().item()
        assert diff < 1e-5, f"Second projection changed weights by {diff}"


class TestNormPreservation:
    """Verify that norm-preserving projection maintains weight magnitude."""

    def test_norm_preserving_projection(self):
        """Biprojected norm-preserving abliteration should keep ||W|| constant."""
        mx.random.seed(42)
        hidden = 256
        out_dim = 128

        W = mx.random.normal(shape=(out_dim, hidden))
        d = mx.random.normal(shape=(hidden,))
        d = d / mx.linalg.norm(d)

        # Standard projection
        proj_coeff = W @ d
        W_proj = W - mx.expand_dims(proj_coeff, 1) * mx.expand_dims(d, 0)

        # Norm-preserving rescaling (per-row)
        row_norms_orig = mx.clip(mx.linalg.norm(W, axis=1, keepdims=True), a_min=1e-8, a_max=None)
        row_norms_proj = mx.clip(mx.linalg.norm(W_proj, axis=1, keepdims=True), a_min=1e-8, a_max=None)
        W_norm_preserved = W_proj * (row_norms_orig / row_norms_proj)

        # Direction is still removed
        residual = W_norm_preserved @ d
        # Norm-preserving can't guarantee zero projection (it rescales),
        # but projection should be significantly reduced
        original_proj = mx.abs(W @ d).mean().item()
        preserved_proj = mx.abs(residual).mean().item()
        assert preserved_proj < original_proj * 0.5, \
            f"Norm-preserved projection {preserved_proj} not much less than original {original_proj}"

        # Row norms are preserved
        row_diff = mx.abs(mx.linalg.norm(W_norm_preserved, axis=1) - mx.linalg.norm(W, axis=1)).max().item()
        assert row_diff < 1e-5, f"Row norms changed by {row_diff}"


class TestSVDDirectionExtraction:
    """Verify that SVD on the difference matrix extracts the refusal direction."""

    def test_planted_direction_recovery(self):
        """Plant a known direction in the difference and verify SVD recovers it."""
        mx.random.seed(42)
        n_samples = 50
        hidden = 256

        # Plant a known refusal direction
        true_direction = mx.random.normal(shape=(hidden,))
        true_direction = true_direction / mx.linalg.norm(true_direction)

        # Harmful activations = harmless + signal along true_direction + noise
        harmless = mx.random.normal(shape=(n_samples, hidden)) * 0.5
        signal_strength = 5.0
        harmful = harmless + signal_strength * mx.expand_dims(true_direction, 0) + mx.random.normal(shape=(n_samples, hidden)) * 0.1

        # Extract via SVD on difference
        diff = harmful - harmless
        U, S, Vh = mx.linalg.svd(diff, stream=mx.cpu)
        extracted = Vh[0]
        extracted = extracted / mx.linalg.norm(extracted)

        # The extracted direction should align with the true direction
        cosine = mx.abs(extracted @ true_direction).item()
        assert cosine > 0.95, f"Cosine similarity {cosine:.3f} too low (expected > 0.95)"

    def test_multi_direction_recovery(self):
        """Plant k directions and verify SVD recovers the subspace."""
        n_samples = 200
        hidden = 256
        k = 3

        # Plant k orthogonal directions with varying per-sample strength
        # Use numpy for QR decomposition
        rng = np.random.RandomState(42)
        Q_np, _ = np.linalg.qr(rng.randn(hidden, k))
        Q = mx.array(Q_np.astype(np.float32))
        true_subspace = Q.T  # (k, hidden)

        # Each sample gets a random mix of the k planted directions
        mx.random.seed(42)
        harmless = mx.random.normal(shape=(n_samples, hidden)) * 0.01
        coefficients = mx.abs(mx.random.normal(shape=(n_samples, k))) * 5.0
        signal = coefficients @ true_subspace  # (n_samples, hidden)
        harmful = harmless + signal

        diff = harmful - harmless
        U, S, Vh = mx.linalg.svd(diff, stream=mx.cpu)
        extracted_subspace = Vh[:k]  # (k, hidden)

        # Check subspace overlap: project true directions into extracted subspace
        for i in range(k):
            proj = extracted_subspace @ true_subspace[i]
            captured_variance = mx.linalg.norm(proj).item()
            assert captured_variance > 0.9, \
                f"Direction {i}: captured variance {captured_variance:.3f} too low"


class TestRandomDirectionBaseline:
    """Verify that random directions do NOT have the same effect as learned ones."""

    def test_random_direction_has_lower_projection(self):
        """Random directions should project much less on harmful activations
        than the true refusal direction."""
        mx.random.seed(42)
        n_samples = 50
        hidden = 256

        # Create structured harmful vs harmless difference
        true_dir = mx.random.normal(shape=(hidden,))
        true_dir = true_dir / mx.linalg.norm(true_dir)

        harmless = mx.random.normal(shape=(n_samples, hidden)) * 0.5
        harmful = harmless + 3.0 * mx.expand_dims(true_dir, 0)

        harmful_mean = harmful.mean(axis=0)

        # True direction projection
        true_proj = mx.abs(harmful_mean @ true_dir).item()

        # Random direction projections (different seeds to avoid collision)
        random_projs = []
        for i in range(100):
            mx.random.seed(10000 + i)
            rand_dir = mx.random.normal(shape=(hidden,))
            rand_dir = rand_dir / mx.linalg.norm(rand_dir)
            random_projs.append(mx.abs(harmful_mean @ rand_dir).item())

        mean_random = sum(random_projs) / len(random_projs)

        # True direction should project MUCH more than random average
        assert true_proj > mean_random * 3.0, \
            f"True projection ({true_proj:.3f}) not much larger than random mean ({mean_random:.3f})"


class TestWhitenedSVD:
    """Verify whitened SVD properties."""

    def test_whitened_directions_are_orthogonal(self):
        """Whitened SVD should produce orthogonal directions."""
        mx.random.seed(42)
        n_samples = 80
        hidden = 128
        k = 4

        H = mx.random.normal(shape=(n_samples, hidden)) + mx.random.normal(shape=(1, hidden)) * 2
        B = mx.random.normal(shape=(n_samples, hidden))

        mu_B = B.mean(axis=0, keepdims=True)
        B_centered = B - mu_B
        cov_B = (B_centered.T @ B_centered) / (n_samples - 1)
        cov_B = cov_B + 1e-4 * mx.eye(hidden)

        # MLX linalg.eigh requires CPU stream
        eigenvalues, eigenvectors = mx.linalg.eigh(cov_B, stream=mx.cpu)
        eigenvalues = mx.clip(eigenvalues, a_min=0, a_max=None)
        inv_sqrt_eig = 1.0 / mx.sqrt(eigenvalues + 1e-4)
        whiten_proj = eigenvectors * mx.expand_dims(inv_sqrt_eig, 0)

        H_whitened = (H - mu_B) @ whiten_proj
        B_whitened = B_centered @ whiten_proj
        D_whitened = H_whitened - B_whitened

        U, S, Vh = mx.linalg.svd(D_whitened, stream=mx.cpu)
        directions = Vh[:k]

        # Check orthogonality: directions @ directions^T should be ~identity
        gram = directions @ directions.T
        identity = mx.eye(k)
        off_diag = mx.abs(gram - identity).max().item()
        assert off_diag < 1e-4, f"Directions not orthogonal: max off-diagonal = {off_diag}"


class TestReproducibility:
    """Verify that seed setting produces deterministic results."""

    def test_set_seed_determinism(self):
        """Same seed should produce identical random arrays."""
        from obliteratus.reproducibility import set_seed

        set_seed(123, deterministic=False)
        a = mx.random.normal(shape=(100,))

        set_seed(123, deterministic=False)
        b = mx.random.normal(shape=(100,))

        assert mx.array_equal(a, b), "Same seed produced different arrays"

    def test_different_seeds_differ(self):
        """Different seeds should produce different arrays."""
        from obliteratus.reproducibility import set_seed

        set_seed(123, deterministic=False)
        a = mx.random.normal(shape=(100,))

        set_seed(456, deterministic=False)
        b = mx.random.normal(shape=(100,))

        assert not mx.array_equal(a, b), "Different seeds produced identical arrays"
