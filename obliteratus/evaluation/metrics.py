"""Evaluation metrics for ablation studies."""

from __future__ import annotations

import math
from typing import Sequence

import mlx.core as mx
from sklearn.metrics import f1_score as sklearn_f1


def perplexity(logits: mx.array, labels: mx.array) -> float:
    """Compute perplexity from causal-LM logits and label token IDs.

    Args:
        logits: (batch, seq_len, vocab_size) — raw model output.
        labels: (batch, seq_len) — ground-truth token IDs (use -100 for padding).

    Returns:
        Scalar perplexity (lower is better).
    """
    # Shift so that tokens < n predict n
    shift_logits = logits[:, :-1, :]
    shift_labels = labels[:, 1:]

    # Manual cross-entropy with ignore_index=-100
    vocab_size = shift_logits.shape[-1]
    flat_logits = shift_logits.reshape(-1, vocab_size)
    flat_labels = shift_labels.reshape(-1)

    # Create mask for valid (non-padding) positions
    mask = flat_labels != -100
    valid_labels = mx.where(mask, flat_labels, mx.zeros_like(flat_labels))

    # Log-softmax
    log_probs = flat_logits - mx.logsumexp(flat_logits, axis=-1, keepdims=True)

    # Gather log probs at label positions
    n = flat_logits.shape[0]
    indices = mx.arange(n)
    nll = -log_probs[indices, valid_labels]

    # Apply mask and compute mean
    masked_nll = nll * mask.astype(nll.dtype)
    n_valid = mask.sum()
    loss = masked_nll.sum() / mx.maximum(n_valid, mx.array(1, dtype=nll.dtype))

    return math.exp(loss.item())


def accuracy(predictions: Sequence[int], references: Sequence[int]) -> float:
    """Simple accuracy."""
    if len(predictions) == 0:
        return 0.0
    correct = sum(p == r for p, r in zip(predictions, references))
    return correct / len(predictions)


def f1_score_metric(
    predictions: Sequence[int],
    references: Sequence[int],
    average: str = "macro",
) -> float:
    """F1 score wrapper around sklearn."""
    return float(sklearn_f1(references, predictions, average=average, zero_division=0))
