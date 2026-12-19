"""Paired comparison statistics for the Phase 3 final evaluation."""
from __future__ import annotations

import numpy as np


def paired_bootstrap(differences, *, seed=20261214, resamples=10000, confidence=0.95):
    """Mean paired difference with a percentile bootstrap confidence interval.

    ``differences`` are paired observations (same scenario, seed and episode
    block for both controllers).  The interval is descriptive: episode blocks
    from one household are not independent households, so it quantifies
    within-benchmark variability, not population generalization.
    """
    values = np.asarray([d for d in differences if d is not None and np.isfinite(d)], dtype=float)
    if values.size == 0:
        raise ValueError("Paired bootstrap needs at least one finite difference")
    rng = np.random.default_rng(seed)
    draws = rng.choice(values, size=(resamples, values.size), replace=True).mean(axis=1)
    alpha = (1.0 - confidence) / 2.0
    low, high = np.quantile(draws, [alpha, 1.0 - alpha])
    return {
        "pairs": int(values.size),
        "mean_difference": float(values.mean()),
        "median_difference": float(np.median(values)),
        "sample_sd": float(values.std(ddof=1)) if values.size > 1 else 0.0,
        "ci_low": float(low),
        "ci_high": float(high),
        "fraction_positive": float((values > 0).mean()),
        "fraction_negative": float((values < 0).mean()),
    }
