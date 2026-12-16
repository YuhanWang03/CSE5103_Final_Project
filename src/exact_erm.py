"""Exact empirical risk minimization by exhaustive enumeration over a finite class.

Given the class prediction matrix restricted to the training sample, every rule's empirical
0-1 loss against the (possibly noisy) training labels is computed, and the first minimizer
in the class's canonical tie-break order is returned. This is a global empirical minimizer
within H by construction. It says nothing about true risk on a finite sample.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ERMResult:
    index: int  # index of the selected rule in the class's canonical order
    train_risk: float  # empirical 0-1 risk on the labels given to the learner
    n_ties: int  # number of rules attaining the minimum empirical risk


def exact_erm(P_sample: np.ndarray, y: np.ndarray) -> ERMResult:
    """P_sample: bool (|H|, m) predictions on the sampled occurrences; y: bool (m,) labels."""
    y = np.asarray(y, dtype=bool)
    if P_sample.ndim != 2 or P_sample.shape[1] != y.shape[0] or y.shape[0] == 0:
        raise ValueError("P_sample must be (|H|, m) with m == len(y) > 0")
    errors = (P_sample != y[None, :]).sum(axis=1)
    best = errors.min()
    is_min = errors == best
    return ERMResult(int(np.argmax(is_min)), float(best) / y.shape[0], int(is_min.sum()))


def brute_force_erm(rules, X_sample: np.ndarray, y: np.ndarray) -> ERMResult:
    """Independent reference implementation (slow, per-rule loop) used only in tests."""
    y = np.asarray(y, dtype=bool)
    best_i, best_err, ties = -1, None, 0
    for i, r in enumerate(rules):
        err = int(sum(int(a) != int(b) for a, b in zip(r.predict(X_sample), y)))
        if best_err is None or err < best_err:
            best_i, best_err, ties = i, err, 1
        elif err == best_err:
            ties += 1
    return ERMResult(best_i, best_err / len(y), ties)
