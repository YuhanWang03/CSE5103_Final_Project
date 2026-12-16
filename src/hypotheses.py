"""Canonical enumeration of the finite rule classes H1 and H2.

Atomic condition: ``a_j = v`` (positive equality only).

* H1: the two constant classifiers, plus "predict 1 iff a_j = v" for every atom.
* H2: H1, plus "predict 1 iff (a_j = v) AND (a_k = w)" for attributes j < k.
* H3 (extension E4, added after the main study): H2, plus 3-atom conjunctions on distinct
  attributes. Not part of the pre-registered design.

Rules are stored in tie-break order: fewer conditions first, then lexicographic order of
the canonical rule string. The ERM learner relies on this order (it takes the first
minimizer), so tie-breaking is deterministic.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np

from .datasets import Domain


@dataclass(frozen=True)
class Rule:
    conditions: tuple[tuple[int, int], ...]  # (attribute index, value code), sorted by attribute
    constant: int | None  # 0/1 for constant classifiers, else None
    text: str

    @property
    def complexity(self) -> int:
        """Number of equality conditions (0 for constants)."""
        return len(self.conditions)

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.constant is not None:
            return np.full(X.shape[0], bool(self.constant))
        out = np.ones(X.shape[0], dtype=bool)
        for j, v in self.conditions:
            out &= X[:, j] == v
        return out


def _rule_text(domain: Domain, conds: tuple[tuple[int, int], ...]) -> str:
    return " AND ".join(f"{domain.attributes[j]}={domain.values[j][v]}" for j, v in conds)


def enumerate_rules(domain: Domain, max_conditions: int) -> list[Rule]:
    """All syntactic rules with at most ``max_conditions`` conditions on distinct attributes."""
    if max_conditions not in (1, 2, 3):
        raise ValueError("only H1 (1), H2 (2) and H3 (3) are defined in this study")
    rules = [Rule((), 0, "CONST_0"), Rule((), 1, "CONST_1")]
    d = len(domain.attributes)
    for k in range(1, max_conditions + 1):
        for attrs in itertools.combinations(range(d), k):
            for vals in itertools.product(*(range(len(domain.values[j])) for j in attrs)):
                conds = tuple(zip(attrs, vals))
                rules.append(Rule(conds, None, _rule_text(domain, conds)))
    rules.sort(key=lambda r: (r.complexity, r.text))
    return rules


@dataclass(frozen=True)
class HypothesisClass:
    name: str
    rules: tuple[Rule, ...]
    P: np.ndarray  # bool, shape (|H|, N): prediction of each rule on each domain point

    @property
    def size(self) -> int:
        return len(self.rules)

    def population_risks(self, y_clean: np.ndarray) -> np.ndarray:
        """Exact clean 0-1 risk of every rule under the uniform distribution on the domain."""
        return (self.P != y_clean[None, :]).mean(axis=1)


def build_class(domain: Domain, name: str) -> HypothesisClass:
    k = {"H1": 1, "H2": 2, "H3": 3}[name]
    rules = enumerate_rules(domain, k)
    P = np.vstack([r.predict(domain.X) for r in rules])
    return HypothesisClass(name, tuple(rules), P)


def count_semantic_duplicates(hc: HypothesisClass) -> int:
    """Number of rules whose truth table on the full domain duplicates an earlier rule."""
    return hc.size - len({row.tobytes() for row in hc.P})
