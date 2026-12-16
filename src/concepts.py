"""The six pre-registered target concepts (three per feature domain).

Each concept maps a Domain to a 0/1 clean-label vector over every domain point.
Only M-complex reuses an original UCI concept (MONK-1); the others are study design choices.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .datasets import Domain


@dataclass(frozen=True)
class Task:
    dataset: str
    task_id: str
    description: str
    expected: str  # pre-registered expected relation to H1/H2 (verified, not assumed)
    fn: Callable[[Domain], np.ndarray]

    def labels(self, domain: Domain) -> np.ndarray:
        if domain.name != self.dataset:
            raise ValueError(f"task {self.task_id} is defined on {self.dataset}, not {domain.name}")
        y = np.asarray(self.fn(domain), dtype=bool)
        assert y.shape == (domain.size,)
        return y


def _eq(d: Domain, attr: str, value: str) -> np.ndarray:
    return d.column(attr) == value


TASKS: tuple[Task, ...] = (
    Task("MONK", "M-simple", "a5 == 1", "realizable in H1 and H2",
         lambda d: _eq(d, "a5", "1")),
    Task("MONK", "M-conj", "(a3 == 1) AND (a6 == 1)", "realizable in H2 only",
         lambda d: _eq(d, "a3", "1") & _eq(d, "a6", "1")),
    Task("MONK", "M-complex", "(a1 == a2) OR (a5 == 1)  [MONK-1]", "not representable in H1 or H2",
         lambda d: (d.column("a1") == d.column("a2")) | _eq(d, "a5", "1")),
    Task("Car", "C-simple", "safety == high", "realizable in H1 and H2",
         lambda d: _eq(d, "safety", "high")),
    Task("Car", "C-conj", "(safety == high) AND (persons == more)", "realizable in H2 only",
         lambda d: _eq(d, "safety", "high") & _eq(d, "persons", "more")),
    Task("Car", "C-complex", "(safety == high) OR (persons == more)", "not representable in H1 or H2",
         lambda d: _eq(d, "safety", "high") | _eq(d, "persons", "more")),
)


def tasks_for(dataset: str) -> list[Task]:
    return [t for t in TASKS if t.dataset == dataset]
