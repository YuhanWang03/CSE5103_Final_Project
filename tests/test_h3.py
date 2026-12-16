"""Extension E4: the 3-atom conjunction class H3."""

import numpy as np
import pytest

from src.concepts import TASKS
from src.exact_erm import brute_force_erm, exact_erm
from src.experiments import make_rng, run_grid, sample_indices
from src.hypotheses import build_class, count_semantic_duplicates

# 2 constants + e1 + e2 + e3 of the attribute value counts (MONK 3,3,2,3,4,2; Car 4,4,4,3,3,3).
EXPECTED_H3 = {"MONK": 2 + 17 + 119 + 439, "Car": 2 + 21 + 183 + 847}


@pytest.fixture(scope="module")
def h3(domains):
    return {n: build_class(d, "H3") for n, d in domains.items()}


@pytest.mark.parametrize("name", ["MONK", "Car"])
def test_h3_size_and_no_duplicates(h3, name):
    assert h3[name].size == EXPECTED_H3[name]
    assert count_semantic_duplicates(h3[name]) == 0


@pytest.mark.parametrize("name", ["MONK", "Car"])
def test_h2_subset_of_h3_and_order(classes, h3, name):
    h2 = classes[name]["H2"]
    assert [r.text for r in h3[name].rules[: h2.size]] == [r.text for r in h2.rules]
    assert max(r.complexity for r in h3[name].rules) == 3


def test_h3_rstar_not_above_h2(domains, classes, h3):
    for t in TASKS:
        y = t.labels(domains[t.dataset])
        assert h3[t.dataset].population_risks(y).min() <= classes[t.dataset]["H2"].population_risks(y).min()


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_h3_erm_matches_brute_force(domains, h3, seed):
    d = domains["MONK"]
    rng = np.random.default_rng(seed)
    idx = sample_indices(d.size, 40, rng)
    y = rng.random(40) < 0.5
    fast = exact_erm(h3["MONK"].P[:, idx], y)
    slow = brute_force_erm(h3["MONK"].rules, d.X[idx], y)
    assert (fast.index, fast.train_risk, fast.n_ties) == (slow.index, slow.train_risk, slow.n_ties)


def test_random_streams_independent_of_class(domains):
    kw = dict(seed=7, repeats=2, m_grid=(50,), p_grid=(0.0, 0.3), domains=domains, tasks=TASKS[:2])
    a = run_grid(class_names=("H2",), **kw)
    b = run_grid(class_names=("H3",), **kw)
    cols = ["task_id", "m", "p", "replicate", "n_distinct_inputs", "realized_flip_rate"]
    assert a[cols].equals(b[cols])
    assert np.array_equal(sample_indices(432, 50, make_rng(7, (0, 50, 0, 0))),
                          sample_indices(432, 50, make_rng(7, (0, 50, 0, 0))))
