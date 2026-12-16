import numpy as np
import pytest

from src.concepts import TASKS
from src.exact_erm import brute_force_erm, exact_erm
from src.experiments import add_rcn_noise


def test_handmade_tie_break():
    # rows: 3 rules over 4 examples. Rules 1 and 2 both make 1 error; rule 1 comes first.
    P = np.array([[0, 0, 0, 0], [1, 1, 0, 1], [1, 1, 1, 0]], dtype=bool)
    y = np.array([1, 1, 0, 0], dtype=bool)
    res = exact_erm(P, y)
    assert res.index == 1 and res.train_risk == 0.25 and res.n_ties == 2


def test_constant_wins_tie_against_atoms(domains, classes):
    # all-zero labels: CONST_0 (complexity 0) must be selected over any zero-error conjunction
    hc = classes["MONK"]["H2"]
    idx = np.arange(10)
    res = exact_erm(hc.P[:, idx], np.zeros(10, dtype=bool))
    assert hc.rules[res.index].text == "CONST_0"


@pytest.mark.parametrize("seed", range(15))
def test_matches_brute_force_on_random_samples(domains, classes, seed):
    rng = np.random.default_rng(seed)
    task = TASKS[seed % len(TASKS)]
    d = domains[task.dataset]
    hname = ("H1", "H2")[seed % 2]
    hc = classes[task.dataset][hname]
    m = int(rng.integers(5, 60))
    idx = rng.integers(0, d.size, size=m)
    y, _ = add_rcn_noise(task.labels(d)[idx], float(rng.choice([0, 0.1, 0.3])), rng)
    fast = exact_erm(hc.P[:, idx], y)
    slow = brute_force_erm(hc.rules, d.X[idx], y)
    assert fast == slow
    # global optimality: no rule has lower empirical risk
    all_risks = (hc.P[:, idx] != y[None, :]).mean(axis=1)
    assert fast.train_risk == pytest.approx(all_risks.min())


def test_erm_is_deterministic(domains, classes):
    hc = classes["Car"]["H2"]
    rng = np.random.default_rng(0)
    idx = rng.integers(0, domains["Car"].size, size=30)
    y = rng.random(30) < 0.5
    assert exact_erm(hc.P[:, idx], y) == exact_erm(hc.P[:, idx].copy(), y.copy())


def test_realizable_noise_free_reaches_zero_train_risk(domains, classes):
    for task in TASKS:
        d = domains[task.dataset]
        idx = np.random.default_rng(1).integers(0, d.size, size=50)
        y = task.labels(d)[idx]
        res = exact_erm(classes[task.dataset]["H2"].P[:, idx], y)
        if "complex" not in task.task_id:
            assert res.train_risk == 0.0
