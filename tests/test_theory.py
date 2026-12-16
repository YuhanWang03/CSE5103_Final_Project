import numpy as np
import pandas as pd
import pytest

from src.analysis import finite_class_bound
from src.concepts import TASKS
from src.experiments import run_grid


@pytest.mark.parametrize("p", [0.0, 0.05, 0.1, 0.2, 0.3, 0.45])
def test_noisy_population_risk_identity(domains, classes, p):
    """R_p(h) = p + (1-2p) R_clean(h), computed analytically by enumerating the domain.

    For each x, the noisy label disagrees with h(x) with probability p if h(x) == f(x)
    and with probability 1 - p otherwise.
    """
    rng = np.random.default_rng(123)
    for task in TASKS:
        d = domains[task.dataset]
        f = task.labels(d)
        hc = classes[task.dataset]["H2"]
        for i in rng.choice(hc.size, size=10, replace=False):
            pred = hc.P[i]
            r_clean = (pred != f).mean()
            r_noisy = np.where(pred == f, p, 1 - p).mean()
            assert r_noisy == pytest.approx(p + (1 - 2 * p) * r_clean, abs=1e-12)


def test_noisy_optimum_equals_clean_optimum(domains, classes):
    for task in TASKS:
        d = domains[task.dataset]
        f = task.labels(d)
        for h in ("H1", "H2"):
            r_clean = classes[task.dataset][h].population_risks(f)
            r_noisy = 0.2 + 0.6 * r_clean
            assert set(np.flatnonzero(r_noisy == r_noisy.min())) == set(np.flatnonzero(r_clean == r_clean.min()))


def test_bound_monotonicity():
    assert finite_class_bound(206, 100, 0.0) > finite_class_bound(19, 100, 0.0)
    assert finite_class_bound(19, 400, 0.0) < finite_class_bound(19, 100, 0.0)
    assert finite_class_bound(19, 100, 0.3) == pytest.approx(finite_class_bound(19, 100, 0.0) / 0.4)


@pytest.fixture(scope="module")
def small_grid(domains):
    return run_grid(seed=2026, repeats=2, m_grid=(50, 200), p_grid=(0.0, 0.2), domains=domains)


def test_excess_risk_nonnegative(small_grid):
    assert (small_grid["excess_risk"] >= -1e-12).all()


def test_classes_share_identical_training_data(small_grid):
    key = ["dataset", "task_id", "m", "p", "replicate"]
    flips = small_grid.pivot_table(index=key, columns="H", values="realized_flip_rate")
    assert (flips["H1"] == flips["H2"]).all()


def test_h2_train_risk_never_above_h1(small_grid):
    key = ["dataset", "task_id", "m", "p", "replicate"]
    tr = small_grid.pivot_table(index=key, columns="H", values="train_noisy_risk")
    assert (tr["H2"] <= tr["H1"] + 1e-12).all()


def test_same_seed_reproduces_identical_trials(domains, small_grid):
    again = run_grid(seed=2026, repeats=2, m_grid=(50, 200), p_grid=(0.0, 0.2), domains=domains)
    pd.testing.assert_frame_equal(small_grid, again)
    other = run_grid(seed=2027, repeats=2, m_grid=(50, 200), p_grid=(0.0, 0.2), domains=domains)
    assert not small_grid["realized_flip_rate"].equals(other["realized_flip_rate"])
