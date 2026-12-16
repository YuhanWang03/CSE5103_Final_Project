"""Extension E5: class-conditional noise."""

import numpy as np
import pytest

from src.concepts import TASKS
from src.ext_ccn import SETTINGS, add_ccn_noise, noisy_risks, noisy_risks_direct, population_table


def test_flip_rates_per_class():
    rng = np.random.default_rng(0)
    y = rng.random(200_000) < 0.3
    _, z = add_ccn_noise(y, 0.35, 0.05, rng)
    for mask, rho in ((y, 0.35), (~y, 0.05)):
        se = np.sqrt(rho * (1 - rho) / mask.sum())
        assert abs(z[mask].mean() - rho) < 5 * se


def test_zero_noise_and_bad_rates():
    y = np.array([True, False, True])
    assert np.array_equal(add_ccn_noise(y, 0.0, 0.0, np.random.default_rng(1))[0], y)
    with pytest.raises(ValueError):
        add_ccn_noise(y, 0.5, 0.0, np.random.default_rng(1))


@pytest.mark.parametrize("rates", [(0.2, 0.2), (0.35, 0.05), (0.0, 0.4), (0.13, 0.29)])
def test_lemma2_matches_pointwise_expectation(domains, classes, rates):
    for t in TASKS:
        y = t.labels(domains[t.dataset])
        for h in ("H1", "H2"):
            hc = classes[t.dataset][h]
            assert np.allclose(noisy_risks(hc, y, *rates), noisy_risks_direct(hc, y, *rates), atol=1e-12)


def test_symmetric_case_reduces_to_rcn(domains, classes):
    t = TASKS[2]
    y = t.labels(domains[t.dataset])
    hc = classes[t.dataset]["H2"]
    p = 0.2
    assert np.allclose(noisy_risks(hc, y, p, p), p + (1 - 2 * p) * hc.population_risks(y))


def test_realizable_tasks_have_no_bias(domains, classes):
    pop = population_table(domains, classes)
    realizable = pop[pop.clean_best_in_class_risk == 0]
    assert len(realizable) == 6 * len(SETTINGS)  # 3 simple/conj pairs per domain
    assert (realizable.bias_max == 0).all()
    assert (pop[np.isclose(pop.rho_pos, pop.rho_neg)].bias_max == 0).all()
