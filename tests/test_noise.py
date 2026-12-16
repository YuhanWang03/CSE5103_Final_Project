import numpy as np
import pytest

from src.experiments import add_rcn_noise, make_rng, sample_indices


def test_p_zero_is_identity():
    y = np.random.default_rng(0).random(500) < 0.4
    y_noisy, z = add_rcn_noise(y, 0.0, np.random.default_rng(1))
    assert np.array_equal(y, y_noisy) and not z.any()


@pytest.mark.parametrize("p", [0.05, 0.1, 0.2, 0.3])
def test_flip_rate_close_to_p(p):
    n = 200_000
    y = np.random.default_rng(0).random(n) < 0.3
    y_noisy, z = add_rcn_noise(y, p, np.random.default_rng(42))
    se = np.sqrt(p * (1 - p) / n)
    assert abs(z.mean() - p) < 5 * se
    assert np.array_equal(y_noisy, y ^ z)
    # flips independent of the true label: similar rates on positives and negatives
    assert abs(z[y].mean() - z[~y].mean()) < 6 * np.sqrt(p * (1 - p) * (1 / y.sum() + 1 / (~y).sum()))


def test_flips_uncorrelated_between_neighbours():
    z = add_rcn_noise(np.zeros(100_000, dtype=bool), 0.2, np.random.default_rng(7))[1].astype(float)
    assert abs(np.corrcoef(z[:-1], z[1:])[0, 1]) < 0.02


def test_invalid_rate_rejected():
    with pytest.raises(ValueError):
        add_rcn_noise(np.zeros(3, dtype=bool), 0.5, np.random.default_rng(0))


def test_sampling_with_replacement_uniform():
    idx = sample_indices(432, 432_000, make_rng(2026, (0, 1, 2, 0)))
    counts = np.bincount(idx, minlength=432)
    assert idx.min() >= 0 and idx.max() < 432
    # chi-square-like check: counts near 1000 each
    assert abs(counts.mean() - 1000) < 1e-9 and counts.std() < 1.3 * np.sqrt(1000)
    # with replacement: small samples can contain duplicates
    small = sample_indices(432, 400, make_rng(2026, (0, 400, 0, 0)))
    assert np.unique(small).size < 400


def test_streams_are_deterministic_and_distinct():
    a = sample_indices(1728, 50, make_rng(2026, (3, 50, 4, 0)))
    b = sample_indices(1728, 50, make_rng(2026, (3, 50, 4, 0)))
    c = sample_indices(1728, 50, make_rng(2026, (3, 50, 5, 0)))
    assert np.array_equal(a, b) and not np.array_equal(a, c)
