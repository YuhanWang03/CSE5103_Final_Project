"""Extension E6: exact ERM over depth-2 trees vs. CART."""

import numpy as np
import pytest

from src.concepts import TASKS
from src.ext_cart import Tree2, all_trees2, brute_force_tree2, exact_tree2, one_hot


@pytest.mark.parametrize("seed", range(6))
def test_exact_tree2_matches_explicit_enumeration(seed):
    rng = np.random.default_rng(seed)
    A = rng.random((30, 5)) < 0.4
    y = rng.random(30) < 0.5
    tree, err = exact_tree2(A.astype(float), y)
    assert np.isclose(err, brute_force_tree2(A, y))
    assert np.isclose(err, float((tree.predict(A) != y).mean()))


def test_tree_count():
    k = 4
    assert sum(1 for _ in all_trees2(k)) == 2 + k * (2 + 4 * k) ** 2


def test_one_hot_shapes(domains):
    for name, n_atoms in (("MONK", 17), ("Car", 21)):
        A, names = one_hot(domains[name])
        assert A.shape == (domains[name].size, n_atoms)
        assert (A.sum(axis=1) == 6).all()


def test_rstar_t2_on_designed_tasks(domains):
    """Depth-2 trees represent every simple, conj and 'complex' (an OR of two atoms) target exactly,
    except MONK-1, which needs a1 == a2."""
    for t in TASKS:
        d = domains[t.dataset]
        A, _ = one_hot(d)
        _, r = exact_tree2(A.astype(float), t.labels(d))
        if t.task_id == "M-complex":
            assert r > 0
        else:
            assert r == 0


def test_cart_never_beats_exact_on_training_error(domains):
    from sklearn.tree import DecisionTreeClassifier
    d = domains["MONK"]
    A, _ = one_hot(d)
    y_dom = TASKS[2].labels(d)
    rng = np.random.default_rng(3)
    for _ in range(20):
        idx = rng.integers(0, d.size, 60)
        y = y_dom[idx] ^ (rng.random(60) < 0.2)
        _, err = exact_tree2(A[idx].astype(float), y)
        clf = DecisionTreeClassifier(max_depth=2, random_state=0).fit(A[idx], y)
        assert float((clf.predict(A[idx]) != y).mean()) >= err - 1e-12
