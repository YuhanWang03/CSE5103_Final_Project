from fractions import Fraction

import numpy as np
import pytest

from src.concepts import TASKS
from src.hypotheses import count_semantic_duplicates

EXPECTED_SIZES = {("MONK", "H1"): 19, ("MONK", "H2"): 138, ("Car", "H1"): 23, ("Car", "H2"): 206}

# Analytic sanity values from the handoff; recomputed here from parsed data.
EXPECTED_RSTAR = {
    "M-simple": (Fraction(0), Fraction(0)),
    "M-conj": (Fraction(1, 4), Fraction(0)),
    "M-complex": (Fraction(1, 4), Fraction(1, 4)),
    "C-simple": (Fraction(0), Fraction(0)),
    "C-conj": (Fraction(1, 9), Fraction(0)),
    "C-complex": (Fraction(2, 9), Fraction(2, 9)),
}


@pytest.mark.parametrize("key", list(EXPECTED_SIZES))
def test_class_sizes(classes, key):
    assert classes[key[0]][key[1]].size == EXPECTED_SIZES[key]


@pytest.mark.parametrize("name", ["MONK", "Car"])
def test_no_semantic_duplicates(classes, name):
    for h in ("H1", "H2"):
        assert count_semantic_duplicates(classes[name][h]) == 0


@pytest.mark.parametrize("name", ["MONK", "Car"])
def test_h1_subset_of_h2(classes, name):
    h1, h2 = classes[name]["H1"], classes[name]["H2"]
    assert {r.text for r in h1.rules} <= {r.text for r in h2.rules}
    rows2 = {row.tobytes() for row in h2.P}
    assert all(row.tobytes() in rows2 for row in h1.P)


@pytest.mark.parametrize("name", ["MONK", "Car"])
def test_rules_well_formed_and_ordered(classes, name):
    for h, kmax in (("H1", 1), ("H2", 2)):
        rules = classes[name][h].rules
        keys = [(r.complexity, r.text) for r in rules]
        assert keys == sorted(keys)
        assert len({r.text for r in rules}) == len(rules)
        for r in rules:
            assert r.complexity <= kmax
            attrs = [j for j, _ in r.conditions]
            assert len(attrs) == len(set(attrs))  # distinct attributes only
        assert rules[0].text == "CONST_0" and rules[1].text == "CONST_1"


@pytest.mark.parametrize("task", TASKS, ids=lambda t: t.task_id)
def test_best_in_class_risks(domains, classes, task):
    d = domains[task.dataset]
    y = task.labels(d)
    rstar = []
    for h in ("H1", "H2"):
        errs = (classes[task.dataset][h].P != y[None, :]).sum(axis=1)
        rstar.append(Fraction(int(errs.min()), d.size))
    assert tuple(rstar) == EXPECTED_RSTAR[task.task_id]
    r1, r2 = rstar
    assert r2 <= r1
    kind = task.task_id.split("-")[1]
    if kind == "simple":
        assert r1 == 0 and r2 == 0
    elif kind == "conj":
        assert r2 == 0 and r1 > 0
    else:
        assert r1 > 0 and r2 > 0


def test_rule_predict_matches_semantics(domains, classes):
    d = domains["Car"]
    rule = next(r for r in classes["Car"]["H2"].rules if r.text == "persons=more AND safety=high")
    expected = (d.column("persons") == "more") & (d.column("safety") == "high")
    assert np.array_equal(rule.predict(d.X), expected)
