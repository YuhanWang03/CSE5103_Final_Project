import itertools

import numpy as np
import pytest

from src.concepts import TASKS
from src.datasets import DatasetError, load_car, load_monk


def test_monk_domain(domains):
    d = domains["MONK"]
    assert d.size == 432
    assert len({tuple(r) for r in d.X}) == 432
    assert d.attributes == ("a1", "a2", "a3", "a4", "a5", "a6")  # no id, no class column
    assert d.X.shape[1] == 6


def test_car_domain(domains):
    d = domains["Car"]
    assert d.size == 1728
    assert len({tuple(r) for r in d.X}) == 1728
    assert d.X.shape[1] == 6
    # categorical values stay strings, including numeric-looking ones
    assert d.values[d.attributes.index("doors")] == ("2", "3", "4", "5more")


@pytest.mark.parametrize("name", ["MONK", "Car"])
def test_domain_is_full_cartesian_product(domains, name):
    d = domains[name]
    expected = set(itertools.product(*(range(len(v)) for v in d.values)))
    assert {tuple(r) for r in d.X} == expected


def test_monk1_concept_matches_official_labels(domains):
    d = domains["MONK"]
    task = next(t for t in TASKS if t.task_id == "M-complex")
    y = task.labels(d).astype(int).astype(str)
    assert np.array_equal(y, d.original_labels.astype(str))


def test_missing_file_fails_loudly(tmp_path):
    with pytest.raises(DatasetError):
        load_monk(tmp_path)
    with pytest.raises(DatasetError):
        load_car(tmp_path)


def test_corrupted_file_fails_loudly(tmp_path):
    (tmp_path / "car").mkdir()
    (tmp_path / "car" / "car.data").write_text("vhigh,vhigh,2,2,small,low,unacc\n")
    with pytest.raises(DatasetError):
        load_car(tmp_path)
