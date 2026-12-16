import numpy as np
import pandas as pd

from src.datasets import load_monk_problem_labels, load_monk_problem_train
from src.experiments import run_grid
from src.extensions import EXT_TASKS, TASK_KEY_OFFSET, monk3_concept, monk3_official_run


def test_monk3_concept_matches_official_labels(domains):
    d = domains["MONK"]
    assert np.array_equal(monk3_concept(d), load_monk_problem_labels(d, 3))


def test_monk3_train_file(domains):
    d = domains["MONK"]
    idx, y = load_monk_problem_train(d, 3)
    assert len(idx) == 122 and np.unique(idx).size == 122
    y_true = load_monk_problem_labels(d, 3)[idx]
    assert int((y != y_true).sum()) == 6  # documented ~5% noise in the official training set


def test_car_original_binarization(domains):
    d = domains["Car"]
    y = EXT_TASKS[0].labels(d)
    assert int(y.sum()) == 1728 - 1210  # all classes except 'unacc'


def test_monk3_official_run_consistent(domains):
    r = monk3_official_run(domains)
    assert len(r) == 4
    assert (r.excess_risk >= -1e-12).all()
    clean = r[r.label_source == "true-concept labels"]
    assert (clean.train_risk_given_labels == clean.train_clean_risk).all()


def test_extension_streams_disjoint_from_main(domains):
    ext = run_grid(2026, 1, (50,), (0.2,), domains, EXT_TASKS, TASK_KEY_OFFSET)
    again = run_grid(2026, 1, (50,), (0.2,), domains, EXT_TASKS, TASK_KEY_OFFSET)
    pd.testing.assert_frame_equal(ext, again)
    assert TASK_KEY_OFFSET >= 6
