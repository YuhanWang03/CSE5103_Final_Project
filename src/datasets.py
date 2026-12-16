"""Load and validate the two UCI feature domains (MONK's Problems, Car Evaluation).

The UCI files are used only to obtain and verify the *feature domains*. Each domain is
returned in a canonical order: the Cartesian product of the documented attribute values,
in the documented value order. Loading fails loudly if the official file does not
contain exactly that set of distinct feature combinations.

Instance IDs are dropped. Original UCI class labels are kept only as metadata
(``Domain.original_labels``) and never enter a predictor or a generated target label.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"

MONK_URL = "https://archive.ics.uci.edu/dataset/70/monk+s+problems"
CAR_URL = "https://archive.ics.uci.edu/dataset/19/car+evaluation"

# Documented attribute values (UCI monks.names / car.names). All treated as categorical strings.
MONK_ATTRIBUTES = ("a1", "a2", "a3", "a4", "a5", "a6")
MONK_VALUES = (
    ("1", "2", "3"),
    ("1", "2", "3"),
    ("1", "2"),
    ("1", "2", "3"),
    ("1", "2", "3", "4"),
    ("1", "2"),
)

CAR_ATTRIBUTES = ("buying", "maint", "doors", "persons", "lug_boot", "safety")
CAR_VALUES = (
    ("vhigh", "high", "med", "low"),
    ("vhigh", "high", "med", "low"),
    ("2", "3", "4", "5more"),
    ("2", "4", "more"),
    ("small", "med", "big"),
    ("low", "med", "high"),
)


class DatasetError(RuntimeError):
    """Raised when an official UCI file is missing or does not match its documented schema."""


@dataclass(frozen=True)
class Domain:
    """A finite categorical feature domain in canonical (Cartesian-product) order."""

    name: str
    attributes: tuple[str, ...]
    values: tuple[tuple[str, ...], ...]
    X: np.ndarray  # shape (N, d), integer value codes
    original_labels: np.ndarray = field(repr=False)  # metadata only, aligned with X
    source_file: str = ""
    source_url: str = ""

    @property
    def size(self) -> int:
        return int(self.X.shape[0])

    def column(self, attr: str) -> np.ndarray:
        """Return the string values of attribute ``attr`` for every domain point."""
        j = self.attributes.index(attr)
        return np.asarray(self.values[j], dtype=object)[self.X[:, j]]


def _cartesian(values: tuple[tuple[str, ...], ...]) -> list[tuple[str, ...]]:
    return list(itertools.product(*values))


def _build_domain(name, attributes, values, file_rows, path, url) -> Domain:
    """file_rows: list of (feature_tuple, original_label)."""
    expected = _cartesian(values)
    feats = [r[0] for r in file_rows]
    if len(set(feats)) != len(feats):
        raise DatasetError(f"{name}: {path} contains duplicate feature combinations")
    if set(feats) != set(expected):
        missing = set(expected) - set(feats)
        extra = set(feats) - set(expected)
        raise DatasetError(
            f"{name}: feature set in {path} does not match documented domain "
            f"({len(missing)} missing, {len(extra)} unexpected)"
        )
    label_of = dict(file_rows)
    code = [{v: i for i, v in enumerate(vals)} for vals in values]
    X = np.array([[code[j][row[j]] for j in range(len(values))] for row in expected], dtype=np.int64)
    original = np.array([label_of[row] for row in expected], dtype=object)
    return Domain(name, tuple(attributes), tuple(values), X, original, str(path), url)


def load_monk(raw_dir: Path = RAW_DIR) -> Domain:
    """Load the MONK domain from the official ``monks-1.test`` file (all 432 combinations).

    Line format: ``class a1 a2 a3 a4 a5 a6 id``. The id is discarded.
    """
    path = Path(raw_dir) / "monk" / "monks-1.test"
    if not path.exists():
        raise DatasetError(f"MONK file not found: {path}. Download from {MONK_URL} (see README).")
    rows = []
    for ln, line in enumerate(path.read_text().splitlines(), 1):
        tok = line.split()
        if not tok:
            continue
        if len(tok) != 8:
            raise DatasetError(f"MONK: {path}:{ln} has {len(tok)} fields, expected 8")
        rows.append((tuple(tok[1:7]), tok[0]))
    return _build_domain("MONK", MONK_ATTRIBUTES, MONK_VALUES, rows, path, MONK_URL)


def load_car(raw_dir: Path = RAW_DIR) -> Domain:
    """Load the Car Evaluation domain from the official ``car.data`` file (1,728 combinations)."""
    path = Path(raw_dir) / "car" / "car.data"
    if not path.exists():
        raise DatasetError(f"Car file not found: {path}. Download from {CAR_URL} (see README).")
    rows = []
    for ln, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        tok = [t.strip() for t in line.split(",")]
        if len(tok) != 7:
            raise DatasetError(f"Car: {path}:{ln} has {len(tok)} fields, expected 7")
        rows.append((tuple(tok[:6]), tok[6]))
    return _build_domain("Car", CAR_ATTRIBUTES, CAR_VALUES, rows, path, CAR_URL)


def _read_monk_file(path: Path) -> list[tuple[tuple[str, ...], str]]:
    if not path.exists():
        raise DatasetError(f"MONK file not found: {path}. Download from {MONK_URL} (see README).")
    rows = []
    for ln, line in enumerate(path.read_text().splitlines(), 1):
        tok = line.split()
        if not tok:
            continue
        if len(tok) != 8:
            raise DatasetError(f"MONK: {path}:{ln} has {len(tok)} fields, expected 8")
        rows.append((tuple(tok[1:7]), tok[0]))
    return rows


def _index_of(domain: Domain) -> dict[tuple[str, ...], int]:
    return {tuple(domain.values[j][v] for j, v in enumerate(row)): i for i, row in enumerate(domain.X)}


def load_monk_problem_labels(domain: Domain, problem: int, raw_dir: Path = RAW_DIR) -> np.ndarray:
    """Official labels of ``monks-<problem>.test`` (all 432 points), aligned to the canonical domain order."""
    rows = _read_monk_file(Path(raw_dir) / "monk" / f"monks-{problem}.test")
    idx = _index_of(domain)
    if len(rows) != domain.size or {f for f, _ in rows} != set(idx):
        raise DatasetError(f"monks-{problem}.test does not cover the 432-point MONK domain exactly")
    y = np.zeros(domain.size, dtype=bool)
    for feats, lab in rows:
        y[idx[feats]] = lab == "1"
    return y


def load_monk_problem_train(domain: Domain, problem: int, raw_dir: Path = RAW_DIR) -> tuple[np.ndarray, np.ndarray]:
    """Official ``monks-<problem>.train`` as (domain indices, labels as given in the file)."""
    rows = _read_monk_file(Path(raw_dir) / "monk" / f"monks-{problem}.train")
    idx = _index_of(domain)
    try:
        ids = np.array([idx[f] for f, _ in rows], dtype=np.int64)
    except KeyError as e:
        raise DatasetError(f"monks-{problem}.train contains a point outside the domain: {e}") from None
    return ids, np.array([lab == "1" for _, lab in rows], dtype=bool)


def load_all(raw_dir: Path = RAW_DIR) -> dict[str, Domain]:
    return {"MONK": load_monk(raw_dir), "Car": load_car(raw_dir)}
