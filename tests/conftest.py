import pytest

from src.datasets import load_all
from src.hypotheses import build_class


@pytest.fixture(scope="session")
def domains():
    return load_all()


@pytest.fixture(scope="session")
def classes(domains):
    return {n: {h: build_class(d, h) for h in ("H1", "H2")} for n, d in domains.items()}
