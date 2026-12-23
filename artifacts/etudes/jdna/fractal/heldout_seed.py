"""Pytest plugin: run the tests of criteria 2 to 5 with another genome seed (``HELDOUT_SEED``), everything else unchanged.

    HELDOUT_SEED=401 PYTHONPATH=.:artifacts/etudes/jdna/fractal python -m pytest -p heldout_seed tests/test_fractal_jdna.py \
        -k "test_c2_degrees_and_levels and 1 or test_c3 or test_c4 or test_c5"

``small_genome`` makes every genome of these tests (``sim_genome`` calls it). The seeds really used are printed.
"""

import os

import pytest

SEED = int(os.environ["HELDOUT_SEED"])
used = []


@pytest.fixture(autouse=True)
def _heldout_seed(request, monkeypatch):
    make = request.module.small_genome

    def with_seed(seed=None, **kw):
        g = make(seed=SEED, **kw)
        used.append((request.node.name, seed, g.seed))
        return g

    monkeypatch.setattr(request.module, "small_genome", with_seed)
    yield


def pytest_terminal_summary(terminalreporter):
    for name, was, now in used:
        terminalreporter.write_line(f"{name}: genome seed {was} -> {now}")
