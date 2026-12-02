"""Shared settings of the spine tests."""

import pytest


@pytest.fixture(autouse=True)
def _one_worker_by_default(monkeypatch, request):
    """The readout runs its work here unless a test asks for workers: the
    tests start no processes, except those marked ``processes`` (which
    compare worker processes with one process, and are run where the
    machine may take them)."""
    if request.node.get_closest_marker("processes") is None:
        monkeypatch.setattr("giant_python.spine.parallel.DEFAULT_WORKERS", 1)


def pytest_configure(config):
    """Register the ``processes`` marker."""
    config.addinivalue_line(
        "markers", "processes: the test starts worker processes"
    )
