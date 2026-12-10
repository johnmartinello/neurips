import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS))


@pytest.fixture(scope="session")
def upstream_ns():
    from common import UPSTREAM_NOTEBOOK
    from upstream_harness import load_upstream_namespace

    if not UPSTREAM_NOTEBOOK.exists():
        pytest.skip("pinned upstream notebook not available (run the tests inside the Docker image)")
    return load_upstream_namespace()
