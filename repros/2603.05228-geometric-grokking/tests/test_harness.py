"""Integrity checks for the upstream harness."""

import json

import pytest

from common import UPSTREAM_NOTEBOOK
from upstream_harness import UpstreamIntegrityError, accuracy_to_count, load_upstream_namespace


def test_tampered_notebook_is_rejected(tmp_path, upstream_ns):
    nb = json.loads(UPSTREAM_NOTEBOOK.read_text(encoding="utf-8"))
    code = next(c for c in nb["cells"] if c["cell_type"] == "code")
    code["source"] = [line.replace("LR = 1e-4", "LR = 1e-3") for line in code["source"]]
    bad = tmp_path / "tampered.ipynb"
    bad.write_text(json.dumps(nb), encoding="utf-8")
    with pytest.raises(UpstreamIntegrityError):
        load_upstream_namespace(bad)


def test_notebook_main_block_does_not_run(upstream_ns):
    # The __main__ block defines `results` and `configs`; executing the cell as a module must not.
    assert "results" not in upstream_ns and "configs" not in upstream_ns
    assert callable(upstream_ns["train_model"]) and upstream_ns["LR"] == 1e-4 and upstream_ns["EPOCHS"] == 20000
    assert upstream_ns["LOG_EVERY"] == 1000 and upstream_ns["SEEDS"] == list(range(1, 11))


@pytest.mark.parametrize("n", [3830, 8939])
def test_accuracy_to_count_recovers_every_float32_mean(n):
    import torch

    hits = torch.zeros(n)
    recovered = []
    for k in range(n + 1):
        if k:
            hits[k - 1] = 1.0
        recovered.append(accuracy_to_count(float(hits.mean()), n))
    assert recovered == list(range(n + 1))
