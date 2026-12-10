"""Run the authors' Table 3 code (Final_No_attention_all_models.ipynb at the pinned commit) unmodified.

The notebook's single code cell is verified by SHA-256 and executed with __name__ != "__main__", so its own
experiment loop (which writes plots to Google Drive) never runs. Then the body of that loop is repeated for one
(condition, seed): set_seed -> make_dataset -> AblatedUnifiedTransformer -> train_model.

Interventions (PROTOCOL.md §10, A1.4):
* while the cell executes, its os.makedirs() call for the Colab Google Drive SAVE_DIR is skipped;
* afterwards only DEVICE is set (the smoke profile also sets LOG_EVERY);
* tqdm is silenced through the TQDM_DISABLE=1 environment variable (set in the image), not by code changes;
* final weights are saved after train_model() returns.
"""

from __future__ import annotations

import json
import os
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable

from common import UPSTREAM_COMMIT, UPSTREAM_NOTEBOOK, UPSTREAM_NOTEBOOK_SHA256, WORKSPACE, sha256_bytes

# Our condition IDs -> the notebook's model_type. The notebook ties the output head to model_type:
# only "spherical_nowd" uses the L2-normalized unembedding scaled by tau=10.
UPSTREAM_MODEL_TYPES = {
    "ln_wd1": "layernorm",
    "sphere_rawhead_wd1": "spherical_wd",
    "sphere_bounded_wd0": "spherical_nowd",
    "sphere_bounded_wd1": "spherical_nowd",
    "sphere_rawhead_wd0": "spherical_wd",
    "nonorm_wd1": "no_norm",
}
# Weight decay the notebook's own config list uses for each model_type (for provenance checks).
NOTEBOOK_WEIGHT_DECAY = {"layernorm": 1.0, "spherical_wd": 1.0, "spherical_nowd": 0.0, "no_norm": 1.0}


class UpstreamIntegrityError(RuntimeError):
    pass


@contextmanager
def _skip_colab_save_dir():
    real_makedirs = os.makedirs

    def guarded(name, *args, **kwargs):
        if str(name).startswith("/content/"):
            return None
        return real_makedirs(name, *args, **kwargs)

    os.makedirs = guarded
    try:
        yield
    finally:
        os.makedirs = real_makedirs


def notebook_source(path: Path | None = None, expected_sha256: str = UPSTREAM_NOTEBOOK_SHA256) -> tuple[str, str]:
    path = Path(path or UPSTREAM_NOTEBOOK)
    raw = path.read_bytes()
    digest = sha256_bytes(raw)
    if digest != expected_sha256:
        raise UpstreamIntegrityError(f"{path.name}: sha256 {digest} != pinned {expected_sha256}")
    cells = [c for c in json.loads(raw.decode("utf-8"))["cells"] if c.get("cell_type") == "code"]
    if len(cells) != 1:
        raise UpstreamIntegrityError(f"expected exactly one code cell, found {len(cells)}")
    return "".join(cells[0]["source"]), digest


def load_upstream_namespace(path: Path | None = None, expected_sha256: str = UPSTREAM_NOTEBOOK_SHA256) -> dict[str, Any]:
    source, digest = notebook_source(path, expected_sha256)
    ns: dict[str, Any] = {"__name__": "upstream_final_no_attention_all_models"}
    with _skip_colab_save_dir():
        exec(compile(source, "upstream:Final_No_attention_all_models.ipynb[code cell]", "exec"), ns)  # noqa: S102
    ns["__notebook_sha256__"] = digest
    return ns


def accuracy_to_count(acc: float, n: int) -> int:
    """Recover the exact correct count from the notebook's float32 mean accuracy."""
    count = round(acc * n)
    if abs(acc * n - count) > 0.05:
        raise ValueError(f"accuracy {acc!r} is not k/{n}")
    return int(count)


def run_upstream(spec: dict[str, Any], log: Callable[[str], None] = print) -> dict[str, Any]:
    import torch

    from grokking import save_weights

    ns = load_upstream_namespace()
    device = torch.device(spec["device"])
    ns["DEVICE"] = device
    log_every_override = spec.get("upstream_log_every")
    if log_every_override is not None:
        ns["LOG_EVERY"] = int(log_every_override)

    model_type = UPSTREAM_MODEL_TYPES[spec["condition"]]
    seed = int(spec["seed"])
    wd = float(spec["weight_decay"])
    if abs(ns["LR"] - spec["lr"]) > 0 or ns["P"] != 113 or abs(ns["FRAC_TRAIN"] - 0.3) > 0:
        raise UpstreamIntegrityError("spec does not match the notebook configuration")
    log(f"upstream: {spec['condition']} (model_type={model_type}, weight_decay={wd}) seed={seed} "
        f"epochs={spec['epochs']} LOG_EVERY={ns['LOG_EVERY']} device={device}")

    # Body of the notebook's __main__ loop, for one (config, seed).
    ns["set_seed"](seed)
    tr_x, tr_y, te_x, te_y = ns["make_dataset"](ns["P"], ns["FRAC_TRAIN"], seed=seed)
    model = ns["AblatedUnifiedTransformer"](ns["P"], ns["D_MODEL"], ns["NUM_HEADS"], ns["MLP_DIM"],
                                            model_type=model_type).to(device)
    t0 = time.perf_counter()
    peak, history = ns["train_model"](model, tr_x, tr_y, te_x, te_y, int(spec["epochs"]), weight_decay=wd)
    if device.type == "cuda":
        torch.cuda.synchronize()
    runtime = time.perf_counter() - t0

    n_tr, n_te = int(tr_y.numel()), int(te_y.numel())
    hist = {
        "epoch": [int(e) for e in history["epoch"]],
        "train_acc": [float(a) for a in history["train_acc"]],
        "test_acc": [float(a) for a in history["test_acc"]],
    }
    hist["train_correct_pre"] = [accuracy_to_count(a, n_tr) for a in hist["train_acc"]]
    hist["test_correct"] = [accuracy_to_count(a, n_te) for a in hist["test_acc"]]
    for e, a, b in zip(hist["epoch"], hist["train_acc"], hist["test_acc"]):
        log(f"epoch={e} train_acc(pre-update)={a:.6f} test_acc={b:.6f}")
    log(f"peak_test_acc={float(peak):.6f} runtime_s={runtime:.1f}")

    weights = save_weights(model, WORKSPACE / spec["weights_out"],
                           {"run_id": spec["run_id"], "impl": "upstream", "seed": seed, "model_type": model_type})
    return {
        "impl": "upstream",
        "history": hist,
        "peak_test_acc_upstream": float(peak),
        "runtime_s": runtime,
        "stop_reason": "max_epochs",
        "last_epoch": hist["epoch"][-1],
        "n_train": n_tr,
        "n_test": n_te,
        "final_weights": weights,
        "upstream": {
            "commit": UPSTREAM_COMMIT,
            "notebook": "Final_No_attention_all_models.ipynb",
            "notebook_sha256": ns["__notebook_sha256__"],
            "model_type": model_type,
            "notebook_weight_decay_for_model_type": NOTEBOOK_WEIGHT_DECAY[model_type],
            "LR": ns["LR"],
            "EPOCHS_notebook": ns["EPOCHS"],
            "LOG_EVERY": ns["LOG_EVERY"],
            "LOG_EVERY_overridden": log_every_override is not None,
        },
        "optimizer": {"name": "AdamW", "lr": ns["LR"], "betas": [0.9, 0.98], "weight_decay": wd,
                      "note": "constructed inside the notebook's train_model()"},
    }
