"""Pre-registered metrics (PROTOCOL.md §6, §10 A1.8) computed from run records of either implementation."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

FAITHFUL_EVERY = 1000
REPORT_EPOCHS = (5000, 10000, 15000, 19999)


def first_at_or_above(epochs: Sequence[int], values: Sequence[float], threshold: float) -> int | None:
    for e, v in zip(epochs, values):
        if v >= threshold:
            return int(e)
    return None


def test_rise_onset(epochs: Sequence[int], acc: Sequence[float], min_acc: float = 0.10, gain: float = 0.05,
                    window: int = 100) -> int | None:
    """The authors' camera-ready definition: first logged test acc >= 10% that gains >= 5 points within 100 epochs."""
    e = np.asarray(epochs)
    a = np.asarray(acc, dtype=float)
    for i in range(len(e)):
        if a[i] < min_acc:
            continue
        future = (e > e[i]) & (e <= e[i] + window)
        if future.any() and a[future].max() >= a[i] + gain:
            return int(e[i])
    return None


def faithful_mask(epochs: Sequence[int], last_epoch: int) -> np.ndarray:
    e = np.asarray(epochs)
    return (e % FAITHFUL_EVERY == 0) | (e == last_epoch)


def instability(epochs: Sequence[int], acc: Sequence[float], correct: Sequence[int], n: int, t99: int | None) -> dict[str, Any]:
    if t99 is None:
        return {"drops_ge_1pt_after_test99": None, "max_drawdown_after_test99": None, "frac_at_100_after_test99": None}
    e = np.asarray(epochs)
    a = np.asarray(acc, dtype=float)
    c = np.asarray(correct)
    m = e >= t99
    aa = a[m]
    drops = int(np.sum(np.diff(aa) <= -0.01)) if aa.size > 1 else 0
    drawdown = float(np.max(np.maximum.accumulate(aa) - aa)) if aa.size else 0.0
    return {"drops_ge_1pt_after_test99": drops, "max_drawdown_after_test99": drawdown,
            "frac_at_100_after_test99": float(np.mean(c[m] == n)) if m.any() else None}


def run_metrics(rec: dict[str, Any]) -> dict[str, Any]:
    """Per-run metrics. The Table 3 'peak' always uses the faithful 21-checkpoint grid."""
    h = rec["history"]
    spec = rec["spec"]
    n_tr, n_te = rec["n_train"], rec["n_test"]
    epochs = [int(x) for x in h["epoch"]]
    last = int(spec["epochs"]) - 1
    test_c = np.asarray(h["test_correct"])
    test_a = test_c / n_te
    fm = faithful_mask(epochs, last)
    out: dict[str, Any] = {
        "profile": rec["profile"], "sub": spec.get("sub"), "run_id": rec["run_id"], "impl": rec["impl"],
        "condition": spec["condition"], "norm": spec["norm"], "head": spec["head"], "weight_decay": spec["weight_decay"],
        "attention": spec["attention"], "seed": spec["seed"], "epochs": spec["epochs"], "grid": spec["grid"],
        "device": spec["device"], "determinism": spec["determinism"], "n_evals": len(epochs),
        "last_logged_epoch": epochs[-1], "stop_reason": rec.get("stop_reason"), "runtime_s": rec.get("runtime_s"),
    }
    grid_c = test_c[fm]
    out["grid_peak_test_acc"] = float(grid_c.max() / n_te) if grid_c.size else None
    out["grid_peak_test_correct"] = int(grid_c.max()) if grid_c.size else None
    out["success_100"] = bool(grid_c.size and grid_c.max() == n_te)
    out["dense_peak_test_acc"] = float(test_a.max())
    out["final_test_acc"] = float(test_a[-1])
    out["final_test_correct"] = int(test_c[-1])
    idx = {e: i for i, e in enumerate(epochs)}
    for e in REPORT_EPOCHS:
        out[f"test_acc_at_{e}"] = float(test_a[idx[e]]) if e in idx else None
    if rec.get("peak_test_acc_upstream") is not None:
        out["peak_test_acc_upstream"] = rec["peak_test_acc_upstream"]

    train_key = "train_correct" if "train_correct" in h else "train_correct_pre"
    train_a = np.asarray(h[train_key]) / n_tr
    out["train_acc_alignment"] = "post_update" if train_key == "train_correct" else "pre_update"
    t99 = first_at_or_above(epochs, test_a, 0.99)
    tr99 = first_at_or_above(epochs, train_a, 0.99)
    out["train_99"] = tr99
    out["test_99"] = t99
    out["train_100"] = next((e for e, c in zip(epochs, h[train_key]) if c == n_tr), None)
    out["test_100"] = next((e for e, c in zip(epochs, test_c) if c == n_te), None)
    out["gap_99"] = (t99 - tr99) if (t99 is not None and tr99 is not None) else None
    if rec["spec"]["grid"] == "dense":
        onset = test_rise_onset(epochs, test_a)
        out["test_rise_onset"] = onset
        out["onset_minus_train_99"] = (onset - tr99) if (onset is not None and tr99 is not None) else None
        out["test_acc_at_train_99"] = float(test_a[idx[tr99]]) if tr99 is not None else None
    else:
        out["test_rise_onset"] = out["onset_minus_train_99"] = out["test_acc_at_train_99"] = None
    out.update(instability(epochs, test_a, test_c, n_te, t99))
    return out


# ----------------------------------------------------------------------------------------- statistics
def fisher_two_sided(k1: int, n1: int, k2: int, n2: int) -> float:
    from scipy.stats import fisher_exact

    return float(fisher_exact([[k1, n1 - k1], [k2, n2 - k2]], alternative="two-sided").pvalue)


def bootstrap_mean_ci(values: Sequence[float], n_boot: int = 10000, seed: int = 20261209, ci: float = 0.95) -> tuple[float, float]:
    v = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, v.size, size=(n_boot, v.size))].mean(axis=1)
    lo, hi = np.percentile(means, [100 * (1 - ci) / 2, 100 * (1 + ci) / 2])
    return float(lo), float(hi)


def sign_test_greater(k: int, n: int) -> float | None:
    if n == 0:
        return None
    from scipy.stats import binomtest

    return float(binomtest(k, n, 0.5, alternative="greater").pvalue)


def clopper_pearson(k: int, n: int, ci: float = 0.95) -> tuple[float, float]:
    from scipy.stats import binomtest

    r = binomtest(k, n).proportion_ci(confidence_level=ci, method="exact")
    return float(r.low), float(r.high)


def nan_to_none(x: Any) -> Any:
    if isinstance(x, float) and math.isnan(x):
        return None
    return x
