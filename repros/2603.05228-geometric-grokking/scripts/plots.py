"""Figures for the arXiv:2603.05228 reproduction (called by analyze.py)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import FuncFormatter, MaxNLocator  # noqa: E402

from metrics import faithful_mask  # noqa: E402

COND_LABEL = {
    "ln_wd1": "LayerNorm (WD=1)",
    "sphere_rawhead_wd1": "Sphere λ=1, raw head (code)",
    "sphere_bounded_wd0": "Sphere λ=0, bounded head",
    "sphere_bounded_wd1": "Sphere λ=1, bounded head (text)",
    "sphere_rawhead_wd0": "Sphere λ=0, raw head",
    "nonorm_wd1": "No norm (WD=1)",
}
PAPER_LABEL = {"ln_wd1": "LayerNorm Baseline (WD=1.0)", "sphere_rawhead_wd1": "Bounded Sphere (λ=1.0)",
               "sphere_bounded_wd0": "Bounded Sphere (λ=0.0)"}
ROWS = ("ln_wd1", "sphere_rawhead_wd1", "sphere_bounded_wd0")
TRAIN_C, TEST_C = "steelblue", "firebrick"

plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 160, "font.size": 9, "axes.grid": True, "grid.alpha": 0.25})


def _save(fig, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path.name


def _acc(rec: dict, key: str) -> np.ndarray:
    h = rec["history"]
    n = rec["n_test"] if key == "test_correct" else rec["n_train"]
    return np.asarray(h[key], dtype=float) / n


def _epochs(ax, xmax: int | None = None) -> None:
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: "0" if x == 0 else f"{x / 1000:g}k"))
    if xmax:
        ax.set_xlim(0, xmax)


def _legend(ax, **kw) -> None:
    if ax.get_legend_handles_labels()[0]:
        ax.legend(**kw)


def _empty(ax, msg: str = "no runs yet") -> None:
    ax.text(0.5, 0.5, msg, ha="center", va="center", transform=ax.transAxes, color="grey", fontsize=8)


def _grid_success(rec: dict) -> bool:
    e = rec["history"]["epoch"]
    c = np.asarray(rec["history"]["test_correct"])[faithful_mask(e, int(rec["spec"]["epochs"]) - 1)]
    return bool(c.size and c.max() == rec["n_test"])


def table3_peaks(p2: dict[str, list[dict]], p6: dict[str, list[dict]], paper: dict[str, dict], out: Path) -> str:
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    rng = np.random.default_rng(0)
    for i, cid in enumerate(ROWS):
        for runs, dx, color, label in ((p2.get(cid, []), -0.15, "black", "seeds 1–10 (P2)"),
                                       (p6.get(cid, []), 0.15, "grey", "seeds 11–40 (P6)")):
            if not runs:
                continue
            y = [100 * r["grid_peak_test_acc"] for r in runs]
            ax.scatter(i + dx + rng.uniform(-0.05, 0.05, len(y)), y, s=14, color=color, alpha=0.7,
                       label=label if i == 0 else None)
            k = sum(r["success_100"] for r in runs)
            ax.text(i + dx, 101.2, f"{k}/{len(runs)}", ha="center", fontsize=8, color=color)
        ax.hlines(paper[cid]["mean_peak_pct"], i - 0.32, i + 0.32, color="firebrick", lw=2.5,
                  label="paper mean peak" if i == 0 else None)
        if p2.get(cid):
            ax.scatter([i - 0.15], [np.mean([100 * r["grid_peak_test_acc"] for r in p2[cid]])], marker="D", s=40,
                       color="tab:blue", label="our mean peak (P2)" if i == 0 else None, zorder=5)
    ax.set_xticks(range(len(ROWS)), [PAPER_LABEL[c] for c in ROWS])
    ax.set_ylabel("peak test accuracy (%)\n(1,000-epoch grid, 20k epochs)")
    lo = min([100 * r["grid_peak_test_acc"] for runs in list(p2.values()) + list(p6.values()) for r in runs] + [90])
    ax.set_ylim(max(0, lo - 2), 102.5)
    ax.set_title("Table 3: per-seed peak test accuracy (numbers above: seeds reaching exactly 100%)")
    _legend(ax, loc="lower left", fontsize=7, ncol=2)
    return _save(fig, out)


def figure2_comparison(p2_seed2: dict[str, dict], p5_seed2: dict[str, dict], paper_pngs: dict[str, Path | None], out: Path) -> str:
    rows = 3 if any(paper_pngs.values()) else 2
    fig, axes = plt.subplots(rows, 3, figsize=(12, 3.0 * rows), squeeze=False)
    r0 = 0
    if rows == 3:
        for j, cid in enumerate(ROWS):
            ax = axes[0, j]
            png = paper_pngs.get(cid)
            if png and Path(png).exists():
                ax.imshow(plt.imread(str(png)))
            ax.set_axis_off()
            ax.set_title(f"Paper Fig. 2: {PAPER_LABEL[cid]}", fontsize=9)
        r0 = 1
    for j, cid in enumerate(ROWS):
        for r, recs, train_key, lw, ylabel in (
                (r0, p2_seed2, "train_correct_pre", 1.5, "ours: authors' code\n1,000-epoch grid"),
                (r0 + 1, p5_seed2, "train_correct", 0.8, "ours: reimplementation\n5-epoch aligned grid")):
            ax = axes[r, j]
            rec = recs.get(cid)
            if rec:
                e = rec["history"]["epoch"]
                ax.plot(e, _acc(rec, train_key), color=TRAIN_C, lw=lw, label="Train Acc")
                ax.plot(e, _acc(rec, "test_correct"), color=TEST_C, lw=lw, label="Test Acc")
            else:
                _empty(ax)
            ax.set_ylim(-0.05, 1.05)
            _epochs(ax, 20000)
            ax.set_title(COND_LABEL[cid], fontsize=9)
            if j == 0:
                ax.set_ylabel(ylabel)
                _legend(ax, fontsize=7, loc="lower right")
        axes[r0 + 1, j].set_xlabel("Epochs")
    fig.suptitle("Figure 2 (seed 2): paper vs. reproduction", y=1.0)
    fig.tight_layout()
    return _save(fig, out)


def curves_grid(groups: dict[str, list[dict]], title: str, out: Path, train_key: str = "train_correct",
                xmax: int | None = None) -> str:
    n = len(groups)
    fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 3.3), squeeze=False)
    for ax, (cid, runs) in zip(axes[0], groups.items()):
        for r in sorted(runs, key=lambda r: r["spec"]["seed"]):
            e = r["history"]["epoch"]
            ax.plot(e, _acc(r, train_key), color=TRAIN_C, lw=0.6, alpha=0.35)
            ax.plot(e, _acc(r, "test_correct"), color=TEST_C, lw=0.7, alpha=0.6)
        ax.set_title(f"{COND_LABEL.get(cid, cid)} ({len(runs)} seeds)", fontsize=9)
        ax.set_ylim(-0.05, 1.05)
        ax.set_xlabel("Epochs")
        _epochs(ax, xmax)
    axes[0, 0].plot([], [], color=TRAIN_C, label="train")
    axes[0, 0].plot([], [], color=TEST_C, label="test")
    axes[0, 0].legend(fontsize=7, loc="lower right")
    axes[0, 0].set_ylabel("accuracy")
    fig.suptitle(title)
    fig.tight_layout()
    return _save(fig, out)


def uniform_vs_learned(p5: dict[str, list[dict]], p4: dict[str, list[dict]], out: Path) -> str:
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.4))
    for ax, cid in zip(axes, ROWS):
        for runs, color, label in ((p4.get(cid, []), "tab:grey", "learned attention"), (p5.get(cid, []), "tab:orange", "uniform attention")):
            for i, r in enumerate(sorted(runs, key=lambda r: r["spec"]["seed"])):
                ax.plot(r["history"]["epoch"], _acc(r, "test_correct"), color=color, lw=0.7, alpha=0.55,
                        label=label if i == 0 else None)
        ax.set_title(COND_LABEL[cid], fontsize=9)
        ax.set_ylim(-0.05, 1.05)
        ax.set_xlabel("Epochs")
        _epochs(ax, 20000)
        if not (p4.get(cid) or p5.get(cid)):
            _empty(ax)
        _legend(ax, fontsize=7, loc="lower right")
    axes[0].set_ylabel("test accuracy")
    fig.suptitle("Matched control (C4): uniform vs learned attention, identical settings (LR 1e-4, β2=0.98, 10 seeds)")
    fig.tight_layout()
    return _save(fig, out)


def onset_vs_train99(c5: dict[str, dict], out: Path) -> str:
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    mx = 1
    for cid, color in zip(ROWS, ("tab:blue", "tab:red", "tab:green")):
        rows = [r for r in c5.get(cid, {}).get("per_seed", []) if r["onset"] is not None and r["train_99"] is not None]
        if rows:
            x = [r["train_99"] for r in rows]
            y = [r["onset"] for r in rows]
            mx = max(mx, *x, *y)
            ax.scatter(x, y, s=18, color=color, label=COND_LABEL[cid])
    ax.plot([0, mx], [0, mx], color="black", lw=0.8, ls="--", label="onset = Train-99")
    ax.set_xlabel("Train-99 epoch (first train acc ≥ 99%)")
    ax.set_ylabel("test-rise onset epoch (authors' rule)")
    ax.set_title("C5: does test accuracy start rising before\nthe training set is memorised? (below line = yes)")
    _legend(ax, fontsize=7)
    return _save(fig, out)


def extended_success(rates: dict[str, dict[str, Any]], paper: dict[str, dict], out: Path) -> str:
    fig, ax = plt.subplots(figsize=(7, 3.4))
    for i, cid in enumerate(ROWS):
        for dx, key, color in ((-0.2, "seeds_1_10", "black"), (0.0, "seeds_11_40", "grey"), (0.2, "seeds_1_40", "tab:blue")):
            r = rates.get(cid, {}).get(key)
            if not r or not r.get("n"):
                continue
            lo, hi = r["clopper_pearson_95"]
            ax.errorbar([i + dx], [r["rate"]], yerr=[[r["rate"] - lo], [hi - r["rate"]]], fmt="o", color=color, capsize=3,
                        label={"seeds_1_10": "seeds 1–10", "seeds_11_40": "seeds 11–40", "seeds_1_40": "seeds 1–40"}[key] if i == 0 else None)
        ax.hlines(paper[cid]["success"] / paper[cid]["n_seeds"], i - 0.32, i + 0.32, color="firebrick", lw=2.5,
                  label="paper" if i == 0 else None)
    ax.set_xticks(range(len(ROWS)), [PAPER_LABEL[c] for c in ROWS])
    ax.set_ylim(-0.05, 1.08)
    ax.set_ylabel("fraction of seeds reaching 100%")
    ax.set_title("Success rate with Clopper–Pearson 95% intervals")
    _legend(ax, fontsize=7, loc="lower left")
    return _save(fig, out)


def heads_factorial(cells: dict[str, list[dict]], out: Path) -> str:
    order = [("sphere_rawhead_wd1", "sphere_bounded_wd1"), ("sphere_rawhead_wd0", "sphere_bounded_wd0")]
    fig, axes = plt.subplots(2, 2, figsize=(9, 5.6), sharex=True, sharey=True)
    for i, row in enumerate(order):
        for j, cid in enumerate(row):
            ax = axes[i, j]
            runs = cells.get(cid, [])
            for r in runs:
                ax.plot(r["history"]["epoch"], _acc(r, "test_correct"), color=TEST_C, lw=0.6, alpha=0.5)
            if not runs:
                _empty(ax)
            k = sum(_grid_success(r) for r in runs)
            ax.set_title(f"{COND_LABEL[cid]}: {k}/{len(runs)} seeds reach 100% (paper's grid)", fontsize=8)
            ax.set_ylim(-0.05, 1.05)
            _epochs(ax, 20000)
    for ax in axes[1]:
        ax.set_xlabel("Epochs")
    for ax in axes[:, 0]:
        ax.set_ylabel("test accuracy")
    fig.suptitle("C3: sphere + uniform attention, output head × weight decay (rows: λ=1, λ=0; columns: raw, bounded)")
    fig.tight_layout()
    return _save(fig, out)


def ln_learned_long(ext: list[dict], out: Path) -> str:
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    for r in sorted(ext, key=lambda r: r["spec"]["seed"]):
        ax.plot(r["history"]["epoch"], _acc(r, "test_correct"), lw=0.8, label=f"seed {r['spec']['seed']}")
    ax.axvline(20000, color="black", lw=0.8, ls="--")
    ax.text(20800, 0.96, "Table 3 horizon (20k)", fontsize=7, va="top",
            bbox=dict(facecolor="white", alpha=0.8, edgecolor="none", pad=1.5))
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel("Epochs")
    _epochs(ax)
    ax.set_ylabel("test accuracy")
    ax.set_title("LayerNorm with learned attention (same settings), extended to ≤100k epochs")
    _legend(ax, fontsize=6, ncol=2)
    return _save(fig, out)
