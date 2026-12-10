"""Turn raw run records into tables, figures, consistency checks, the pre-registered verdict, results.json,
results/summary_report.md and the explainer's data files.

    python scripts/analyze.py

Works on partial results: missing profiles are reported as "not run" and the verdict stays "inconclusive".
"""

from __future__ import annotations

import json
import struct
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import plots  # noqa: E402
import verdict as V  # noqa: E402
from common import (RAW_DIR, RESULTS_DIR, WORKSPACE, atomic_write_json, atomic_write_text, load_config, log,  # noqa: E402
                    read_json, rel, utc_now)
from metrics import clopper_pearson, run_metrics  # noqa: E402

FIG = RESULTS_DIR / "figures"
PROFILE_DIRS = {"P2": "faithful", "P5": "timing", "P3": "heads", "P4": "matched", "P7a": "repeat/det",
                "P7b": "repeat/upstream_flags", "P6": "extended", "ext100k": "ext100k", "P8": "cpu_path"}


def load_records(sub: str) -> list[dict]:
    d = RAW_DIR / sub
    out = []
    if d.exists():
        for p in sorted(d.glob("*.json")):
            rec = read_json(p)
            if rec.get("status") == "complete":
                out.append(rec)
    return out


def key(rec: dict) -> tuple[str, str, int]:
    s = rec["spec"]
    return s["condition"], s["attention"], int(s["seed"])


def group(recs: list[dict]) -> dict[str, list[dict]]:
    g: dict[str, list[dict]] = defaultdict(list)
    for r in recs:
        g[r["spec"]["condition"]].append(r)
    return {k: sorted(v, key=lambda r: r["spec"]["seed"]) for k, v in g.items()}


def at_epochs(rec: dict, field: str, epochs: list[int]) -> list[Any]:
    idx = {e: i for i, e in enumerate(rec["history"]["epoch"])}
    return [rec["history"][field][idx[e]] if e in idx else None for e in epochs]


def fmt_pct(x: float | None, nd: int = 2) -> str:
    return "–" if x is None else f"{x:.{nd}f}%"


def md_table(rows: list[dict], cols: list[tuple[str, str]]) -> str:
    head = "| " + " | ".join(h for _, h in cols) + " |\n|" + "|".join("---" for _ in cols) + "|\n"
    return head + "".join("| " + " | ".join(str(r.get(k, "")) for k, _ in cols) + " |\n" for r in rows)


def _safetensors_tensors(path: Path) -> dict[str, tuple[str, list[int], bytes]]:
    data = path.read_bytes()
    hlen = struct.unpack("<Q", data[:8])[0]
    header = json.loads(data[8 : 8 + hlen].decode("utf-8"))
    body = memoryview(data)[8 + hlen :]
    return {k: (v["dtype"], v["shape"], bytes(body[v["data_offsets"][0] : v["data_offsets"][1]]))
            for k, v in header.items() if k != "__metadata__"}


def weights_tensors_equal(a: dict, b: dict) -> bool:
    """Bitwise equality of saved weight tensors, ignoring safetensors' non-deterministic __metadata__ key order."""
    fa, fb = a.get("final_weights") or {}, b.get("final_weights") or {}
    if fa.get("sha256") and fa.get("sha256") == fb.get("sha256"):
        return True
    pa = WORKSPACE / fa["path"] if fa.get("path") else None
    pb = WORKSPACE / fb["path"] if fb.get("path") else None
    if pa and pb and pa.exists() and pb.exists():
        return _safetensors_tensors(pa) == _safetensors_tensors(pb)
    return False


def consistency_checks(R: dict[str, list[dict]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    p2 = {key(r): r for r in R["P2"]}
    # P5 (our implementation, dense grid) must equal P2 (authors' code) at the 21 shared checkpoints.
    rows = []
    for r in R["P5"]:
        up = p2.get(key(r))
        if not up:
            continue
        ep = up["history"]["epoch"]
        rows.append({"run": "/".join(map(str, key(r))),
                     "test_correct_identical": at_epochs(r, "test_correct", ep) == up["history"]["test_correct"],
                     "train_correct_pre_identical": at_epochs(r, "train_correct_pre", ep) == up["history"]["train_correct_pre"]})
    out["P5_vs_P2_shared_grid"] = {"pairs": len(rows), "identical": sum(x["test_correct_identical"] and x["train_correct_pre_identical"] for x in rows),
                                   "details": rows}
    rows = []
    for r in R["P7a"]:
        up = p2.get(key(r))
        if up:
            rows.append({"run": "/".join(map(str, key(r))), "history_identical": r["history"] == up["history"],
                         "final_weights_identical": weights_tensors_equal(r, up)})
    out["P7a_vs_P2"] = {"pairs": len(rows), "identical": sum(x["history_identical"] and x["final_weights_identical"] for x in rows),
                        "details": rows, "all_identical": (all(x["history_identical"] and x["final_weights_identical"] for x in rows)
                                                           if len(rows) >= 9 else None)}
    rows = []
    for r in R["P7b"]:
        up = p2.get(key(r))
        if up:
            rows.append({"run": "/".join(map(str, key(r))), "history_identical": r["history"] == up["history"],
                         "success_p2": max(up["history"]["test_correct"]) == up["n_test"],
                         "success_p7b": max(r["history"]["test_correct"]) == r["n_test"]})
    out["P7b_vs_P2"] = {"pairs": len(rows), "identical": sum(x["history_identical"] for x in rows),
                        "success_flips": sum(x["success_p2"] != x["success_p7b"] for x in rows), "details": rows}
    p4 = {key(r): r for r in R["P4"]}
    rows = []
    for r in R["ext100k"]:
        base = p4.get((r["spec"]["condition"], r["spec"]["attention"], int(r["spec"]["seed"])))
        if base:
            shared = [e for e in base["history"]["epoch"] if e in set(r["history"]["epoch"])]
            rows.append({"seed": r["spec"]["seed"], "shared_epochs": len(shared),
                         "identical": at_epochs(r, "test_correct", shared) == at_epochs(base, "test_correct", shared)})
    out["ext100k_vs_P4_first_20k"] = {"pairs": len(rows), "identical": sum(x["identical"] for x in rows), "details": rows}
    rows = []
    for r in R["P8"]:
        up = p2.get(key(r))
        if up:
            rows.append({"seed": r["spec"]["seed"], "history_identical": r["history"] == up["history"],
                         "success_gpu": max(up["history"]["test_correct"]) == up["n_test"],
                         "success_cpu": max(r["history"]["test_correct"]) == r["n_test"],
                         "peak_gpu_pct": 100 * max(up["history"]["test_correct"]) / up["n_test"],
                         "peak_cpu_pct": 100 * max(r["history"]["test_correct"]) / r["n_test"]})
    out["P8_cpu_vs_P2_gpu"] = {"pairs": len(rows), "identical": sum(x["history_identical"] for x in rows),
                               "success_agreement": sum(x["success_gpu"] == x["success_cpu"] for x in rows), "details": rows}
    code = {}
    for label, recs in R.items():
        hashes = {json.dumps(r.get("code_sha256"), sort_keys=True) for r in recs}
        code[label] = {"runs": len(recs), "distinct_training_code_versions": len(hashes)}
    out["training_code_versions_per_profile"] = code
    det = [r["run_id"] for recs in R.values() for r in recs
           if r["spec"]["determinism"] == "full" and not r.get("determinism", {}).get("deterministic_algorithms")]
    out["determinism_flag_mismatches"] = det
    calib = RESULTS_DIR / "smoke" / "calibration.json"
    out["smoke"] = read_json(calib)["checks"] if calib.exists() else None
    eq = RESULTS_DIR / "equivalence_report.json"
    out["equivalence_C2"] = ({"all_passed": read_json(eq)["all_passed"], "steps": read_json(eq)["steps"],
                              "conditions": [{k: c[k] for k in ("condition", "passed", "init_identical", "max_rel_loss_diff",
                                                                "final_weights_bitwise_identical")} for c in read_json(eq)["conditions"]]}
                             if eq.exists() else None)
    return out


def main() -> int:
    cfg = load_config()
    FIG.mkdir(parents=True, exist_ok=True)
    R = {label: load_records(sub) for label, sub in PROFILE_DIRS.items()}
    log("records: " + ", ".join(f"{k}={len(v)}" for k, v in R.items()))
    M = {label: [dict(run_metrics(r), profile_label=label) for r in recs] for label, recs in R.items()}
    all_rows = [m for rows in M.values() for m in rows]
    if all_rows:
        pd.DataFrame(all_rows).to_csv(RESULTS_DIR / "per_run_metrics.csv", index=False)
    Mg = {label: group_metrics(rows) for label, rows in M.items()}
    paper = {t["condition"]: t for t in cfg["targets"]["table3"]}

    # C1 (P2) and P6/P7b context
    c1 = {cid: V.c1_row(Mg["P2"].get(cid, []), paper[cid], check_min_peak=cid in V.MIN_PEAK_ROWS) for cid in V.ROW_IDS}
    c1_p7b = V.c1_row(Mg["P7b"].get("sphere_rawhead_wd1", []), paper["sphere_rawhead_wd1"], check_min_peak=False)
    lambda1_sensitive = None
    if c1_p7b.get("complete") and c1["sphere_rawhead_wd1"].get("complete"):
        lambda1_sensitive = c1_p7b["consistent"] != c1["sphere_rawhead_wd1"]["consistent"]
    rates = {}
    for cid in V.ROW_IDS:
        a, b = Mg["P2"].get(cid, []), Mg["P6"].get(cid, [])
        rates[cid] = {"seeds_1_10": V.extended_rates(a), "seeds_11_40": V.extended_rates(b), "seeds_1_40": V.extended_rates(a + b)}
    checks = consistency_checks(R)
    c2_pass = checks["equivalence_C2"]["all_passed"] if checks["equivalence_C2"] else None
    p7a_identical = checks["P7a_vs_P2"]["all_identical"]

    # C3 (P5 + P3), C4 (P4 vs P5), C5 (P5)
    cells = {"sphere_rawhead_wd1": Mg["P5"].get("sphere_rawhead_wd1", []), "sphere_bounded_wd0": Mg["P5"].get("sphere_bounded_wd0", []),
             "sphere_bounded_wd1": Mg["P3"].get("sphere_bounded_wd1", []), "sphere_rawhead_wd0": Mg["P3"].get("sphere_rawhead_wd0", [])}
    c3 = V.c3_heads(cells)
    c4 = {cid: V.c4_matched(Mg["P4"].get(cid, []), Mg["P5"].get(cid, []), cfg["common"]["epochs"]) for cid in V.ROW_IDS}
    c5 = {cid: V.c5_concurrent(Mg["P5"].get(cid, [])) for cid in V.ROW_IDS}
    final = V.overall(c1, c2_pass, c4["ln_wd1"], p7a_identical, lambda1_sensitive, rates["sphere_rawhead_wd1"]["seeds_11_40"])
    verdict_doc = {"time_utc": utc_now(), "verdict": final["verdict"], "complete": final["complete"], "reasons": final["reasons"],
                   "routes": final.get("routes"), "C1": c1, "C1_lambda1_on_P7b": c1_p7b, "lambda1_nondeterminism_sensitive": lambda1_sensitive,
                   "C2_equivalence_passed": c2_pass, "C3": c3, "C4": c4, "C5": c5, "P6_rates": rates,
                   "P7a_identical_to_P2": p7a_identical, "criteria_source": "PROTOCOL.md §7 with Amendment A1 (§10)"}
    atomic_write_json(RESULTS_DIR / "verdict_summary.json", verdict_doc, indent=2)
    atomic_write_json(RESULTS_DIR / "consistency_checks.json", checks, indent=2)

    tables = write_tables(cfg, Mg, c1, c3, c4, c5, rates, checks)
    fig2 = figure2_features(cfg, R)
    if fig2:
        pd.DataFrame(fig2).to_csv(RESULTS_DIR / "figure2_features.csv", index=False)
    figs = make_figures(R, Mg, c5, rates, paper, cells)
    runtime = {label: round(sum(m["runtime_s"] or 0 for m in rows) / 60, 1) for label, rows in M.items()}
    write_results_json(cfg, c1, c3, c4, c5, rates, final, runtime, R)
    write_report(cfg, c1, c1_p7b, c3, c4, c5, rates, final, checks, runtime, tables, figs, R, fig2)
    export_explainer(cfg, R, Mg, c1, c3, c4, c5, rates, checks, final, paper)
    log(f"verdict: {final['verdict']} (complete={final['complete']}); figures: {len(figs)}")
    return 0


def group_metrics(rows: list[dict]) -> dict[str, list[dict]]:
    g: dict[str, list[dict]] = defaultdict(list)
    for m in rows:
        g[m["condition"]].append(m)
    return {k: sorted(v, key=lambda m: m["seed"]) for k, v in g.items()}


def write_tables(cfg, Mg, c1, c3, c4, c5, rates, checks) -> dict[str, str]:
    paper = {t["condition"]: t for t in cfg["targets"]["table3"]}
    t3 = []
    for cid in V.ROW_IDS:
        r = c1[cid]
        p6 = rates[cid]["seeds_11_40"]
        t3.append({"row": paper[cid]["paper_label"], "condition": cid,
                   "paper_mean_peak": fmt_pct(paper[cid]["mean_peak_pct"]), "ours_mean_peak": fmt_pct(r.get("mean_peak_pct")),
                   "ours_ci95": "–" if not r.get("bootstrap_ci_pct") else f"[{r['bootstrap_ci_pct'][0]:.2f}, {r['bootstrap_ci_pct'][1]:.2f}]",
                   "paper_max_peak": fmt_pct(paper[cid]["max_peak_pct"]), "ours_max_peak": fmt_pct(r.get("max_peak_pct")),
                   "paper_success": f"{paper[cid]['success']}/10", "ours_success": f"{r['success']}/{r['n']}",
                   "fisher_p": "–" if r.get("fisher_p") is None else f"{r['fisher_p']:.3f}",
                   "consistent_C1": r.get("consistent"), "exact_match": r.get("exact"),
                   "extended_seeds_11_40": f"{p6['success']}/{p6['n']}" if p6.get("n") else "not run"})
    pd.DataFrame(t3).to_csv(RESULTS_DIR / "table3_comparison.csv", index=False)
    md3 = md_table(t3, [("row", "Table 3 row"), ("paper_mean_peak", "Paper mean peak"), ("ours_mean_peak", "Ours mean peak"),
                        ("ours_ci95", "Ours 95% CI"), ("paper_success", "Paper 100%"), ("ours_success", "Ours 100%"),
                        ("fisher_p", "Fisher p"), ("consistent_C1", "C1 consistent"), ("exact_match", "Exact"),
                        ("extended_seeds_11_40", "Seeds 11–40")])
    atomic_write_text(RESULTS_DIR / "table3_comparison.md", md3)
    per_seed = []
    p5 = {(m["condition"], m["seed"]): m for rows in Mg["P5"].values() for m in rows}
    for cid in list(V.ROW_IDS) + ["nonorm_wd1"]:
        for m in Mg["P2"].get(cid, []):
            o = p5.get((cid, m["seed"]), {})
            per_seed.append({"condition": cid, "seed": m["seed"], "p2_grid_peak_pct": 100 * m["grid_peak_test_acc"],
                             "p2_success": m["success_100"], "p2_final_pct": 100 * m["final_test_acc"],
                             "p2_acc_5000_pct": 100 * (m["test_acc_at_5000"] or 0), "p2_acc_10000_pct": 100 * (m["test_acc_at_10000"] or 0),
                             "p2_acc_15000_pct": 100 * (m["test_acc_at_15000"] or 0),
                             "p5_grid_peak_pct": 100 * o["grid_peak_test_acc"] if o else None,
                             "p5_dense_peak_pct": 100 * o["dense_peak_test_acc"] if o else None,
                             "p5_test_99": o.get("test_99"), "p5_train_99": o.get("train_99"), "p5_onset": o.get("test_rise_onset")})
    pd.DataFrame(per_seed).to_csv(RESULTS_DIR / "table3_per_seed.csv", index=False)
    pd.DataFrame([{"cell": k, **v} for k, v in c3["table"].items()]).to_csv(RESULTS_DIR / "heads_factorial.csv", index=False)
    mc = [{"condition": cid, **p} for cid in V.ROW_IDS for p in c4[cid]["pairs"]]
    pd.DataFrame(mc).to_csv(RESULTS_DIR / "matched_control.csv", index=False)
    ts = [{"condition": cid, **p} for cid in V.ROW_IDS for p in c5[cid]["per_seed"]]
    pd.DataFrame(ts).to_csv(RESULTS_DIR / "timing_summary.csv", index=False)
    inst = [{k: m[k] for k in ("profile_label", "condition", "attention", "seed", "test_99", "final_test_acc",
                               "drops_ge_1pt_after_test99", "max_drawdown_after_test99", "frac_at_100_after_test99")}
            for label in ("P5", "P3", "P4") for rows in Mg[label].values() for m in rows]
    pd.DataFrame(inst).to_csv(RESULTS_DIR / "instability.csv", index=False)
    ext = [{"condition": cid, "set": s, **{k: v for k, v in rates[cid][s].items()}} for cid in V.ROW_IDS for s in rates[cid]]
    pd.DataFrame(ext).to_csv(RESULTS_DIR / "extended_seeds.csv", index=False)
    pd.DataFrame(checks["P8_cpu_vs_P2_gpu"]["details"]).to_csv(RESULTS_DIR / "cpu_path.csv", index=False)
    lx = [{k: m[k] for k in ("seed", "last_logged_epoch", "stop_reason", "train_99", "test_99", "test_100", "test_rise_onset",
                             "dense_peak_test_acc", "final_test_acc")} for rows in Mg["ext100k"].values() for m in rows]
    pd.DataFrame(lx).to_csv(RESULTS_DIR / "ln_learned_100k.csv", index=False)
    return {"table3_md": md3}


def paper_figure_pngs() -> dict[str, Path | None]:
    base = RESULTS_DIR / "figures" / "paper"
    names = {"ln_wd1": "LayerNorm_Baseline_seed_2.png", "sphere_rawhead_wd1": "Spherical_Model_WD1.0_seed_2.png",
             "sphere_bounded_wd0": "Fully_Bounded_Sphere_WD0.0_seed_2.png"}
    return {cid: (base / n if (base / n).exists() else None) for cid, n in names.items()}


def make_figures(R, Mg, c5, rates, paper, cells_m) -> list[str]:
    figs = []
    gp2 = {cid: Mg["P2"].get(cid, []) for cid in V.ROW_IDS}
    gp6 = {cid: Mg["P6"].get(cid, []) for cid in V.ROW_IDS}
    if any(gp2.values()):
        figs.append(plots.table3_peaks(gp2, gp6, paper, FIG / "table3_peaks.png"))
    p2s2 = {r["spec"]["condition"]: r for r in R["P2"] if r["spec"]["seed"] == 2}
    p5s2 = {r["spec"]["condition"]: r for r in R["P5"] if r["spec"]["seed"] == 2}
    if p2s2:
        figs.append(plots.figure2_comparison(p2s2, p5s2, paper_figure_pngs(), FIG / "figure2_comparison.png"))
    g5, g4, g3 = group(R["P5"]), group(R["P4"]), group(R["P3"])
    if g5:
        figs.append(plots.curves_grid({c: g5[c] for c in V.ROW_IDS if c in g5},
                                      "Uniform attention (P5): train (blue) and test (red) accuracy, all seeds, 5-epoch aligned grid",
                                      FIG / "uniform_curves_all_seeds.png"))
        figs.append(plots.curves_grid({c: g5[c] for c in V.ROW_IDS if c in g5}, "Uniform attention (P5), first 5,000 epochs",
                                      FIG / "uniform_curves_first5k.png", xmax=5000))
        figs.append(plots.onset_vs_train99(c5, FIG / "onset_vs_train99.png"))
    if g4 and g5:
        figs.append(plots.uniform_vs_learned(g5, g4, FIG / "uniform_vs_learned.png"))
    cells = {"sphere_rawhead_wd1": g5.get("sphere_rawhead_wd1", []), "sphere_bounded_wd0": g5.get("sphere_bounded_wd0", []),
             "sphere_bounded_wd1": g3.get("sphere_bounded_wd1", []), "sphere_rawhead_wd0": g3.get("sphere_rawhead_wd0", [])}
    if g3 and g5:
        figs.append(plots.heads_factorial(cells, FIG / "heads_factorial.png"))
    if any(rates[c]["seeds_1_10"].get("n") for c in V.ROW_IDS):
        figs.append(plots.extended_success(rates, paper, FIG / "extended_success.png"))
    if R["ext100k"]:
        figs.append(plots.ln_learned_long(R["ext100k"], FIG / "ln_learned_100k.png"))
    return figs


def hardware_line(R) -> str:
    recs = [r for recs in R.values() for r in recs if r["spec"]["device"] == "cuda"]
    if not recs:
        return "not run yet"
    e = recs[0]["env"]
    return f"1x {e.get('gpu_name')} (sm_{str(e.get('gpu_capability')).replace('.', '')}) via Docker Desktop/WSL2; torch {e['torch']} CUDA {e['torch_cuda']}"


def write_results_json(cfg, c1, c3, c4, c5, rates, final, runtime, R) -> None:
    paper = {t["condition"]: t for t in cfg["targets"]["table3"]}
    reported = {cid: {"label": paper[cid]["paper_label"], "mean_peak_pct": paper[cid]["mean_peak_pct"],
                      "max_peak_pct": paper[cid]["max_peak_pct"], "success_100": f"{paper[cid]['success']}/10"} for cid in V.ROW_IDS}
    measured = {cid: {"mean_peak_pct": c1[cid].get("mean_peak_pct"), "max_peak_pct": c1[cid].get("max_peak_pct"),
                      "success_100": f"{c1[cid]['success']}/{c1[cid]['n']}", "bootstrap_ci95_pct": c1[cid].get("bootstrap_ci_pct"),
                      "fisher_p_vs_paper": c1[cid].get("fisher_p"), "consistent_C1": c1[cid].get("consistent"),
                      "exact_match": c1[cid].get("exact"), "per_seed_peak_pct": c1[cid].get("peaks_pct"),
                      "extended_seeds_11_40": rates[cid]["seeds_11_40"]} for cid in V.ROW_IDS}
    doc = {
        "schema": "neurips26-repro/results-v1",
        "claim_id": "2603.05228/table-3",
        "paper": {"arxiv": "2603.05228v3", "title": cfg["paper"]["title"], "claim_card": cfg["claim_card"]["url"]},
        "verdict": final["verdict"], "verdict_reasons": final["reasons"], "complete": final["complete"],
        "reported": reported, "measured": measured,
        "metric": "per-seed peak held-out test accuracy over the authors' 21-checkpoint grid (epoch % 1000 == 0 or 19999), 20,000 epochs; success = exactly 8939/8939 at some checkpoint",
        "tolerance": "pre-registered criteria C1-C5 (PROTOCOL.md §7 and Amendment A1 §10)",
        "criteria": {"C3_head_attribution": c3.get("attribution"),
                     "C4_uniform_earlier_than_learned": {cid: f"{c4[cid]['uniform_earlier']}/{c4[cid]['n_pairs']}" for cid in V.ROW_IDS},
                     "C5_onset_before_train99": {cid: f"{c5[cid]['seeds_supporting']}/{c5[cid]['n']}" for cid in V.ROW_IDS}},
        "entrypoint": "python scripts/run_all.py --profile full",
        "hardware": hardware_line(R),
        "runtime_min": round(sum(runtime.values()), 1),
        "runtime_min_by_profile": runtime,
        "time_utc": utc_now(),
    }
    atomic_write_json(WORKSPACE / "results.json", doc, indent=2)


def figure2_features(cfg, R) -> list[dict]:
    """Qualitative check: the visual reads of the paper's Figure 2 (seed 2) next to the same features of our P2 seed-2 runs."""
    paper = cfg["targets"].get("figure2_seed2_approx", {})
    ours = {r["spec"]["condition"]: r for r in R["P2"] if r["spec"]["seed"] == 2}
    rows = []
    for cid, feats in paper.items():
        rec = ours.get(cid)
        if not isinstance(feats, dict) or rec is None:
            continue
        h = rec["history"]
        ep = [int(e) for e in h["epoch"]]
        tr = [c / rec["n_train"] for c in h["train_correct_pre"]]
        te = [c / rec["n_test"] for c in h["test_correct"]]
        full = [e for e, c in zip(ep, h["test_correct"]) if c == rec["n_test"]]
        first = lambda xs, t: next((e for e, x in zip(ep, xs) if x >= t), None)  # noqa: E731
        at = lambda xs, e: round(xs[ep.index(e)], 4) if e in ep else None  # noqa: E731
        for name, pv in feats.items():
            if name.startswith(("train_at_", "test_at_")):
                ov = at(tr if name.startswith("train") else te, int(name.rsplit("_", 1)[1]))
            elif name == "train_ge_0.99_epoch":
                ov = first(tr, 0.99)
            elif name in ("test_ge_0.99_epoch", "test_first_ge_0.99_epoch"):
                ov = first(te, 0.99)
            elif name == "test_1.0_epoch":
                ov = full[0] if full else None
            elif name == "test_1.0_epochs":
                ov = full
            elif name == "test_final":
                ov = round(te[-1], 4)
            elif name.startswith("oscillates_after_"):
                e0 = int(name.rsplit("_", 1)[1])
                tail = [x for e, x in zip(ep, te) if e >= e0]
                ov = any(b <= a - 0.01 for a, b in zip(tail, tail[1:]))
            else:
                continue
            rows.append({"condition": cid, "feature": name, "paper_visual_read": json.dumps(pv), "ours_p2_seed2": json.dumps(ov)})
    return rows


def write_report(cfg, c1, c1_p7b, c3, c4, c5, rates, final, checks, runtime, tables, figs, R, fig2=None) -> None:
    L = [f"# Results summary — arXiv:2603.05228 Table 3 / Figure 2\n",
         f"_Generated {utc_now()} by `scripts/analyze.py` from {sum(len(v) for v in R.values())} complete run records._\n",
         f"## Verdict: `{final['verdict']}`{'' if final['complete'] else ' (incomplete: not all pre-registered runs are done)'}\n"]
    L += [f"- {r}" for r in final["reasons"]] + [""]
    L += ["## Table 3 (P2: authors' code, seeds 1–10, 20,000 epochs, 1,000-epoch grid)\n", tables["table3_md"]]
    L += ["## Criteria\n",
          f"- **C2 equivalence (CPU, 200 steps, 6 conditions):** {'passed' if checks['equivalence_C2'] and checks['equivalence_C2']['all_passed'] else checks['equivalence_C2'] and 'FAILED' or 'not run'}",
          f"- **C3 output-head attribution (λ=1 failures):** {c3.get('attribution')}; table in `heads_factorial.csv`",
          "- **C4 matched control (uniform earlier than learned, Test-99, ≥ 9/10 needed):** " + "; ".join(
              f"{cid}: {c4[cid]['uniform_earlier']}/{c4[cid]['n_pairs']} (learned censored {c4[cid]['learned_censored']}, uniform censored {c4[cid]['uniform_censored']})" for cid in V.ROW_IDS),
          "- **C5 test-rise onset ≤ Train-99 (≥ 9/10 needed):** " + "; ".join(f"{cid}: {c5[cid]['seeds_supporting']}/{c5[cid]['n']}" for cid in V.ROW_IDS),
          f"- **P7(a) determinism repeat identical to P2:** {checks['P7a_vs_P2']['identical']}/{checks['P7a_vs_P2']['pairs']}",
          f"- **P7(b) upstream flags only (λ=1):** {checks['P7b_vs_P2']['identical']}/{checks['P7b_vs_P2']['pairs']} identical to P2, "
          f"{checks['P7b_vs_P2']['success_flips']} success flips; λ=1 C1 consistency on P7(b): {c1_p7b.get('consistent')}",
          f"- **P5 (our code) vs P2 (authors' code) at the 21 shared checkpoints:** {checks['P5_vs_P2_shared_grid']['identical']}/{checks['P5_vs_P2_shared_grid']['pairs']} identical",
          f"- **P8 CPU vs GPU (λ=1):** {checks['P8_cpu_vs_P2_gpu']['identical']}/{checks['P8_cpu_vs_P2_gpu']['pairs']} histories identical; success agrees in {checks['P8_cpu_vs_P2_gpu']['success_agreement']}",
          f"- **ext100k first 20k epochs identical to P4:** {checks['ext100k_vs_P4_first_20k']['identical']}/{checks['ext100k_vs_P4_first_20k']['pairs']}", ""]
    L += ["## Success rates incl. extended seeds\n", md_table(
        [{"row": cid, **{s: (f"{v['success']}/{v['n']} [{v['clopper_pearson_95'][0]:.2f}, {v['clopper_pearson_95'][1]:.2f}]" if v.get("n") else "–")
                         for s, v in rates[cid].items()}} for cid in V.ROW_IDS],
        [("row", "Row"), ("seeds_1_10", "Seeds 1–10"), ("seeds_11_40", "Seeds 11–40"), ("seeds_1_40", "Seeds 1–40")])]
    if fig2:
        L += ["## Figure 2 (seed 2): key features, paper (visual read of the PNG, ±0.03) vs. our P2 run\n",
              "_Qualitative only: per-seed trajectories are not expected to match across hardware (PROTOCOL.md §2, §8)._\n",
              md_table(fig2, [("condition", "Condition"), ("feature", "Feature"), ("paper_visual_read", "Paper (visual read)"),
                              ("ours_p2_seed2", "Ours (P2, seed 2)")])]
    L += ["## Training time (sum of per-run training loops, minutes)\n", md_table([{"profile": k, "minutes": v} for k, v in runtime.items()],
                                                                                    [("profile", "Profile"), ("minutes", "Minutes")])]
    L += ["## Figures\n"] + [f"![{f}](figures/{f})" for f in figs] + [""]
    atomic_write_text(RESULTS_DIR / "summary_report.md", "\n".join(L) + "\n")


def _down(rec: dict, every: int, keep: list[int | None]) -> dict:
    h = rec["history"]
    ep = h["epoch"]
    marks = {e for e in keep if e is not None}
    idx = [i for i, e in enumerate(ep) if e % every == 0 or e in marks or e == ep[-1] or e % 1000 == 0]
    tk = "train_correct" if "train_correct" in h else "train_correct_pre"
    return {"epoch": [ep[i] for i in idx], "train": [round(h[tk][i] / rec["n_train"], 4) for i in idx],
            "test": [round(h["test_correct"][i] / rec["n_test"], 4) for i in idx]}


def export_explainer(cfg, R, Mg, c1, c3, c4, c5, rates, checks, final, paper) -> None:
    out = WORKSPACE / "explainer" / "data"
    out.mkdir(parents=True, exist_ok=True)
    curves = []
    m_by = {(m["profile_label"], m["condition"], m["attention"], m["seed"]): m for rows in Mg.values() for ms in rows.values() for m in ms}
    for label in ("P5", "P3", "P4"):
        for r in R[label]:
            s = r["spec"]
            m = m_by.get((label, s["condition"], s["attention"], s["seed"]))
            if not m:
                continue
            curves.append({"condition": s["condition"], "attention": s["attention"], "seed": s["seed"], "profile": label,
                           "markers": {"train_99": m["train_99"], "onset": m["test_rise_onset"], "test_99": m["test_99"]},
                           "grid_peak": m["grid_peak_test_acc"], "dense_peak": m["dense_peak_test_acc"], "final": m["final_test_acc"],
                           "drops_ge_1pt": m["drops_ge_1pt_after_test99"], "max_drawdown": m["max_drawdown_after_test99"],
                           **_down(r, 50, [m["train_99"], m["test_rise_onset"], m["test_99"]])})
    atomic_write_json(out / "curves.json", {"generated_utc": utc_now(), "grid_note": "every 50 epochs + every 1,000 + marker epochs, from the 5-epoch grid",
                                            "curves": curves}, indent=None)
    ext_curves = []
    for r in sorted(R["ext100k"], key=lambda x: x["spec"]["seed"]):
        s = r["spec"]
        m = m_by.get(("ext100k", s["condition"], s["attention"], s["seed"]))
        if not m:
            continue
        ext_curves.append({"seed": s["seed"], "train_99": m["train_99"], "test_99": m["test_99"], "test_100": m["test_100"],
                           "onset": m["test_rise_onset"], "dense_peak": m["dense_peak_test_acc"], "final": m["final_test_acc"],
                           "last_epoch": m["last_logged_epoch"],
                           **_down(r, 250, [m["train_99"], m["test_rise_onset"], m["test_99"], m["test_100"]])})
    if ext_curves:
        atomic_write_json(out / "ext100k.json", {"generated_utc": utc_now(), "curves": ext_curves}, indent=None)
    p8_rows = checks.get("P8_cpu_vs_P2_gpu", {}).get("details") or []
    p8_sum = ({"n": len(p8_rows), "success_cpu": sum(bool(x["success_cpu"]) for x in p8_rows),
               "mean_peak_cpu_pct": mean(x["peak_cpu_pct"] for x in p8_rows),
               "success_agreement": checks["P8_cpu_vs_P2_gpu"]["success_agreement"]} if p8_rows else None)
    inst_sum = {}
    for label, cid in (("P5", "ln_wd1"), ("P5", "sphere_rawhead_wd1"), ("P5", "sphere_bounded_wd0"),
                       ("P3", "sphere_bounded_wd1"), ("P3", "sphere_rawhead_wd0")):
        rows = [m for m in Mg[label].get(cid, []) if m.get("max_drawdown_after_test99") is not None]
        if rows:
            inst_sum[cid] = {
                "n_reached_test99": len(rows),
                "min_drops": min(m["drops_ge_1pt_after_test99"] for m in rows),
                "max_drops": max(m["drops_ge_1pt_after_test99"] for m in rows),
                "min_drawdown_pct": 100 * min(m["max_drawdown_after_test99"] for m in rows),
                "max_drawdown_pct": 100 * max(m["max_drawdown_after_test99"] for m in rows),
            }
    summary = {"generated_utc": utc_now(), "verdict": final["verdict"], "complete": final["complete"], "reasons": final["reasons"],
               "total_runs": sum(len(v) for v in R.values()),
               "rows": [{"condition": cid, "label": paper[cid]["paper_label"], "paper_mean_peak_pct": paper[cid]["mean_peak_pct"],
                         "paper_success": paper[cid]["success"], "ours_mean_peak_pct": c1[cid].get("mean_peak_pct"),
                         "ours_success": c1[cid]["success"], "ours_n": c1[cid]["n"]} for cid in V.ROW_IDS],
               "p6": rates, "p8_cpu": p8_sum, "instability": inst_sum,
               "ext100k_summary": [{k: c[k] for k in ("seed", "train_99", "test_99", "test_100", "dense_peak", "final", "last_epoch")}
                                   for c in ext_curves],
               "c3": {k: c3.get(k) for k in ("attribution", "table")},
               "c4": {cid: {k: c4[cid][k] for k in ("uniform_earlier", "n_pairs", "learned_censored", "uniform_censored")} for cid in V.ROW_IDS},
               "c5": {cid: {k: c5[cid][k] for k in ("seeds_supporting", "n")} for cid in V.ROW_IDS}}
    atomic_write_json(out / "summary.json", summary, indent=1)
    att = attention_examples(R)
    if att:
        atomic_write_json(out / "attention.json", att, indent=1)


def attention_examples(R) -> dict | None:
    """Mean attention weights from the '=' position to [a, b, =] for learned-attention models (P4, seed 2)."""
    try:
        import torch
        from safetensors.torch import load_file

        from grokking import GrokTransformer, make_dataset
    except Exception:  # noqa: BLE001
        return None
    out = {}
    for r in R["P4"]:
        s = r["spec"]
        if s["seed"] != 2:
            continue
        path = WORKSPACE / r["final_weights"]["path"]
        if not path.exists():
            continue
        m = GrokTransformer(norm=s["norm"], head=s["head"], attention="learned")
        m.load_state_dict(load_file(str(path)))
        _, _, te_x, _ = make_dataset(s["seed"])
        probs = m.attention_probs(te_x)[:, :, 2, :]  # (B, heads, keys)
        out[s["condition"]] = {"mean": probs.mean(0).tolist(), "std": probs.std(0).tolist(),
                               "example_inputs": te_x[:4, :2].tolist(), "example_probs": probs[:4].tolist()}
    return {"note": "attention from the '=' query to keys [a, b, =], learned-attention runs (P4) seed 2, final weights, averaged over the test set",
            "models": out} if out else None


if __name__ == "__main__":
    sys.exit(main())
