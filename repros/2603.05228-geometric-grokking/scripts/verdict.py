"""Pre-registered criteria C1-C5 and the overall verdict rule (PROTOCOL.md §7 with Amendment A1 §10.8).

All functions take plain per-run metric dicts (see metrics.run_metrics) so they can be unit-tested on synthetic data.
"""

from __future__ import annotations

import math
from statistics import mean
from typing import Any

from metrics import bootstrap_mean_ci, clopper_pearson, fisher_two_sided, sign_test_greater

ROW_IDS = ("ln_wd1", "sphere_rawhead_wd1", "sphere_bounded_wd0")
MIN_PEAK_ROWS = ("ln_wd1", "sphere_bounded_wd0")
CONCURRENT_RISE_ROWS = ("ln_wd1", "sphere_bounded_wd0")


def c1_row(runs: list[dict], paper: dict, *, check_min_peak: bool, n_expected: int = 10,
           bootstrap_seed: int = 20261209) -> dict[str, Any]:
    """C1: success count (Fisher), mean peak inside the bootstrap CI, and (LN, lambda=0) every peak >= 99%."""
    runs = sorted(runs, key=lambda r: r["seed"])
    peaks = [100.0 * r["grid_peak_test_acc"] for r in runs]
    k = sum(bool(r["success_100"]) for r in runs)
    out: dict[str, Any] = {"n": len(runs), "seeds": [r["seed"] for r in runs], "peaks_pct": peaks, "success": k,
                           "paper_success": paper["success"], "paper_mean_peak_pct": paper["mean_peak_pct"],
                           "paper_n": paper["n_seeds"]}
    if len(runs) < n_expected:
        out.update(complete=False, consistent=None, exact=None)
        return out
    m = mean(peaks)
    lo, hi = bootstrap_mean_ci(peaks, seed=bootstrap_seed)
    p = fisher_two_sided(k, len(runs), paper["success"], paper["n_seeds"])
    in_ci = (lo - 0.005) <= paper["mean_peak_pct"] <= (hi + 0.005)
    below_99 = sum(1 for x in peaks if x < 99.0) if check_min_peak else None
    out.update(complete=True, mean_peak_pct=m, max_peak_pct=max(peaks), bootstrap_ci_pct=[lo, hi], fisher_p=p,
               a_success_consistent=p >= 0.05, b_mean_in_ci=in_ci, c_seeds_below_99=below_99,
               c_all_seeds_ge_99=(below_99 == 0) if check_min_peak else None)
    out["consistent"] = bool(out["a_success_consistent"] and in_ci and (below_99 == 0 if check_min_peak else True))
    out["exact"] = bool(k == paper["success"] and abs(round(m, 2) - paper["mean_peak_pct"]) < 1e-9)
    return out


def c3_heads(cells: dict[str, list[dict]]) -> dict[str, Any]:
    """C3: attribute the lambda=1 failures to the raw output head or to weight decay (P5 + P3, dense grid)."""
    table = {}
    for cid, runs in cells.items():
        if not runs:
            table[cid] = {"n": 0}
            continue
        table[cid] = {
            "n": len(runs), "success": sum(bool(r["success_100"]) for r in runs),
            "mean_grid_peak_pct": 100 * mean(r["grid_peak_test_acc"] for r in runs),
            "mean_final_test_acc_pct": 100 * mean(r["final_test_acc"] for r in runs),
            "seeds_reaching_test99": sum(r["test_99"] is not None for r in runs),
            "max_drawdown_after_test99_pct": max((100 * r["max_drawdown_after_test99"] for r in runs
                                                  if r["max_drawdown_after_test99"] is not None), default=None),
        }
    bw1 = cells.get("sphere_bounded_wd1") or []
    rw1 = cells.get("sphere_rawhead_wd1") or []
    if len(bw1) < 10 or len(rw1) < 10:
        return {"complete": False, "table": table, "attribution": None}
    stable = all(r["test_99"] is not None and r["final_test_acc"] >= 0.99 and r["max_drawdown_after_test99"] < 0.05
                 for r in bw1)
    bounded_all = all(r["success_100"] for r in bw1)
    raw_fail = sum(not r["success_100"] for r in rw1)
    if raw_fail == 0:
        attribution = "no_failure_to_attribute"
    elif bounded_all and stable:
        attribution = "raw_output_head"
    else:
        attribution = "paper_attribution_stands"
    return {"complete": True, "table": table, "bounded_wd1_all_success": bounded_all, "bounded_wd1_stable": stable,
            "rawhead_wd1_failures": raw_fail, "attribution": attribution}


def _t(x: int | None) -> float:
    return math.inf if x is None else float(x)


def c4_matched(learned: list[dict], uniform: list[dict], horizon: int) -> dict[str, Any]:
    """C4: paired by seed, does uniform attention reach Test-99 earlier than learned attention?"""
    by_l = {r["seed"]: r for r in learned}
    by_u = {r["seed"]: r for r in uniform}
    seeds = sorted(set(by_l) & set(by_u))
    pairs = []
    for s in seeds:
        tl, tu = _t(by_l[s]["test_99"]), _t(by_u[s]["test_99"])
        pairs.append({"seed": s, "learned_test99": by_l[s]["test_99"], "uniform_test99": by_u[s]["test_99"],
                      "uniform_earlier": tu < tl, "learned_not_later": tl <= tu, "tie": tl == tu})
    n = len(pairs)
    ue = sum(p["uniform_earlier"] for p in pairs)
    lnl = sum(p["learned_not_later"] for p in pairs)
    ties = sum(p["tie"] for p in pairs)
    out = {"n_pairs": n, "horizon": horizon, "pairs": pairs, "uniform_earlier": ue, "learned_not_later": lnl,
           "ties": ties, "learned_censored": sum(p["learned_test99"] is None for p in pairs),
           "uniform_censored": sum(p["uniform_test99"] is None for p in pairs),
           "sign_test_p_all_pairs": sign_test_greater(ue, n), "sign_test_p_ties_removed": sign_test_greater(ue, n - ties)}
    if n < 10:
        out.update(complete=False, supported=None, contradicted=None)
    else:
        out.update(complete=True, supported=ue >= 9, contradicted=lnl >= 9)
    return out


def c5_concurrent(uniform: list[dict]) -> dict[str, Any]:
    """C5: test-rise onset at or before Train-99 in >= 9/10 seeds (dense, aligned grid)."""
    rows = []
    for r in sorted(uniform, key=lambda r: r["seed"]):
        on, tr = r["test_rise_onset"], r["train_99"]
        rows.append({"seed": r["seed"], "onset": on, "train_99": tr, "test_99": r["test_99"],
                     "onset_minus_train_99": r["onset_minus_train_99"], "test_acc_at_train_99": r["test_acc_at_train_99"],
                     "supports": on is not None and tr is not None and on <= tr})
    k = sum(x["supports"] for x in rows)
    out = {"n": len(rows), "seeds_supporting": k, "per_seed": rows}
    out.update(complete=len(rows) >= 10, supported=(k >= 9) if len(rows) >= 10 else None)
    return out


def extended_rates(runs: list[dict]) -> dict[str, Any]:
    if not runs:
        return {"n": 0}
    k = sum(bool(r["success_100"]) for r in runs)
    lo, hi = clopper_pearson(k, len(runs))
    return {"n": len(runs), "success": k, "rate": k / len(runs), "clopper_pearson_95": [lo, hi],
            "mean_peak_pct": 100 * mean(r["grid_peak_test_acc"] for r in runs)}


def overall(c1: dict[str, dict], c2_pass: bool | None, c4_ln: dict, p7a_identical: bool | None,
            lambda1_sensitive: bool | None, p6_lambda1: dict) -> dict[str, Any]:
    reasons: list[str] = []
    complete = (all(c1[r].get("complete") for r in ROW_IDS) and c4_ln.get("complete") and c2_pass is not None
                and p7a_identical is not None and lambda1_sensitive is not None)
    if not complete:
        return {"verdict": "inconclusive", "complete": False,
                "reasons": ["not all pre-registered runs/checks are complete"]}

    ln, l1, w0 = c1["ln_wd1"], c1["sphere_rawhead_wd1"], c1["sphere_bounded_wd0"]
    verified = bool(ln["consistent"] and w0["consistent"] and l1["consistent"] and c2_pass and c4_ln["supported"]
                    and lambda1_sensitive is False)
    route_i = (ln.get("c_seeds_below_99") or 0) >= 2 or (w0.get("c_seeds_below_99") or 0) >= 2
    route_ii = bool(c4_ln["contradicted"])
    ci = p6_lambda1.get("clopper_pearson_95")
    route_iii = bool(not l1["consistent"] and ci is not None and not (ci[0] <= 0.6 <= ci[1]) and lambda1_sensitive is False)
    artifacts_ruled_out = bool(c2_pass and p7a_identical)

    if verified:
        verdict = "verified"
        reasons.append("LayerNorm, lambda=1 (code-faithful head) and lambda=0 rows are C1-consistent; C2 equivalence passed; "
                       "C4 supported for LayerNorm; lambda=1 row not nondeterminism-sensitive (P7)")
    elif (route_i or route_ii or route_iii) and artifacts_ruled_out:
        verdict = "falsified"
        if route_i:
            reasons.append("(i) LayerNorm or lambda=0 row has >= 2 seeds with peak < 99%")
        if route_ii:
            reasons.append("(ii) C4 contradicted for LayerNorm: learned attention not later than uniform in >= 9/10 seeds")
        if route_iii:
            reasons.append("(iii) lambda=1 row inconsistent on seeds 1-10 and P6 Clopper-Pearson 95% CI excludes 0.6")
    else:
        verdict = "inconclusive"
        for name, row in (("LayerNorm", ln), ("lambda=1", l1), ("lambda=0", w0)):
            if not row["consistent"]:
                reasons.append(f"{name} row not C1-consistent")
        if not c2_pass:
            reasons.append("C2 equivalence tests failed")
        if not c4_ln["supported"]:
            reasons.append("C4 not supported for LayerNorm")
        if lambda1_sensitive:
            reasons.append("lambda=1 row is nondeterminism-sensitive (P7(b) flips its C1 consistency)")
        if (route_i or route_ii or route_iii) and not artifacts_ruled_out:
            reasons.append("a falsification route applies but P7(a)/C2 do not rule out artifacts")
    return {"verdict": verdict, "complete": True, "reasons": reasons, "routes": {"i": route_i, "ii": route_ii, "iii": route_iii},
            "artifacts_ruled_out": artifacts_ruled_out}
