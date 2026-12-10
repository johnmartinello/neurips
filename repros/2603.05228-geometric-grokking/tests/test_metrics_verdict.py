"""Metric definitions and the pre-registered decision rules on synthetic data with known answers."""

import math

import pytest

from metrics import (bootstrap_mean_ci, clopper_pearson, first_at_or_above, fisher_two_sided, instability, run_metrics,
                     sign_test_greater)
from metrics import test_rise_onset as rise_onset  # aliased so pytest does not collect it as a test
from verdict import c1_row, c3_heads, c4_matched, c5_concurrent, extended_rates, overall

N_TE, N_TR = 8939, 3830


def test_threshold_and_onset_definitions():
    epochs = list(range(0, 1000, 5))
    acc = [0.01] * 40 + [0.10 + 0.002 * i for i in range(160)]  # rises from epoch 200 by 0.002 per 5 epochs
    assert first_at_or_above(epochs, acc, 0.10) == 200
    assert first_at_or_above(epochs, acc, 0.99) is None
    # 100 epochs after 200 the curve has gained 0.04 < 0.05, so the authors' onset rule fires later.
    assert rise_onset(epochs, acc) is None
    steep = [0.01] * 40 + [min(1.0, 0.10 + 0.01 * i) for i in range(160)]
    assert rise_onset(epochs, steep) == 200


def test_instability_counts_drops_and_drawdown():
    e = [0, 5, 10, 15, 20, 25]
    a = [0.5, 0.995, 1.0, 0.97, 1.0, 0.985]
    c = [round(x * N_TE) for x in a]
    r = instability(e, a, c, N_TE, t99=5)
    assert r["drops_ge_1pt_after_test99"] == 2
    assert math.isclose(r["max_drawdown_after_test99"], 0.03, abs_tol=1e-12)
    assert math.isclose(r["frac_at_100_after_test99"], 2 / 5)


def _record(test_correct, epochs, grid="dense", train_correct=None, seed=1, condition="ln_wd1", attention="uniform", total=20000):
    train_correct = train_correct or [N_TR] * len(epochs)
    return {"profile": "timing", "run_id": f"r{seed}", "impl": "ours", "n_train": N_TR, "n_test": N_TE,
            "spec": {"condition": condition, "norm": "layernorm", "head": "raw", "weight_decay": 1.0, "attention": attention,
                     "seed": seed, "epochs": total, "grid": grid, "device": "cuda", "determinism": "full"},
            "history": {"epoch": epochs, "test_correct": test_correct, "train_correct": train_correct,
                        "train_correct_pre": train_correct}}


def test_run_metrics_uses_the_faithful_grid_for_the_table3_peak():
    epochs = [0, 500, 1000, 19999]
    m = run_metrics(_record([0, N_TE, N_TE - 1, N_TE - 2], epochs))
    assert m["dense_peak_test_acc"] == 1.0
    assert m["grid_peak_test_correct"] == N_TE - 1 and not m["success_100"]
    assert m["test_99"] == 500 and m["final_test_correct"] == N_TE - 2


def test_statistics_reference_values():
    assert math.isclose(fisher_two_sided(6, 10, 10, 10), 0.08669, abs_tol=1e-4)
    assert fisher_two_sided(10, 10, 10, 10) == 1.0
    assert math.isclose(sign_test_greater(9, 10), 11 / 1024, rel_tol=1e-9)
    lo, hi = clopper_pearson(30, 30)
    assert hi == 1.0 and math.isclose(lo, 0.8843, abs_tol=1e-3)
    assert bootstrap_mean_ci([100.0] * 10) == (100.0, 100.0)


def _metric_rows(peaks, seeds=None):
    seeds = seeds or list(range(1, len(peaks) + 1))
    return [{"seed": s, "grid_peak_test_acc": p, "success_100": p == 1.0} for s, p in zip(seeds, peaks)]


PAPER = {"ln_wd1": {"success": 10, "mean_peak_pct": 100.0, "n_seeds": 10},
         "sphere_rawhead_wd1": {"success": 6, "mean_peak_pct": 97.65, "n_seeds": 10},
         "sphere_bounded_wd0": {"success": 10, "mean_peak_pct": 100.0, "n_seeds": 10}}


def test_c1_perfect_rows_and_lambda1_row():
    ln = c1_row(_metric_rows([1.0] * 10), PAPER["ln_wd1"], check_min_peak=True)
    assert ln["consistent"] and ln["exact"] and ln["c_seeds_below_99"] == 0
    # lambda=1 row that never fails: Fisher p=0.087 passes, but 97.65 lies outside the degenerate CI [100, 100].
    l1 = c1_row(_metric_rows([1.0] * 10), PAPER["sphere_rawhead_wd1"], check_min_peak=False)
    assert l1["a_success_consistent"] and not l1["b_mean_in_ci"] and not l1["consistent"]
    # A row resembling the paper (6/10, mean ~97.65%).
    l1b = c1_row(_metric_rows([1.0] * 6 + [0.96, 0.95, 0.93, 0.925]), PAPER["sphere_rawhead_wd1"], check_min_peak=False)
    assert l1b["consistent"] and l1b["exact"]


def test_c1_flags_seeds_below_99_and_incomplete_rows():
    r = c1_row(_metric_rows([1.0] * 8 + [0.5, 0.98]), PAPER["ln_wd1"], check_min_peak=True)
    assert r["c_seeds_below_99"] == 2 and not r["consistent"]
    assert c1_row(_metric_rows([1.0] * 9), PAPER["ln_wd1"], check_min_peak=True)["complete"] is False


def _timing_rows(t99s, onsets=None, tr99s=None):
    onsets = onsets or [None] * len(t99s)
    tr99s = tr99s or [None] * len(t99s)
    return [{"seed": i + 1, "test_99": t, "test_rise_onset": o, "train_99": tr,
             "onset_minus_train_99": (o - tr) if (o is not None and tr is not None) else None, "test_acc_at_train_99": None}
            for i, (t, o, tr) in enumerate(zip(t99s, onsets, tr99s))]


def test_c4_censoring_and_ties():
    learned = _timing_rows([None] * 10)
    uniform = _timing_rows([8000] * 9 + [None])
    r = c4_matched(learned, uniform, 20000)
    assert r["uniform_earlier"] == 9 and r["ties"] == 1 and r["supported"] and not r["contradicted"]
    both_censored = c4_matched(_timing_rows([None] * 10), _timing_rows([None] * 10), 20000)
    assert both_censored["learned_not_later"] == 10 and both_censored["contradicted"] and not both_censored["supported"]


def test_c5_counts_onset_before_train99():
    rows = _timing_rows([3000] * 10, onsets=[200] * 9 + [2500], tr99s=[400] * 10)
    r = c5_concurrent(rows)
    assert r["seeds_supporting"] == 9 and r["supported"]


def test_c3_attribution():
    def runs(success, stable=True):
        return [{"seed": i + 1, "success_100": s, "grid_peak_test_acc": 1.0 if s else 0.95, "final_test_acc": 1.0 if stable else 0.9,
                 "test_99": 500, "max_drawdown_after_test99": 0.0 if stable else 0.1} for i, s in enumerate(success)]
    r = c3_heads({"sphere_bounded_wd1": runs([True] * 10), "sphere_rawhead_wd1": runs([True] * 6 + [False] * 4),
                  "sphere_bounded_wd0": runs([True] * 10), "sphere_rawhead_wd0": runs([True] * 10)})
    assert r["attribution"] == "raw_output_head"
    r2 = c3_heads({"sphere_bounded_wd1": runs([True] * 7 + [False] * 3, stable=False), "sphere_rawhead_wd1": runs([True] * 6 + [False] * 4)})
    assert r2["attribution"] == "paper_attribution_stands"


@pytest.mark.parametrize("scenario,expected", [
    ("all_good", "verified"), ("ln_fails", "falsified"), ("lambda1_never_fails_p6_all", "falsified"),
    ("nondeterministic_lambda1", "inconclusive"), ("p7a_mismatch_with_route", "inconclusive"),
])
def test_overall_rule(scenario, expected):
    good = {r: {"complete": True, "consistent": True, "c_seeds_below_99": 0} for r in PAPER}
    c4 = {"complete": True, "supported": True, "contradicted": False}
    kwargs = dict(c1=good, c2_pass=True, c4_ln=c4, p7a_identical=True, lambda1_sensitive=False,
                  p6_lambda1=extended_rates(_metric_rows([1.0] * 18 + [0.9] * 12)))
    if scenario == "ln_fails":
        kwargs["c1"] = dict(good, ln_wd1={"complete": True, "consistent": False, "c_seeds_below_99": 3})
    elif scenario == "lambda1_never_fails_p6_all":
        kwargs["c1"] = dict(good, sphere_rawhead_wd1={"complete": True, "consistent": False, "c_seeds_below_99": None})
        kwargs["p6_lambda1"] = extended_rates(_metric_rows([1.0] * 30))
    elif scenario == "nondeterministic_lambda1":
        kwargs["lambda1_sensitive"] = True
    elif scenario == "p7a_mismatch_with_route":
        kwargs["c1"] = dict(good, ln_wd1={"complete": True, "consistent": False, "c_seeds_below_99": 3})
        kwargs["p7a_identical"] = False
    assert overall(**kwargs)["verdict"] == expected


def test_weights_tensors_equal_ignores_safetensors_metadata_key_order(tmp_path, monkeypatch):
    import json
    import struct

    import analyze

    def write_st(path, meta_pairs, payload):
        header_obj = {"__metadata__": dict(meta_pairs), "w": {"dtype": "F32", "shape": [2], "data_offsets": [0, len(payload)]}}
        hdr = json.dumps(header_obj, separators=(",", ":")).encode("utf-8")
        path.write_bytes(struct.pack("<Q", len(hdr)) + hdr + payload)

    monkeypatch.setattr(analyze, "WORKSPACE", tmp_path)
    p1, p2, p3 = tmp_path / "a.safetensors", tmp_path / "b.safetensors", tmp_path / "c.safetensors"
    raw = struct.pack("<2f", 1.25, -3.5)
    raw_diff = struct.pack("<2f", 1.25, -3.25)
    write_st(p1, [("a", "1"), ("b", "2")], raw)
    write_st(p2, [("b", "2"), ("a", "1")], raw)
    write_st(p3, [("a", "1"), ("b", "2")], raw_diff)

    rec1 = {"final_weights": {"path": "a.safetensors", "sha256": "h1"}}
    rec2 = {"final_weights": {"path": "b.safetensors", "sha256": "h2"}}
    rec3 = {"final_weights": {"path": "c.safetensors", "sha256": "h3"}}
    assert analyze.weights_tensors_equal(rec1, rec2) is True
    assert analyze.weights_tensors_equal(rec1, rec3) is False

