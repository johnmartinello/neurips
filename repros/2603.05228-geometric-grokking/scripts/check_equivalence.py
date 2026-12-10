"""C2 equivalence check: our implementation vs the authors' notebook, on CPU, for every condition we train.

For each condition and seed it compares: the train/test split, the initial weights, the per-step training loss
for N full-batch AdamW steps (criterion: max relative difference <= 1e-6), and the final weights. The notebook's
own train_model() is used unchanged; its loss values are recorded by swapping in a CrossEntropyLoss subclass
that only appends each value to a list.

    python scripts/check_equivalence.py --steps 200 --seed 1 --out results/equivalence_report.json
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import WORKSPACE, atomic_write_json, env_info, log, set_determinism, utc_now  # noqa: E402

# condition id -> (norm, head, weight_decay) for ours; the notebook model_type comes from upstream_harness.
CONDITIONS = {
    "ln_wd1": ("layernorm", "raw", 1.0),
    "sphere_rawhead_wd1": ("sphere", "raw", 1.0),
    "sphere_bounded_wd0": ("sphere", "bounded", 0.0),
    "sphere_bounded_wd1": ("sphere", "bounded", 1.0),
    "sphere_rawhead_wd0": ("sphere", "raw", 0.0),
    "nonorm_wd1": ("none", "raw", 1.0),
}
MAX_REL_LOSS_DIFF = 1e-6


def _recording_nn(sink: list):
    import torch

    class RecordingCrossEntropy(torch.nn.CrossEntropyLoss):
        def forward(self, input, target):  # noqa: A002 - mirrors the torch signature
            out = super().forward(input, target)
            sink.append(out.detach().clone())
            return out

    class NNProxy:
        def __getattr__(self, name):
            return getattr(torch.nn, name)

        CrossEntropyLoss = RecordingCrossEntropy

    return NNProxy()


def compare_condition(condition: str, seed: int, steps: int) -> dict[str, Any]:
    import torch

    from grokking import GrokTransformer, make_dataset, set_seed, train
    from upstream_harness import UPSTREAM_MODEL_TYPES, load_upstream_namespace

    norm, head, wd = CONDITIONS[condition]
    model_type = UPSTREAM_MODEL_TYPES[condition]
    cpu = torch.device("cpu")

    # Notebook path (its own functions, its own train_model).
    ns = load_upstream_namespace()
    ns["DEVICE"] = cpu
    sink: list = []
    ns["nn"] = _recording_nn(sink)
    ns["set_seed"](seed)
    up_data = ns["make_dataset"](ns["P"], ns["FRAC_TRAIN"], seed=seed)
    up_model = ns["AblatedUnifiedTransformer"](ns["P"], ns["D_MODEL"], ns["NUM_HEADS"], ns["MLP_DIM"], model_type=model_type).to(cpu)
    up_init = {k: v.detach().clone() for k, v in up_model.state_dict().items()}
    t0 = time.perf_counter()
    _, up_hist = ns["train_model"](up_model, *up_data, steps, weight_decay=wd)
    up_time = time.perf_counter() - t0
    up_losses = torch.stack(sink).double()

    # Our implementation.
    set_seed(seed)
    our_data = make_dataset(seed)
    our_model = GrokTransformer(norm=norm, head=head, attention="uniform").to(cpu)
    our_init = {k: v.detach().clone() for k, v in our_model.state_dict().items()}
    t0 = time.perf_counter()
    res = train(our_model, our_data, epochs=steps, lr=ns["LR"], weight_decay=wd, betas=(0.9, 0.98),
                eval_epochs=[0, steps - 1], device=cpu, record_step_loss=True, progress_every=0)
    our_time = time.perf_counter() - t0
    our_losses = torch.tensor(res["step_loss"], dtype=torch.float64)

    data_equal = all(torch.equal(a, b) for a, b in zip(up_data, our_data))
    keys_equal = list(up_init) == list(our_init)
    init_equal = keys_equal and all(torch.equal(up_init[k], our_init[k]) for k in up_init)
    rel = ((up_losses - our_losses).abs() / up_losses.abs().clamp_min(1e-30)).max().item() if len(up_losses) == len(our_losses) else float("inf")
    up_final = up_model.state_dict()
    our_final = our_model.state_dict()
    final_max_abs = max((up_final[k] - our_final[k]).abs().max().item() for k in up_final) if keys_equal else float("inf")
    n_te = len(up_data[3])
    up_test = [round(a * n_te) for a in up_hist["test_acc"]]
    our_test = res["history"]["test_correct"]
    passed = bool(data_equal and init_equal and rel <= MAX_REL_LOSS_DIFF)
    return {"condition": condition, "upstream_model_type": model_type, "norm": norm, "head": head, "weight_decay": wd,
            "seed": seed, "steps": steps, "data_identical": data_equal, "param_names_identical": keys_equal,
            "init_identical": init_equal, "loss_steps_compared": int(min(len(up_losses), len(our_losses))),
            "max_rel_loss_diff": rel, "final_weights_max_abs_diff": final_max_abs,
            "final_weights_bitwise_identical": final_max_abs == 0.0,
            "test_correct_upstream_epochs": up_hist["epoch"], "test_correct_upstream": up_test,
            "test_correct_ours": our_test, "upstream_seconds": round(up_time, 1), "ours_seconds": round(our_time, 1),
            "passed": passed}


def run_equivalence(conditions: list[str], seed: int, steps: int) -> dict[str, Any]:
    set_determinism("full")
    results = []
    for c in conditions:
        r = compare_condition(c, seed, steps)
        log(f"equivalence {c}: passed={r['passed']} init_identical={r['init_identical']} "
            f"max_rel_loss_diff={r['max_rel_loss_diff']:.3g} final_weights_bitwise={r['final_weights_bitwise_identical']}")
        results.append(r)
    return {"time_utc": utc_now(), "criterion": f"data and initial weights identical; per-step training loss max relative "
            f"difference <= {MAX_REL_LOSS_DIFF} over {steps} steps (CPU)", "seed": seed, "steps": steps,
            "env": env_info("cpu"), "conditions": results, "all_passed": all(r["passed"] for r in results)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--conditions", nargs="*", default=list(CONDITIONS))
    ap.add_argument("--out", default="results/equivalence_report.json")
    args = ap.parse_args()
    report = run_equivalence(args.conditions, args.seed, args.steps)
    atomic_write_json(WORKSPACE / args.out, report, indent=2)
    log(f"equivalence all_passed={report['all_passed']} -> {args.out}")
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
