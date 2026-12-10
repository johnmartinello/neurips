"""Assemble the open-artifact dataset folder: every training curve, final weights, a per-run table and a dataset card.

    python scripts/export_artifact.py

Output (upload-ready, nothing is uploaded): open_artifact/
  README.md                       dataset card (Hub viewer configs: per_run, curves_dense, curves_faithful)
  data/per_run.csv                one row per run: configuration + all pre-registered metrics
  data/curves_dense.csv           5-epoch aligned train/test curves (our implementation: P3, P4, P5, ext100k)
  data/curves_faithful.csv        1,000-epoch curves from the authors' code (P2, P6, P7, P8)
  runs/<profile>/<run>.json       raw run records (spec, environment, determinism flags, full history)
  weights/<profile>/<run>.safetensors  final weights of every run
  SHA256SUMS                      checksums of every file above
"""

from __future__ import annotations

import csv
import hashlib
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import RAW_DIR, RESULTS_DIR, WORKSPACE, log, read_json, utc_now  # noqa: E402

OUT = WORKSPACE / "open_artifact"
PROFILES = ["faithful", "timing", "heads", "matched", "repeat/det", "repeat/upstream_flags", "extended", "ext100k", "cpu_path"]
LABEL = {"faithful": "P2", "timing": "P5", "heads": "P3", "matched": "P4", "repeat/det": "P7a",
         "repeat/upstream_flags": "P7b", "extended": "P6", "ext100k": "ext100k", "cpu_path": "P8"}


def main() -> int:
    for sub in ("data", "runs", "weights"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    dense_f = open(OUT / "data" / "curves_dense.csv", "w", newline="", encoding="utf-8")
    faith_f = open(OUT / "data" / "curves_faithful.csv", "w", newline="", encoding="utf-8")
    dense = csv.writer(dense_f)
    faith = csv.writer(faith_f)
    dense.writerow(["profile", "run_id", "condition", "norm", "head", "weight_decay", "attention", "seed", "epoch",
                    "train_correct_pre", "train_correct", "test_correct", "train_acc", "test_acc", "train_loss", "test_loss"])
    faith.writerow(["profile", "run_id", "condition", "norm", "head", "weight_decay", "attention", "seed", "device", "determinism",
                    "epoch", "train_correct_pre", "test_correct", "train_acc_pre", "test_acc"])
    n_runs = 0
    for prof in PROFILES:
        src = RAW_DIR / prof
        if not src.exists():
            continue
        for p in sorted(src.glob("*.json")):
            rec = read_json(p)
            if rec.get("status") != "complete":
                continue
            n_runs += 1
            s, h = rec["spec"], rec["history"]
            dst = OUT / "runs" / prof / p.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dst)
            w = WORKSPACE / rec["final_weights"]["path"]
            if w.exists():
                wd = OUT / "weights" / prof / w.name
                wd.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(w, wd)
            base = [LABEL[prof], rec["run_id"], s["condition"], s["norm"], s["head"], s["weight_decay"], s["attention"], s["seed"]]
            if s["grid"] == "dense":
                for i, e in enumerate(h["epoch"]):
                    dense.writerow(base + [e, h["train_correct_pre"][i], h["train_correct"][i], h["test_correct"][i],
                                           f"{h['train_correct'][i] / rec['n_train']:.6f}", f"{h['test_correct'][i] / rec['n_test']:.6f}",
                                           f"{h['train_loss'][i]:.7g}", f"{h['test_loss'][i]:.7g}"])
            else:
                for i, e in enumerate(h["epoch"]):
                    faith.writerow(base + [s["device"], s["determinism"], e, h["train_correct_pre"][i], h["test_correct"][i],
                                           f"{h['train_correct_pre'][i] / rec['n_train']:.6f}", f"{h['test_correct'][i] / rec['n_test']:.6f}"])
    dense_f.close()
    faith_f.close()
    if (RESULTS_DIR / "per_run_metrics.csv").exists():
        shutil.copy2(RESULTS_DIR / "per_run_metrics.csv", OUT / "data" / "per_run.csv")
    sums = []
    for f in sorted(OUT.rglob("*")):
        if f.is_file() and f.name not in ("SHA256SUMS", "README.md"):
            sums.append(f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(OUT).as_posix()}")
    (OUT / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8", newline="\n")
    log(f"open artifact: {n_runs} runs exported to open_artifact/ ({len(sums)} files) at {utc_now()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
