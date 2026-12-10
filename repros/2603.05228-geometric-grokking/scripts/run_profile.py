"""In-container scheduler: expand a profile from configs/experiments.json and execute it.

    python scripts/run_profile.py --profile faithful [--workers N] [--threads T] [--retries 1]

Training profiles run one subprocess (scripts/train_one.py) per (condition, seed) on N workers. Runs whose
record is complete and whose spec hash matches are skipped, so an interrupted profile resumes where it stopped.
Every attempt gets its own log under logs/runs/<profile>/ and a line in logs/runs/<profile>/index.jsonl.
Failed attempts are kept (results/raw/<profile>/failed/). Non-training profiles: test, smoke, analyze, package.
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (LOGS_DIR, RESULTS_DIR, WORKSPACE, atomic_write_json, load_config, log, read_json,  # noqa: E402
                    rel, spec_sha256, utc_now, utc_stamp)

SCRIPTS = Path(__file__).resolve().parent


# ----------------------------------------------------------------------------------------- specs
def make_spec(cfg: dict, profile: str, sub: str | None, impl: str, condition: str, attention: str, seed: int,
              epochs: int, grid: str, determinism: str, device: str, *, threads: int | None = None,
              upstream_log_every: int | None = None, early_stop: dict | None = None,
              base_override: str | None = None) -> dict[str, Any]:
    common = cfg["common"]
    cond = cfg["conditions"][condition]
    if impl == "upstream" and (attention != "uniform" or grid != "faithful"):
        raise ValueError("the authors' notebook only implements uniform attention on its own 1,000-epoch grid")
    run_id = f"{impl}__{condition}__{attention}__s{seed:02d}"
    if epochs != common["epochs"]:
        run_id += f"__e{epochs}"
    base = base_override or (f"{profile}/{sub}" if sub else profile)
    spec: dict[str, Any] = {
        "profile": profile, "sub": sub, "run_id": run_id, "impl": impl, "condition": condition,
        "norm": cond["norm"], "head": cond["head"], "weight_decay": cond["weight_decay"], "attention": attention,
        "seed": seed, "epochs": epochs, "lr": common["optimizer"]["lr"], "betas": common["optimizer"]["betas"],
        "grid": grid, "dense_every": common["dense_every"], "determinism": determinism, "device": device,
        "out": f"results/raw/{base}/{run_id}.json", "weights_out": f"artifacts/weights/{base}/{run_id}.safetensors",
    }
    if threads:
        spec["threads"] = int(threads)
    if upstream_log_every is not None:
        spec["upstream_log_every"] = int(upstream_log_every)
    if early_stop:
        spec["early_stop"] = early_stop
    return spec


def censored_seeds(cfg: dict, rule: dict, seed_range: list[int]) -> list[int]:
    from metrics import first_at_or_above

    seeds = []
    for seed in range(seed_range[0], seed_range[1] + 1):
        path = RESULTS_DIR / "raw" / rule["profile"] / f"ours__{rule['condition']}__{rule['attention']}__s{seed:02d}.json"
        if not path.exists():
            raise SystemExit(f"{rel(path)} is missing: run the '{rule['profile']}' profile first")
        rec = read_json(path)
        if rec.get("status") != "complete":
            raise SystemExit(f"{rel(path)} is not complete")
        h = rec["history"]
        acc = [c / rec["n_test"] for c in h["test_correct"]]
        if first_at_or_above(h["epoch"], acc, 0.99) is None:
            seeds.append(seed)
    return seeds


def expand_train(cfg: dict, name: str, device_override: str | None = None) -> list[dict[str, Any]]:
    prof = cfg["profiles"][name]
    device = device_override or prof["device"]
    base_suffix = f"__{device}" if device_override and device_override != prof["device"] else ""
    specs = []
    for r in prof["runs"]:
        if r.get("seeds") == "censored":
            rule = prof["select_censored_from"]
            seeds = censored_seeds(cfg, rule, cfg["profiles"][rule["profile"]]["runs"][0]["seed_range"])
        elif "seed_range" in r:
            seeds = list(range(r["seed_range"][0], r["seed_range"][1] + 1))
        else:
            seeds = list(r["seeds"])
        for condition in r["conditions"]:
            for seed in seeds:
                sub = r.get("sub")
                base = (f"{name}{base_suffix}/{sub}" if sub else f"{name}{base_suffix}")
                specs.append(make_spec(cfg, name, sub, r["impl"], condition, r["attention"], seed,
                                       r.get("epochs", cfg["common"]["epochs"]), r["grid"], r["determinism"], device,
                                       threads=prof.get("threads") if device == "cpu" else None,
                                       early_stop=r.get("early_stop"), base_override=base))
    return specs


# ----------------------------------------------------------------------------------------- execution
def record_complete(spec: dict[str, Any]) -> bool:
    path = WORKSPACE / spec["out"]
    if not path.exists():
        return False
    try:
        rec = read_json(path)
    except (OSError, json.JSONDecodeError):
        return False
    return rec.get("status") == "complete" and rec.get("spec_sha256") == spec_sha256(spec)


class GpuSampler(threading.Thread):
    """Polls nvidia-smi so calibration and profile summaries can report peak GPU memory and utilisation."""

    def __init__(self, interval: float = 2.0):
        super().__init__(daemon=True)
        self.interval, self.samples, self._halt = interval, [], threading.Event()

    def run(self) -> None:
        while not self._halt.is_set():
            try:
                out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu,temperature.gpu,clocks.sm",
                                      "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10)
                vals = [float(v) for v in out.stdout.strip().splitlines()[0].split(",")]
                self.samples.append(vals)
            except Exception:  # noqa: BLE001 - sampling is best effort (no GPU / no nvidia-smi)
                pass
            self._halt.wait(self.interval)

    def stop(self) -> dict[str, Any]:
        self._halt.set()
        self.join(timeout=15)
        if not self.samples:
            return {"available": False}
        mem = [s[0] for s in self.samples]
        util = [s[2] for s in self.samples]
        return {"available": True, "samples": len(self.samples), "max_memory_used_mib": max(mem),
                "memory_total_mib": self.samples[0][1], "mean_utilization_pct": round(statistics.mean(util), 1),
                "max_temperature_c": max(s[3] for s in self.samples), "median_sm_clock_mhz": statistics.median(s[4] for s in self.samples)}


class Runner:
    def __init__(self, profile: str, retries: int = 1):
        self.profile = profile
        self.retries = retries
        self.lock = threading.Lock()
        self.index = LOGS_DIR / "runs" / profile / "index.jsonl"
        self.index.parent.mkdir(parents=True, exist_ok=True)

    def _index(self, entry: dict[str, Any]) -> None:
        with self.lock, open(self.index, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")

    def run_one(self, spec: dict[str, Any]) -> dict[str, Any]:
        sub = f"/{spec['sub']}" if spec.get("sub") else ""
        outcome: dict[str, Any] = {"run_id": spec["run_id"], "status": "failed", "attempts": 0}
        for attempt in range(1 + self.retries):
            log_path = LOGS_DIR / "runs" / f"{self.profile}{sub}" / f"{spec['run_id']}__{utc_stamp()}.log"
            log_path.parent.mkdir(parents=True, exist_ok=True)
            t0 = time.perf_counter()
            with open(log_path, "w", encoding="utf-8") as fh:
                fh.write(f"# run: {spec['run_id']}\n# profile: {self.profile}{sub}\n# attempt: {attempt + 1}\n"
                         f"# started_utc: {utc_now()}\n# spec: {json.dumps(spec, sort_keys=True)}\n\n")
                fh.flush()
                proc = subprocess.run([sys.executable, "-u", str(SCRIPTS / "train_one.py"), "--spec-json", json.dumps(spec)],
                                      cwd=WORKSPACE, stdout=fh, stderr=subprocess.STDOUT)
                elapsed = time.perf_counter() - t0
                fh.write(f"\n# exit_code: {proc.returncode}\n# elapsed_seconds: {elapsed:.1f}\n")
            ok = proc.returncode == 0 and record_complete(spec)
            outcome.update(status="complete" if ok else "failed", attempts=attempt + 1, elapsed_s=round(elapsed, 1))
            self._index({"time_utc": utc_now(), "run_id": spec["run_id"], "sub": spec.get("sub"), "attempt": attempt + 1,
                         "exit_code": proc.returncode, "status": outcome["status"], "elapsed_s": round(elapsed, 1),
                         "log": rel(log_path), "record": spec["out"] if ok else None})
            log(f"{outcome['status']}: {spec['run_id']}{' (' + spec['sub'] + ')' if spec.get('sub') else ''} "
                f"attempt {attempt + 1} in {elapsed:.0f} s")
            if ok:
                break
        return outcome

    def run_all(self, specs: list[dict[str, Any]], workers: int) -> dict[str, Any]:
        todo = [s for s in specs if not record_complete(s)]
        log(f"profile {self.profile}: {len(specs)} runs planned, {len(specs) - len(todo)} already complete, "
            f"{len(todo)} to run with {workers} worker(s)")
        t0 = time.perf_counter()
        outcomes = []
        with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
            futures = [ex.submit(self.run_one, s) for s in todo]
            for i, fut in enumerate(as_completed(futures), 1):
                outcomes.append(fut.result())
                log(f"progress {self.profile}: {i}/{len(todo)} finished")
        failed = [o["run_id"] for o in outcomes if o["status"] != "complete"]
        return {"planned": len(specs), "skipped_complete": len(specs) - len(todo), "ran": len(todo),
                "completed": len(todo) - len(failed), "failed": failed, "wall_s": round(time.perf_counter() - t0, 1)}


# ----------------------------------------------------------------------------------------- profiles
def default_workers(cfg: dict, name: str) -> int:
    prof = cfg["profiles"][name]
    if prof.get("device") == "cpu":
        return int(prof.get("default_workers", 1))
    calib = RESULTS_DIR / "smoke" / "calibration.json"
    if calib.exists():
        return int(read_json(calib).get("chosen_workers", 1))
    return 1


def run_train_profile(cfg: dict, name: str, workers: int, retries: int, device_override: str | None) -> int:
    specs = expand_train(cfg, name, device_override)
    summary_path = LOGS_DIR / "runs" / name / f"summary__{utc_stamp()}.json"
    if not specs:
        log(f"profile {name}: nothing to run")
        atomic_write_json(summary_path, {"profile": name, "planned": 0, "note": "no runs selected", "time_utc": utc_now()})
        return 0
    sampler = GpuSampler() if specs[0]["device"] == "cuda" else None
    if sampler:
        sampler.start()
    summary = Runner(name, retries).run_all(specs, workers)
    summary.update(profile=name, workers=workers, time_utc=utc_now(), gpu=sampler.stop() if sampler else None)
    atomic_write_json(summary_path, summary)
    log(f"profile {name} summary: {json.dumps({k: summary[k] for k in ('planned', 'skipped_complete', 'completed', 'failed', 'wall_s')})}")
    return 1 if summary["failed"] else 0


def histories_equal(a: dict, b: dict, keys: tuple[str, ...]) -> bool:
    return all(a["history"].get(k) == b["history"].get(k) for k in keys)


def run_smoke(cfg: dict, retries: int) -> int:
    run_cmds([[sys.executable, str(SCRIPTS / "capture_env.py")]])
    s = cfg["profiles"]["smoke"]
    g = s["gpu"]
    seeds = list(g["seeds"]) + [max(g["seeds"]) + 1]  # two seeds -> 12 runs, a multiple of every N tried
    calibration: list[dict[str, Any]] = []
    records: dict[int, dict[str, dict]] = {}
    failed_any = False
    for n in g["workers_to_try"]:
        specs = [make_spec(cfg, "smoke", f"n{n}", impl, c, g["attention"], seed, g["epochs"],
                           "faithful" if impl == "upstream" else "dense", "full", "cuda",
                           upstream_log_every=g["upstream_log_every"] if impl == "upstream" else None)
                 for impl in g["impls"] for c in g["conditions"] for seed in seeds]
        sampler = GpuSampler(interval=1.0)
        sampler.start()
        summary = Runner("smoke", retries).run_all(specs, n)
        gpu = sampler.stop()
        failed_any |= bool(summary["failed"])
        recs = {sp["run_id"]: read_json(WORKSPACE / sp["out"]) for sp in specs if record_complete(sp)}
        records[n] = recs
        rates = [r["history"]["epoch"][-1] / r["runtime_s"] for r in recs.values() if r.get("runtime_s")]
        calibration.append({"workers": n, "runs": len(specs), "completed": len(recs), "wall_s": summary["wall_s"],
                            "median_run_epochs_per_s": round(statistics.median(rates), 1) if rates else None,
                            "throughput_epochs_per_s": round(n * statistics.median(rates), 1) if rates else None,
                            "gpu": gpu})

    cpu = s["cpu"]
    cpu_specs = [make_spec(cfg, "smoke", "cpu", cpu["impl"], c, cpu["attention"], seed, cpu["epochs"], "faithful",
                           "full", "cpu", threads=cpu["threads"]) for c in cpu["conditions"] for seed in cpu["seeds"]]
    cpu_summary = Runner("smoke", retries).run_all(cpu_specs, 1)
    failed_any |= bool(cpu_summary["failed"])
    cpu_rec = read_json(WORKSPACE / cpu_specs[0]["out"]) if record_complete(cpu_specs[0]) else None

    # Checks: identical outputs for every N, and our implementation == the notebook at shared grid points.
    ns = sorted(records)
    ref = records[ns[0]]
    across_n = {f"n{n}": all(rid in records[n] and histories_equal(rec, records[n][rid], tuple(rec["history"]))
                             for rid, rec in ref.items()) for n in ns[1:]}
    impl_match = {}
    for rid, rec in ref.items():
        if rec["impl"] != "ours":
            continue
        up = ref.get(rid.replace("ours__", "upstream__", 1))
        if not up:
            continue
        idx = {e: i for i, e in enumerate(rec["history"]["epoch"])}
        shared = [e for e in up["history"]["epoch"] if e in idx]
        same_test = all(up["history"]["test_correct"][j] == rec["history"]["test_correct"][idx[e]]
                        for j, e in enumerate(up["history"]["epoch"]) if e in idx)
        same_train = all(up["history"]["train_correct_pre"][j] == rec["history"]["train_correct_pre"][idx[e]]
                         for j, e in enumerate(up["history"]["epoch"]) if e in idx)
        impl_match[rid] = {"shared_epochs": len(shared), "test_correct_identical": same_test,
                           "train_correct_pre_identical": same_train}
    total = None
    usable = []
    for c in calibration:
        total = (c["gpu"] or {}).get("memory_total_mib") or total
        if c["throughput_epochs_per_s"] and c["completed"] == c["runs"]:
            headroom_ok = (not c["gpu"].get("available")) or (c["gpu"]["memory_total_mib"] - c["gpu"]["max_memory_used_mib"] >= g["min_free_gpu_mib"])
            if headroom_ok:
                usable.append(c)
    best = max(usable, key=lambda c: c["throughput_epochs_per_s"]) if usable else None
    # Prefer fewer workers unless more workers are at least 5% faster.
    chosen = best["workers"] if best else 1
    for c in sorted(usable, key=lambda c: c["workers"]):
        if best and c["throughput_epochs_per_s"] >= 0.95 * best["throughput_epochs_per_s"]:
            chosen = c["workers"]
            break
    cpu_rate = (cpu_rec["history"]["epoch"][-1] / cpu_rec["runtime_s"]) if cpu_rec else None
    out = {
        "time_utc": utc_now(),
        "evidence": False,
        "gpu_calibration": calibration,
        "chosen_workers": chosen,
        "cpu_timing": {"threads": cpu["threads"], "epochs": cpu["epochs"], "epochs_per_s": round(cpu_rate, 2) if cpu_rate else None,
                       "est_20k_run_min": round(20000 / cpu_rate / 60, 1) if cpu_rate else None},
        "checks": {"identical_across_workers": across_n, "ours_vs_upstream_shared_grid": impl_match,
                   "all_identical": all(across_n.values()) and all(v["test_correct_identical"] and v["train_correct_pre_identical"] for v in impl_match.values())},
        "failed_runs": failed_any,
    }
    atomic_write_json(RESULTS_DIR / "smoke" / "calibration.json", out, indent=2)
    log(f"smoke: chosen_workers={chosen} checks_all_identical={out['checks']['all_identical']} "
        f"cpu_est_20k_run_min={out['cpu_timing']['est_20k_run_min']}")
    return 1 if failed_any or not out["checks"]["all_identical"] else 0


def run_cmds(cmds: list[list[str]]) -> int:
    rc = 0
    for cmd in cmds:
        log("$ " + " ".join(cmd))
        r = subprocess.run(cmd, cwd=WORKSPACE)
        log(f"exit {r.returncode}: {' '.join(cmd[:4])}")
        rc = rc or r.returncode
    return rc


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", required=True)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--retries", type=int, default=1)
    ap.add_argument("--device", choices=["cuda", "cpu"], default=None,
                    help="override the profile's device (results go to results/raw/<profile>__<device>/)")
    args = ap.parse_args()
    cfg = load_config()
    if args.profile not in cfg["profiles"]:
        raise SystemExit(f"unknown profile {args.profile!r}; choose from {sorted(cfg['profiles'])}")
    kind = cfg["profiles"][args.profile]["kind"]
    py = sys.executable
    if kind == "test":
        t = cfg["profiles"]["test"]
        return run_cmds([[py, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests"],
                         [py, str(SCRIPTS / "check_equivalence.py"), "--steps", str(t["equivalence_steps"]),
                          "--seed", str(t["equivalence_seed"]), "--out", "results/equivalence_report.json"]])
    if kind == "smoke":
        return run_smoke(cfg, args.retries)
    if kind == "analyze":
        run_cmds([[py, str(SCRIPTS / "fetch_paper_figures.py")]])  # best effort: the comparison figure works without it
        return run_cmds([[py, str(SCRIPTS / "analyze.py")]])
    if kind == "package":
        return run_cmds([[py, str(SCRIPTS / "export_artifact.py")], [py, str(SCRIPTS / "build_space.py")],
                         [py, str(SCRIPTS / "precheck_space.py")], [py, str(SCRIPTS / "scrub_pii.py")]])
    workers = args.workers or default_workers(cfg, args.profile)
    return run_train_profile(cfg, args.profile, workers, args.retries, args.device)


if __name__ == "__main__":
    sys.exit(main())
