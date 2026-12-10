"""Write env/hardware_manifest.json from inside the container: software versions, GPU/CPU/RAM and pip freeze."""

from __future__ import annotations

import os
import platform
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import WORKSPACE, atomic_write_json, determinism_state, env_info, log, utc_now  # noqa: E402


def _read(path: str) -> str:
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def main() -> int:
    import torch

    info = {"captured_utc": utc_now(), "image": os.environ.get("GG_IMAGE", "grokking-repro:2603.05228"),
            "image_id": os.environ.get("GG_IMAGE_ID"), "upstream_commit": os.environ.get("UPSTREAM_COMMIT")}
    info.update(env_info("cuda" if torch.cuda.is_available() else "cpu"))
    info["determinism_defaults"] = determinism_state()
    cpu = [ln.split(":", 1)[1].strip() for ln in _read("/proc/cpuinfo").splitlines() if ln.startswith("model name")]
    info["cpu_model"] = cpu[0] if cpu else platform.processor()
    info["cpu_count_visible"] = os.cpu_count()
    mem = [ln for ln in _read("/proc/meminfo").splitlines() if ln.startswith("MemTotal")]
    info["mem_total_gib"] = round(int(mem[0].split()[1]) / 2**20, 1) if mem else None
    info["os_release"] = next((ln.split("=", 1)[1].strip('"') for ln in _read("/etc/os-release").splitlines()
                               if ln.startswith("PRETTY_NAME=")), None)
    try:
        smi = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,compute_cap",
                              "--format=csv,noheader"], capture_output=True, text=True, timeout=30)
        info["nvidia_smi"] = smi.stdout.strip() or None
    except Exception:  # noqa: BLE001
        info["nvidia_smi"] = None
    freeze = subprocess.run([sys.executable, "-m", "pip", "freeze", "--all"], capture_output=True, text=True)
    info["pip_freeze"] = freeze.stdout.strip().splitlines()
    out = WORKSPACE / "env" / "hardware_manifest.json"
    atomic_write_json(out, info, indent=2)
    log(f"wrote env/hardware_manifest.json (gpu={info.get('gpu_name')}, torch={info['torch']}, cuda={info['torch_cuda']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
