"""Fetch the three Figure 2 panels from the arXiv v3 source (CC BY 4.0) for the paper-vs-reproduction figure.

    python scripts/fetch_paper_figures.py

The source archive is verified against the SHA-256 recorded in PROTOCOL.md before anything is extracted.
Images are written to results/figures/paper/ (attribution: Alper Yıldırım, arXiv:2603.05228v3, CC BY 4.0).
"""

from __future__ import annotations

import hashlib
import io
import sys
import tarfile
import urllib.request
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parent.parent
URL = "https://arxiv.org/src/2603.05228v3"
SHA256 = "53ce5c3fb53237cf3b4fbeb15379181ca86abe72c0044f7ebb13a41f4c107dd5"
NAMES = ("LayerNorm_Baseline_seed_2.png", "Spherical_Model_WD1.0_seed_2.png", "Fully_Bounded_Sphere_WD0.0_seed_2.png")
OUT = WORKSPACE / "results" / "figures" / "paper"


def main() -> int:
    if all((OUT / n).exists() for n in NAMES):
        print("paper figures already present")
        return 0
    req = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0 (reproduction script)"})
    data = urllib.request.urlopen(req, timeout=120).read()
    digest = hashlib.sha256(data).hexdigest()
    if digest != SHA256:
        print(f"arXiv source sha256 {digest} != pinned {SHA256}; not extracting", file=sys.stderr)
        return 1
    OUT.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        for name in NAMES:
            member = tar.getmember(name)
            (OUT / name).write_bytes(tar.extractfile(member).read())
    (OUT / "ATTRIBUTION.md").write_text(
        "Figure 2 panels from *The Geometric Inductive Bias of Grokking: Bypassing Phase Transitions via Architectural "
        "Topology*, Alper Yıldırım, arXiv:2603.05228v3 (https://arxiv.org/abs/2603.05228v3), licensed CC BY 4.0 "
        "(https://creativecommons.org/licenses/by/4.0/). Extracted unchanged from the arXiv source archive "
        f"(sha256 {SHA256}).\n", encoding="utf-8")
    print(f"extracted {len(NAMES)} figures to {OUT.relative_to(WORKSPACE).as_posix()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
