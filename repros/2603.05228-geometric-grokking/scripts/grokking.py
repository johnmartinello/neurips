"""Independent re-implementation of the one-layer transformer behind Table 3 of arXiv:2603.05228.

The module mirrors the authors' parameter-creation order and op order (see PROTOCOL.md §3), so for the
same seed the initial weights and the training trajectory match the authors' notebook. Equivalence with
the pinned notebook is checked by scripts/check_equivalence.py and tests/test_equivalence.py.

Differences from the notebook are additions only:
* attention can be "learned" (QK^T/sqrt(d_head), no mask) as well as "uniform" (scores fixed at zero);
* norm ("layernorm" | "sphere" | "none"), output head ("raw" | "bounded", tau=10) and weight decay are
  independent switches (the notebook ties the head to its model_type);
* evaluation records exact integer correct counts and cross-entropy for train and test after the same
  update, on a configurable grid, without host-device syncs between progress lines.
"""

from __future__ import annotations

import math
import os
import random
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

P = 113
FRAC_TRAIN = 0.3
D_MODEL = 128
N_HEADS = 4
D_MLP = 512
SEQ_LEN = 3
TAU = 10.0

NORMS = ("layernorm", "sphere", "none")
HEADS = ("raw", "bounded")
ATTENTIONS = ("uniform", "learned")


def set_seed(seed: int) -> None:
    """Same seeding as the notebook's set_seed()."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def make_dataset(seed: int, p: int = P, frac_train: float = FRAC_TRAIN):
    """All p*p ordered pairs [a, b, p] -> (a + b) mod p, shuffled with random.Random(seed); first 30% train."""
    pairs = [(a, b) for a in range(p) for b in range(p)]
    random.Random(seed).shuffle(pairs)
    n_train = int(len(pairs) * frac_train)

    def build(part):
        x = torch.tensor([[a, b, p] for a, b in part], dtype=torch.long)
        y = torch.tensor([(a + b) % p for a, b in part], dtype=torch.long)
        return x, y

    train_x, train_y = build(pairs[:n_train])
    test_x, test_y = build(pairs[n_train:])
    return train_x, train_y, test_x, test_y


class GrokTransformer(nn.Module):
    def __init__(self, norm: str = "layernorm", head: str = "raw", attention: str = "uniform", tau: float = TAU,
                 p: int = P, d_model: int = D_MODEL, n_heads: int = N_HEADS, d_mlp: int = D_MLP):
        super().__init__()
        if norm not in NORMS or head not in HEADS or attention not in ATTENTIONS:
            raise ValueError(f"bad config norm={norm} head={head} attention={attention}")
        self.norm_type, self.head, self.attention, self.tau = norm, head, attention, float(tau)
        self.d_model, self.n_heads, self.d_head = d_model, n_heads, d_model // n_heads

        # Creation order matters: it fixes which random numbers each parameter receives.
        self.tok_embed = nn.Embedding(p + 1, d_model)
        self.pos_embed = nn.Embedding(SEQ_LEN, d_model)
        self.W_Q = nn.Linear(d_model, d_model, bias=False)
        self.W_K = nn.Linear(d_model, d_model, bias=False)
        self.W_V = nn.Linear(d_model, d_model, bias=False)
        self.W_O = nn.Linear(d_model, d_model, bias=False)
        self.mlp_in = nn.Linear(d_model, d_mlp)
        self.mlp_out = nn.Linear(d_mlp, d_model)
        self.unembed = nn.Linear(d_model, p, bias=False)
        if norm == "layernorm":
            self.norm1 = nn.LayerNorm(d_model)
            self.norm2 = nn.LayerNorm(d_model)
            self.norm3 = nn.LayerNorm(d_model)

    def _norm(self, h: torch.Tensor, i: int) -> torch.Tensor:
        if self.norm_type == "layernorm":
            return (self.norm1, self.norm2, self.norm3)[i](h)
        if self.norm_type == "sphere":
            return F.normalize(h, dim=-1)
        return h

    def _embed(self, x: torch.Tensor) -> torch.Tensor:
        pos = torch.arange(x.shape[1], device=x.device).unsqueeze(0)
        return self._norm(self.tok_embed(x) + self.pos_embed(pos), 0)

    def _qkv(self, h: torch.Tensor):
        B, L, _ = h.shape
        Q = self.W_Q(h).view(B, L, self.n_heads, self.d_head).transpose(1, 2)
        K = self.W_K(h).view(B, L, self.n_heads, self.d_head).transpose(1, 2)
        V = self.W_V(h).view(B, L, self.n_heads, self.d_head).transpose(1, 2)
        if self.attention == "uniform":
            scores = torch.zeros((B, self.n_heads, L, L), device=h.device)
        else:
            scores = (Q @ K.transpose(-2, -1)) / math.sqrt(self.d_head)
        return scores, V

    @torch.no_grad()
    def attention_probs(self, x: torch.Tensor) -> torch.Tensor:
        """Attention weights (B, heads, query, key)."""
        scores, _ = self._qkv(self._embed(x))
        return F.softmax(scores, dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L = x.shape
        h = self._embed(x)
        scores, V = self._qkv(h)
        attn_out = self.W_O((F.softmax(scores, dim=-1) @ V).transpose(1, 2).contiguous().view(B, L, self.d_model))
        h = self._norm(h + attn_out, 1)
        h = self._norm(h + self.mlp_out(F.relu(self.mlp_in(h))), 2)
        h_final = h[:, 2, :]
        if self.head == "bounded":
            logits = F.linear(h_final, F.normalize(self.unembed.weight, dim=1))
            return logits * self.tau
        return self.unembed(h_final)


def dense_grid(epochs: int, every: int = 5) -> list[int]:
    grid = list(range(0, epochs, every))
    if grid[-1] != epochs - 1:
        grid.append(epochs - 1)
    return grid


def faithful_grid(epochs: int, every: int = 1000) -> list[int]:
    return [e for e in range(epochs) if e % every == 0 or e == epochs - 1]


def train(model: GrokTransformer, data, *, epochs: int, lr: float, weight_decay: float, betas,
          eval_epochs: list[int], device: torch.device, early_stop: dict | None = None,
          record_step_loss: bool = False, progress_every: int = 1000,
          log: Callable[[str], None] = print) -> dict[str, Any]:
    """Full-batch AdamW training in the notebook's step order, with aligned train/test evaluation."""
    train_x, train_y, test_x, test_y = (t.to(device) for t in data)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay, betas=tuple(betas))
    criterion = nn.CrossEntropyLoss()
    n_tr, n_te = int(train_y.numel()), int(test_y.numel())

    eval_set = set(eval_epochs)
    counts = torch.zeros((len(eval_epochs), 3), dtype=torch.int64, device=device)
    losses = torch.zeros((len(eval_epochs), 2), dtype=torch.float32, device=device)
    step_loss = torch.zeros(epochs, dtype=torch.float32, device=device) if record_step_loss else None
    logged: list[int] = []
    k = 0
    stop_reason = "max_epochs"
    t0 = time.perf_counter()

    for epoch in range(epochs):
        model.train()
        logits = model(train_x)
        loss = criterion(logits, train_y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step_loss is not None:
            step_loss[epoch] = loss.detach()

        if epoch in eval_set:
            model.eval()
            with torch.no_grad():
                counts[k, 0] = (logits.argmax(-1) == train_y).sum()  # pre-update train acc, as in the notebook
                tr_logits = model(train_x)
                counts[k, 1] = (tr_logits.argmax(-1) == train_y).sum()
                losses[k, 0] = F.cross_entropy(tr_logits, train_y)
                te_logits = model(test_x)
                counts[k, 2] = (te_logits.argmax(-1) == test_y).sum()
                losses[k, 1] = F.cross_entropy(te_logits, test_y)
            logged.append(epoch)
            k += 1

        if progress_every and k and (epoch % progress_every == 0 or epoch == epochs - 1):
            c, l = counts[k - 1].tolist(), losses[k - 1].tolist()
            log(f"epoch={logged[-1]} train_pre={c[0] / n_tr:.4f} train={c[1] / n_tr:.4f} test={c[2] / n_te:.4f} "
                f"train_loss={l[0]:.4g} test_loss={l[1]:.4g} elapsed_s={time.perf_counter() - t0:.1f}")
            if early_stop and epoch % early_stop["check_every"] == 0 and epoch >= early_stop["window_epochs"]:
                lo = epoch - early_stop["window_epochs"]
                first = next(i for i, e in enumerate(logged) if e >= lo)
                window = counts[first:k, 2].cpu().double() / n_te
                if bool((window >= early_stop["threshold"]).all()):
                    stop_reason = (f"early_stop: test_acc >= {early_stop['threshold']} at every evaluation "
                                   f"in epochs [{lo}, {epoch}]")
                    log(stop_reason)
                    break

    if device.type == "cuda":
        torch.cuda.synchronize()
    runtime = time.perf_counter() - t0
    c = counts[:k].cpu().tolist()
    l = losses[:k].cpu().tolist()
    history = {
        "epoch": logged,
        "train_correct_pre": [r[0] for r in c],
        "train_correct": [r[1] for r in c],
        "test_correct": [r[2] for r in c],
        "train_loss": [r[0] for r in l],
        "test_loss": [r[1] for r in l],
    }
    defaults = {key: optimizer.defaults.get(key) for key in
                ("lr", "betas", "eps", "weight_decay", "amsgrad", "foreach", "fused", "maximize", "capturable")}
    out: dict[str, Any] = {"history": history, "runtime_s": runtime, "stop_reason": stop_reason,
                           "last_epoch": logged[-1] if logged else None, "n_train": n_tr, "n_test": n_te,
                           "optimizer": {"name": "AdamW", **defaults}}
    if step_loss is not None:
        out["step_loss"] = step_loss[: (logged[-1] + 1) if logged else epochs].cpu().tolist()
    return out


def save_weights(model: nn.Module, path: Path, metadata: dict[str, Any]) -> dict[str, Any]:
    from safetensors.torch import save_file

    from common import rel, sha256_file

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tensors = {k: v.detach().to("cpu").contiguous() for k, v in model.state_dict().items()}
    save_file(tensors, str(tmp), metadata={k: str(v) for k, v in metadata.items()})
    os.replace(tmp, path)
    return {"path": rel(path), "sha256": sha256_file(path), "bytes": path.stat().st_size}


def run_ours(spec: dict[str, Any], log: Callable[[str], None] = print) -> dict[str, Any]:
    from common import WORKSPACE

    device = torch.device(spec["device"])
    seed = int(spec["seed"])
    set_seed(seed)
    data = make_dataset(seed)
    model = GrokTransformer(norm=spec["norm"], head=spec["head"], attention=spec["attention"]).to(device)
    if spec["grid"] == "dense":
        eval_epochs = dense_grid(spec["epochs"], spec.get("dense_every", 5))
    else:
        eval_epochs = faithful_grid(spec["epochs"])
    log(f"ours: {spec['condition']} attention={spec['attention']} seed={seed} epochs={spec['epochs']} "
        f"grid={spec['grid']} ({len(eval_epochs)} evaluations) device={device}")
    result = train(model, data, epochs=spec["epochs"], lr=spec["lr"], weight_decay=spec["weight_decay"],
                   betas=spec["betas"], eval_epochs=eval_epochs, device=device,
                   early_stop=spec.get("early_stop"), log=log)
    result["final_weights"] = save_weights(model, WORKSPACE / spec["weights_out"],
                                           {"run_id": spec["run_id"], "impl": "ours", "seed": seed})
    result["impl"] = "ours"
    return result
