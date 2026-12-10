"""Data, initialisation and architecture checks for our implementation against the pinned notebook."""

import pytest
import torch
import torch.nn.functional as F

from grokking import GrokTransformer, dense_grid, faithful_grid, make_dataset, set_seed
from upstream_harness import UPSTREAM_MODEL_TYPES

CONDITIONS = {  # condition -> (norm, head)
    "ln_wd1": ("layernorm", "raw"),
    "sphere_rawhead_wd1": ("sphere", "raw"),
    "sphere_bounded_wd0": ("sphere", "bounded"),
    "nonorm_wd1": ("none", "raw"),
}


def test_dataset_sizes_labels_and_partition():
    tr_x, tr_y, te_x, te_y = make_dataset(1)
    assert (len(tr_y), len(te_y)) == (3830, 8939)
    x = torch.cat([tr_x, te_x])
    y = torch.cat([tr_y, te_y])
    assert torch.equal(y, (x[:, 0] + x[:, 1]) % 113)
    assert bool((x[:, 2] == 113).all())
    assert len({(int(a), int(b)) for a, b, _ in x.tolist()}) == 113 * 113


@pytest.mark.parametrize("seed", range(1, 11))
def test_split_matches_notebook(upstream_ns, seed):
    ours = make_dataset(seed)
    theirs = upstream_ns["make_dataset"](113, 0.3, seed=seed)
    assert all(torch.equal(a, b) for a, b in zip(ours, theirs))


@pytest.mark.parametrize("condition", sorted(CONDITIONS))
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_initial_weights_match_notebook(upstream_ns, condition, seed):
    norm, head = CONDITIONS[condition]
    upstream_ns["set_seed"](seed)
    upstream_ns["make_dataset"](113, 0.3, seed=seed)
    theirs = upstream_ns["AblatedUnifiedTransformer"](113, 128, 4, 512, model_type=UPSTREAM_MODEL_TYPES[condition])
    set_seed(seed)
    make_dataset(seed)
    ours = GrokTransformer(norm=norm, head=head, attention="uniform")
    a, b = theirs.state_dict(), ours.state_dict()
    assert list(a) == list(b)
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_uniform_attention_is_exactly_one_third():
    set_seed(0)
    m = GrokTransformer(attention="uniform")
    probs = m.attention_probs(make_dataset(0)[0][:64])
    assert probs.shape == (64, 4, 3, 3)
    assert torch.equal(probs, torch.full_like(probs, 1.0 / 3.0))


def test_learned_attention_with_zero_qk_equals_uniform():
    set_seed(0)
    uniform = GrokTransformer(norm="layernorm", attention="uniform")
    learned = GrokTransformer(norm="layernorm", attention="learned")
    learned.load_state_dict(uniform.state_dict())
    with torch.no_grad():
        learned.W_Q.weight.zero_()
        learned.W_K.weight.zero_()
    x = make_dataset(0)[0][:256]
    assert torch.allclose(uniform(x), learned(x), atol=0, rtol=0)


def test_sphere_projection_has_unit_norm_and_bounded_head_is_within_tau():
    set_seed(0)
    m = GrokTransformer(norm="sphere", head="bounded")
    h = torch.randn(7, 3, 128) * 50
    assert torch.allclose(m._norm(h, 1).norm(dim=-1), torch.ones(7, 3), atol=1e-6)
    with torch.no_grad():
        logits = m(make_dataset(0)[0][:512])
    assert float(logits.abs().max()) <= 10.0 + 1e-5


def test_sphere_projection_matches_definition():
    h = torch.randn(4, 3, 128)
    expected = h / h.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    assert torch.allclose(F.normalize(h, dim=-1), expected, atol=1e-7)


def test_grids():
    d = dense_grid(20000)
    assert len(d) == 4001 and d[0] == 0 and d[-2] == 19995 and d[-1] == 19999
    f = faithful_grid(20000)
    assert f == list(range(0, 20000, 1000)) + [19999]
    assert set(f) <= set(d)
