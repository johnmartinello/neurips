"""Independent algorithmic tests for Appendix B (unified bilinear QK) and Appendix C (softmax IG)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPRO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPRO_ROOT / "scripts"))

from metrics import (
    direct_attention_score_np,
    ig_softmax_attributions_np,
    unified_bilinear_attention_score_np,
)


def _random_rotary_matrix(rng: np.random.Generator, R: int) -> np.ndarray:
    """Block-diagonal 2D rotation matrix (exact orthogonal RoPE structure)."""
    mat = np.eye(R)
    for k in range(0, R - 1, 2):
        theta = rng.uniform(-np.pi, np.pi)
        c, s = np.cos(theta), np.sin(theta)
        mat[k, k] = c
        mat[k, k + 1] = -s
        mat[k + 1, k] = s
        mat[k + 1, k + 1] = c
    return mat


def test_unified_bilinear_form_bias_rope_and_both():
    rng = np.random.default_rng(42)
    D, R = 32, 8
    x_d = rng.normal(size=D)
    x_s = rng.normal(size=D)
    W_Q = rng.normal(size=(D, R))
    W_K = rng.normal(size=(D, R))
    b_Q = rng.normal(size=R)
    b_K = rng.normal(size=R)
    R_d = _random_rotary_matrix(rng, R)
    R_s = _random_rotary_matrix(rng, R)

    # Case 1: Bias only (GPT-2 style, Appendix B.1)
    s_direct = direct_attention_score_np(x_d, x_s, W_Q, W_K, b_Q=b_Q, b_K=b_K)
    s_unif = unified_bilinear_attention_score_np(x_d, x_s, W_Q, W_K, b_Q=b_Q, b_K=b_K)
    assert np.isclose(s_direct, s_unif, atol=1e-10)

    # Case 2: RoPE only (Gemma-2 style, Appendix B.2)
    s_direct = direct_attention_score_np(x_d, x_s, W_Q, W_K, R_d=R_d, R_s=R_s)
    s_unif = unified_bilinear_attention_score_np(x_d, x_s, W_Q, W_K, R_d=R_d, R_s=R_s)
    assert np.isclose(s_direct, s_unif, atol=1e-10)

    # Case 3: Bias + RoPE (Pythia style, Appendix B.3)
    s_direct = direct_attention_score_np(x_d, x_s, W_Q, W_K, b_Q=b_Q, b_K=b_K, R_d=R_d, R_s=R_s)
    s_unif = unified_bilinear_attention_score_np(x_d, x_s, W_Q, W_K, b_Q=b_Q, b_K=b_K, R_d=R_d, R_s=R_s)
    assert np.isclose(s_direct, s_unif, atol=1e-10)


def test_softmax_ig_completeness_axiom():
    """Verify Integrated Gradients completeness: sum_i IG_i == p_s(1) - 1/d."""
    rng = np.random.default_rng(7)
    Q, d = 25, 10
    C = rng.normal(scale=0.4, size=(Q, d))
    target_s = 3
    ig, p_end = ig_softmax_attributions_np(C, s=target_s, T=256)
    baseline_prob = 1.0 / d
    assert np.isclose(ig.sum(), p_end[target_s] - baseline_prob, atol=1e-5)

    # Zero-contribution candidate must receive zero attribution (dummy axiom)
    C_with_zero = np.vstack([C, np.zeros((1, d))])
    ig2, _ = ig_softmax_attributions_np(C_with_zero, s=target_s, T=64)
    assert np.isclose(ig2[-1], 0.0, atol=1e-12)
