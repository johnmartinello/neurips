"""Short version of the C2 equivalence check (the full 200-step check runs in the `test` profile)."""

import pytest

from check_equivalence import CONDITIONS, compare_condition


@pytest.mark.parametrize("condition", sorted(CONDITIONS))
def test_matches_notebook_for_10_steps(upstream_ns, condition):
    r = compare_condition(condition, seed=2, steps=10)
    assert r["data_identical"] and r["init_identical"]
    assert r["max_rel_loss_diff"] <= 1e-6
    assert r["final_weights_bitwise_identical"]
    assert r["test_correct_upstream"] == r["test_correct_ours"]
