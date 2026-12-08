"""Worked hand-calculated tests for Bonus S4 (Dr. GRPO & Sequence-Level IS / GSPO)."""

import math

import pytest

from rlvr.objectives import aggregate_loss, clipped_token_loss, group_advantages
from submission.stretch.objective_variants import (
    dr_grpo_advantages,
    dr_grpo_loss,
    sequence_is_loss,
)


def test_dr_grpo_worked_example_removes_std_and_length_bias():
    # Hand calculation 1 (advantages):
    # rewards = [1, 0, 0, 1], G = 4 -> mean = 0.5
    # Dr. GRPO: A = r - 0.5 = [+0.5, -0.5, -0.5, +0.5] (no division by sample std)
    # Standard GRPO divides by sqrt(1/3) + 1e-4 -> +-0.865875...
    adv_dr = dr_grpo_advantages([1.0, 0.0, 0.0, 1.0], G=4)
    adv_grpo, _ = group_advantages([1.0, 0.0, 0.0, 1.0], G=4)
    assert adv_dr == [0.5, -0.5, -0.5, 0.5]
    assert abs(adv_dr[0]) < abs(adv_grpo[0])

    # Hand calculation 2 (loss aggregation with asymmetric lengths):
    # per_token = [[-1.0], [1.0, 1.0, 1.0]], mask = [[1], [1, 1, 1]], max_len = 4
    # GRPO     = ((-1/1) + (3/3)) / 2 = 0.0
    # DAPO     = (-1 + 3) / 4         = 0.5
    # Dr. GRPO = (-1 + 3) / (2 * 4)   = 0.25
    per_token = [[-1.0], [1.0, 1.0, 1.0]]
    mask = [[1], [1, 1, 1]]
    assert aggregate_loss(per_token, mask, "grpo") == pytest.approx(0.0)
    assert aggregate_loss(per_token, mask, "dapo") == pytest.approx(0.5)
    assert dr_grpo_loss(per_token, mask, max_len=4) == pytest.approx(0.25)


def test_sequence_is_worked_example_both_signs():
    # Hand calculation (GSPO sequence-level importance sampling):
    # Seq 0: log_ratios = [ln(1.44), ln(1.0)], mask = [1, 1], adv = +1.0
    #   mean_lr = 0.5 * ln(1.44) = ln(1.2) -> s_0 = 1.2, clip([0.8, 1.2]) = 1.2 -> loss = -1.2
    # Seq 1: log_ratios = [ln(0.5), ln(0.5)], mask = [1, 1], adv = -1.0
    #   mean_lr = ln(0.5) -> s_1 = 0.5, clip([0.8, 1.2]) = 0.8
    #   min(0.5 * -1, 0.8 * -1) = min(-0.5, -0.8) = -0.8 -> loss = +0.8
    # Batch mean = (-1.2 + 0.8) / 2 = -0.2
    log_ratios = [[math.log(1.44), 0.0], [math.log(0.5), math.log(0.5)]]
    mask = [[1, 1], [1, 1]]
    loss = sequence_is_loss(log_ratios, mask, [1.0, -1.0], eps_low=0.2, eps_high=0.2)
    assert loss == pytest.approx(-0.2, abs=1e-9)


def test_sequence_is_differs_from_token_clipping_on_cancelling_spikes():
    # Token-level log_ratios = [ln(4.0), ln(0.25)], adv = +1.0, eps = 0.2
    # Sequence geometric mean: exp((ln(4) + ln(0.25)) / 2) = exp(0) = 1.0 -> loss = -1.0
    # Token-level clipping: clip(4.0)=1.2 -> -1.2; unclipped 0.25 -> -0.25 -> mean = -0.725
    seq_loss = sequence_is_loss([[math.log(4.0), math.log(0.25)]], [[1, 1]], [1.0], eps_low=0.2)
    tok_loss = (clipped_token_loss(4.0, 1.0, 0.2) + clipped_token_loss(0.25, 1.0, 0.2)) / 2
    assert seq_loss == pytest.approx(-1.0, abs=1e-9)
    assert tok_loss == pytest.approx(-0.725, abs=1e-9)


def test_variants_validate_inputs():
    with pytest.raises(ValueError):
        dr_grpo_advantages([True, False], G=2)
    with pytest.raises(ValueError):
        dr_grpo_loss([[1.0]], [[1]], max_len=0)
    with pytest.raises(ValueError):
        sequence_is_loss([[0.0]], [[1]], [1.0], eps_low=-0.1)
    assert dr_grpo_loss([], [], max_len=128) == 0.0
    assert sequence_is_loss([], [], []) == 0.0
