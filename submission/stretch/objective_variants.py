"""Bonus S4: Pure-Python RLVR objective variants (Dr. GRPO and Sequence-Level IS / GSPO).

Both variants eliminate specific biases present in standard GRPO:
- Dr. GRPO removes group-std scaling (difficulty bias) and per-sequence length
  division (length bias), normalizing summed token losses by constant N * max_len.
- Sequence-Level Importance Sampling (GSPO) aggregates token log-ratios into a
  length-normalized sequence ratio s_i = exp(mean(log_ratio_i)) before clipping.
"""

import math


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def dr_grpo_advantages(rewards: list[float], G: int) -> list[float]:
    """Unscaled group-centered advantages: A_i = r_i - mean(r_group) (no std division)."""
    if not isinstance(rewards, list) or not all(_is_number(r) for r in rewards):
        raise ValueError("rewards must be a list of finite numbers")
    if not _is_int(G) or G < 1:
        raise ValueError("G must be a positive int")
    if len(rewards) % G != 0:
        raise ValueError("len(rewards) must be a multiple of G")

    advantages: list[float] = []
    for start in range(0, len(rewards), G):
        group = [float(r) for r in rewards[start : start + G]]
        mean_g = sum(group) / G
        advantages.extend(r - mean_g for r in group)
    return advantages


def dr_grpo_loss(per_token: list[list[float]], mask: list[list[int]], max_len: int) -> float:
    """Dr. GRPO loss: sum of active token losses divided by constant (num_seqs * max_len)."""
    if not _is_int(max_len) or max_len < 1:
        raise ValueError("max_len must be a positive int")
    if not isinstance(per_token, list) or not isinstance(mask, list) or len(per_token) != len(mask):
        raise ValueError("per_token and mask must be lists of equal length")
    if not per_token:
        return 0.0

    total_loss = 0.0
    for t_row, m_row in zip(per_token, mask):
        if not isinstance(t_row, list) or not isinstance(m_row, list) or len(t_row) != len(m_row):
            raise ValueError("each row must have matching length")
        for t, m in zip(t_row, m_row):
            if not _is_number(t) or not _is_int(m) or m not in (0, 1):
                raise ValueError("invalid token loss or mask entry")
            if m == 1:
                total_loss += float(t)

    return float(total_loss / (len(per_token) * max_len))


def sequence_is_loss(
    log_ratios: list[list[float]],
    mask: list[list[int]],
    advantages: list[float],
    eps_low: float = 0.2,
    eps_high: float | None = None,
) -> float:
    """GSPO-style sequence-level clipped surrogate loss using geometric-mean token ratio."""
    if (
        not isinstance(log_ratios, list)
        or not isinstance(mask, list)
        or not isinstance(advantages, list)
        or not (len(log_ratios) == len(mask) == len(advantages))
    ):
        raise ValueError("log_ratios, mask, and advantages must be lists of equal length")
    if not _is_number(eps_low) or eps_low < 0.0:
        raise ValueError("eps_low must be a finite non-negative number")
    if eps_high is not None and (not _is_number(eps_high) or eps_high < 0.0):
        raise ValueError("eps_high must be None or a finite non-negative number")
    if not log_ratios:
        return 0.0

    lo = float(eps_low)
    hi = lo if eps_high is None else float(eps_high)

    seq_losses: list[float] = []
    for lr_row, m_row, adv in zip(log_ratios, mask, advantages):
        if not isinstance(lr_row, list) or not isinstance(m_row, list) or len(lr_row) != len(m_row):
            raise ValueError("each log_ratios and mask row must have matching length")
        if not _is_number(adv):
            raise ValueError("advantages must be finite numbers")

        kept: list[float] = []
        for lr, m in zip(lr_row, m_row):
            if not _is_number(lr) or not _is_int(m) or m not in (0, 1):
                raise ValueError("invalid log_ratio or mask entry")
            if m == 1:
                kept.append(float(lr))

        if not kept:
            seq_losses.append(0.0)
            continue

        mean_log_ratio = sum(kept) / len(kept)
        seq_ratio = math.exp(mean_log_ratio)
        clipped = min(max(seq_ratio, 1.0 - lo), 1.0 + hi)
        a = float(adv)
        loss = -min(seq_ratio * a, clipped * a)
        seq_losses.append(0.0 if loss == 0.0 else float(loss))

    return float(sum(seq_losses) / len(seq_losses))
