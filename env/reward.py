"""
Reward function for the Self-Improving Tool-Optimizing Agent Environment.

reward = accuracy_score * improvement_bonus - tool_cost_penalty + efficiency_bonus
"""

from dataclasses import dataclass
from typing import List
import logging

logger = logging.getLogger(__name__)


@dataclass
class RewardBreakdown:
    accuracy_score: float        # 0.0–1.0 from grader
    improvement_bonus: float     # how much better than previous best
    tool_cost_penalty: float     # normalised cost usage penalty
    efficiency_bonus: float      # fewer steps → higher bonus
    total: float

    def to_dict(self):
        return {
            "accuracy_score": round(self.accuracy_score, 4),
            "improvement_bonus": round(self.improvement_bonus, 4),
            "tool_cost_penalty": round(self.tool_cost_penalty, 4),
            "efficiency_bonus": round(self.efficiency_bonus, 4),
            "total": round(self.total, 4),
        }


def compute_reward(
    accuracy_score: float,
    previous_best: float,
    budget_total: float,
    budget_remaining: float,
    step_count: int,
    max_steps: int = 20,
) -> RewardBreakdown:
    """
    Composite reward calculation.

    Parameters
    ----------
    accuracy_score   : grader output [0, 1]
    previous_best    : best score so far (0 if first attempt)
    budget_total     : total budget at episode start
    budget_remaining : budget remaining after this step
    step_count       : number of steps taken so far
    max_steps        : maximum allowed steps (for efficiency normalisation)
    """
    # ── accuracy component ──────────────────────────────────────────────────
    # Raw accuracy is the primary signal
    acc = max(0.0, min(1.0, accuracy_score))

    # ── improvement bonus ───────────────────────────────────────────────────
    # Rewards progress; zero if no improvement
    improvement = max(0.0, acc - previous_best)
    improvement_bonus = improvement * 0.5   # scale to [0, 0.5]

    # ── tool cost penalty ───────────────────────────────────────────────────
    # Fraction of budget consumed, penalised proportionally
    cost_used = budget_total - budget_remaining
    if budget_total > 0:
        cost_fraction = cost_used / budget_total
    else:
        cost_fraction = 0.0
    tool_cost_penalty = cost_fraction * 0.3    # scale to [0, 0.3]

    # ── efficiency bonus ────────────────────────────────────────────────────
    # Fewer steps taken → higher bonus, linear decay
    steps_fraction = step_count / max(max_steps, 1)
    efficiency_bonus = (1.0 - steps_fraction) * 0.2   # scale to [0, 0.2]

    # ── total ───────────────────────────────────────────────────────────────
    total = acc + improvement_bonus - tool_cost_penalty + efficiency_bonus
    total = round(max(-1.0, min(2.0, total)), 4)

    breakdown = RewardBreakdown(
        accuracy_score=acc,
        improvement_bonus=improvement_bonus,
        tool_cost_penalty=tool_cost_penalty,
        efficiency_bonus=efficiency_bonus,
        total=total,
    )
    logger.info("Reward breakdown: %s", breakdown.to_dict())
    return breakdown
