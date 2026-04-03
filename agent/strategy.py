"""
Strategy modification logic for the baseline agent.
Determines when and how to adjust reasoning strategy based on past performance.
"""

from typing import List, Optional
from env.state import Strategy, Attempt, Difficulty


PROMPT_STYLE_SEQUENCE = ["direct", "chain_of_thought", "decompose", "few_shot"]
TOOL_POLICY_SEQUENCE = ["none", "as_needed", "aggressive"]


def next_prompt_style(current: str) -> str:
    """Escalate to the next more complex prompt style."""
    try:
        idx = PROMPT_STYLE_SEQUENCE.index(current)
        return PROMPT_STYLE_SEQUENCE[min(idx + 1, len(PROMPT_STYLE_SEQUENCE) - 1)]
    except ValueError:
        return "chain_of_thought"


def next_tool_policy(current: str) -> str:
    """Escalate to more aggressive tool usage."""
    try:
        idx = TOOL_POLICY_SEQUENCE.index(current)
        return TOOL_POLICY_SEQUENCE[min(idx + 1, len(TOOL_POLICY_SEQUENCE) - 1)]
    except ValueError:
        return "as_needed"


def should_escalate_strategy(
    attempts: List[Attempt],
    threshold: float = 0.6,
) -> bool:
    """
    Returns True if recent attempts are below threshold and strategy should escalate.
    Uses last 2 attempts to avoid thrashing.
    """
    if not attempts:
        return False
    recent = attempts[-2:]
    return all(a.score < threshold for a in recent)


def recommend_strategy(
    current: Strategy,
    attempts: List[Attempt],
    difficulty: Difficulty,
    budget_remaining: float,
) -> Optional[Strategy]:
    """
    Returns a new Strategy if escalation is recommended, else None.

    Rules:
    - No attempts yet: don't change (try direct first)
    - Low score on recent attempts: escalate prompt_style
    - Score still low after style escalation: escalate tool_policy
    - If budget is tight: do NOT escalate to aggressive tools
    """
    if not attempts:
        return None

    last_score = attempts[-1].score
    best_score = max(a.score for a in attempts)

    if best_score >= 0.85:
        return None

    new_strategy = Strategy(
        prompt_style=current.prompt_style,
        reasoning_depth=current.reasoning_depth,
        tool_policy=current.tool_policy,
    )
    changed = False

    if difficulty == Difficulty.HARD and current.reasoning_depth < 3:
        new_strategy.reasoning_depth = current.reasoning_depth + 1
        changed = True

    if last_score < 0.5 and current.prompt_style != "few_shot":
        new_strategy.prompt_style = next_prompt_style(current.prompt_style)
        changed = True

    if last_score < 0.4 and budget_remaining > 5.0:
        new_strategy.tool_policy = next_tool_policy(current.tool_policy)
        changed = True

    return new_strategy if changed else None
