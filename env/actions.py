"""
Action space for the Self-Improving Tool-Optimizing Agent Environment.
All actions are typed dataclasses with built-in validation.
"""

from dataclasses import dataclass
from typing import Any, Dict, Literal, Union
from enum import Enum


class ActionType(str, Enum):
    MODIFY_STRATEGY = "MODIFY_STRATEGY"
    USE_TOOL = "USE_TOOL"
    SUBMIT_ANSWER = "SUBMIT_ANSWER"


# ── MODIFY_STRATEGY ──────────────────────────────────────────────────────────

VALID_PROMPT_STYLES = {"direct", "chain_of_thought", "decompose", "few_shot"}
VALID_TOOL_POLICIES = {"none", "as_needed", "aggressive"}


@dataclass
class ModifyStrategyAction:
    """
    Changes the agent's reasoning strategy.
    Any field left as None is left unchanged.
    """
    action_type: Literal[ActionType.MODIFY_STRATEGY] = ActionType.MODIFY_STRATEGY
    prompt_style: str | None = None        # one of VALID_PROMPT_STYLES
    reasoning_depth: int | None = None     # 1–5
    tool_policy: str | None = None         # one of VALID_TOOL_POLICIES

    def validate(self) -> None:
        if self.prompt_style is not None and self.prompt_style not in VALID_PROMPT_STYLES:
            raise ValueError(f"prompt_style must be one of {VALID_PROMPT_STYLES}")
        if self.reasoning_depth is not None:
            if not (1 <= self.reasoning_depth <= 5):
                raise ValueError("reasoning_depth must be between 1 and 5")
        if self.tool_policy is not None and self.tool_policy not in VALID_TOOL_POLICIES:
            raise ValueError(f"tool_policy must be one of {VALID_TOOL_POLICIES}")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "action_type": self.action_type,
            "prompt_style": self.prompt_style,
            "reasoning_depth": self.reasoning_depth,
            "tool_policy": self.tool_policy,
        }


# ── USE_TOOL ─────────────────────────────────────────────────────────────────

@dataclass
class UseToolAction:
    """
    Invokes a named tool with the given input string.
    The environment validates that the tool exists and budget is sufficient.
    """
    action_type: Literal[ActionType.USE_TOOL] = ActionType.USE_TOOL
    tool_name: str = ""
    tool_input: str = ""

    def validate(self) -> None:
        if not self.tool_name:
            raise ValueError("tool_name cannot be empty")
        if not isinstance(self.tool_input, str):
            raise ValueError("tool_input must be a string")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "action_type": self.action_type,
            "tool_name": self.tool_name,
            "tool_input": self.tool_input,
        }


# ── SUBMIT_ANSWER ─────────────────────────────────────────────────────────────

@dataclass
class SubmitAnswerAction:
    """
    Submits the agent's final answer for scoring.
    Triggers the grader and terminates the episode (or penalises if over budget).
    """
    action_type: Literal[ActionType.SUBMIT_ANSWER] = ActionType.SUBMIT_ANSWER
    answer: str = ""

    def validate(self) -> None:
        if not isinstance(self.answer, str):
            raise ValueError("answer must be a string")
        if len(self.answer.strip()) == 0:
            raise ValueError("answer cannot be blank")

    def to_dict(self) -> Dict[str, Any]:
        return {"action_type": self.action_type, "answer": self.answer}


# ── Union type ────────────────────────────────────────────────────────────────

Action = Union[ModifyStrategyAction, UseToolAction, SubmitAnswerAction]


def parse_action(d: Dict[str, Any]) -> Action:
    """Deserialises a dict into the correct Action subtype."""
    atype = d.get("action_type")
    if atype == ActionType.MODIFY_STRATEGY:
        return ModifyStrategyAction(
            prompt_style=d.get("prompt_style"),
            reasoning_depth=d.get("reasoning_depth"),
            tool_policy=d.get("tool_policy"),
        )
    elif atype == ActionType.USE_TOOL:
        return UseToolAction(
            tool_name=d.get("tool_name", ""),
            tool_input=d.get("tool_input", ""),
        )
    elif atype == ActionType.SUBMIT_ANSWER:
        return SubmitAnswerAction(answer=d.get("answer", ""))
    else:
        raise ValueError(f"Unknown action_type: {atype}")
