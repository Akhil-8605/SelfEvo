"""
State schema for the Self-Improving Tool-Optimizing Agent Environment.
Defines all typed data structures used to represent environment state.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any
from enum import Enum


class TaskType(str, Enum):
    MATH = "math"
    REASONING = "reasoning"
    CODING = "coding"


class Difficulty(str, Enum):
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


@dataclass
class Strategy:
    """Represents the agent's current reasoning strategy."""
    prompt_style: str = "direct"           # direct | chain_of_thought | decompose | few_shot
    reasoning_depth: int = 1               # 1 (shallow) to 5 (deep)
    tool_policy: str = "none"              # none | as_needed | aggressive

    def to_dict(self) -> Dict[str, Any]:
        return {
            "prompt_style": self.prompt_style,
            "reasoning_depth": self.reasoning_depth,
            "tool_policy": self.tool_policy,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Strategy":
        return cls(
            prompt_style=d.get("prompt_style", "direct"),
            reasoning_depth=d.get("reasoning_depth", 1),
            tool_policy=d.get("tool_policy", "none"),
        )


@dataclass
class ToolSpec:
    """Describes an available tool and its cost."""
    name: str
    description: str
    cost: float          # budget units consumed per call

    def to_dict(self) -> Dict[str, Any]:
        return {"name": self.name, "description": self.description, "cost": self.cost}


@dataclass
class Attempt:
    """Records one answer attempt by the agent."""
    step: int
    answer: str
    score: float
    strategy_snapshot: Dict[str, Any]
    tools_used: List[str]
    cost_incurred: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "step": self.step,
            "answer": self.answer,
            "score": self.score,
            "strategy_snapshot": self.strategy_snapshot,
            "tools_used": self.tools_used,
            "cost_incurred": self.cost_incurred,
        }


@dataclass
class EnvironmentState:
    """Complete snapshot of the environment at any point in time."""
    task: str
    task_id: str
    task_type: TaskType
    difficulty: Difficulty
    current_strategy: Strategy
    available_tools: List[ToolSpec]
    budget_remaining: float
    budget_total: float
    previous_attempts: List[Attempt] = field(default_factory=list)
    step_count: int = 0
    done: bool = False
    info: Dict[str, Any] = field(default_factory=dict)

    def best_score(self) -> float:
        """Returns the highest score achieved so far. 0.5 if none yet."""
        if not self.previous_attempts:
            return 0.5   # neutral — never 0.0 or 1.0
        return max(a.score for a in self.previous_attempts)

    def total_cost_used(self) -> float:
        return self.budget_total - self.budget_remaining

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task": self.task,
            "task_id": self.task_id,
            "task_type": self.task_type.value,
            "difficulty": self.difficulty.value,
            "current_strategy": self.current_strategy.to_dict(),
            "available_tools": [t.to_dict() for t in self.available_tools],
            "budget_remaining": round(self.budget_remaining, 4),
            "budget_total": self.budget_total,
            "previous_attempts": [a.to_dict() for a in self.previous_attempts],
            "step_count": self.step_count,
            "done": self.done,
            "best_score": self.best_score(),
            "info": self.info,
        }
