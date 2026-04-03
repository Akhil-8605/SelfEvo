"""
Main OpenEnv environment: Self-Improving Tool-Optimizing Agent Environment.

Implements the three core OpenEnv methods:
  - reset()  → EnvironmentState
  - step(action) → (EnvironmentState, float, bool, dict)
  - state()  → EnvironmentState
"""

import json
import logging
import random
import time
from typing import Any, Dict, List, Optional, Tuple

from env.actions import (
    Action, ActionType, ModifyStrategyAction,
    SubmitAnswerAction, UseToolAction,
)
from env.reward import compute_reward, RewardBreakdown
from env.state import (
    Attempt, Difficulty, EnvironmentState, Strategy, TaskType, ToolSpec,
)
from env.tasks import ALL_TASKS, Task, get_task
from env.tools import all_tools, get_tool

logger = logging.getLogger(__name__)


class SelfImprovingAgentEnv:
    """
    OpenEnv-compliant environment.

    The agent must:
      1. Observe the current task.
      2. Optionally modify its reasoning strategy.
      3. Optionally use tools (consuming budget).
      4. Submit an answer for scoring.

    The episode ends when:
      - A SUBMIT_ANSWER action is taken, OR
      - The budget runs out (forced termination with score=0).
    """

    MAX_STEPS: int = 20
    LOG_FILE: str = "logs/env_log.jsonl"

    def __init__(self, seed: int = 42, task_id: Optional[str] = None):
        self.seed = seed
        self._rng = random.Random(seed)
        self._task_id = task_id
        self._current_task: Optional[Task] = None
        self._state: Optional[EnvironmentState] = None
        self._tool_results: List[Dict[str, Any]] = []  # accumulated this episode
        self._log_records: List[Dict[str, Any]] = []

        import os
        os.makedirs("logs", exist_ok=True)

    # ── Public OpenEnv interface ──────────────────────────────────────────────

    def reset(self, task_id: Optional[str] = None) -> EnvironmentState:
        """
        Reset the environment to the start of a new episode.
        Returns the initial EnvironmentState.
        """
        chosen_id = task_id or self._task_id
        if chosen_id:
            task = get_task(chosen_id)
            if task is None:
                raise ValueError(f"Unknown task_id: {chosen_id}")
        else:
            # Pick a random task using the seeded RNG for reproducibility
            task = self._rng.choice(ALL_TASKS)

        self._current_task = task
        self._tool_results = []

        tools = [
            ToolSpec(name=t.name, description=t.description, cost=t.cost)
            for t in all_tools()
        ]

        self._state = EnvironmentState(
            task=task.description,
            task_id=task.task_id,
            task_type=task.task_type,
            difficulty=task.difficulty,
            current_strategy=Strategy(),
            available_tools=tools,
            budget_remaining=task.budget,
            budget_total=task.budget,
        )

        self._log_event("reset", {"task_id": task.task_id, "budget": task.budget})
        logger.info("Environment reset. Task: %s", task.task_id)
        return self._state

    def step(self, action: Action) -> Tuple[EnvironmentState, float, bool, Dict]:
        """
        Apply an action and advance the environment.

        Returns
        -------
        state    : updated EnvironmentState
        reward   : scalar reward for this step
        done     : whether the episode has ended
        info     : dict with extra diagnostics
        """
        if self._state is None or self._current_task is None:
            raise RuntimeError("Call reset() before step().")

        if self._state.done:
            raise RuntimeError("Episode is finished. Call reset() to start a new one.")

        action.validate()
        self._state.step_count += 1
        info: Dict[str, Any] = {"action_type": action.action_type}
        reward = 0.0

        # ── Budget exhaustion guard ──────────────────────────────────────────
        if self._state.budget_remaining <= 0 and action.action_type != ActionType.SUBMIT_ANSWER:
            logger.warning("Budget exhausted — forcing episode termination.")
            self._state.done = True
            info["forced_termination"] = "budget_exhausted"
            self._log_event("forced_termination", info)
            return self._state, -0.5, True, info

        # ── Step limit guard ─────────────────────────────────────────────────
        if self._state.step_count > self.MAX_STEPS:
            logger.warning("Step limit exceeded.")
            self._state.done = True
            info["forced_termination"] = "step_limit"
            return self._state, -0.3, True, info

        # ── Dispatch action ──────────────────────────────────────────────────
        if action.action_type == ActionType.MODIFY_STRATEGY:
            reward, info = self._handle_modify_strategy(action, info)

        elif action.action_type == ActionType.USE_TOOL:
            reward, info = self._handle_use_tool(action, info)

        elif action.action_type == ActionType.SUBMIT_ANSWER:
            reward, info = self._handle_submit_answer(action, info)
            self._state.done = True

        self._log_event("step", {
            "step": self._state.step_count,
            "action": action.to_dict(),
            "reward": reward,
            "done": self._state.done,
            "info": info,
        })

        return self._state, reward, self._state.done, info

    def state(self) -> EnvironmentState:
        """Return the current environment state (read-only snapshot)."""
        if self._state is None:
            raise RuntimeError("Call reset() first.")
        return self._state

    # ── Action handlers ───────────────────────────────────────────────────────

    def _handle_modify_strategy(
        self, action: ModifyStrategyAction, info: Dict
    ) -> Tuple[float, Dict]:
        s = self._state.current_strategy
        changes = {}
        if action.prompt_style is not None and action.prompt_style != s.prompt_style:
            changes["prompt_style"] = (s.prompt_style, action.prompt_style)
            s.prompt_style = action.prompt_style
        if action.reasoning_depth is not None and action.reasoning_depth != s.reasoning_depth:
            changes["reasoning_depth"] = (s.reasoning_depth, action.reasoning_depth)
            s.reasoning_depth = action.reasoning_depth
        if action.tool_policy is not None and action.tool_policy != s.tool_policy:
            changes["tool_policy"] = (s.tool_policy, action.tool_policy)
            s.tool_policy = action.tool_policy

        logger.info("Strategy modified: %s", changes)
        info["strategy_changes"] = changes
        # Small positive reward for meaningful strategy changes
        reward = 0.01 * len(changes)
        return reward, info

    def _handle_use_tool(
        self, action: UseToolAction, info: Dict
    ) -> Tuple[float, Dict]:
        tool = get_tool(action.tool_name)
        if tool is None:
            info["error"] = f"Unknown tool: {action.tool_name}"
            logger.warning("Unknown tool: %s", action.tool_name)
            return -0.1, info

        if tool.cost > self._state.budget_remaining:
            info["error"] = "Insufficient budget for this tool"
            logger.warning("Tool %s costs %.2f but only %.2f remaining",
                           tool.name, tool.cost, self._state.budget_remaining)
            return -0.05, info

        result = tool.run(action.tool_input)
        self._state.budget_remaining -= result.cost
        self._tool_results.append(result.to_dict())

        info["tool_result"] = result.to_dict()
        self._state.info["last_tool_result"] = result.to_dict()
        logger.info("Tool %s used. Cost=%.2f. Success=%s", tool.name, result.cost, result.success)
        # Neutral reward — tool usage evaluated holistically at SUBMIT time
        return 0.0, info

    def _handle_submit_answer(
        self, action: SubmitAnswerAction, info: Dict
    ) -> Tuple[float, Dict]:
        task = self._current_task
        accuracy = task.grader.score(action.answer)
        prev_best = self._state.best_score()

        rb: RewardBreakdown = compute_reward(
            accuracy_score=accuracy,
            previous_best=prev_best,
            budget_total=self._state.budget_total,
            budget_remaining=self._state.budget_remaining,
            step_count=self._state.step_count,
            max_steps=self.MAX_STEPS,
        )

        attempt = Attempt(
            step=self._state.step_count,
            answer=action.answer,
            score=accuracy,
            strategy_snapshot=self._state.current_strategy.to_dict(),
            tools_used=[r["tool_name"] for r in self._tool_results],
            cost_incurred=self._state.budget_total - self._state.budget_remaining,
        )
        self._state.previous_attempts.append(attempt)

        info.update({
            "accuracy": accuracy,
            "reward_breakdown": rb.to_dict(),
            "expected": task.grader.expected,
        })
        logger.info(
            "Answer submitted. Accuracy=%.2f Reward=%.4f", accuracy, rb.total
        )
        return rb.total, info

    # ── Logging ───────────────────────────────────────────────────────────────

    def _log_event(self, event_type: str, data: Dict) -> None:
        record = {
            "timestamp": time.time(),
            "event": event_type,
            "task_id": self._state.task_id if self._state else None,
            "step": self._state.step_count if self._state else 0,
            **data,
        }
        self._log_records.append(record)
        try:
            with open(self.LOG_FILE, "a") as f:
                f.write(json.dumps(record) + "\n")
        except OSError:
            pass  # Don't crash if log file unavailable
