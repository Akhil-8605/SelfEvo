"""
agent/llm_agent.py — LLM-backed Self-Improving Agent for SelfEvo

Uses huggingface_hub InferenceClient (serverless, free tier) or OpenAI-compatible
API to generate answers. Falls back to BaselineAgent heuristics when no token is set.
"""

import logging
import os
import re
from typing import Any, Dict, List, Optional, Tuple

from env.environment import SelfImprovingAgentEnv
from env.actions import ModifyStrategyAction, SubmitAnswerAction, UseToolAction
from env.state import EnvironmentState, Difficulty, TaskType
from agent.strategy import recommend_strategy
from agent.baseline_agent import BaselineAgent

logger = logging.getLogger(__name__)

# ── Supported free HF models (serverless inference) ──────────────────────────
HF_MODELS = {
    "Qwen2.5-72B (Best)": "Qwen/Qwen2.5-72B-Instruct",
    "Llama-3.3-70B": "meta-llama/Llama-3.3-70B-Instruct",
    "Mistral-7B": "mistralai/Mistral-7B-Instruct-v0.3",
    "Qwen2.5-7B (Fast)": "Qwen/Qwen2.5-7B-Instruct",
    "Phi-3.5-mini (Fast)": "microsoft/Phi-3.5-mini-instruct",
    "Gemma-2-9B": "google/gemma-2-9b-it",
}
DEFAULT_MODEL_LABEL = "Qwen2.5-72B (Best)"


def _build_prompt(state: EnvironmentState, prompt_style: str, depth: int,
                  tool_context: str = "") -> str:
    """Build a task prompt based on current strategy settings."""

    style_prefix = {
        "direct": "Answer concisely and directly.",
        "chain_of_thought": (
            "Think step by step. Show your reasoning, then give the final answer "
            "on its own line starting with 'Answer:'."
        ),
        "few_shot": (
            "Here are examples of how to solve problems:\n"
            "Q: What is 3 × 4? A: 12\n"
            "Q: Who wrote Romeo and Juliet? A: Shakespeare\n\n"
            "Now solve the following step by step, ending with 'Answer: <answer>'."
        ),
    }.get(prompt_style, "Answer concisely and directly.")

    depth_hint = ""
    if depth >= 3:
        depth_hint = " Use deep, multi-step analysis."
    elif depth >= 2:
        depth_hint = " Think carefully before answering."

    tool_section = f"\n\nRelevant context from tools:\n{tool_context}\n" if tool_context else ""

    system = (
        f"You are a precise problem-solving AI. {style_prefix}{depth_hint} "
        "Your final answer must be a single concise value — a number, a name, or a short phrase. "
        "Do not add explanations after the final answer."
    )

    user = (
        f"Task: {state.task}"
        f"{tool_section}\n\n"
        "Give only the final answer (one number, word, or short phrase)."
    )

    return system, user


def _extract_answer(text: str) -> str:
    """Extract the clean final answer from LLM output."""
    # Look for explicit "Answer:" pattern
    for line in text.strip().split("\n"):
        if line.lower().startswith("answer:"):
            return line[7:].strip()

    # Last non-empty line
    lines = [l.strip() for l in text.strip().split("\n") if l.strip()]
    if lines:
        last = lines[-1]
        # Remove trailing punctuation
        last = re.sub(r"[.!?]+$", "", last).strip()
        # If it's short enough, it's likely the answer
        if len(last) < 200:
            return last

    return text.strip()[:200]


class LLMAgent:
    """
    Self-improving agent backed by an LLM via HuggingFace InferenceClient.

    Falls back gracefully to rule-based BaselineAgent when no token is provided.
    """

    def __init__(
        self,
        seed: int = 42,
        hf_token: str = "",
        model_label: str = DEFAULT_MODEL_LABEL,
        max_attempts: int = 4,
    ):
        self.seed = seed
        self.hf_token = hf_token.strip()
        self.model_id = HF_MODELS.get(model_label, HF_MODELS[DEFAULT_MODEL_LABEL])
        self.max_attempts = max_attempts
        self.history: List[Dict] = []
        self._client = None
        self._llm_available = False

        if self.hf_token:
            try:
                from huggingface_hub import InferenceClient
                self._client = InferenceClient(
                    model=self.model_id,
                    token=self.hf_token,
                )
                self._llm_available = True
                logger.info("LLM agent: using %s", self.model_id)
            except Exception as e:
                logger.warning("Could not init InferenceClient: %s — falling back to heuristics", e)

        # Fallback
        self._fallback = BaselineAgent(seed=seed, max_attempts=max_attempts)

    # ── Main entry ────────────────────────────────────────────────────────────

    def run_episode(
        self, env: SelfImprovingAgentEnv, task_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """Run a full episode using LLM if available."""
        if not self._llm_available:
            result = self._fallback.run_episode(env, task_id=task_id)
            self.history = self._fallback.history
            result["model_used"] = "heuristic"
            return result

        state = env.reset(task_id=task_id)
        self.history = []
        done = False
        total_reward = 0.0
        attempt_num = 0
        tool_context = ""

        logger.info("=== LLM Episode: %s [%s] ===", state.task_id, state.difficulty.value)

        while not done and attempt_num < self.max_attempts:
            attempt_num += 1
            logger.info("--- Attempt %d ---", attempt_num)

            # 1. Strategy modification
            if state.previous_attempts:
                new_strat = recommend_strategy(
                    current=state.current_strategy,
                    attempts=state.previous_attempts,
                    difficulty=state.difficulty,
                    budget_remaining=state.budget_remaining,
                )
                if new_strat:
                    action = ModifyStrategyAction(
                        prompt_style=new_strat.prompt_style,
                        reasoning_depth=new_strat.reasoning_depth,
                        tool_policy=new_strat.tool_policy,
                    )
                    state, r, done, info = env.step(action)
                    self._record(action, r, info)
                    total_reward += r
                    if done:
                        break

            # 2. Tool use
            if not done and self._should_use_tool(state, attempt_num):
                tool_action = self._fallback._pick_tool_action(state)
                if tool_action:
                    state, r, done, info = env.step(tool_action)
                    self._record(tool_action, r, info)
                    total_reward += r
                    # Capture tool output for LLM context
                    tr = info.get("tool_result", {})
                    if tr.get("success"):
                        tool_context = f"[{tr.get('tool_name','')}]: {str(tr.get('output',''))[:500]}"
                    if done:
                        break

            # 3. LLM answer generation
            if not done:
                answer = self._llm_answer(state, tool_context)
                submit = SubmitAnswerAction(answer=answer)
                state, r, done, info = env.step(submit)
                self._record(submit, r, info)
                total_reward += r
                tool_context = ""  # reset context after submission

                accuracy = info.get("accuracy", 0.0)
                logger.info("Attempt %d: answer=%r accuracy=%.2f", attempt_num, answer[:60], accuracy)
                if accuracy >= 0.9:
                    break

        summary = {
            "task_id": state.task_id,
            "difficulty": state.difficulty.value,
            "steps": state.step_count,
            "best_score": state.best_score(),
            "total_reward": round(total_reward, 4),
            "budget_used": round(state.total_cost_used(), 4),
            "budget_total": state.budget_total,
            "strategy_final": state.current_strategy.to_dict(),
            "attempts": len(state.previous_attempts),
            "model_used": self.model_id if self._llm_available else "heuristic",
        }
        logger.info("Episode summary: %s", summary)
        return summary

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _llm_answer(self, state: EnvironmentState, tool_context: str = "") -> str:
        """Call the LLM and extract its answer."""
        try:
            system_msg, user_msg = _build_prompt(
                state,
                state.current_strategy.prompt_style,
                state.current_strategy.reasoning_depth,
                tool_context,
            )
            response = self._client.chat_completion(
                messages=[
                    {"role": "system", "content": system_msg},
                    {"role": "user", "content": user_msg},
                ],
                max_tokens=512,
                temperature=0.1,
            )
            raw = response.choices[0].message.content
            answer = _extract_answer(raw)
            logger.info("LLM raw: %s | extracted: %s", raw[:100], answer)
            return answer
        except Exception as e:
            logger.warning("LLM call failed: %s — using heuristic fallback", e)
            return self._fallback._generate_answer(state)

    def _should_use_tool(self, state: EnvironmentState, attempt_num: int) -> bool:
        policy = state.current_strategy.tool_policy
        if policy == "none":
            return False
        if policy == "aggressive":
            return True
        if state.previous_attempts and state.previous_attempts[-1].score < 0.5:
            return True
        if state.difficulty == Difficulty.HARD and attempt_num >= 2:
            return True
        return False

    def _record(self, action, reward: float, info: Dict) -> None:
        self.history.append({"action": action.to_dict(), "reward": reward, "info": info})
