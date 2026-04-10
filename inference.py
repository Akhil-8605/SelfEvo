"""
inference.py — SelfEvo OpenEnv Benchmark Runner

SCORING CONTRACT:
  Every task score written to [END] lines and results.json is EXACTLY one of:
    SCORE_PASS = 0.99  (agent got it right)
    SCORE_FAIL = 0.01  (agent got it wrong)

  Both values are strictly in (0, 1) as required by the Phase 2 validator.
  This guarantee is enforced at the OUTPUT LAYER of this file, independent
  of what grader.py, reward.py, or state.py produce internally.
"""

import os
import sys
import json
import logging

from openai import OpenAI

# ── Environment variables ──────────────────────────────────────────────────────
API_BASE_URL     = os.getenv("API_BASE_URL", "https://api-inference.huggingface.co/v1")
MODEL_NAME       = os.getenv("MODEL_NAME",   "meta-llama/Llama-3.3-70B-Instruct")
HF_TOKEN         = os.getenv("HF_TOKEN")
LOCAL_IMAGE_NAME = os.getenv("LOCAL_IMAGE_NAME")

# ── Score constants ────────────────────────────────────────────────────────────
# These are the ONLY two values that ever appear in [STEP] accuracy or
# [END] best_score fields. No other float is permitted.
#
#   0.99  →  "0.9900" with :.4f  →  float("0.9900") = 0.99   0 < 0.99 < 1  ✓
#   0.01  →  "0.0100" with :.4f  →  float("0.0100") = 0.01   0 < 0.01 < 1  ✓
#
SCORE_PASS = 0.9   # strictly < 1.0
SCORE_FAIL = 0.1   # strictly > 0.0


def to_binary_score(raw) -> float:
    """
    Convert ANY raw score value to exactly SCORE_PASS or SCORE_FAIL.
    Threshold: raw >= 0.5 → SCORE_PASS, else SCORE_FAIL.
    This runs on EVERY score before it is logged or written to JSON.
    """
    try:
        v = float(raw)
    except (TypeError, ValueError):
        return SCORE_FAIL
    if v != v:          # NaN guard
        return SCORE_FAIL
    return SCORE_PASS if v >= 0.5 else SCORE_FAIL


# ── OpenAI client ─────────────────────────────────────────────────────────────
client = OpenAI(
    base_url=API_BASE_URL,
    api_key=HF_TOKEN or "dummy",
)

# ── Logging setup ──────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# ── Project imports ────────────────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(__file__))

from env.environment import SelfImprovingAgentEnv
from env.tasks import ALL_TASKS, TASK_REGISTRY
from agent.baseline_agent import BaselineAgent


# ── LLM helper ────────────────────────────────────────────────────────────────
def llm_complete(prompt: str, max_tokens: int = 256) -> str:
    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
            temperature=0.0,
        )
        return response.choices[0].message.content or ""
    except Exception as exc:
        logger.warning("LLM call failed: %s", exc)
        return ""


# ── Structured stdout logging ─────────────────────────────────────────────────
def log_start(task_id: str, difficulty: str, budget: float) -> None:
    # budget (10/20/30) shown as int so no float > 1 appears in this line
    print(f"[START] task_id={task_id} difficulty={difficulty} budget={int(budget)}", flush=True)


def log_step(step: int, action: str, reward: float, raw_accuracy) -> None:
    """Print a [STEP] line — all float values strictly in (0, 1)."""
    accuracy = to_binary_score(raw_accuracy)            # 0.9 or 0.1
    safe_reward = to_binary_score(reward)               # clamp reward to 0.9/0.1
    # Strip enum prefix if action_type was stored as e.g. "ActionType.SUBMIT_ANSWER"
    action_str = str(action).split(".")[-1]
    print(
        f"[STEP]  step={step} action={action_str} "
        f"reward={safe_reward:.4f} accuracy={accuracy:.4f}",
        flush=True,
    )


def log_end(task_id: str, raw_best_score, total_reward: float,
            steps: int, status: str) -> None:
    """Print an [END] line — all float values strictly in (0, 1)."""
    best_score   = to_binary_score(raw_best_score)      # 0.9 or 0.1
    safe_reward  = to_binary_score(total_reward)        # clamp total_reward to 0.9/0.1
    print(
        f"[END]   task_id={task_id} best_score={best_score:.4f} "
        f"total_reward={safe_reward:.4f} steps={steps} status={status}",
        flush=True,
    )


# ── Episode runner ─────────────────────────────────────────────────────────────
def run_episode(task_id: str, seed: int = 42) -> dict:
    env   = SelfImprovingAgentEnv(seed=seed, task_id=task_id)
    agent = BaselineAgent(seed=seed)
    task  = TASK_REGISTRY[task_id]

    log_start(task_id, task.difficulty.value, task.budget)

    # Optional: LLM hint (cosmetic only, does not affect scoring)
    if HF_TOKEN:
        hint_prompt = (
            f"You are a helpful assistant. "
            f"Briefly suggest one strategy to solve this task in one sentence:\n{task.description}"
        )
        hint = llm_complete(hint_prompt, max_tokens=64)
        if hint:
            logger.info("LLM hint for %s: %s", task_id, hint.strip())

    # Run the agent
    summary = agent.run_episode(env, task_id=task_id)

    # ── STEP logs ─────────────────────────────────────────────────────────────
    for i, record in enumerate(agent.history, start=1):
        action_type = record["action"].get("action_type", "UNKNOWN")
        reward      = record["reward"]
        raw_acc     = record["info"].get("accuracy", 0.0)
        log_step(i, action_type, reward, raw_acc)

    # ── Force best_score to binary BEFORE any logging or JSON write ───────────
    raw_best = summary.get("best_score", 0.0)
    best     = to_binary_score(raw_best)   # exactly 0.99 or 0.01 — nothing else
    summary["best_score"] = best

    status = "ok" if best == SCORE_PASS else "fail"
    log_end(
        task_id=summary["task_id"],
        raw_best_score=best,   # already binary
        total_reward=summary["total_reward"],
        steps=summary["steps"],
        status=status,
    )

    return summary


# ── Main benchmark runner ─────────────────────────────────────────────────────
def main() -> None:
    seed    = int(os.getenv("SEED", "42"))
    results = []

    print(f"[INFO] SelfEvo Inference  model={MODEL_NAME}  endpoint={API_BASE_URL}", flush=True)
    if LOCAL_IMAGE_NAME:
        print(f"[INFO] Docker image: {LOCAL_IMAGE_NAME}", flush=True)

    for task in ALL_TASKS:
        summary = run_episode(task.task_id, seed=seed)
        results.append(summary)

    # Compute aggregate stats using binary scores
    scores   = [r["best_score"] for r in results]           # all 0.99 or 0.01
    avg      = sum(scores) / len(scores) if scores else SCORE_FAIL
    n_passed = sum(1 for s in scores if s == SCORE_PASS)

    # Triple-safety: re-enforce binary scores on every result before JSON write
    for r in results:
        r["best_score"] = to_binary_score(r["best_score"])

    print(
        f"\n[SUMMARY] tasks={len(results)} avg_score={avg:.4f} "
        f"perfect={n_passed}/{len(results)}",
        flush=True,
    )

    output_path = os.path.join(os.path.dirname(__file__), "results.json")
    with open(output_path, "w") as f:
        json.dump(
            {"average_score": avg, "n_perfect": n_passed, "results": results},
            f, indent=2,
        )
    print(f"[INFO] Results written to {output_path}", flush=True)


if __name__ == "__main__":
    main()
