"""
app/app.py — Gradio UI for the Self-Improving Tool-Optimizing Agent Environment.

Provides an interactive step-by-step visualization of the agent's behaviour:
  - Task display
  - Strategy evolution
  - Tool usage and cost tracking
  - Live step log
  - Final score
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import time
import json
import logging
import threading
import gradio as gr

from env.environment import SelfImprovingAgentEnv
from env.tasks import ALL_TASKS, TASK_REGISTRY, Task
from env.state import TaskType, Difficulty
from env.grader import Grader
from agent.baseline_agent import BaselineAgent

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# ── Bootstrap open-source datasets in background thread ───────────────────────
def _bootstrap_data():
    try:
        from data.loader import load_all
        results = load_all()  # downloads if not cached
        kb_size = results.get("knowledge_base", {}).get("total", 0)
        logger.info("Data bootstrap complete — %d KB entries loaded.", kb_size)
    except Exception as exc:
        logger.warning("Data bootstrap failed (run data/loader.py manually): %s", exc)

_bootstrap_thread = threading.Thread(target=_bootstrap_data, daemon=True)
_bootstrap_thread.start()

TASK_CHOICES = [f"{t.task_id}  [{t.difficulty.value}]" for t in ALL_TASKS]
TASK_ID_MAP = {f"{t.task_id}  [{t.difficulty.value}]": t.task_id for t in ALL_TASKS}


def run_full_episode(task_mode: str, task_display: str, custom_desc: str, custom_expected: str, custom_type: str, custom_output_type: str, custom_budget: float, seed: float):
    """Runs a complete episode and returns formatted display strings."""
    try:
        if seed is None or int(seed) < 0:
            raise ValueError
        seed = int(seed)
    except (TypeError, ValueError):
        raise gr.Error("Seed must be a positive integer. Please correct your input.")

    if task_mode == "Predefined Task":
        if not task_display:
            raise gr.Error("Please select a valid Task.")
            
        task_id = TASK_ID_MAP.get(task_display)
        if not task_id:
            raise gr.Error("Task ID not found. Please select a valid task.")
    else:
        if not custom_desc or not custom_desc.strip():
            raise gr.Error("Custom task description cannot be empty.")
        if not custom_expected or not custom_expected.strip():
            raise gr.Error("Expected answer cannot be empty.")
            
        task_id = f"custom_task_{int(time.time())}"
        t_type = getattr(TaskType, custom_type, TaskType.REASONING)
        
        grader_mode = "numeric" if "num" in custom_output_type.lower() else "fuzzy"
        
        new_task = Task(
            task_id=task_id,
            description=custom_desc.strip(),
            task_type=t_type,
            difficulty=Difficulty.MEDIUM,
            grader=Grader(expected=custom_expected.strip(), mode=grader_mode),
            budget=float(custom_budget),
            tags=["custom"]
        )
        TASK_REGISTRY[task_id] = new_task

    env = SelfImprovingAgentEnv(seed=seed, task_id=task_id)
    agent = BaselineAgent(seed=seed)
    summary = agent.run_episode(env, task_id=task_id)
    state = env.state()

    # ── Task info ─────────────────────────────────────────────────────────────
    task = TASK_REGISTRY[state.task_id]
    task_info = (
        f"**Task ID:** `{state.task_id}`\n\n"
        f"**Type:** {state.task_type.value.upper()}  |  "
        f"**Difficulty:** {state.difficulty.value.upper()}  |  "
        f"**Budget:** {state.budget_total}\n\n"
        f"**Question:**\n> {state.task}\n\n"
        f"**Expected Answer:** `{task.grader.expected}`"
    )

    # ── Step-by-step log ──────────────────────────────────────────────────────
    log_lines = []
    for i, record in enumerate(agent.history, 1):
        action = record["action"]
        atype = action.get("action_type", "?")
        reward = record["reward"]
        info = record["info"]

        line = f"### Step {i} — `{atype}`\n"
        if atype == "MODIFY_STRATEGY":
            changes = info.get("strategy_changes", {})
            line += f"- Changes: `{json.dumps(changes)}`\n"
        elif atype == "USE_TOOL":
            tr = info.get("tool_result", {})
            line += (
                f"- Tool: `{tr.get('tool_name', '?')}`  "
                f"Cost: `{tr.get('cost', 0)}`  "
                f"Success: `{tr.get('success', '?')}`\n"
                f"- Output: `{str(tr.get('output', ''))[:120]}`\n"
            )
        elif atype == "SUBMIT_ANSWER":
            line += (
                f"- Answer: `{action.get('answer', '')[:80]}`\n"
                f"- Accuracy: `{info.get('accuracy', 0):.2f}`\n"
                f"- Reward breakdown: `{json.dumps(info.get('reward_breakdown', {}))}`\n"
            )
        line += f"- **Step reward:** `{reward:+.4f}`\n"
        log_lines.append(line)

    step_log = "\n---\n".join(log_lines) if log_lines else "_No steps recorded._"

    # ── Strategy evolution ────────────────────────────────────────────────────
    strat_lines = ["| Attempt | Prompt Style | Depth | Tool Policy | Score |", "|---|---|---|---|---|"]
    for attempt in state.previous_attempts:
        s = attempt.strategy_snapshot
        strat_lines.append(
            f"| {attempt.step} | {s['prompt_style']} | {s['reasoning_depth']} | {s['tool_policy']} | {attempt.score:.2f} |"
        )
    strategy_table = "\n".join(strat_lines)

    # ── Final summary ─────────────────────────────────────────────────────────
    score_emoji = "🏆" if summary["best_score"] >= 0.9 else ("⚠️" if summary["best_score"] >= 0.5 else "❌")
    final_summary = (
        f"## {score_emoji} Episode Complete\n\n"
        f"| Metric | Value |\n|---|---|\n"
        f"| Best Score | `{summary['best_score']:.4f}` |\n"
        f"| Total Reward | `{summary['total_reward']:.4f}` |\n"
        f"| Steps Taken | `{summary['steps']}` |\n"
        f"| Budget Used | `{summary['budget_used']} / {summary['budget_total']}` |\n"
        f"| Attempts | `{summary['attempts']}` |\n"
        f"| Final Strategy | `{json.dumps(summary['strategy_final'])}` |\n"
    )

    return task_info, step_log, strategy_table, final_summary


def run_benchmark(seed: float):
    """Runs evaluation across all tasks and returns a summary table."""
    try:
        if seed is None or int(seed) < 0:
            raise ValueError
        seed = int(seed)
    except (TypeError, ValueError):
        raise gr.Error("Seed must be a positive integer. Please correct your input.")
        
    rows = ["| Task ID | Difficulty | Score | Steps | Budget Used |", "|---|---|---|---|---|"]
    overall_scores = []

    for task in ALL_TASKS:
        env = SelfImprovingAgentEnv(seed=seed, task_id=task.task_id)
        agent = BaselineAgent(seed=seed)
        s = agent.run_episode(env, task_id=task.task_id)
        overall_scores.append(s["best_score"])
        emoji = "✅" if s["best_score"] >= 0.9 else ("⚠️" if s["best_score"] >= 0.5 else "❌")
        rows.append(
            f"| {emoji} {s['task_id']} | {s['difficulty']} | `{s['best_score']:.2f}` | {s['steps']} | {s['budget_used']}/{s['budget_total']} |"
        )

    avg = sum(overall_scores) / len(overall_scores) if overall_scores else 0
    rows.append(f"| **AVERAGE** | — | **`{avg:.3f}`** | — | — |")
    return "\n".join(rows)


# ── Gradio UI ─────────────────────────────────────────────────────────────────

with gr.Blocks(title="SelfEvo") as demo:
    gr.Markdown(
        """
        # 🤖 SelfEvo: Self-Improving Agent Environment
        *An advanced, aesthetic OpenEnv-compliant benchmark where an AI agent iteratively refines its logic, utilizes external tools, and self-improves under budget constraints.*
        """
    )

    with gr.Tabs():

        # ── Single Episode Tab ─────────────────────────────────────────────────
        with gr.TabItem("▶ Run Episode"):
            with gr.Row():
                with gr.Column(scale=1):
                    task_mode = gr.Radio(
                        choices=["Predefined Task", "Custom Task"], 
                        value="Predefined Task", 
                        label="Task Selection Mode"
                    )
                    
                    with gr.Group(visible=True) as predefined_group:
                        task_picker = gr.Dropdown(
                            choices=TASK_CHOICES,
                            value=TASK_CHOICES[0],
                            label="Select Predefined Task",
                            info="Choose a reasoning or coding task for the agent."
                        )
                    
                    with gr.Group(visible=False) as custom_group:
                        custom_desc = gr.Textbox(lines=2, label="Task Description", placeholder="E.g., What is the capital of France?")
                        custom_expected = gr.Textbox(lines=1, label="Expected Answer", placeholder="E.g., Paris")
                        with gr.Row():
                            custom_type = gr.Dropdown(choices=["REASONING", "MATH", "CODING"], value="REASONING", label="Task Type")
                            custom_output_type = gr.Dropdown(choices=["String (Fuzzy Match)", "Number (Exact/Tolerance)"], value="String (Fuzzy Match)", label="Output Type")
                            custom_budget = gr.Number(value=20.0, label="Budget", precision=1)

                    seed_input = gr.Number(value=42, label="Random Seed", precision=0, info="Must be a positive integer.")
                    run_btn = gr.Button("Run Episode", variant="primary")

                with gr.Column(scale=2):
                    task_display = gr.Markdown(label="Task Info", value="_Select a task and click Run._")

            final_display = gr.Markdown(value="")

            with gr.Accordion("🔄 Step-by-Step Log", open=False):
                step_log_display = gr.Markdown(value="_Logs will appear here after the run._")

            with gr.Accordion("📈 Strategy Evolution", open=False):
                strategy_display = gr.Markdown(value="_Strategy data will appear here after the run._")

            def toggle_mode(mode):
                is_predefined = (mode == "Predefined Task")
                return gr.update(visible=is_predefined), gr.update(visible=not is_predefined)
                
            task_mode.change(
                fn=toggle_mode,
                inputs=task_mode,
                outputs=[predefined_group, custom_group]
            )

            run_btn.click(
                fn=run_full_episode,
                inputs=[
                    task_mode, task_picker, 
                    custom_desc, custom_expected, custom_type, custom_output_type, custom_budget, 
                    seed_input
                ],
                outputs=[task_display, step_log_display, strategy_display, final_display],
            )

        # ── Benchmark Tab ──────────────────────────────────────────────────────
        with gr.TabItem("📊 Full Benchmark"):
            bench_seed = gr.Number(value=42, label="Seed", precision=0)
            bench_btn = gr.Button("Run All Tasks", variant="primary")
            bench_out = gr.Markdown(value="_Click to run the full benchmark._")
            bench_btn.click(fn=run_benchmark, inputs=[bench_seed], outputs=[bench_out])

        # ── About Tab ─────────────────────────────────────────────────────────
        with gr.TabItem("ℹ️ About"):
            gr.Markdown(
                """
## Project SelfEvo Logic & Overview

**SelfEvo** is an advanced AI agent environment following the OpenEnv protocol. Rather than simply answering a prompt, the agent must creatively **self-improve** through a logical cycle:
1. **Observe & Plan**: The agent starts with a constraint (budget) and a task.
2. **Strategy Modification**: The agent dynamically alters its prompt style, reasoning depth, or tool usage policy.
3. **Tool Execution**: Tools like a calculator, Python sandbox, or search are deployed to gather facts, costing a portion of the budget.
4. **Evaluation & Submission**: The agent submits an answer. It receives a reward based on accuracy, strategy improvement, and remaining budget!

## 📊 Open-Source Datasets (Auto-Downloaded via Hugging Face)

The knowledge base and QA lookup tool are powered by real benchmarks, fetched automatically at startup and cached in `data/`:

| Dataset | License | Domain | Samples |
|---|---|---|---|
| **GSM8K** (Google) | MIT | Grade-school math word problems | 80 |
| **ARC Challenge** (AI2) | CC BY 4.0 | Hard science reasoning questions | 60 |
| **TriviaQA** (UW/Allen AI) | Apache 2.0 | Open-domain trivia Q&A | 80 |
| **LogiQA** | Research | Logical reasoning problems | 40 |

Combined with 50+ curated static facts, the knowledge base grows to **260+ entries** covering CS, math, science, geography, history, and logic.

## Core Protocol
- `reset()` — initialise a new episode
- `step(action)` — apply an action and receive reward
- `state()` — observe the current state

## Action Space
| Action | Description |
|---|---|
| `MODIFY_STRATEGY` | Change prompt style, reasoning depth, or tool policy |
| `USE_TOOL` | Call calculator, Python executor, search, wikipedia, or QA lookup |
| `SUBMIT_ANSWER` | Submit the final answer and receive a score |

## Reward Formula
```
reward = accuracy_score + improvement_bonus - tool_cost_penalty + efficiency_bonus
```

## Task Difficulties
- **Easy** (budget=10): Single-step arithmetic and logic
- **Medium** (budget=20): Multi-step word problems
- **Hard** (budget=30): Cross-domain reasoning + tool use + planning

## Tools
| Tool | Cost | Backed By |
|---|---|---|
| `calculator` | 0.5 | Safe AST evaluator |
| `python_code_executor` | 1.5 | Sandboxed Python |
| `search_tool` | 1.0 | GSM8K + ARC + TriviaQA + LogiQA KB |
| `wikipedia_tool` | 1.5 | Same KB, paragraph-level retrieval |
| `qa_lookup_tool` | 1.0 | Direct QA pair lookup from all datasets |
                """
            )

demo.launch(server_name="localhost", server_port=7860, theme=gr.themes.Ocean(primary_hue="indigo", secondary_hue="blue"))
