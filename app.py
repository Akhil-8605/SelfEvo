"""
app.py — SelfEvo: Combined Gradio UI + OpenEnv REST API

Architecture:
  - FastAPI app with REST endpoints at /reset /step /state /health /tasks
  - Gradio Blocks UI mounted at /ui  (ssr_mode=False — no Node.js process)
  - Launched by uvicorn via Dockerfile:  uvicorn app:app --host 0.0.0.0 --port 7860

REST endpoints are on the same app object and always reachable regardless of
how the Gradio UI is served.
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import time, json, logging, threading
from typing import Any, Dict, Optional

import gradio as gr
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from env.environment import SelfImprovingAgentEnv
from env.tasks import ALL_TASKS, TASK_REGISTRY, Task
from env.state import TaskType, Difficulty
from env.grader import Grader
from env.actions import parse_action
from agent.baseline_agent import BaselineAgent
from agent.llm_agent import LLMAgent, HF_MODELS

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# ── Bootstrap datasets ────────────────────────────────────────────────────────
def _bootstrap():
    try:
        from data.loader import load_all
        r = load_all()
        logger.info("Data bootstrap complete — %d KB entries.", r.get("knowledge_base", {}).get("total", 0))
    except Exception as e:
        logger.warning("Data bootstrap failed: %s", e)

threading.Thread(target=_bootstrap, daemon=True).start()

TASK_CHOICES = [f"{t.task_id}  [{t.difficulty.value}]" for t in ALL_TASKS]
TASK_ID_MAP  = {f"{t.task_id}  [{t.difficulty.value}]": t.task_id for t in ALL_TASKS}
MODEL_CHOICES = list(HF_MODELS.keys())

# ── Session store ─────────────────────────────────────────────────────────────
_sessions: Dict[str, SelfImprovingAgentEnv] = {}

# ── Request models ────────────────────────────────────────────────────────────
class ResetRequest(BaseModel):
    task_id: Optional[str] = None
    seed: int = 42
    session_id: str = "default"

class StepRequest(BaseModel):
    action_type: str
    prompt_style: Optional[str] = None
    reasoning_depth: Optional[int] = None
    tool_policy: Optional[str] = None
    tool_name: Optional[str] = None
    tool_input: Optional[str] = None
    answer: Optional[str] = None
    session_id: str = "default"

# ── FastAPI app ───────────────────────────────────────────────────────────────
app = FastAPI(title="SelfEvo OpenEnv API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.get("/", response_class=HTMLResponse)
def root():
    return HTMLResponse(
        '<html><head><meta http-equiv="refresh" content="0; url=/ui"></head>'
        '<body>Redirecting to <a href="/ui">UI</a>...</body></html>',
        status_code=200,
    )


@app.get("/health")
def health():
    return {"status": "ok", "service": "SelfEvo"}


@app.post("/reset")
def openenv_reset(req: ResetRequest = None):
    if req is None:
        req = ResetRequest()
    try:
        env   = SelfImprovingAgentEnv(seed=req.seed, task_id=req.task_id)
        state = env.reset(task_id=req.task_id)
        _sessions[req.session_id] = env
        logger.info("POST /reset  session=%s task=%s", req.session_id, state.task_id)
        return JSONResponse(content=state.to_dict(), status_code=200)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/step")
def openenv_step(req: StepRequest):
    env = _sessions.get(req.session_id)
    if env is None:
        raise HTTPException(400, f"No session '{req.session_id}'. Call POST /reset first.")
    d: Dict[str, Any] = {"action_type": req.action_type}
    if req.action_type == "MODIFY_STRATEGY":
        d.update({"prompt_style": req.prompt_style, "reasoning_depth": req.reasoning_depth, "tool_policy": req.tool_policy})
    elif req.action_type == "USE_TOOL":
        d.update({"tool_name": req.tool_name or "", "tool_input": req.tool_input or ""})
    elif req.action_type == "SUBMIT_ANSWER":
        d["answer"] = req.answer or ""
    else:
        raise HTTPException(400, f"Unknown action_type: {req.action_type}")
    try:
        action = parse_action(d)
        state, reward, done, info = env.step(action)
        return JSONResponse({"state": state.to_dict(), "reward": round(reward, 6), "done": done, "info": info})
    except (ValueError, RuntimeError) as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        raise HTTPException(500, str(e))


@app.get("/state")
def openenv_state(session_id: str = "default"):
    env = _sessions.get(session_id)
    if env is None:
        raise HTTPException(400, f"No session '{session_id}'. Call POST /reset first.")
    return JSONResponse(env.state().to_dict())


@app.get("/tasks")
def list_tasks():
    return [{"task_id": t.task_id, "task_type": t.task_type.value,
              "difficulty": t.difficulty.value, "budget": t.budget} for t in ALL_TASKS]


# ── Custom CSS (dark premium theme) ──────────────────────────────────────────
CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

/* ── Root variables ── */
:root {
    --bg-primary:    #0d0f17;
    --bg-secondary:  #131726;
    --bg-card:       #1a1f33;
    --bg-card-hover: #1f2540;
    --border:        #2a3050;
    --border-glow:   #4f6ef7;
    --accent:        #4f6ef7;
    --accent-2:      #7c3aed;
    --accent-grad:   linear-gradient(135deg, #4f6ef7 0%, #7c3aed 100%);
    --success:       #10b981;
    --warning:       #f59e0b;
    --danger:        #ef4444;
    --text-primary:  #e8eaf6;
    --text-secondary:#9ba3c4;
    --text-muted:    #5c6487;
    --mono:          'JetBrains Mono', monospace;
    --sans:          'Inter', sans-serif;
    --radius:        12px;
    --radius-sm:     8px;
    --shadow:        0 4px 24px rgba(0,0,0,0.4);
    --shadow-glow:   0 0 24px rgba(79,110,247,0.15);
}

/* ── Global reset ── */
*, *::before, *::after { box-sizing: border-box; }

body, .gradio-container {
    background: var(--bg-primary) !important;
    font-family: var(--sans) !important;
    color: var(--text-primary) !important;
}

.gradio-container {
    max-width: 1280px !important;
    margin: 0 auto !important;
    padding: 0 !important;
}

/* ── Header banner ── */
.selfevo-header {
    background: var(--bg-secondary);
    border-bottom: 1px solid var(--border);
    padding: 24px 32px 20px;
    margin-bottom: 0;
}

.selfevo-header h1 {
    font-size: 2rem;
    font-weight: 700;
    background: var(--accent-grad);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin: 0 0 4px;
    letter-spacing: -0.5px;
}

.selfevo-header p {
    color: var(--text-secondary);
    font-size: 0.9rem;
    margin: 0;
}

/* ── Tabs ── */
.tab-nav {
    background: var(--bg-secondary) !important;
    border-bottom: 1px solid var(--border) !important;
    padding: 0 32px !important;
    gap: 0 !important;
}

.tab-nav button {
    background: transparent !important;
    color: var(--text-secondary) !important;
    border: none !important;
    border-bottom: 2px solid transparent !important;
    padding: 14px 20px !important;
    font-family: var(--sans) !important;
    font-size: 0.875rem !important;
    font-weight: 500 !important;
    border-radius: 0 !important;
    transition: color 0.2s, border-color 0.2s !important;
}

.tab-nav button:hover {
    color: var(--text-primary) !important;
    background: transparent !important;
}

.tab-nav button.selected {
    color: var(--accent) !important;
    border-bottom-color: var(--accent) !important;
    background: transparent !important;
}

/* ── Tab content area ── */
.tabitem {
    padding: 28px 32px !important;
    background: var(--bg-primary) !important;
}

/* ── Cards / Groups ── */
.gr-group, .gr-box, .group-border {
    background: var(--bg-card) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius) !important;
    padding: 20px !important;
    box-shadow: var(--shadow) !important;
    transition: border-color 0.2s !important;
}

.gr-group:hover, .gr-box:hover {
    border-color: var(--border-glow) !important;
}

/* ── Labels ── */
label span, .gr-form > label, fieldset > label {
    color: var(--text-secondary) !important;
    font-size: 0.8rem !important;
    font-weight: 600 !important;
    letter-spacing: 0.06em !important;
    text-transform: uppercase !important;
    margin-bottom: 6px !important;
}

/* ── Inputs ── */
input[type="number"],
input[type="text"],
textarea,
.gr-text-input input,
.gr-number input {
    background: var(--bg-primary) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius-sm) !important;
    color: var(--text-primary) !important;
    font-family: var(--sans) !important;
    font-size: 0.9rem !important;
    padding: 10px 14px !important;
    transition: border-color 0.2s, box-shadow 0.2s !important;
    outline: none !important;
}

input[type="number"]:focus,
input[type="text"]:focus,
textarea:focus {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 3px rgba(79,110,247,0.15) !important;
}

textarea {
    resize: vertical !important;
    min-height: 80px !important;
    font-family: var(--sans) !important;
}

/* ── Password / token input ── */
input[type="password"] {
    background: var(--bg-primary) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius-sm) !important;
    color: var(--text-primary) !important;
    font-family: var(--mono) !important;
    font-size: 0.85rem !important;
    padding: 10px 14px !important;
    transition: border-color 0.2s !important;
}

input[type="password"]:focus {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 3px rgba(79,110,247,0.15) !important;
    outline: none !important;
}

/* ── Dropdown / Select ── */
.wrap-inner, .svelte-select, select,
.gr-dropdown .wrap-inner {
    background: var(--bg-primary) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius-sm) !important;
    color: var(--text-primary) !important;
}

/* ── Buttons ── */
button.primary, .btn-primary, button[class*="primary"] {
    background: var(--accent-grad) !important;
    border: none !important;
    border-radius: var(--radius-sm) !important;
    color: #fff !important;
    font-family: var(--sans) !important;
    font-weight: 600 !important;
    font-size: 0.9rem !important;
    padding: 12px 24px !important;
    cursor: pointer !important;
    transition: opacity 0.2s, transform 0.15s, box-shadow 0.2s !important;
    box-shadow: 0 4px 15px rgba(79,110,247,0.35) !important;
    letter-spacing: 0.02em !important;
}

button.primary:hover, .btn-primary:hover {
    opacity: 0.9 !important;
    transform: translateY(-1px) !important;
    box-shadow: 0 6px 20px rgba(79,110,247,0.45) !important;
}

button.primary:active {
    transform: translateY(0) !important;
}

button.secondary {
    background: var(--bg-card) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius-sm) !important;
    color: var(--text-primary) !important;
    font-family: var(--sans) !important;
    font-weight: 500 !important;
    padding: 10px 20px !important;
    transition: border-color 0.2s, background 0.2s !important;
}

button.secondary:hover {
    border-color: var(--accent) !important;
    background: var(--bg-card-hover) !important;
}

/* ── Radio buttons ── */
.gr-radio label {
    background: var(--bg-card) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius-sm) !important;
    color: var(--text-secondary) !important;
    padding: 8px 16px !important;
    cursor: pointer !important;
    transition: all 0.2s !important;
    text-transform: none !important;
    letter-spacing: 0 !important;
    font-size: 0.875rem !important;
}

.gr-radio input:checked + label,
.gr-radio label[data-checked="true"] {
    border-color: var(--accent) !important;
    color: var(--accent) !important;
    background: rgba(79,110,247,0.1) !important;
}

/* ── Markdown output ── */
.gr-markdown, .prose {
    color: var(--text-primary) !important;
    font-family: var(--sans) !important;
    line-height: 1.7 !important;
}

.gr-markdown h1, .gr-markdown h2, .gr-markdown h3 {
    color: var(--text-primary) !important;
    font-weight: 600 !important;
    border-bottom: 1px solid var(--border) !important;
    padding-bottom: 8px !important;
    margin-bottom: 16px !important;
}

.gr-markdown code, code {
    background: rgba(79,110,247,0.12) !important;
    color: #a5b4fc !important;
    font-family: var(--mono) !important;
    font-size: 0.825rem !important;
    padding: 2px 6px !important;
    border-radius: 4px !important;
    border: 1px solid rgba(79,110,247,0.2) !important;
}

.gr-markdown pre {
    background: #0a0c14 !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius-sm) !important;
    padding: 16px !important;
    overflow-x: auto !important;
}

.gr-markdown pre code {
    background: transparent !important;
    border: none !important;
    padding: 0 !important;
    color: #c4cfff !important;
}

.gr-markdown blockquote {
    border-left: 3px solid var(--accent) !important;
    background: rgba(79,110,247,0.05) !important;
    padding: 12px 16px !important;
    border-radius: 0 var(--radius-sm) var(--radius-sm) 0 !important;
    color: var(--text-secondary) !important;
    margin: 12px 0 !important;
}

.gr-markdown table {
    border-collapse: collapse !important;
    width: 100% !important;
    border-radius: var(--radius-sm) !important;
    overflow: hidden !important;
}

.gr-markdown th {
    background: rgba(79,110,247,0.15) !important;
    color: var(--accent) !important;
    font-weight: 600 !important;
    padding: 10px 14px !important;
    font-size: 0.8rem !important;
    letter-spacing: 0.05em !important;
    text-transform: uppercase !important;
    border: 1px solid var(--border) !important;
}

.gr-markdown td {
    padding: 9px 14px !important;
    border: 1px solid var(--border) !important;
    color: var(--text-secondary) !important;
    font-size: 0.875rem !important;
}

.gr-markdown tr:nth-child(even) td {
    background: rgba(255,255,255,0.02) !important;
}

/* ── Accordion ── */
details, .gr-accordion {
    background: var(--bg-card) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius) !important;
    transition: border-color 0.2s !important;
    margin-top: 16px !important;
}

details[open], .gr-accordion[open] {
    border-color: var(--border-glow) !important;
}

details summary, .gr-accordion summary {
    background: transparent !important;
    color: var(--text-primary) !important;
    font-weight: 600 !important;
    font-size: 0.9rem !important;
    padding: 14px 18px !important;
    cursor: pointer !important;
    user-select: none !important;
    border-radius: var(--radius) !important;
    transition: color 0.2s !important;
}

details summary:hover {
    color: var(--accent) !important;
}

/* ── Status badges ── */
.badge {
    display: inline-block;
    padding: 2px 10px;
    border-radius: 100px;
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 0.04em;
}

.badge-success { background: rgba(16,185,129,0.15); color: #10b981; border: 1px solid rgba(16,185,129,0.3); }
.badge-warn    { background: rgba(245,158,11,0.15);  color: #f59e0b; border: 1px solid rgba(245,158,11,0.3); }
.badge-danger  { background: rgba(239,68,68,0.15);   color: #ef4444; border: 1px solid rgba(239,68,68,0.3); }

/* ── Model badge row ── */
#model-status-row {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 10px 14px;
    background: rgba(79,110,247,0.06);
    border: 1px solid rgba(79,110,247,0.2);
    border-radius: var(--radius-sm);
    margin-bottom: 4px;
}

/* ── Progress / loading ── */
.progress-bar {
    height: 3px;
    background: var(--accent-grad);
    border-radius: 2px;
    animation: progress-pulse 1.5s ease-in-out infinite;
}

@keyframes progress-pulse {
    0%, 100% { opacity: 1; }
    50% { opacity: 0.4; }
}

/* ── Score display ── */
.score-block {
    text-align: center;
    padding: 20px;
    border-radius: var(--radius);
    background: var(--bg-card);
    border: 1px solid var(--border);
}

.score-block .score-value {
    font-size: 3rem;
    font-weight: 700;
    font-family: var(--mono);
    background: var(--accent-grad);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

/* ── Loader overlay ── */
.generating {
    background: rgba(10,12,20,0.7) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius) !important;
    backdrop-filter: blur(4px) !important;
}

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: var(--border); border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: var(--text-muted); }

/* ── Footer ── */
footer { display: none !important; }
"""

# ── Gradio UI functions ───────────────────────────────────────────────────────
def run_full_episode(task_mode, task_display, custom_desc, custom_expected,
                     custom_type, custom_output_type, custom_budget, seed,
                     model_choice, hf_token):
    try:
        seed = int(seed)
        if seed < 0: raise ValueError
    except (TypeError, ValueError):
        raise gr.Error("Seed must be a non-negative integer.")

    if task_mode == "Predefined Task":
        task_id = TASK_ID_MAP.get(task_display)
        if not task_id:
            raise gr.Error("Please select a valid task.")
    else:
        if not custom_desc or not custom_expected:
            raise gr.Error("Description and expected answer are required.")
        task_id = f"custom_task_{int(time.time())}"
        t_type = getattr(TaskType, custom_type, TaskType.REASONING)
        grader_mode = "numeric" if "num" in custom_output_type.lower() else "fuzzy"
        TASK_REGISTRY[task_id] = Task(
            task_id=task_id, description=custom_desc.strip(), task_type=t_type,
            difficulty=Difficulty.MEDIUM,
            grader=Grader(expected=custom_expected.strip(), mode=grader_mode),
            budget=float(custom_budget), tags=["custom"],
        )

    env = SelfImprovingAgentEnv(seed=seed, task_id=task_id)

    # Use LLM agent if token provided, else fallback
    token = (hf_token or "").strip()
    if token:
        agent = LLMAgent(seed=seed, hf_token=token, model_label=model_choice)
        mode_label = f"🤖 {model_choice}"
    else:
        agent = BaselineAgent(seed=seed)
        mode_label = "⚙️ Rule-based (no token)"

    summary = agent.run_episode(env, task_id=task_id)
    state   = env.state()
    task    = TASK_REGISTRY[state.task_id]

    task_info = (
        f"**Task ID:** `{state.task_id}`\n\n"
        f"**Type:** `{state.task_type.value.upper()}`  ·  "
        f"**Difficulty:** `{state.difficulty.value.upper()}`  ·  "
        f"**Budget:** `{state.budget_total}`  ·  "
        f"**Agent:** {mode_label}\n\n"
        f"**Question:**\n> {state.task}\n\n"
        f"**Expected Answer:** `{task.grader.expected}`"
    )

    log_lines = []
    for i, rec in enumerate(agent.history, 1):
        act   = rec["action"]
        atype = act.get("action_type", "?")
        line  = f"### Step {i} — `{atype}`\n"
        if atype == "MODIFY_STRATEGY":
            changes = json.dumps(rec['info'].get('strategy_changes', {}), indent=2)
            line += f"```json\n{changes}\n```\n"
        elif atype == "USE_TOOL":
            tr = rec["info"].get("tool_result", {})
            out = str(tr.get('output', ''))[:150]
            line += (
                f"- **Tool:** `{tr.get('tool_name','?')}`  "
                f"**Cost:** `{tr.get('cost',0)}`  "
                f"**Success:** `{tr.get('success', False)}`\n"
                f"- **Output:** `{out}`\n"
            )
        elif atype == "SUBMIT_ANSWER":
            acc = rec['info'].get('accuracy', 0)
            bar = "🟩" * int(acc * 10) + "⬜" * (10 - int(acc * 10))
            line += (
                f"- **Answer:** `{act.get('answer','')[:120]}`\n"
                f"- **Accuracy:** {bar} `{acc:.2f}`\n"
            )
        line += f"- **Reward:** `{rec['reward']:+.4f}`\n"
        log_lines.append(line)

    strat = ["| Attempt | Style | Depth | Policy | Score |", "|---|---|---|---|---|"]
    for a in state.previous_attempts:
        s = a.strategy_snapshot
        score_bar = "🟩" * int(a.score * 5) + "⬜" * (5 - int(a.score * 5))
        strat.append(
            f"| {a.step} | `{s['prompt_style']}` | `{s['reasoning_depth']}` "
            f"| `{s['tool_policy']}` | {score_bar} `{a.score:.2f}` |"
        )

    best = summary["best_score"]
    if best >= 0.9:
        emoji, badge = "🏆", "EXCELLENT"
        color_class = "success"
    elif best >= 0.5:
        emoji, badge = "⚠️", "PARTIAL"
        color_class = "warning"
    else:
        emoji, badge = "❌", "FAILED"
        color_class = "danger"

    model_used = summary.get("model_used", "heuristic")
    final = (
        f"## {emoji} Episode Complete — **{badge}**\n\n"
        f"| Metric | Value |\n|---|---|\n"
        f"| 🎯 Best Score | `{best:.4f}` |\n"
        f"| 💰 Total Reward | `{summary['total_reward']:.4f}` |\n"
        f"| 🔢 Steps | `{summary['steps']}` |\n"
        f"| 💸 Budget Used | `{summary['budget_used']} / {summary['budget_total']}` |\n"
        f"| 🤖 Model | `{model_used}` |\n"
    )
    return task_info, "\n---\n".join(log_lines) or "_No steps recorded._", "\n".join(strat), final


def run_benchmark(seed, model_choice, hf_token):
    try:
        seed = int(seed)
        if seed < 0: raise ValueError
    except (TypeError, ValueError):
        raise gr.Error("Seed must be a non-negative integer.")

    token = (hf_token or "").strip()
    rows = ["| Task | Difficulty | Score | Steps | Model |", "|---|---|---|---|---|"]
    scores = []
    for task in ALL_TASKS:
        env = SelfImprovingAgentEnv(seed=seed, task_id=task.task_id)
        if token:
            agent = LLMAgent(seed=seed, hf_token=token, model_label=model_choice)
        else:
            agent = BaselineAgent(seed=seed)
        s = agent.run_episode(env, task_id=task.task_id)
        scores.append(s["best_score"])
        e = "✅" if s["best_score"] >= 0.9 else ("⚠️" if s["best_score"] >= 0.5 else "❌")
        model_used = s.get("model_used", "heuristic")
        rows.append(
            f"| {e} `{s['task_id']}` | `{s['difficulty']}` "
            f"| `{s['best_score']:.2f}` | {s['steps']} | `{model_used[:20]}` |"
        )
    avg = sum(scores) / len(scores)
    rows.append(f"| **AVG** | — | **`{avg:.3f}`** | — | — |")
    return "\n".join(rows)


def get_model_status(hf_token, model_choice):
    token = (hf_token or "").strip()
    if not token:
        return "⚙️ **Mode:** Rule-based heuristics  ·  _Add a HF token above to enable LLM_"
    return f"🤖 **Mode:** LLM  ·  **Model:** `{HF_MODELS.get(model_choice, model_choice)}`  ·  ✅ Token set"


# ── Gradio Blocks ─────────────────────────────────────────────────────────────
# Wrapped in try/except: if Gradio UI setup fails for any reason, the REST API
# routes (/reset /step /state /health) defined above still work correctly.
try:
  _ui_error = None
  with gr.Blocks(title="SelfEvo — Self-Improving Agent", css=CUSTOM_CSS) as demo:

    # ── Header ──
    gr.HTML("""
    <div class="selfevo-header">
      <h1>⚡ SelfEvo</h1>
      <p>Self-Improving Agent Environment · OpenEnv-compliant benchmark · Agent iteratively refines its strategy under budget constraints</p>
    </div>
    """)

    with gr.Tabs():

        # ────────────────────── TAB 1: Run Episode ──────────────────────────
        with gr.TabItem("▶  Run Episode"):
            with gr.Row(equal_height=False):

                # Left panel — controls
                with gr.Column(scale=1, min_width=320):
                    gr.Markdown("### 🔑 Model Configuration")
                    hf_token  = gr.Textbox(
                        label="Hugging Face Token (optional)",
                        placeholder="hf_xxxxxxxxxxxxxxxxxxxx",
                        type="password",
                        info="Get yours free at huggingface.co/settings/tokens",
                    )
                    model_choice = gr.Dropdown(
                        choices=MODEL_CHOICES,
                        value=MODEL_CHOICES[0],
                        label="Model",
                        info="Serverless HF Inference — free tier",
                    )
                    model_status = gr.Markdown(
                        value="⚙️ **Mode:** Rule-based heuristics  ·  _Add a HF token to enable LLM_"
                    )
                    hf_token.change(fn=get_model_status, inputs=[hf_token, model_choice], outputs=model_status)
                    model_choice.change(fn=get_model_status, inputs=[hf_token, model_choice], outputs=model_status)

                    gr.Markdown("### 🎯 Task Selection")
                    task_mode = gr.Radio(
                        choices=["Predefined Task", "Custom Task"],
                        value="Predefined Task",
                        label="Mode",
                    )
                    with gr.Group(visible=True) as pg:
                        task_picker = gr.Dropdown(
                            choices=TASK_CHOICES,
                            value=TASK_CHOICES[0],
                            label="Select Task",
                        )
                    with gr.Group(visible=False) as cg:
                        custom_desc     = gr.Textbox(lines=3, label="Task Description", placeholder="Describe your task here...")
                        custom_expected = gr.Textbox(lines=1, label="Expected Answer", placeholder="The correct answer")
                        with gr.Row():
                            custom_type        = gr.Dropdown(choices=["REASONING", "MATH", "CODING"], value="REASONING", label="Type")
                            custom_output_type = gr.Dropdown(choices=["String (Fuzzy Match)", "Number (Exact/Tolerance)"], value="String (Fuzzy Match)", label="Output")
                        custom_budget = gr.Number(value=20.0, label="Budget", precision=1)

                    with gr.Row():
                        seed_input = gr.Number(value=42, label="Random Seed", precision=0, scale=1)
                    run_btn = gr.Button("⚡  Run Episode", variant="primary", size="lg")

                # Right panel — outputs
                with gr.Column(scale=2):
                    gr.Markdown("### 📋 Task Info")
                    task_info_out = gr.Markdown(value="_Select a task and click **Run Episode**._")

                    gr.Markdown("### 🏁 Result")
                    final_display = gr.Markdown(value="")

            with gr.Row():
                with gr.Column():
                    with gr.Accordion("🔄  Step-by-Step Log", open=True):
                        step_log_display = gr.Markdown(value="_Logs will appear after running._")
                with gr.Column():
                    with gr.Accordion("📈  Strategy Evolution", open=True):
                        strategy_display = gr.Markdown(value="_Strategy data will appear here._")

            task_mode.change(
                fn=lambda m: (gr.update(visible=m == "Predefined Task"), gr.update(visible=m != "Predefined Task")),
                inputs=task_mode, outputs=[pg, cg]
            )
            run_btn.click(
                fn=run_full_episode,
                inputs=[task_mode, task_picker, custom_desc, custom_expected,
                        custom_type, custom_output_type, custom_budget, seed_input,
                        model_choice, hf_token],
                outputs=[task_info_out, step_log_display, strategy_display, final_display],
            )

        # ────────────────────── TAB 2: Benchmark ────────────────────────────
        with gr.TabItem("📊  Benchmark"):
            gr.Markdown("### Run All Tasks\nScores every task in the registry and reports aggregate performance.")
            with gr.Row():
                with gr.Column(scale=1):
                    bench_token  = gr.Textbox(label="HF Token", placeholder="hf_xxxx", type="password")
                    bench_model  = gr.Dropdown(choices=MODEL_CHOICES, value=MODEL_CHOICES[0], label="Model")
                    bench_seed   = gr.Number(value=42, label="Seed", precision=0)
                    bench_btn    = gr.Button("🚀  Run Full Benchmark", variant="primary")
                with gr.Column(scale=2):
                    bench_out = gr.Markdown(value="_Click **Run Full Benchmark** to start._")
            bench_btn.click(fn=run_benchmark, inputs=[bench_seed, bench_model, bench_token], outputs=[bench_out])

        # ────────────────────── TAB 3: API Reference ────────────────────────
        with gr.TabItem("🔌  API"):
            gr.Markdown("""
## OpenEnv REST API

All endpoints are on the **same port** as this UI.

| Endpoint | Method | Description |
|---|---|---|
| `/health` | `GET` | Liveness probe |
| `/reset` | `POST` | Start new episode |
| `/step` | `POST` | Apply one action |
| `/state` | `GET` | Read current state |
| `/tasks` | `GET` | List all tasks |

### POST /reset
```json
{"task_id": "easy_math_001", "seed": 42, "session_id": "default"}
```

### POST /step — MODIFY_STRATEGY
```json
{"action_type": "MODIFY_STRATEGY", "prompt_style": "chain_of_thought", "reasoning_depth": 3, "tool_policy": "as_needed", "session_id": "default"}
```

### POST /step — USE_TOOL
```json
{"action_type": "USE_TOOL", "tool_name": "calculator", "tool_input": "347 * 58", "session_id": "default"}
```

### POST /step — SUBMIT_ANSWER
```json
{"action_type": "SUBMIT_ANSWER", "answer": "20126", "session_id": "default"}
```

### GET /state
```
GET /state?session_id=default
```
""")

        # ────────────────────── TAB 4: About ────────────────────────────────
        with gr.TabItem("ℹ️  About"):
            gr.Markdown("""
## SelfEvo

An OpenEnv-compliant benchmark where an agent iteratively **self-improves** its strategy to solve tasks within a budget.

### The Self-Improvement Loop
```
Observe Task → Modify Strategy → Use Tools → Submit Answer → Score → Repeat
```

### Reward Formula
```
reward = accuracy_score
       + improvement_bonus   (beat your previous best)
       - tool_cost_penalty   (budget consumed)
       + efficiency_bonus    (finished in fewer steps)
```

### Available Tools
| Tool | Cost | Description |
|---|---|---|
| `calculator` | 0.5 | Safe math expression evaluator |
| `python_code_executor` | 1.5 | Sandboxed Python runner |
| `search_tool` | 1.0 | Knowledge-base lookup |
| `wikipedia_tool` | 1.0 | Wikipedia summary |
| `qa_lookup_tool` | 0.5 | QA dataset lookup |

### Difficulty Levels
| Level | Budget | Tasks |
|---|---|---|
| 🟢 Easy | 10 | Arithmetic, simple logic |
| 🟡 Medium | 20 | Multi-step word problems |
| 🔴 Hard | 30 | Cross-domain, algorithms |

---
**Team LowIQBoys** · Akhilesh Adam · Pavav Sandhuptla
""")

  # ── Mount Gradio at /ui — REST API routes stay on root ─────────────────────
  app = gr.mount_gradio_app(app, demo, path="/ui")
  logger.info("Gradio UI mounted at /ui")

except Exception as _ui_error:
  logger.error("Gradio UI failed to initialise — REST API still operational: %s", _ui_error)
  # Add a fallback /ui route so the space doesn't hard-404
  @app.get("/ui", response_class=HTMLResponse)
  def ui_fallback():
      return HTMLResponse(
          f'<html><body style="font-family:monospace;padding:40px;background:#0d0f17;color:#e8eaf6">'  
          f'<h2>⚡ SelfEvo — REST API is running</h2>'
          f'<p>UI could not be loaded: <code>{_ui_error}</code></p>'
          f'<p>REST endpoints: <code>/reset  /step  /state  /health  /tasks</code></p>'
          f'</body></html>'
      )


if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=7860, log_level="info")
