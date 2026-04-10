"""
Tool implementations for the Self-Improving Tool-Optimizing Agent Environment.
Each tool has a fixed cost, structured output, and usage logging.
"""

import ast
import math
import operator
import io
import re
import contextlib
import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# ── Lazy-loaded dataset cache (populated once on first use) ──────────────────
_DATASET_CACHE: Dict[str, Any] = {}


def _get_kb() -> List[Dict]:
    """Returns the knowledge-base entries, loading from data/loader if needed."""
    global _DATASET_CACHE
    if "kb" not in _DATASET_CACHE:
        try:
            from data.loader import get_knowledge_base
            _DATASET_CACHE["kb"] = get_knowledge_base()
            logger.info("Loaded %d KB entries from data/loader.", len(_DATASET_CACHE["kb"]))
        except Exception as exc:
            logger.warning("Could not load KB from data/loader: %s — using empty KB.", exc)
            _DATASET_CACHE["kb"] = []
    return _DATASET_CACHE["kb"]


def _get_qa_pairs() -> List[Dict]:
    """Returns all QA pairs across all downloaded datasets."""
    global _DATASET_CACHE
    if "qa" not in _DATASET_CACHE:
        try:
            from data.loader import get_qa_pairs
            _DATASET_CACHE["qa"] = get_qa_pairs()
            logger.info("Loaded %d QA pairs from datasets.", len(_DATASET_CACHE["qa"]))
        except Exception as exc:
            logger.warning("Could not load QA pairs: %s", exc)
            _DATASET_CACHE["qa"] = []
    return _DATASET_CACHE["qa"]


@dataclass
class ToolResult:
    """Structured output returned by any tool."""
    tool_name: str
    success: bool
    output: str
    cost: float
    metadata: Dict[str, Any] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "tool_name": self.tool_name,
            "success": self.success,
            "output": self.output,
            "cost": self.cost,
            "metadata": self.metadata or {},
        }


# ── Safe expression evaluator ─────────────────────────────────────────────────

_SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}

_SAFE_NAMES = {
    "abs": abs, "round": round, "min": min, "max": max,
    "sqrt": math.sqrt, "pi": math.pi, "e": math.e,
    "log": math.log, "log10": math.log10, "log2": math.log2,
    "sin": math.sin, "cos": math.cos, "tan": math.tan,
    "ceil": math.ceil, "floor": math.floor,
    "factorial": math.factorial,
}


def _safe_eval_node(node: ast.AST) -> Any:
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name) and node.id in _SAFE_NAMES:
        return _SAFE_NAMES[node.id]
    if isinstance(node, ast.BinOp):
        op = _SAFE_OPS.get(type(node.op))
        if op is None:
            raise ValueError(f"Unsupported operator: {type(node.op).__name__}")
        return op(_safe_eval_node(node.left), _safe_eval_node(node.right))
    if isinstance(node, ast.UnaryOp):
        op = _SAFE_OPS.get(type(node.op))
        if op is None:
            raise ValueError(f"Unsupported unary operator: {type(node.op).__name__}")
        return op(_safe_eval_node(node.operand))
    if isinstance(node, ast.Call):
        func = _safe_eval_node(node.func)
        args = [_safe_eval_node(a) for a in node.args]
        return func(*args)
    raise ValueError(f"Unsupported AST node: {type(node).__name__}")


# ── Tool definitions ──────────────────────────────────────────────────────────

class BaseTool:
    name: str
    description: str
    cost: float

    def run(self, tool_input: str) -> ToolResult:
        raise NotImplementedError


class CalculatorTool(BaseTool):
    """Safe arithmetic / math expression evaluator."""
    name = "calculator"
    description = "Evaluates mathematical expressions safely. Input: a math expression string."
    cost = 0.5

    def run(self, tool_input: str) -> ToolResult:
        logger.info("calculator called with: %s", tool_input)
        try:
            tree = ast.parse(tool_input.strip(), mode="eval")
            result = _safe_eval_node(tree.body)
            output = str(round(result, 10) if isinstance(result, float) else result)
            logger.info("calculator result: %s", output)
            return ToolResult(
                tool_name=self.name, success=True,
                output=output, cost=self.cost,
                metadata={"expression": tool_input},
            )
        except Exception as exc:
            logger.warning("calculator error: %s", exc)
            return ToolResult(
                tool_name=self.name, success=False,
                output=f"Error: {exc}", cost=self.cost,
                metadata={"expression": tool_input},
            )


class PythonExecutorTool(BaseTool):
    """
    Sandboxed Python code executor.
    Captures stdout; blocks file I/O, network, and dangerous builtins.
    """
    name = "python_code_executor"
    description = "Executes a snippet of Python code and returns stdout. No I/O or network."
    cost = 1.5

    _BLOCKED = {"open", "exec", "eval", "__import__", "compile",
                 "breakpoint", "input", "print"}  # print is re-added via stdout capture

    def run(self, tool_input: str) -> ToolResult:
        logger.info("python_code_executor called")
        stdout_capture = io.StringIO()
        safe_globals: Dict[str, Any] = {
            "__builtins__": {
                k: v for k, v in __builtins__.items()  # type: ignore[attr-defined]
                if k not in self._BLOCKED
            }
            if isinstance(__builtins__, dict)
            else {
                k: getattr(__builtins__, k)
                for k in dir(__builtins__)
                if k not in self._BLOCKED
            },
            "math": math,
            "print": lambda *a, **kw: print(*a, **kw, file=stdout_capture),
        }
        try:
            with contextlib.redirect_stdout(stdout_capture):
                exec(tool_input, safe_globals)  # noqa: S102
            output = stdout_capture.getvalue().strip() or "(no output)"
            logger.info("python_code_executor output: %s", output[:200])
            return ToolResult(
                tool_name=self.name, success=True,
                output=output, cost=self.cost,
                metadata={"lines": tool_input.count("\n") + 1},
            )
        except Exception as exc:
            logger.warning("python_code_executor error: %s", exc)
            return ToolResult(
                tool_name=self.name, success=False,
                output=f"Error: {exc}", cost=self.cost,
                metadata={},
            )


class SearchTool(BaseTool):
    """
    Knowledge-base search tool backed by open-source datasets
    (GSM8K, ARC Challenge, TriviaQA, LogiQA) downloaded via HuggingFace.
    Falls back to built-in static facts if datasets are unavailable.
    """
    name = "search_tool"
    description = "Searches a rich knowledge base built from open-source datasets. Input: a natural-language query."
    cost = 1.0

    def _score_entry(self, entry: Dict, query_words: List[str]) -> int:
        """Score an entry by how many query words appear in topic+content."""
        text = (entry.get("topic", "") + " " + entry.get("content", "")).lower()
        return sum(1 for w in query_words if w in text)

    def run(self, tool_input: str) -> ToolResult:
        query = tool_input.lower().strip()
        logger.info("search_tool query: %s", query)

        kb = _get_kb()
        if not kb:
            return ToolResult(
                tool_name=self.name, success=False,
                output="[SEARCH_UNAVAILABLE] Knowledge base not loaded. Run data/loader.py first.",
                cost=self.cost, metadata={"hits": 0},
            )

        query_words = [w for w in re.split(r'\W+', query) if len(w) > 2]

        # Score each entry
        scored = [
            (self._score_entry(e, query_words), e)
            for e in kb
        ]
        scored.sort(key=lambda x: x[0], reverse=True)

        # Keep entries with at least 1 matching word
        hits = [e for score, e in scored if score > 0]

        if hits:
            output = "\n---\n".join(h["content"] for h in hits[:4])
        else:
            output = f"[SEARCH_NO_MATCH] No relevant knowledge found for: {tool_input[:120]}"

        logger.info("search_tool returned %d hits from %d KB entries", len(hits), len(kb))
        return ToolResult(
            tool_name=self.name, success=bool(hits),
            output=output, cost=self.cost,
            metadata={"hits": len(hits), "kb_size": len(kb)},
        )


class WikipediaTool(BaseTool):
    """
    Paragraph-level retrieval from the knowledge base.
    Returns more context than SearchTool — useful for reasoning tasks.
    """
    name = "wikipedia_tool"
    description = "Retrieves detailed factual paragraphs from a curated knowledge base. Input: topic or question."
    cost = 1.5

    def run(self, tool_input: str) -> ToolResult:
        query = tool_input.lower().strip()
        logger.info("wikipedia_tool query: %s", query)

        kb = _get_kb()
        if not kb:
            return ToolResult(
                tool_name=self.name, success=False,
                output="[WIKI_UNAVAILABLE] Knowledge base not loaded.",
                cost=self.cost, metadata={"hits": 0},
            )

        query_words = [w for w in re.split(r'\W+', query) if len(w) > 3]
        scored = sorted(
            kb,
            key=lambda e: sum(1 for w in query_words if w in (e.get("topic","") + e.get("content","")).lower()),
            reverse=True,
        )
        hits = [e for e in scored if any(
            w in (e.get("topic","") + e.get("content","")).lower() for w in query_words
        )]

        if hits:
            output = "\n\n".join(
                f"[{h.get('source','kb')}] {h['content']}" for h in hits[:3]
            )
        else:
            output = f"[WIKI_NO_MATCH] Could not find information on: {tool_input[:100]}"

        logger.info("wikipedia_tool returned %d hits", len(hits))
        return ToolResult(
            tool_name=self.name, success=bool(hits),
            output=output, cost=self.cost,
            metadata={"hits": len(hits)},
        )


class QALookupTool(BaseTool):
    """
    Direct QA lookup from open-source datasets (GSM8K, ARC, TriviaQA, LogiQA).
    Finds the closest matching question and returns its known answer.
    """
    name = "qa_lookup_tool"
    description = "Looks up answers from open-source QA datasets (math, science, trivia, logic). Input: a question."
    cost = 1.0

    def run(self, tool_input: str) -> ToolResult:
        query = tool_input.lower().strip()
        logger.info("qa_lookup_tool query: %s", query)

        qa_pairs = _get_qa_pairs()
        if not qa_pairs:
            return ToolResult(
                tool_name=self.name, success=False,
                output="[QA_UNAVAILABLE] QA dataset not loaded. Run data/loader.py first.",
                cost=self.cost, metadata={"matched": False},
            )

        query_words = set(w for w in re.split(r'\W+', query) if len(w) > 3)

        best_score = 0.1
        best_pair = None
        for pair in qa_pairs:
            q_words = set(w for w in re.split(r'\W+', pair["question"].lower()) if len(w) > 3)
            overlap = len(query_words & q_words)
            if overlap > best_score:
                best_score = overlap
                best_pair = pair

        if best_pair and best_score >= 2:
            output = (
                f"[SOURCE: {best_pair.get('source','dataset')}]\n"
                f"Matched Q: {best_pair['question'][:200]}\n"
                f"Answer: {best_pair['answer']}"
            )
            matched = True
        else:
            output = f"[QA_NO_MATCH] No close match found for: {tool_input[:120]}"
            matched = False

        logger.info("qa_lookup_tool matched=%s score=%d", matched, best_score)
        return ToolResult(
            tool_name=self.name, success=matched,
            output=output, cost=self.cost,
            metadata={"matched": matched, "score": best_score, "dataset_size": len(qa_pairs)},
        )


# ── Registry ──────────────────────────────────────────────────────────────────

_TOOL_REGISTRY: Dict[str, BaseTool] = {
    t.name: t for t in [
        CalculatorTool(),
        PythonExecutorTool(),
        SearchTool(),
        WikipediaTool(),
        QALookupTool(),
    ]
}


def get_tool(name: str) -> Optional[BaseTool]:
    return _TOOL_REGISTRY.get(name)


def all_tools() -> List[BaseTool]:
    return list(_TOOL_REGISTRY.values())
