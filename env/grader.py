"""
Grader system for the Self-Improving Tool-Optimizing Agent Environment.
Supports exact match, numeric tolerance, and fuzzy partial credit.
"""

import re
import math
import difflib
import logging
from typing import Any, Callable, Dict, Optional

logger = logging.getLogger(__name__)


def _normalise(text: str) -> str:
    """Strip whitespace, lowercase, remove punctuation noise."""
    return re.sub(r"[^\w\.\-]", " ", text.lower()).strip()


def _try_float(s: str) -> Optional[float]:
    """Attempt to parse a float from a string, ignoring surrounding text."""
    m = re.search(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", s.replace(",", ""))
    if m:
        try:
            return float(m.group())
        except ValueError:
            pass
    return None


def grade_exact(answer: str, expected: str) -> float:
    """Full credit for exact normalised match."""
    return 1.0 if _normalise(answer) == _normalise(expected) else 0.0


def grade_numeric(answer: str, expected: str, rel_tol: float = 0.01) -> float:
    """
    Numeric grading with relative tolerance.
    1.0 → within tolerance
    0.7 → within 10× tolerance
    0.0 → wrong
    """
    a = _try_float(answer)
    e = _try_float(expected)
    if a is None or e is None:
        return grade_exact(answer, expected)
    if math.isclose(a, e, rel_tol=rel_tol, abs_tol=1e-9):
        return 1.0
    if math.isclose(a, e, rel_tol=rel_tol * 10, abs_tol=1e-6):
        return 0.7
    return 0.0


def grade_fuzzy(answer: str, expected: str) -> float:
    """
    Sequence-based similarity scoring.
    1.0  → ≥ 0.95 similarity
    0.7  → ≥ 0.75 similarity
    0.4  → ≥ 0.50 similarity
    0.0  → below threshold
    """
    ratio = difflib.SequenceMatcher(
        None, _normalise(answer), _normalise(expected)
    ).ratio()
    if ratio >= 0.95:
        return 1.0
    if ratio >= 0.75:
        return 0.7
    if ratio >= 0.50:
        return 0.4
    return 0.0


def grade_contains_keywords(answer: str, keywords: list[str]) -> float:
    """Partial credit based on fraction of expected keywords present."""
    if not keywords:
        return 1.0
    norm = _normalise(answer)
    found = sum(1 for kw in keywords if _normalise(kw) in norm)
    fraction = found / len(keywords)
    if fraction >= 1.0:
        return 1.0
    if fraction >= 0.66:
        return 0.7
    if fraction >= 0.33:
        return 0.4
    return 0.0


def grade_code_output(answer: str, expected_output: str) -> float:
    """
    Compare code output lines, awarding partial credit per matching line.
    """
    ans_lines = [l.strip() for l in answer.strip().splitlines() if l.strip()]
    exp_lines = [l.strip() for l in expected_output.strip().splitlines() if l.strip()]
    if not exp_lines:
        return 1.0
    matched = sum(1 for a, e in zip(ans_lines, exp_lines) if a == e)
    ratio = matched / len(exp_lines)
    return min(ratio, 1.0) if ratio >= 0.5 else (0.4 if ratio >= 0.25 else 0.0)


class Grader:
    """
    Configurable grader for a single task.
    mode can be: exact | numeric | fuzzy | keywords | code_output | composite
    """

    def __init__(
        self,
        expected: str,
        mode: str = "fuzzy",
        keywords: Optional[list] = None,
        numeric_tol: float = 0.01,
    ):
        self.expected = expected
        self.mode = mode
        self.keywords = keywords or []
        self.numeric_tol = numeric_tol

    def score(self, answer: str) -> float:
        logger.debug("Grading answer=%r expected=%r mode=%s", answer[:80], self.expected[:80], self.mode)
        if self.mode == "exact":
            s = grade_exact(answer, self.expected)
        elif self.mode == "numeric":
            s = grade_numeric(answer, self.expected, self.numeric_tol)
        elif self.mode == "fuzzy":
            s = grade_fuzzy(answer, self.expected)
        elif self.mode == "keywords":
            s = grade_contains_keywords(answer, self.keywords)
        elif self.mode == "code_output":
            s = grade_code_output(answer, self.expected)
        elif self.mode == "composite":
            # Take best of numeric and fuzzy
            s = max(
                grade_numeric(answer, self.expected, self.numeric_tol),
                grade_fuzzy(answer, self.expected),
                grade_contains_keywords(answer, self.keywords),
            )
        else:
            s = grade_fuzzy(answer, self.expected)
        logger.info("Grade score: %.2f", s)
        return round(s, 4)
