"""
Grader system for the Self-Improving Tool-Optimizing Agent Environment.

SCORING RULE (enforced at every level):
  Correct → SCORE_CORRECT = 0.99
  Wrong   → SCORE_WRONG   = 0.01

These are the ONLY two values ever returned by Grader.score().
Both are strictly in (0, 1) and survive :.4f formatting:
  0.99 → "0.9900" → float("0.9900") = 0.99  ✓  (0 < 0.99 < 1)
  0.01 → "0.0100" → float("0.0100") = 0.01  ✓  (0 < 0.01 < 1)
"""

import re
import math
import difflib
import logging
from typing import Optional

logger = logging.getLogger(__name__)

# ── The only two allowed score values ─────────────────────────────────────────
# 0.9  →  "0.9000" with :.4f  →  float("0.9000") = 0.9   0 < 0.9 < 1  ✓
# 0.1  →  "0.1000" with :.4f  →  float("0.1000") = 0.1   0 < 0.1 < 1  ✓
SCORE_CORRECT = 0.9   # binary "right"  — strictly < 1.0
SCORE_WRONG   = 0.1   # binary "wrong"  — strictly > 0.0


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


def _binary(correct: bool) -> float:
    """Return the binary score constant — never 0.0 or 1.0."""
    return SCORE_CORRECT if correct else SCORE_WRONG


def grade_numeric(answer: str, expected: str, rel_tol: float = 0.01) -> float:
    a = _try_float(answer)
    e = _try_float(expected)
    if a is None or e is None:
        return _binary(_normalise(answer) == _normalise(expected))
    return _binary(math.isclose(a, e, rel_tol=rel_tol, abs_tol=1e-9))


def grade_fuzzy(answer: str, expected: str) -> float:
    ratio = difflib.SequenceMatcher(
        None, _normalise(answer), _normalise(expected)
    ).ratio()
    return _binary(ratio >= 0.75)


def grade_contains_keywords(answer: str, keywords: list) -> float:
    if not keywords:
        return SCORE_WRONG
    norm  = _normalise(answer)
    found = sum(1 for kw in keywords if _normalise(kw) in norm)
    return _binary(found >= len(keywords))


def grade_code_output(answer: str, expected_output: str) -> float:
    ans_lines = [l.strip() for l in answer.strip().splitlines() if l.strip()]
    exp_lines = [l.strip() for l in expected_output.strip().splitlines() if l.strip()]
    if not exp_lines:
        return SCORE_WRONG
    matched = sum(1 for a, e in zip(ans_lines, exp_lines) if a == e)
    return _binary(matched == len(exp_lines))


class Grader:
    """
    Configurable binary grader for a single task.
    mode: exact | numeric | fuzzy | keywords | code_output | composite

    GUARANTEE: score() returns SCORE_CORRECT (0.99) or SCORE_WRONG (0.01).
    Never 0.0, never 1.0, never any other float.
    """

    def __init__(
        self,
        expected: str,
        mode: str = "fuzzy",
        keywords: Optional[list] = None,
        numeric_tol: float = 0.01,
    ):
        self.expected    = expected
        self.mode        = mode
        self.keywords    = keywords or []
        self.numeric_tol = numeric_tol

    def score(self, answer: str) -> float:
        """
        Grade an answer.
        Returns SCORE_CORRECT (0.99) if correct, SCORE_WRONG (0.01) otherwise.
        """
        logger.debug("Grading answer=%r expected=%r mode=%s",
                     answer[:80], self.expected[:80], self.mode)

        if self.mode == "exact":
            raw = _binary(_normalise(answer) == _normalise(self.expected))

        elif self.mode == "numeric":
            raw = grade_numeric(answer, self.expected, self.numeric_tol)

        elif self.mode == "fuzzy":
            raw = grade_fuzzy(answer, self.expected)

        elif self.mode == "keywords":
            raw = grade_contains_keywords(answer, self.keywords)

        elif self.mode == "code_output":
            raw = grade_code_output(answer, self.expected)

        elif self.mode == "composite":
            # Correct if ANY sub-grader says correct
            correct = (
                grade_numeric(answer, self.expected, self.numeric_tol) == SCORE_CORRECT
                or grade_fuzzy(answer, self.expected) == SCORE_CORRECT
                or grade_contains_keywords(answer, self.keywords) == SCORE_CORRECT
            )
            raw = _binary(correct)

        else:
            raw = grade_fuzzy(answer, self.expected)

        # Final safety assert — raw MUST be one of exactly two allowed values
        assert raw in (SCORE_CORRECT, SCORE_WRONG), \
            f"Grader produced invalid score {raw!r} — must be {SCORE_CORRECT} or {SCORE_WRONG}"

        logger.info("Grade: %s → %.2f", "CORRECT" if raw == SCORE_CORRECT else "WRONG", raw)
        return raw
