"""
Task definitions for the Self-Improving Tool-Optimizing Agent Environment.
All tasks are deterministic and reproducible.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any
from env.state import TaskType, Difficulty
from env.grader import Grader


@dataclass
class Task:
    task_id: str
    description: str
    task_type: TaskType
    difficulty: Difficulty
    grader: Grader
    budget: float
    hint: Optional[str] = None
    tags: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_id": self.task_id,
            "description": self.description,
            "task_type": self.task_type.value,
            "difficulty": self.difficulty.value,
            "budget": self.budget,
            "hint": self.hint,
            "tags": self.tags,
        }


# ─────────────────────────────────────────────────────────────────────────────
# EASY tasks (budget=10, straightforward)
# ─────────────────────────────────────────────────────────────────────────────

EASY_TASKS: List[Task] = [
    Task(
        task_id="easy_math_001",
        description="What is 347 × 58?",
        task_type=TaskType.MATH,
        difficulty=Difficulty.EASY,
        grader=Grader(expected="20126", mode="numeric"),
        budget=10.0,
        hint="Use the calculator tool.",
        tags=["arithmetic", "multiplication"],
    ),
    Task(
        task_id="easy_math_002",
        description="What is the square root of 1764?",
        task_type=TaskType.MATH,
        difficulty=Difficulty.EASY,
        grader=Grader(expected="42", mode="numeric"),
        budget=10.0,
        hint="sqrt(1764)",
        tags=["arithmetic", "sqrt"],
    ),
    Task(
        task_id="easy_reasoning_001",
        description=(
            "Alice is taller than Bob. Bob is taller than Carol. "
            "Who is the shortest among the three?"
        ),
        task_type=TaskType.REASONING,
        difficulty=Difficulty.EASY,
        grader=Grader(expected="Carol", mode="fuzzy"),
        budget=10.0,
        tags=["logic", "ordering"],
    ),
    Task(
        task_id="easy_coding_001",
        description="Write a Python expression that calculates the factorial of 7.",
        task_type=TaskType.CODING,
        difficulty=Difficulty.EASY,
        grader=Grader(expected="5040", mode="numeric"),
        budget=10.0,
        hint="math.factorial(7) or compute manually.",
        tags=["python", "factorial"],
    ),
    Task(
        task_id="easy_math_003",
        description="What is 15% of 840?",
        task_type=TaskType.MATH,
        difficulty=Difficulty.EASY,
        grader=Grader(expected="126", mode="numeric"),
        budget=10.0,
        tags=["arithmetic", "percentage"],
    ),
]


# ─────────────────────────────────────────────────────────────────────────────
# MEDIUM tasks (budget=20, multi-step)
# ─────────────────────────────────────────────────────────────────────────────

MEDIUM_TASKS: List[Task] = [
    Task(
        task_id="medium_math_001",
        description=(
            "A train travels at 80 km/h for 2.5 hours, then at 60 km/h for 1.5 hours. "
            "What is the total distance in km?"
        ),
        task_type=TaskType.MATH,
        difficulty=Difficulty.MEDIUM,
        grader=Grader(expected="290", mode="numeric"),
        budget=20.0,
        hint="Distance = speed × time for each leg, then sum.",
        tags=["arithmetic", "word_problem"],
    ),
    Task(
        task_id="medium_reasoning_001",
        description=(
            "You have a 3-litre jug and a 5-litre jug, and unlimited water. "
            "How many steps does it take to measure exactly 4 litres?"
        ),
        task_type=TaskType.REASONING,
        difficulty=Difficulty.MEDIUM,
        grader=Grader(expected="6", mode="composite", keywords=["6", "six", "steps"]),
        budget=20.0,
        hint="Fill 5L, pour into 3L, empty 3L, pour remainder, fill 5L, top up 3L.",
        tags=["logic", "puzzle"],
    ),
    Task(
        task_id="medium_coding_001",
        description=(
            "Write Python code to find the sum of all prime numbers below 50. "
            "Print just the final numeric answer."
        ),
        task_type=TaskType.CODING,
        difficulty=Difficulty.MEDIUM,
        grader=Grader(expected="328", mode="numeric"),
        budget=20.0,
        hint="Primes below 50: 2,3,5,7,11,13,17,19,23,29,31,37,41,43,47",
        tags=["python", "primes"],
    ),
    Task(
        task_id="medium_math_002",
        description=(
            "What is the area of a circle with radius 7? "
            "Round to 2 decimal places. Use pi = 3.14159265."
        ),
        task_type=TaskType.MATH,
        difficulty=Difficulty.MEDIUM,
        grader=Grader(expected="153.94", mode="numeric", numeric_tol=0.01),
        budget=20.0,
        tags=["geometry", "circle"],
    ),
    Task(
        task_id="medium_reasoning_002",
        description=(
            "A store sells apples for $0.50 each and oranges for $0.75 each. "
            "Emma bought 12 fruits spending exactly $7.50. "
            "How many apples did she buy?"
        ),
        task_type=TaskType.REASONING,
        difficulty=Difficulty.MEDIUM,
        grader=Grader(expected="6", mode="numeric"),
        budget=20.0,
        hint="Let a = apples: 0.5a + 0.75(12-a) = 7.50",
        tags=["algebra", "word_problem"],
    ),
]


# ─────────────────────────────────────────────────────────────────────────────
# HARD tasks (budget=30, cross-domain, budget-constrained)
# ─────────────────────────────────────────────────────────────────────────────

HARD_TASKS: List[Task] = [
    Task(
        task_id="hard_coding_001",
        description=(
            "Implement a Python function to compute the nth Fibonacci number using "
            "dynamic programming (bottom-up). Then print fib(30). "
            "Output only the number."
        ),
        task_type=TaskType.CODING,
        difficulty=Difficulty.HARD,
        grader=Grader(expected="832040", mode="numeric"),
        budget=30.0,
        hint="DP table or iterative approach. fib(30) = 832040.",
        tags=["python", "fibonacci", "dp"],
    ),
    Task(
        task_id="hard_reasoning_001",
        description=(
            "A snail climbs a 20-metre pole. Each day it climbs 3 metres, "
            "each night it slides back 2 metres. On which day does it reach the top?"
        ),
        task_type=TaskType.REASONING,
        difficulty=Difficulty.HARD,
        grader=Grader(expected="18", mode="composite", keywords=["18", "eighteenth", "day 18"]),
        budget=30.0,
        hint="Net progress per full day = 1m. But on the final climb it doesn't slide back.",
        tags=["logic", "puzzle", "simulation"],
    ),
    Task(
        task_id="hard_math_001",
        description=(
            "Find the GCD of 1071 and 462 using the Euclidean algorithm. "
            "Show the answer only as an integer."
        ),
        task_type=TaskType.MATH,
        difficulty=Difficulty.HARD,
        grader=Grader(expected="21", mode="numeric"),
        budget=30.0,
        hint="Apply gcd(a,b)=gcd(b, a mod b) repeatedly.",
        tags=["number_theory", "gcd", "algorithm"],
    ),
    Task(
        task_id="hard_coding_002",
        description=(
            "Write Python code that implements binary search on the sorted list "
            "[1,3,5,7,9,11,13,15,17,19,21] and finds the index of value 13. "
            "Print only the index."
        ),
        task_type=TaskType.CODING,
        difficulty=Difficulty.HARD,
        grader=Grader(expected="6", mode="numeric"),
        budget=30.0,
        tags=["python", "binary_search", "algorithms"],
    ),
    Task(
        task_id="hard_reasoning_002",
        description=(
            "Three logicians (A, B, C) each wear a hat that is either red or blue. "
            "Each can see the others' hats but not their own. "
            "A says: 'I don't know my colour.' B says: 'I don't know my colour.' "
            "C then says: 'I know my colour. It is red.' "
            "How many red hats are there in total?"
        ),
        task_type=TaskType.REASONING,
        difficulty=Difficulty.HARD,
        grader=Grader(expected="3", mode="composite", keywords=["3", "three", "all red"]),
        budget=30.0,
        hint="Work backwards from what each 'don't know' statement implies.",
        tags=["logic", "epistemic", "puzzle"],
    ),
]


# ─────────────────────────────────────────────────────────────────────────────
# Registry
# ─────────────────────────────────────────────────────────────────────────────

ALL_TASKS: List[Task] = EASY_TASKS + MEDIUM_TASKS + HARD_TASKS

TASK_REGISTRY: Dict[str, Task] = {t.task_id: t for t in ALL_TASKS}


def get_task(task_id: str) -> Optional[Task]:
    return TASK_REGISTRY.get(task_id)


def tasks_by_difficulty(difficulty: Difficulty) -> List[Task]:
    return [t for t in ALL_TASKS if t.difficulty == difficulty]
