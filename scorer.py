"""
scorer.py — A1: scoring harness for engine.py

Runs the agent loop against a fixed task set and scores responses
mechanically. No LLM judging — correct answers are computed from ground
truth at runtime, so the harness stays valid as files change.

Run:
    source .env && python scorer.py
    source .env && AGENTLAB_PROVIDER=anthropic python scorer.py
"""

from __future__ import annotations

import contextlib
import dataclasses
import io
import os
import time
from typing import Callable

import engine
from engine import strip_ansi


# ---------------------------------------------------------------------------
# Ground-truth helpers — these define correct answers, not the agent's answers
# ---------------------------------------------------------------------------

def _ground_line_count(filename: str) -> str:
    with open(filename) as f:
        return str(sum(1 for _ in f))


def _ground_largest_file() -> str:
    files = [(os.path.getsize(f), f) for f in os.listdir(".") if os.path.isfile(f) and not f.startswith(".")]
    return max(files)[1]


# ---------------------------------------------------------------------------
# Task definition
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class Task:
    id: str
    prompt: str
    # Expected answer is computed fresh each run so it stays correct as files
    # change. Pass a zero-arg callable; it's called just before the task runs.
    expected_fn: Callable[[], str]


TASKS: list[Task] = [
    Task(
        id="line-count",
        prompt="How many lines does engine.py have? Use a shell command to count.",
        expected_fn=lambda: _ground_line_count("engine.py"),
    ),
    Task(
        id="largest-file",
        prompt=(
            "What is the name of the largest file in the current directory? "
            "Consider files only, not directories or hidden files."
        ),
        expected_fn=_ground_largest_file,
    ),
    Task(
        id="arithmetic",
        prompt="Run `python3 -c 'print(sum(range(10)))'` and tell me the output.",
        expected_fn=lambda: "45",
    ),
    Task(
        id="exit-code",
        prompt=(
            "Run `python3 -c 'import sys; sys.exit(7)'` and report the exit code "
            "you observe in the result."
        ),
        expected_fn=lambda: "7",
    ),
]


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def _run_task(task: Task, provider) -> tuple[bool, str, str]:
    """Run one task. Returns (passed, expected, captured_output)."""
    expected = task.expected_fn()

    buf = io.StringIO()
    state = None
    with contextlib.redirect_stdout(buf):
        try:
            state = engine.run_loop(task.prompt, provider)
        except Exception as exc:
            buf.write(f"\n[scorer] exception: {exc}\n")

    output = strip_ansi(buf.getvalue())
    # Only DONE means the model gave a final answer; CAPPED/ESCALATED are failures.
    passed = (state == engine.RunState.DONE) and (expected in output)
    return passed, expected, output


INTER_TASK_DELAY_S = 15  # stay within free-tier 5 req/min limit


def main() -> None:
    provider_name = os.getenv("AGENTLAB_PROVIDER", "gemini")
    provider = engine.make_provider(provider_name)
    print(f"provider: {provider.label}")

    results: list[tuple[str, bool, str]] = []

    for i, task in enumerate(TASKS):
        if i > 0:
            print(f"  (waiting {INTER_TASK_DELAY_S}s for rate limit...)")
            time.sleep(INTER_TASK_DELAY_S)
        sep = "─" * 60
        print(f"\n{sep}")
        print(f"Task [{task.id}]  {task.prompt}")

        passed, expected, output = _run_task(task, provider)

        # Print the last few non-empty lines (the model's final answer)
        tail = [l for l in output.splitlines() if l.strip()][-6:]
        for line in tail:
            print(f"  {line}")

        status = "PASS" if passed else "FAIL"
        print(f"  → expected: {expected!r}   result: {status}")
        results.append((task.id, passed, expected))

    # Summary
    print(f"\n{'═' * 60}")
    n_pass = sum(1 for _, p, _ in results if p)
    for tid, passed, _ in results:
        mark = "✓" if passed else "✗"
        print(f"  {mark} {tid}")
    print(f"\n  Score: {n_pass}/{len(results)}")


if __name__ == "__main__":
    main()
