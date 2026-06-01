"""
Tests for engine.py — T2 and T3 behaviours:
  - RunState values (DONE / CAPPED / ESCALATED / BUDGET / TIMEOUT)
  - status field on tool results
  - self-correction injection after MAX_CONSECUTIVE_ERRORS failures
  - consecutive error counter resets on success
  - token cap and wall-clock cap (RunConfig)
  - workspace isolation (bash cwd)

All tests use FakeProvider so no API calls are made.
"""

from __future__ import annotations

import contextlib
import io
import pathlib
import tempfile
from typing import Any

import engine
from engine import MAX_CONSECUTIVE_ERRORS, RunConfig, RunState, temp_workspace
from provider import ToolCall, Turn


# ---------------------------------------------------------------------------
# FakeProvider — scriptable stand-in for any real provider
# ---------------------------------------------------------------------------

class FakeProvider:
    """Replays a fixed list of Turns in order.

    Raises AssertionError if send() is called more times than scripted.
    Pass overflow=<turn> to allow unlimited extra calls with that turn.
    Captures every results list passed to add_tool_results for assertions.
    """

    def __init__(self, turns: list[Turn], overflow: Turn | None = None) -> None:
        self._turns = list(turns)
        self._overflow = overflow
        self._idx = 0
        self.label = "fake/test"
        self.received_results: list[list[dict]] = []

    def add_user_message(self, history: list[Any], text: str) -> None:
        history.append(("user", text))

    def send(self, history: list[Any]) -> Turn:
        if self._idx < len(self._turns):
            turn = self._turns[self._idx]
        elif self._overflow is not None:
            turn = self._overflow
        else:
            raise AssertionError(
                f"FakeProvider.send() called {self._idx + 1} times "
                f"but only {len(self._turns)} turns were scripted"
            )
        self._idx += 1
        history.append(("assistant", turn))
        return turn

    def add_tool_results(
        self, history: list[Any], calls: list[ToolCall], results: list[dict]
    ) -> None:
        self.received_results.append(list(results))
        history.append(("tool_results", results))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_FAIL    = Turn(text=None, tool_calls=[ToolCall(id="bash", name="bash", args={"command": "false"})])
_SUCCEED = Turn(text=None, tool_calls=[ToolCall(id="bash", name="bash", args={"command": "echo hi"})])
_DONE    = Turn(text="here is the answer", tool_calls=[])

_ESCALATE_TURNS = [_FAIL] * (MAX_CONSECUTIVE_ERRORS * 2)


def _run(
    turns: list[Turn],
    overflow: Turn | None = None,
    config: RunConfig | None = None,
) -> tuple[RunState, FakeProvider]:
    provider = FakeProvider(turns, overflow=overflow)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        state = engine.run_loop("test prompt", provider, config)
    return state, provider


def _fail_run() -> FakeProvider:
    _, provider = _run(_ESCALATE_TURNS)
    return provider


# ---------------------------------------------------------------------------
# RunState tests
# ---------------------------------------------------------------------------

def test_done_on_text_with_no_tool_calls():
    state, _ = _run([_DONE])
    assert state == RunState.DONE


def test_capped_when_max_turns_exceeded():
    state, _ = _run([_SUCCEED] * engine.MAX_TURNS)
    assert state == RunState.CAPPED


def test_escalated_after_sustained_failures():
    state, _ = _run(_ESCALATE_TURNS)
    assert state == RunState.ESCALATED


# ---------------------------------------------------------------------------
# status field tests
# ---------------------------------------------------------------------------

def test_status_ok_on_successful_command():
    _, provider = _run([_SUCCEED, _DONE])
    assert provider.received_results[0][0]["status"] == "ok"


def test_status_error_on_failing_command():
    _, provider = _run([_FAIL, _DONE])
    assert provider.received_results[0][0]["status"] == "error"


def test_status_error_on_unknown_tool():
    unknown = Turn(text=None, tool_calls=[ToolCall(id="x", name="unknown_tool", args={})])
    _, provider = _run([unknown, _DONE])
    assert provider.received_results[0][0]["status"] == "error"


# ---------------------------------------------------------------------------
# Self-correction tests
# ---------------------------------------------------------------------------

def test_guidance_injected_exactly_once_on_sustained_failures():
    provider = _fail_run()
    all_results = [r for batch in provider.received_results for r in batch]
    assert sum(1 for r in all_results if "_guidance" in r) == 1


def test_consecutive_errors_reset_on_success():
    state, _ = _run([_FAIL, _FAIL, _SUCCEED, _FAIL, _FAIL, _DONE])
    assert state == RunState.DONE


def test_no_guidance_when_errors_stay_below_threshold():
    _, provider = _run([_FAIL, _FAIL, _DONE])
    all_results = [r for batch in provider.received_results for r in batch]
    assert not any("_guidance" in r for r in all_results)


# ---------------------------------------------------------------------------
# T3: resource cap tests
# ---------------------------------------------------------------------------

def test_budget_on_token_cap():
    # Turn reports 1000 tokens; limit is 500 → BUDGET after the first send().
    heavy = Turn(
        text=None,
        tool_calls=[ToolCall(id="bash", name="bash", args={"command": "echo hi"})],
        usage_tokens=1000,
    )
    state, _ = _run([heavy] * 10, config=RunConfig(max_tokens=500))
    assert state == RunState.BUDGET


def test_timeout_on_wall_clock():
    # max_wall_s=-1 makes elapsed > -1 always true — reliable without sleeping.
    state, _ = _run([_DONE], config=RunConfig(max_wall_s=-1.0))
    assert state == RunState.TIMEOUT


def test_workspace_bash_runs_in_workspace():
    # File lives only inside the temp workspace; bash can read it only if
    # execute_bash received the correct cwd.
    with tempfile.TemporaryDirectory() as ws:
        pathlib.Path(ws, "secret.txt").write_text("found_it")
        read_turn = Turn(
            text=None,
            tool_calls=[ToolCall(id="bash", name="bash", args={"command": "cat secret.txt"})],
        )
        _, provider = _run([read_turn, _DONE], config=RunConfig(workspace_path=ws))
        result = provider.received_results[0][0]
        assert result["status"] == "ok"
        assert "found_it" in result["stdout"]


def test_temp_workspace_creates_and_cleans_up():
    captured = None
    with temp_workspace() as ws:
        captured = ws
        assert pathlib.Path(ws).is_dir()
    assert not pathlib.Path(captured).exists()
