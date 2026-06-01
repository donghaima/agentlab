"""
engine.py — hand-written ReAct loop, provider-neutral.

The loop imports only from provider.py. Neither google.genai nor anthropic
appears here. Provider selection happens in make_provider() / main().

Run:
    source .env && python engine.py "<prompt>"
    source .env && AGENTLAB_PROVIDER=anthropic python engine.py "<prompt>"
"""

from __future__ import annotations

import contextlib
import dataclasses
import os
import shutil
import subprocess
import sys
import tempfile
import time
from enum import Enum

from provider import AnthropicProvider, GeminiProvider, Provider, ToolCall, ToolDef

# --- config ------------------------------------------------------------------

MAX_TURNS = 10
COMMAND_TIMEOUT_S = 5
MAX_CONSECUTIVE_ERRORS = 3  # trigger self-correction after this many back-to-back failures


@dataclasses.dataclass
class RunConfig:
    """Caps for a single run. Zero / None means no limit for that cap."""
    max_turns: int = MAX_TURNS
    max_tokens: int = 0        # cumulative input+output tokens; 0 = no limit
    max_wall_s: float = 0.0    # wall-clock seconds; 0 = no limit
    workspace_path: str | None = None  # None = inherit cwd

SYSTEM_PROMPT = (
    "You are a systems diagnostic agent with access to a bash tool. "
    "When you need information from the system, call the bash tool. "
    "The tool returns a structured result: exit_code, stdout, stderr, "
    "timed_out, wall_time_ms. If a command fails, examine the structured "
    "output and try a different approach rather than repeating the same "
    "command. Be concise: take action, report results, stop."
)

BASH_TOOL_DEF = ToolDef(
    name="bash",
    description=(
        "Execute a shell command in the current working directory. "
        "Returns exit_code, stdout, stderr, timed_out, and wall_time_ms. "
        "Commands have a 5-second deadline; longer commands return "
        "timed_out=true. If a command fails, inspect the result and try "
        "a different command."
    ),
    parameters={
        "type": "object",
        "properties": {
            "command": {
                "type": "string",
                "description": "The shell command to run.",
            },
        },
        "required": ["command"],
    },
)


# --- tool: bash with a structured result envelope ----------------------------

@dataclasses.dataclass
class SandboxResult:
    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool
    wall_time_ms: int


def execute_bash(command: str, cwd: str | None = None) -> SandboxResult:
    """Run a shell command with a hard wall-clock deadline.

    cwd: directory to run in; None inherits the process working directory.
    Synchronous subprocess.run is correct for a one-shot CLI — there is no
    event loop to block.
    """
    start = time.monotonic()
    try:
        proc = subprocess.run(
            command,
            shell=True,
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=COMMAND_TIMEOUT_S,
        )
        return SandboxResult(
            exit_code=proc.returncode,
            stdout=proc.stdout.strip(),
            stderr=proc.stderr.strip(),
            timed_out=False,
            wall_time_ms=int((time.monotonic() - start) * 1000),
        )
    except subprocess.TimeoutExpired as exc:
        def _text(v: object) -> str:
            if v is None:
                return ""
            return v.decode(errors="replace") if isinstance(v, bytes) else str(v)

        return SandboxResult(
            exit_code=124,
            stdout=_text(exc.stdout).strip(),
            stderr=_text(exc.stderr).strip(),
            timed_out=True,
            wall_time_ms=int((time.monotonic() - start) * 1000),
        )


# --- terminal states ---------------------------------------------------------

class RunState(Enum):
    DONE = "done"            # model gave a final answer
    CAPPED = "capped"        # turn limit hit
    ESCALATED = "escalated"  # too many consecutive tool failures; loop gave up
    TIMEOUT = "timeout"      # wall-clock limit hit
    BUDGET = "budget"        # token limit hit


# --- tiny ANSI helpers -------------------------------------------------------

def _c(code: str, text: str) -> str:
    return f"\x1b[{code}m{text}\x1b[0m"

def dim(t: str) -> str:
    return _c("2", t)

def header(label: str, code: str = "33") -> None:
    print(_c(code, f"\n━━━ {label} ━━━"))

def strip_ansi(text: str) -> str:
    import re
    return re.sub(r"\x1b\[[0-9;]*m", "", text)


@contextlib.contextmanager
def temp_workspace():
    """Yield a path to a fresh isolated temp directory, then delete it.

    Usage:
        with temp_workspace() as ws:
            state = run_loop(prompt, provider, RunConfig(workspace_path=ws))
    """
    path = tempfile.mkdtemp(prefix="agentlab_")
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


# --- the ReAct loop ----------------------------------------------------------

def run_loop(prompt: str, provider: Provider, config: RunConfig | None = None) -> RunState:
    config = config or RunConfig()
    history: list = []
    provider.add_user_message(history, prompt)

    print(dim(f"[engine] provider={provider.label} "
              f"max_turns={config.max_turns} "
              f"max_wall_s={config.max_wall_s or '∞'} "
              f"max_tokens={config.max_tokens or '∞'}"))
    print(dim(f"[engine] prompt: {prompt}"))

    consecutive_errors = 0
    correction_sent = False
    total_tokens = 0
    wall_start = time.monotonic()

    for turn in range(1, config.max_turns + 1):
        if config.max_wall_s and (time.monotonic() - wall_start) > config.max_wall_s:
            header("TIMEOUT", "31")
            print(dim(f"wall-clock limit {config.max_wall_s}s exceeded"))
            return RunState.TIMEOUT

        header(f"TURN {turn}")

        result_turn = provider.send(history)
        total_tokens += result_turn.usage_tokens
        if config.max_tokens and total_tokens > config.max_tokens:
            header("BUDGET", "31")
            print(dim(f"token limit {config.max_tokens} exceeded ({total_tokens} used)"))
            return RunState.BUDGET

        if result_turn.text:
            print(result_turn.text)

        if not result_turn.tool_calls:
            header("FINAL", "32")
            print(dim(f"tokens used: {total_tokens}"))
            return RunState.DONE

        results: list[dict] = []
        for tc in result_turn.tool_calls:
            print(_c("34", f"[tool call] {tc.name}({tc.args})"))

            if tc.name == "bash":
                sr = execute_bash(tc.args.get("command", ""), cwd=config.workspace_path)
                errored = sr.timed_out or sr.exit_code != 0
                # "status" makes the error structurally explicit — the model
                # can't miss it even if it skims the other fields.
                payload = {"status": "error" if errored else "ok", **dataclasses.asdict(sr)}
            else:
                payload = {"status": "error", "error": f"unknown tool: {tc.name}"}

            tag = _c("31", " (error)") if payload["status"] == "error" else ""
            print(_c("32", f"[tool result]{tag}"))
            print(payload)
            results.append(payload)

        if any(r["status"] == "error" for r in results):
            consecutive_errors += 1
        else:
            consecutive_errors = 0

        if consecutive_errors >= MAX_CONSECUTIVE_ERRORS:
            if correction_sent:
                header("ESCALATED", "31")
                print(dim("self-correction failed; escalating"))
                return RunState.ESCALATED
            # Inject guidance into the last result so it arrives in the same
            # user turn as the tool output — avoids a bare user message that
            # would break role-alternation on Anthropic.
            results[-1]["_guidance"] = (
                f"[harness] {consecutive_errors} consecutive tool failures. "
                "Your current approach is not working. Stop and try something "
                "fundamentally different."
            )
            correction_sent = True
            consecutive_errors = 0
            print(_c("33", f"[engine] correction injected after {MAX_CONSECUTIVE_ERRORS} consecutive errors"))

        provider.add_tool_results(history, result_turn.tool_calls, results)

    header("TURN CAP HIT", "31")
    print(dim(f"reached {config.max_turns} turns without a final answer"))
    return RunState.CAPPED


# --- provider factory --------------------------------------------------------

def make_provider(name: str = "gemini") -> Provider:
    if name == "gemini":
        return GeminiProvider(
            model="gemini-3.1-flash-lite",
            system=SYSTEM_PROMPT,
            tools=[BASH_TOOL_DEF],
        )
    if name in ("anthropic", "claude"):
        return AnthropicProvider(
            model="claude-sonnet-4-6",
            system=SYSTEM_PROMPT,
            tools=[BASH_TOOL_DEF],
        )
    raise ValueError(f"unknown provider: {name!r}  (choices: gemini, anthropic)")


def main() -> None:
    prompt = " ".join(sys.argv[1:]).strip()
    if not prompt:
        print('usage: python engine.py "<prompt>"', file=sys.stderr)
        print('       set AGENTLAB_PROVIDER=anthropic to use Claude', file=sys.stderr)
        sys.exit(1)
    provider = make_provider(os.getenv("AGENTLAB_PROVIDER", "gemini"))
    run_loop(prompt, provider)


if __name__ == "__main__":
    main()
