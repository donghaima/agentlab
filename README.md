# agentlab

A ground-up exploration of how programs that drive language models actually
work. The goal is understanding the machinery, not shipping a product — so
we write the loop ourselves instead of using the high-level wrappers.

## What's here

| File | What it does |
|------|-------------|
| `engine.py` | Hand-written ReAct loop. Sends context, reads tool calls, executes, appends results, repeats. Provider-neutral. |
| `provider.py` | Thin adapter layer. `GeminiProvider` and `AnthropicProvider` implement the same three-method interface so the loop never imports either SDK directly. |
| `scorer.py` | Scoring harness (A1). Runs the agent against a fixed task set and scores responses mechanically — no LLM judging. |
| `tests/` | Unit tests for loop state-machine logic. Uses `FakeProvider` so no API calls are made. |

## Running it

```bash
# set up
python -m venv .venv && source .venv/bin/activate
pip install google-genai anthropic

# add keys
echo 'export GEMINI_API_KEY=...' >> .env
echo 'export ANTHROPIC_API_KEY=...' >> .env
source .env

# run a prompt
python engine.py "list the files in this directory and tell me which is largest"

# switch provider
AGENTLAB_PROVIDER=anthropic python engine.py "same prompt"

# score the agent
python scorer.py

# run tests (no API calls)
python -m pytest tests/
```

## Containment

Every run can be bounded with `RunConfig`:

```python
from engine import run_loop, RunConfig, temp_workspace

with temp_workspace() as ws:
    state = run_loop(prompt, provider, RunConfig(
        max_turns=5,
        max_tokens=10_000,
        max_wall_s=60.0,
        workspace_path=ws,   # bash runs here, not in the repo
    ))
# workspace deleted on exit
```

`run_loop` returns a `RunState`: `DONE`, `CAPPED`, `ESCALATED`, `TIMEOUT`, or `BUDGET`.

## Roadmap

See `CLAUDE.md` for the full design and decisions log.
Short version: foundation (T1–T3) is done. Next is Branch A — a self-improving
loop that searches over configurations and scores itself.
