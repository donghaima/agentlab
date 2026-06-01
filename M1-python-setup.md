# Milestone 1 (Python) — setup and verification

## What changed from the TypeScript plan

Switching to Python means the central dependency (`@earendil-works/pi-ai`)
is gone — there's no Python port. We use the native **google-genai** SDK
instead. This changes three things worth being explicit about:

1. **No unified provider layer.** pi-ai abstracted over providers; google-genai
   is Gemini-only. If the project later wants DeepSeek/Claude fallback (the
   old "secondary engine" idea), that returns as a real design question —
   either add `litellm`, or write a thin provider interface ourselves. Not
   an M1 concern.

2. **AFC replaces the Agent class as "the thing that hides the loop."**
   google-genai's Automatic Function Calling is ON by default and will run
   the whole tool loop for you. We disable it
   (`AutomaticFunctionCallingConfig(disable=True)`) to keep the loop in our
   hands. This is the Python translation of the Q1 decision.

3. **Non-streaming for M1.** Reassembling streamed chunks into a history
   entry while preserving Gemini 3.x thought signatures is fiddly and the
   official docs warn against doing it by hand. M1 uses `generate_content`
   and prints each turn whole. Streaming is deferred.

Everything else from the agreed plan holds: one tool, structured error
envelope, self-correction as the central test, LoopGuard at M3, JSONL at M4.

## Note on Gemini's sign-off

Gemini approved a TypeScript/pi-ai plan. The language swap is a real change
to that plan (different dependency, AFC instead of Agent, non-streaming M1).
If you want to keep the buy-in loop honest, forward this "what changed"
section to Gemini before going further. None of it alters the goals or
milestones — it's an implementation-substrate change — but it's the kind of
thing the agreed process says to run past Gemini.

## Setup

`engine.py` lives at the repo root. From `agentlab/`:

```bash
uv venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
uv pip install google-genai

export GEMINI_API_KEY=AIza...    # Windows: set GEMINI_API_KEY=...
```

Python 3.10+ (the code uses `list[...]` annotations and `X | Y` unions).
`uv` respects the active venv, so `uv pip install` is a drop-in for `pip install` — faster, no other ceremony needed.

## Run it

```bash
python engine.py "list the files in the current directory and tell me which is largest"
```

Expected shape:
- `TURN 1` — model emits a `bash` tool call (`ls -la` or similar)
- `[tool call] bash({'command': 'ls -la'})`
- `[tool result]` — the structured envelope dict
- `TURN 2` — model reads it, names the largest file, gives a final answer
- `FINAL` — token counts printed

## Verification gate (M1 done when this works)

1. The call returns without an exception.
2. At least one `bash` tool call executes successfully.
3. The model produces a final answer (loop exits via `FINAL`, not
   `TURN CAP HIT`).
4. Token usage prints.

## Things to watch for

- **`gemini-3.5-flash` not resolvable?** Switch `MODEL` to
  `gemini-2.5-flash`. Same code path.
- **400 error about `role` on turn 2.** The function-response role is the one
  API detail I flagged inline in the code (`# VERIFY ON FIRST RUN`). The
  Gemini convention is to return results in a `role="user"` Content; if your
  SDK version disagrees, that's the single line to change.
- **`fc.args` access.** It comes back as a dict-like mapping; we copy it with
  `dict(fc.args)`. If a future arg is a nested object, it's still plain
  dict/list/scalars (the schema only allows those).
- **Thought signatures.** Handled by appending `candidate.content` directly.
  If you ever switch to reconstructing the model turn by hand, you'll have to
  carry `part.thought_signature` yourself — see Google's "Thought signatures"
  doc.

## Inspect the history once

After a successful run, eyeball the conversation structure — it's what M2/M3
build on:

```python
import json
# temporarily, at the end of run_loop before returning:
print(json.dumps([c.model_dump(exclude_none=True) for c in contents], indent=2, default=str))
```

`types.Content` is a Pydantic model, so `.model_dump()` gives you a clean dict
view. Remove the line once you've looked. M4 turns this into a proper JSONL log.
```
