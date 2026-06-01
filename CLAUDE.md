# agentlab

Standing context for Claude Code. Read this at the start of every session.
It holds the goals, structure, decisions already made (so we don't redo them),
and the working rules for this repo.

## What this is

A ground-up exploration of how programs that drive language models actually
work, built to understand the machinery rather than to ship a product. We
avoid the high-level wrapper classes that frameworks provide and write the
loop ourselves so we feel where the seams are.

## Two main goals (kept separate on purpose)

These are co-equal and intentionally decoupled. They share a foundation but
optimize for different things and fail for opposite reasons. Don't build them
as one tangled system.

1. **Self-improving loop** — a program that iterates against a measurable
   score, keeps what works, discards what doesn't, improves while unattended.
   - Lives or dies on **measurement quality**. Characteristic failure: the
     score is gameable, so the optimizer converges on a winning configuration
     that's actually garbage.
2. **Parallel work** — several programs running with light supervision,
   coordinating their output.
   - Lives or dies on **isolation and coordination**. Characteristic failure:
     workers corrupt shared state, or one bug gets multiplied by N.

## Supporting goals (woven in, not separate phases)

- **Automate real repetition.** This is the substrate. Use an actual repeated
  task from real product work as the driving example for the foundation, so
  it stays honest and both branches have something real to optimize or
  parallelize.
- **Context as a first-class artifact.** Push the project's specific knowledge
  into files that the program reads, and treat those files as part of the
  system. Validated differently in each branch: in Branch A, show that adding
  context moves the score; in Branch B, show that shared context keeps
  parallel workers coherent. This CLAUDE.md is itself an instance.
- **Guardrails and safe tools.** Folded into the foundation (T3) and Branch B.
  The tension to hold: autonomy pulls against safety. The synthesis is
  bounded, reversible work inside a sandbox with hard blast-radius limits and
  a human-on-exception escape hatch. Never optimize against production.
- **Voice (speech in → text → speech out).** A separate side track, parallel
  to everything. It's the right forcing function for low-latency streaming,
  which we punt on elsewhere.

## Structure: shared foundation, two branches

Build the foundation once. Then push **one branch at a time** — not both in
parallel, or we re-tangle them.

### Foundation (both branches depend on this)
- **T1** — single, reliable, hand-written loop. *(exists: `engine.py`)*
- **T2** — structured error envelope plus self-correction. The reliability
  bar for a single worker.
- **T3** — containment: turn / token / wall-clock / dollar caps, a clean
  terminal state (done / failed / escalated), and an isolated-workspace
  abstraction. Branch A needs bounded runs it can fire thousands of times;
  Branch B needs per-worker isolation. Same primitive, two uses.

### Branch A — Self-improving loop
- **A1** — scoring harness: fixed task set, deterministic scoring,
  reproducible runs. **Build this absurdly early — right after T1, before
  polishing anything.** Everything downstream depends on the score being
  trustworthy.
- **A2** — a configuration "genome" and the dumbest-possible search over it
  (grid or random over system prompt, tool descriptions, temperature,
  decomposition strategy). Runs unattended, checkpoints the best.
- **A3** — **anti-gaming hardening: held-out task set, repeated runs with
  variance analysis, scores designed to resist gaming. This is where the
  real skill lives.**
- **A4** — the program proposes its own changes to the configuration. Only
  after A3 makes the score trustworthy.

### Branch B — Parallel work
- **B1** — two workers, fully isolated working directories, no shared
  mutable state. Prove isolation before coordination.
- **B2** — result reconciliation: how N outputs become one answer, how
  conflicts resolve.
- **B3** — topology (fan-out, supervisor/worker, pipeline) — picked based
  on a real task.
- **B4** — failure handling at N>1: partial failures, stragglers, one
  worker poisoning the pool.

The branches compose later, by choice: a mature Branch A is how you'd prove
a Branch B topology actually beats a single worker; a mature Branch B is how
you'd run Branch A's search in parallel. Don't build that coupling early.

## Decisions already made (do not re-litigate)

1. **Framework-less, hand-written loop.** We write the send / read / execute
   / append / repeat cycle ourselves. No wrapper classes that hide it.
2. **Python with the native `google-genai` SDK** for the current
   implementation.
3. **Automatic function calling is off.** Set
   `automatic_function_calling=AutomaticFunctionCallingConfig(disable=True)`.
   With it on, the SDK runs the whole tool cycle for us — that's the exact
   thing we're trying to learn, so we drive it manually.
4. **Preserve model-side state on history append.** When managing history by
   hand on Gemini 3.x, append the model's *actual* returned content object
   (not a hand-rebuilt copy) so its `thought_signature` fields ride along.
   The signatures are required on subsequent function-calling turns.
5. **No streaming for now.** Use `generate_content`, not the stream variant.
   Reassembling streamed chunks by hand while preserving thought signatures
   is fiddly and error-prone. Streaming gets done properly in the **voice
   side track**, where latency makes it mandatory.
6. **Provider-neutral seam (recommended, not yet built).** Goal: the loop
   never imports `google.genai` directly. A thin interface takes
   `(messages, tools)` and returns `(text, tool_calls, opaque_blob_to_append)`,
   where the blob hides provider quirks (Gemini's thought signatures,
   Anthropic's prompt caching, etc.) so the loop stays generic. Both main
   goals benefit: Branch A can treat the model as one of the things being
   searched over, Branch B can mix model tiers across workers. Add a second
   provider (Claude or OpenAI) only once the seam is proven — two is enough.
7. **No Go port.** It was always provisional and serves none of the goals.
8. **Measure before polishing.** A score goes in front of us right after T1,
   so every later change is measured rather than just felt.

## Current state and open questions

- `engine.py` exists (T1) and **has been run successfully against the live API** (2026-06-01).
- **VERIFIED:** `role="user"` for function-response turns is correct — multi-turn
  tool calls worked without a 400 error.
- **VERIFIED:** `gemini-3.1-flash-lite` is the active model (switched from `gemini-3.5-flash` which had a 20 req/day free cap).
- **T1 done.** `engine.py` — hand-written loop, verified live.
- **T2 done.** Structured error envelope (`status` field), self-correction,
  `RunState` (DONE / CAPPED / ESCALATED / TIMEOUT / BUDGET).
- **T3 done.** `RunConfig` (turn / token / wall-clock caps), `temp_workspace()`
  context manager, `execute_bash(cwd=)` for workspace isolation.
- **A1 done.** `scorer.py` — 4-task harness, baseline 4/4, `RunState`-based
  completion check, runtime-computed expected answers.
- **Provider seam done.** `provider.py` — `GeminiProvider` + `AnthropicProvider`,
  loop is provider-neutral.
- **Next: A2** — configuration genome + search.

## Working rules

- **Verify against current docs; don't guess.** SDK shapes, event names,
  field names, and role conventions change. When unsure, check the doc, don't
  pattern-match from memory.
- **Measure before polishing, and resist the rush.** A coding assistant makes
  it fast to build something that *looks* like it's working. That speed is
  exactly the trap: without a score, you can't tell working from broken-but-
  plausible. **Do not skip A1.** The natural friction that used to slow us
  down is gone, so the rule has to do the work instead.
- **One branch at a time.** Half a scoring harness plus half a coordinator,
  each demo-working and neither trusted, is the worst outcome.
- **Keep components small.** The original hand-rolled budget was tight on
  purpose. Hold that line.

## Conventions

- Python 3.10+, type hints throughout, `dataclass` for structured records,
  docstrings on non-trivial functions.
- Layout: flat for now — `engine.py` at the repo root alongside this file.
  Promote to a `agentlab/` package directory only when a second module needs
  to import from the first (likely at A1, the scoring harness).
- The shell tool uses synchronous `subprocess.run(..., timeout=...)`. Sync is
  *correct* for a one-shot CLI (no event loop to block), not a compromise.
- Structured results: dataclass → `dataclasses.asdict()` → handed back to the
  model, so it reasons over fields rather than concatenated text.
