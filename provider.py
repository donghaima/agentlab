"""
provider.py — provider-neutral seam (decision 6 in CLAUDE.md).

The loop in engine.py imports only from here. Neither google.genai nor
anthropic is imported at the module level — adapter __init__ methods pull
in the SDK they need, so unused providers don't need to be installed.

What the seam hides:
  - Gemini:    Content objects with thought_signature fields, role="user" for
               function responses, types.Part.from_function_response format.
  - Anthropic: tool_use_id pairing between calls and results, content block
               list format, Messages API vs. GenerateContent API shape.

The loop sees only: Turn, ToolCall, and three methods on Provider.
History is a list the loop passes through without inspecting — each adapter
appends its own native message type.
"""

from __future__ import annotations

import dataclasses
import json
from typing import Any, Protocol


@dataclasses.dataclass
class ToolDef:
    """Provider-neutral tool definition (name, description, JSON Schema params)."""
    name: str
    description: str
    parameters: dict  # JSON Schema object describing the parameters


@dataclasses.dataclass
class ToolCall:
    """One tool call from the model."""
    id: str    # Anthropic needs this to match results; Gemini: set to name
    name: str
    args: dict


@dataclasses.dataclass
class Turn:
    """Parsed output from one model call."""
    text: str | None
    tool_calls: list[ToolCall]
    usage_tokens: int = 0  # input + output tokens this call; 0 if provider doesn't report


class Provider(Protocol):
    label: str  # e.g. "gemini/gemini-3.5-flash" — shown in engine output

    def add_user_message(self, history: list[Any], text: str) -> None: ...

    def send(self, history: list[Any]) -> Turn:
        """Call the model. Appends the model's response to history in-place."""
        ...

    def add_tool_results(
        self,
        history: list[Any],
        calls: list[ToolCall],
        results: list[dict],
    ) -> None: ...


# ---------------------------------------------------------------------------
# Gemini adapter
# ---------------------------------------------------------------------------

class GeminiProvider:
    """
    Wraps google-genai with AFC disabled.

    Key detail: send() appends candidate.content (the SDK's own object) rather
    than a hand-rebuilt copy. This preserves thought_signature fields, which
    Gemini 3.x requires on subsequent function-calling turns.
    """

    def __init__(self, model: str, system: str, tools: list[ToolDef]) -> None:
        from google import genai
        from google.genai import types as gt
        self._gt = gt
        self._client = genai.Client()
        self._model = model
        self.label = f"gemini/{model}"
        self._config = gt.GenerateContentConfig(
            system_instruction=system,
            tools=[self._build_gemini_tool(tools)],
            automatic_function_calling=gt.AutomaticFunctionCallingConfig(disable=True),
        )

    def _build_gemini_tool(self, tools: list[ToolDef]):
        gt = self._gt
        return gt.Tool(function_declarations=[
            gt.FunctionDeclaration(
                name=t.name,
                description=t.description,
                parameters=self._to_gemini_schema(t.parameters),
            )
            for t in tools
        ])

    # Built once when the first schema is converted; avoids rebuilding per recursive call.
    _TYPE_MAP: dict | None = None

    def _to_gemini_schema(self, d: dict):
        """Recursively convert a JSON Schema dict to a types.Schema object."""
        gt = self._gt
        if GeminiProvider._TYPE_MAP is None:
            GeminiProvider._TYPE_MAP = {
                "object": gt.Type.OBJECT, "string": gt.Type.STRING,
                "integer": gt.Type.INTEGER, "number": gt.Type.NUMBER,
                "boolean": gt.Type.BOOLEAN, "array": gt.Type.ARRAY,
            }
        props = {k: self._to_gemini_schema(v) for k, v in d.get("properties", {}).items()}
        return gt.Schema(
            type=GeminiProvider._TYPE_MAP.get(d.get("type", "string"), gt.Type.STRING),
            description=d.get("description"),
            properties=props or None,
            required=d.get("required"),
        )

    def add_user_message(self, history: list[Any], text: str) -> None:
        gt = self._gt
        history.append(gt.Content(role="user", parts=[gt.Part(text=text)]))

    def send(self, history: list[Any]) -> Turn:
        response = self._client.models.generate_content(
            model=self._model, contents=history, config=self._config,
        )
        candidate = response.candidates[0]
        history.append(candidate.content)  # SDK object — preserves thought_signature

        texts = [
            p.text for p in (candidate.content.parts or [])
            if getattr(p, "text", None)
        ]
        calls = [
            ToolCall(id=fc.name, name=fc.name, args=dict(fc.args or {}))
            for fc in (response.function_calls or [])
        ]
        usage = response.usage_metadata
        tokens = (usage.prompt_token_count or 0) + (usage.candidates_token_count or 0) if usage else 0
        return Turn(text="\n".join(texts) or None, tool_calls=calls, usage_tokens=tokens)

    def add_tool_results(
        self, history: list[Any], calls: list[ToolCall], results: list[dict],
    ) -> None:
        gt = self._gt
        parts = [
            gt.Part.from_function_response(name=c.name, response=r)
            for c, r in zip(calls, results)
        ]
        # Function responses travel as a user-role turn on the Gemini API.
        history.append(gt.Content(role="user", parts=parts))


# ---------------------------------------------------------------------------
# Anthropic adapter
# ---------------------------------------------------------------------------

class AnthropicProvider:
    """
    Wraps the Anthropic Messages API.

    Key detail: Anthropic pairs tool results to calls via tool_use_id.
    ToolCall.id carries the block.id from the tool_use content block so
    add_tool_results() can reconstruct the pairing correctly.
    """

    def __init__(self, model: str, system: str, tools: list[ToolDef]) -> None:
        import anthropic
        self._client = anthropic.Anthropic()
        self._model = model
        self._system = system
        self.label = f"anthropic/{model}"
        # Anthropic's tool format: input_schema is a JSON Schema object
        self._tools = [
            {"name": t.name, "description": t.description, "input_schema": t.parameters}
            for t in tools
        ]

    def add_user_message(self, history: list[Any], text: str) -> None:
        history.append({"role": "user", "content": text})

    def send(self, history: list[Any]) -> Turn:
        response = self._client.messages.create(
            model=self._model,
            max_tokens=4096,
            system=self._system,
            tools=self._tools,
            messages=history,
        )
        # Append the assistant turn. The SDK accepts its own content block
        # objects here; they serialize correctly on the next round-trip.
        history.append({"role": "assistant", "content": response.content})

        text_parts: list[str] = []
        calls: list[ToolCall] = []
        for block in response.content:
            if block.type == "text":
                text_parts.append(block.text)
            elif block.type == "tool_use":
                calls.append(ToolCall(id=block.id, name=block.name, args=dict(block.input)))

        tokens = response.usage.input_tokens + response.usage.output_tokens
        return Turn(text="\n".join(text_parts) or None, tool_calls=calls, usage_tokens=tokens)

    def add_tool_results(
        self, history: list[Any], calls: list[ToolCall], results: list[dict],
    ) -> None:
        history.append({
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": c.id,
                    "content": json.dumps(r),
                }
                for c, r in zip(calls, results)
            ],
        })
