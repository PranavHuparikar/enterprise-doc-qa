"""
base.py — Core agentic loop using the Anthropic API.

AgentRunner wraps a Claude model with tools and runs the standard
tool-use loop until the model stops calling tools (end_turn).

Improvements over v1:
- Retry with exponential backoff for transient API errors (rate limits, 529s)
- Optional shared_state context injection: the orchestrator's blackboard is
  prepended to every sub-agent's initial task message so agents don't
  re-discover what previous agents already found.
- Structured result extraction: run() returns the final text AND populates
  self.last_result so the orchestrator can parse findings without regex.
"""

from __future__ import annotations

import json
import os
import time
from typing import Callable

import anthropic


class AgentRunner:
    """
    Drives a single Claude agent through its tool-use loop.

    Args:
        name:           Display name used in logs.
        system_prompt:  The agent's role and instructions.
        tools:          List of Anthropic tool dicts (name, description, input_schema).
        tool_handlers:  Dict mapping tool name → callable(**tool_input) → str.
        model:          Claude model ID.
        max_iterations: Hard cap on tool-call rounds to prevent runaway loops.
        max_tokens:     Max tokens per LLM call.
        verbose:        Print each step to stdout.
        max_retries:    Retries per LLM call on transient errors (rate limit, 529).
    """

    def __init__(
        self,
        name: str,
        system_prompt: str,
        tools: list[dict],
        tool_handlers: dict[str, Callable],
        model: str = "claude-sonnet-4-6",
        max_iterations: int = 20,
        max_tokens: int = 4096,
        verbose: bool = True,
        max_retries: int = 3,
    ):
        self.name = name
        self.system_prompt = system_prompt
        self.tools = tools
        self.tool_handlers = tool_handlers
        self.model = model
        self.max_iterations = max_iterations
        self.max_tokens = max_tokens
        self.verbose = verbose
        self.max_retries = max_retries
        self.last_result: str = ""  # populated after run() — readable by orchestrator

        api_key = os.environ.get("ANTHROPIC_API_KEY", "")
        if not api_key:
            raise EnvironmentError(
                "ANTHROPIC_API_KEY is not set. "
                "Export it before running: set ANTHROPIC_API_KEY=sk-ant-..."
            )
        self.client = anthropic.Anthropic(api_key=api_key)

    def _log(self, msg: str) -> None:
        if self.verbose:
            print(f"  [{self.name}] {msg}")

    def _call_api(self, messages: list[dict]) -> anthropic.types.Message:
        """Call the API with exponential backoff retry on transient errors."""
        last_exc: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                return self.client.messages.create(
                    model=self.model,
                    max_tokens=self.max_tokens,
                    system=self.system_prompt,
                    tools=self.tools or anthropic.NOT_GIVEN,
                    messages=messages,
                )
            except anthropic.RateLimitError as e:
                wait = 2 ** attempt
                self._log(f"Rate limit hit (attempt {attempt}/{self.max_retries}) — retrying in {wait}s")
                time.sleep(wait)
                last_exc = e
            except anthropic.APIStatusError as e:
                if e.status_code in (529, 503, 502):
                    wait = 2 ** attempt
                    self._log(f"API overload {e.status_code} (attempt {attempt}/{self.max_retries}) — retrying in {wait}s")
                    time.sleep(wait)
                    last_exc = e
                else:
                    raise
            except anthropic.APIConnectionError as e:
                wait = 2 ** attempt
                self._log(f"Connection error (attempt {attempt}/{self.max_retries}) — retrying in {wait}s")
                time.sleep(wait)
                last_exc = e
        raise last_exc  # exhausted retries

    def run(self, task: str, shared_state: dict | None = None) -> str:
        """
        Run the agent on `task`. Returns the agent's final text response.

        Args:
            task:         The task description for this agent.
            shared_state: Blackboard from the orchestrator. Key findings from
                          previously-run agents are injected at the top of the
                          task message so this agent doesn't re-discover them.
        """
        # Prepend accumulated context from the orchestrator's blackboard
        if shared_state:
            context_lines = ["[Context from previous agents — use this, don't re-discover it]"]
            for key, value in shared_state.items():
                context_lines.append(f"  {key}: {value}")
            task = "\n".join(context_lines) + "\n\n" + task

        messages: list[dict] = [{"role": "user", "content": task}]
        self._log(f"START — {task[:100]}{'…' if len(task) > 100 else ''}")

        for iteration in range(1, self.max_iterations + 1):
            try:
                response = self._call_api(messages)
            except Exception as e:
                self._log(f"API call failed after all retries: {e}")
                return f"[{self.name}] failed: {e}"

            self._log(f"iter={iteration} stop={response.stop_reason} "
                      f"blocks={len(response.content)}")

            messages.append({"role": "assistant", "content": response.content})

            if response.stop_reason == "end_turn":
                for block in response.content:
                    if hasattr(block, "text") and block.text:
                        self._log(f"DONE — {block.text[:120]}…")
                        self.last_result = block.text
                        return block.text
                self.last_result = ""
                return ""

            if response.stop_reason == "tool_use":
                tool_results = []
                for block in response.content:
                    if block.type != "tool_use":
                        continue

                    handler = self.tool_handlers.get(block.name)
                    self._log(f"TOOL {block.name}({json.dumps(block.input)[:120]})")

                    if handler is None:
                        result_str = f"ERROR: unknown tool '{block.name}'"
                    else:
                        try:
                            raw = handler(**block.input)
                            result_str = raw if isinstance(raw, str) else json.dumps(raw)
                        except Exception as exc:
                            result_str = f"Tool raised exception: {exc}"

                    self._log(f"RESULT {block.name} → {result_str[:200]}")
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": result_str,
                    })

                messages.append({"role": "user", "content": tool_results})

            else:
                self._log(f"Unexpected stop_reason={response.stop_reason}, breaking")
                break

        result = f"[{self.name}] reached max_iterations={self.max_iterations} without finishing."
        self.last_result = result
        return result
