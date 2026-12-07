"""Claude (Anthropic Messages API) backend for the multi-turn eval harness.

Used only for the post-test frontier reference runs (see the PREREG addendum of 2026-12-06). It talks to
the API through the official SDK so thinking, stop sequences and prompt caching are set explicitly
instead of being dropped by a proxy.

Protocol notes (kept identical to the Qwen evals wherever the API allows):
  - Same turn-0 prompt, tools, observations, turn budget and verifier.
  - The model reasons in its own thinking (`thinking={"type": "adaptive"}` for the reference run) and
    replies with only `<action>...</action>`: Claude Sonnet 5.5 refuses requests to write its reasoning
    in the reply (`reasoning_extraction`), so the system prompt's turn-format lines and the tool-error
    hint are the only prompt text that differs (see `adapt_for_claude`).
  - `max_tokens` caps thinking + reply together per turn, the same cap the Qwen evals use.
  - `stop_sequences=["</action>"]`; the API strips the matched stop string, so it is restored here
    exactly as the vLLM backend does.
  - Sampling temperature cannot be set on Claude Sonnet 5.5 (the API rejects it); the harness's
    `temperature` argument is ignored and the model's default sampling is used.
"""

from __future__ import annotations

import asyncio
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from env.protocol import ACTION_CLOSE, ACTION_OPEN, STOP_SEQUENCES
from env.rollout import GenerationResult

# USD per million tokens, from platform.claude.com model pages (checked 2026-12-06). Haiku 5.5 uses the
# tier for prompts up to 100,000 tokens (every prompt in these evals is far below that).
PRICES_PER_MTOK: Dict[str, Dict[str, float]] = {
    "claude-sonnet-5-5": {"input": 2.0, "cache_write_5m": 2.5, "cache_read": 0.10, "output": 10.0},
    "claude-haiku-5-5": {"input": 0.10, "cache_write_5m": 0.125, "cache_read": 0.01, "output": 0.50},
}

THINKING_MODES = ("between_tools", "adaptive")


def split_system(conversation: List[Dict[str, str]]) -> Tuple[str, List[Dict[str, str]]]:
    """Move the leading system message to the top-level `system` field the Messages API expects."""
    system = ""
    messages: List[Dict[str, str]] = []
    for i, m in enumerate(conversation):
        if m["role"] == "system":
            if i != 0:
                raise ValueError("Only a leading system message is supported by the frontier eval backend")
            system = m["content"]
        else:
            messages.append({"role": m["role"], "content": m["content"]})
    if not messages or messages[-1]["role"] != "user":
        raise ValueError("Conversation must end with a user turn (no assistant prefill)")
    return system, messages


def finalize_text(text: str, stop_reason: Optional[str]) -> str:
    """Restore the stripped `</action>` and keep only the first action, matching the vLLM backend."""
    if stop_reason == "stop_sequence" and ACTION_OPEN in text and ACTION_CLOSE not in text:
        text = text + ACTION_CLOSE
    if ACTION_CLOSE in text:
        text = text[: text.index(ACTION_CLOSE) + len(ACTION_CLOSE)]
    if ACTION_OPEN in text and ACTION_CLOSE not in text:
        text = text + ACTION_CLOSE
    return text



# Claude Sonnet 5.5 refuses requests that ask it to write its reasoning in the reply
# (`stop_reason="refusal"`, category `reasoning_extraction`). For this backend it reasons in its own
# thinking and replies with only the action; these are the only prompt lines that change.
QWEN_TURN_SHAPE = (
    "Every turn has exactly this shape:\n"
    "<think>\n"
    "2-4 short sentences: what the last observation showed and why your next action follows from it.\n"
    "</think>\n"
    '<action>{"name": "<tool>", "args": {...}}</action>\n'
)
CLAUDE_TURN_SHAPE = (
    "Every turn has exactly this shape (decide from the last observation, then reply with only the action):\n"
    '<action>{"name": "<tool>", "args": {...}}</action>\n'
    "Write the call as JSON inside <action> tags exactly as shown; no other tool-call syntax is read.\n"
)
QWEN_TOOL_ERROR = "Reply with <think>...</think> followed by exactly one valid JSON tool call"
CLAUDE_TOOL_ERROR = "Reply with exactly one valid JSON tool call"


def adapt_for_claude(system: str, messages: List[Dict[str, str]]) -> Tuple[str, List[Dict[str, str]]]:
    """Swap the visible-<think> turn format for an action-only one; fail loudly if the prompt drifted."""
    if QWEN_TURN_SHAPE not in system:
        raise ValueError("SYSTEM_PROMPT turn-shape block changed; update eval/anthropic_generator.py")
    system = system.replace(QWEN_TURN_SHAPE, CLAUDE_TURN_SHAPE)
    adapted = [
        {**m, "content": m["content"].replace(QWEN_TOOL_ERROR, CLAUDE_TOOL_ERROR)} if m["role"] == "user" else m
        for m in messages
    ]
    return system, adapted


class AnthropicGenerator:
    """Async batch generator over the Claude Messages API with a concurrency cap and usage accounting."""

    def __init__(
        self,
        *,
        model: str,
        thinking: str = "between_tools",
        effort: Optional[str] = None,
        max_concurrent: int = 16,
        max_retries: int = 8,
        usage_path: Optional[Path] = None,
        resume_usage: bool = False,
        outage_retries: int = 5,
        outage_backoff_s: float = 30.0,
        client: Any = None,
    ) -> None:
        if thinking not in THINKING_MODES:
            raise ValueError(f"thinking must be one of {THINKING_MODES}, got {thinking!r}")
        if client is None:
            import anthropic

            client = anthropic.AsyncAnthropic(max_retries=max_retries)
        self.client = client
        self.model = model
        self.thinking = thinking
        self.effort = effort
        self.usage_path = usage_path
        self.outage_retries = outage_retries
        self.outage_backoff_s = outage_backoff_s
        self._sem = asyncio.Semaphore(max_concurrent)
        self.usage: Dict[str, Any] = {
            "requests": 0,
            "input_tokens": 0,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
            "output_tokens": 0,
            "stop_reasons": Counter(),
            "refusal_categories": Counter(),
            "thinking_blocks_dropped": 0,
            "server_errors": 0,
            "segments": 1,
        }
        if resume_usage and usage_path is not None and usage_path.exists():
            # A resumed run keeps accumulating spend from the earlier segment(s), including any partial batch.
            prev = json.loads(usage_path.read_text(encoding="utf-8"))
            for k, v in self.usage.items():
                if isinstance(v, Counter):
                    v.update(prev.get(k, {}))
                elif k == "segments":
                    self.usage[k] = int(prev.get(k, 1)) + 1
                else:
                    self.usage[k] = v + int(prev.get(k, 0))

    def request_kwargs(self, conversation: List[Dict[str, str]], max_tokens: int) -> Dict[str, Any]:
        system, messages = adapt_for_claude(*split_system(conversation))
        kwargs: Dict[str, Any] = {
            "model": self.model,
            # Hard cap on thinking + reply together, the same per-turn cap the Qwen evals use.
            "max_tokens": max_tokens,
            "system": system,
            "messages": messages,
            "stop_sequences": list(STOP_SEQUENCES),
            "thinking": {"type": self.thinking},
            # Automatic caching: each turn re-reads the conversation prefix written by the previous turn.
            "cache_control": {"type": "ephemeral"},
        }
        if self.effort:
            kwargs["output_config"] = {"effort": self.effort}
        return kwargs

    def _record(self, resp: Any) -> None:
        u = resp.usage
        self.usage["requests"] += 1
        self.usage["input_tokens"] += int(u.input_tokens or 0)
        self.usage["cache_creation_input_tokens"] += int(u.cache_creation_input_tokens or 0)
        self.usage["cache_read_input_tokens"] += int(u.cache_read_input_tokens or 0)
        self.usage["output_tokens"] += int(u.output_tokens or 0)
        self.usage["stop_reasons"][str(resp.stop_reason)] += 1
        if resp.stop_reason == "refusal":
            details = getattr(resp, "stop_details", None)
            self.usage["refusal_categories"][str(getattr(details, "category", None))] += 1
        self.usage["thinking_blocks_dropped"] += sum(1 for b in resp.content if b.type != "text")

    def cost_usd(self) -> Optional[float]:
        p = PRICES_PER_MTOK.get(self.model)
        if p is None:
            return None
        u = self.usage
        return round(
            (
                u["input_tokens"] * p["input"]
                + u["cache_creation_input_tokens"] * p["cache_write_5m"]
                + u["cache_read_input_tokens"] * p["cache_read"]
                + u["output_tokens"] * p["output"]
            )
            / 1e6,
            6,
        )

    def write_usage(self) -> None:
        if self.usage_path is None:
            return
        payload = {
            "model": self.model,
            "thinking": self.thinking,
            "effort": self.effort or "api_default",
            "temperature": "api_default (not settable)",
            **{k: (dict(v) if isinstance(v, Counter) else v) for k, v in self.usage.items()},
            "estimated_cost_usd": self.cost_usd(),
        }
        self.usage_path.parent.mkdir(parents=True, exist_ok=True)
        self.usage_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    async def _one(self, conversation: List[Dict[str, str]], max_tokens: int) -> GenerationResult:
        import anthropic

        kwargs = self.request_kwargs(conversation, max_tokens)
        resp = None
        # The SDK already retries 5xx/429/connection errors with short backoff; on top of that, wait out
        # longer server-side outages so one failing request cannot abort a whole 64-episode batch.
        for attempt in range(self.outage_retries + 1):
            try:
                async with self._sem:
                    resp = await self.client.messages.create(**kwargs)
                break
            except (anthropic.InternalServerError, anthropic.APIConnectionError, anthropic.RateLimitError):
                if attempt == self.outage_retries:
                    # Persistent server failure: the turn yields no action (counted invalid) and is reported.
                    self.usage["server_errors"] += 1
                    return GenerationResult(text="")
                await asyncio.sleep(self.outage_backoff_s * (attempt + 1))
        self._record(resp)
        text = "".join(b.text for b in resp.content if b.type == "text")
        u = resp.usage
        cache_read = int(u.cache_read_input_tokens or 0)
        return GenerationResult(
            text=finalize_text(text, resp.stop_reason),
            prompt_tokens=int(u.input_tokens or 0) + int(u.cache_creation_input_tokens or 0) + cache_read,
            cached_tokens=cache_read,
            completion_tokens=int(u.output_tokens or 0),
        )

    async def generate_batch(
        self,
        conversations: List[List[Dict[str, str]]],
        *,
        temperature: float = 0.7,  # ignored: not settable on this model
        max_tokens: int = 1536,
    ) -> List[GenerationResult]:
        results = list(await asyncio.gather(*(self._one(c, max_tokens) for c in conversations)))
        self.write_usage()
        return results
