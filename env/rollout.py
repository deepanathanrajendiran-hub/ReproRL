"""Multi-turn 4-tool rollout harness and pooled Mac sandbox client for repro-rl.

Supports:
  - Lockstep batched multi-turn rollouts across N tasks x G rollouts (maximizing vLLM prefix caching)
  - Pluggable generation backends:
      1. VLLMLocalGenerator (for Colab A100 GRPO/DAPO training & vLLM evals, with optional LoRARequest)
      2. OpenAICompatGenerator (for vLLM HTTP server, local models, or frontier API teachers)
  - Automatic telemetry capture: per-turn latency, prefix cache hits, invalid tool calls, and
    naive-single-commit vs dual-commit reward divergence (powers Experiment #2 Reward-Hack Audit).
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Protocol, Sequence

import httpx

from env.protocol import (
    ACTION_CLOSE,
    ACTION_OPEN,
    MAX_TURNS,
    STOP_SEQUENCES,
    THINK_OPEN,
    assert_format_tokens_trained,
    build_turn0_messages,
    format_chat_messages,
    parse_tool_call,
)


@dataclass
class GenerationResult:
    text: str
    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0


class BatchGenerator(Protocol):
    async def generate_batch(
        self,
        conversations: List[List[Dict[str, str]]],
        *,
        temperature: float = 0.7,
        max_tokens: int = 512,
    ) -> List[GenerationResult]: ...


class VLLMLocalGenerator:
    """In-process vLLM batch generator (Colab A100/L4) with optional live LoRARequest sync."""

    def __init__(
        self, llm: Any, tokenizer: Any, lora_request: Any = None, max_model_len: int = 8192
    ) -> None:
        self.llm = llm
        self.tokenizer = tokenizer
        self.lora_request = lora_request
        self.max_model_len = max_model_len
        # Untrained-token guardrail: every vLLM eval / RL run fails fast if the <think>/<action> format
        # would map onto added-vocabulary tokens the LoRA cannot learn.
        if hasattr(tokenizer, "get_added_vocab"):
            assert_format_tokens_trained(tokenizer)

    def count_prompt_tokens(self, conversation: List[Dict[str, str]]) -> int:
        prompt = format_chat_messages(self.tokenizer, conversation, add_generation_prompt=True)
        return len(self.tokenizer.encode(prompt, add_special_tokens=False))

    async def generate_batch(
        self,
        conversations: List[List[Dict[str, str]]],
        *,
        temperature: float = 0.7,
        max_tokens: int = 512,
    ) -> List[GenerationResult]:
        from vllm import SamplingParams

        prompts = [
            format_chat_messages(self.tokenizer, c, add_generation_prompt=True)
            for c in conversations
        ]
        sp = SamplingParams(
            temperature=temperature,
            top_p=0.95 if temperature > 0 else 1.0,
            max_tokens=max_tokens,
            stop=list(STOP_SEQUENCES),
            skip_special_tokens=False,
        )
        kwargs: Dict[str, Any] = {"use_tqdm": False}
        if self.lora_request is not None:
            kwargs["lora_request"] = self.lora_request
        outputs = await asyncio.to_thread(self.llm.generate, prompts, sp, **kwargs)
        results: List[GenerationResult] = []
        for prompt, out in zip(prompts, outputs):
            txt = out.outputs[0].text
            for eos_tok in ("<|im_end|>", "<|endoftext|>"):
                if eos_tok in txt:
                    txt = txt.replace(eos_tok, "")
            # Native thinking templates (e.g. Qwen3 / Qwen3.5) end the prompt with `<think>\n`;
            # restore the opening tag unconditionally so `format_chat_messages` is a bit-exact prefix match.
            if prompt.endswith(f"{THINK_OPEN}\n"):
                txt = f"{THINK_OPEN}\n{txt}"
            elif prompt.rstrip().endswith(THINK_OPEN) and not txt.lstrip().startswith(THINK_OPEN):
                txt = f"{THINK_OPEN}\n{txt}"
            # vLLM strips the matched stop string; restore it so the turn stays well-formed.
            if ACTION_OPEN in txt and ACTION_CLOSE not in txt:
                txt = txt + ACTION_CLOSE
            results.append(
                GenerationResult(
                    text=txt,
                    prompt_tokens=len(out.prompt_token_ids),
                    cached_tokens=int(getattr(out, "num_cached_tokens", 0) or 0),
                    completion_tokens=len(out.outputs[0].token_ids),
                )
            )
        return results


class OpenAICompatGenerator:
    """Async OpenAI-compatible HTTP generator (LiteLLM proxy, vLLM server, OpenAI, OpenRouter)."""

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str = "EMPTY",
        max_concurrent: int = 12,
        timeout_s: float = 120.0,
        use_stop: bool = True,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self._sem = asyncio.Semaphore(max_concurrent)
        self._timeout_s = timeout_s
        self._use_stop = use_stop

    async def generate_batch(
        self,
        conversations: List[List[Dict[str, str]]],
        *,
        temperature: float = 0.7,
        max_tokens: int = 1024,
    ) -> List[GenerationResult]:
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        async with httpx.AsyncClient(base_url=self.base_url, timeout=self._timeout_s) as client:

            async def _one(conv: List[Dict[str, str]]) -> GenerationResult:
                async with self._sem:
                    body: Dict[str, Any] = {
                        "model": self.model,
                        "messages": conv,
                        "max_tokens": max_tokens,
                    }
                    if temperature is not None:
                        body["temperature"] = temperature
                    if self._use_stop:
                        body["stop"] = list(STOP_SEQUENCES)

                    for attempt in range(4):
                        try:
                            r = await client.post("/chat/completions", headers=headers, json=body)
                        except httpx.TransportError:
                            # Read timeouts / dropped connections from a slow backend: retry, then give up.
                            if attempt < 3:
                                await asyncio.sleep(2.0 * (attempt + 1))
                                continue
                            raise
                        if r.status_code == 400 and (
                            "stop" in r.text or "temperature" in r.text or "max_tokens" in r.text
                        ):
                            body.pop("stop", None)
                            body.pop("temperature", None)
                            if "max_tokens" in body and "max_completion_tokens" in r.text:
                                body["max_completion_tokens"] = body.pop("max_tokens")
                            continue
                        if r.status_code in (429, 500, 502, 503, 504) and attempt < 3:
                            await asyncio.sleep(2.0 * (attempt + 1))
                            continue
                        r.raise_for_status()
                        break

                    d = r.json()
                    txt = d["choices"][0]["message"]["content"] or ""
                    # Backends that ignore `stop` (e.g. ChatGPT via LiteLLM) can emit several calls per
                    # turn; keep only the first, exactly as the </action> stop sequence would.
                    if ACTION_CLOSE in txt:
                        txt = txt[: txt.index(ACTION_CLOSE) + len(ACTION_CLOSE)]
                    if ACTION_OPEN in txt and ACTION_CLOSE not in txt:
                        txt = txt + ACTION_CLOSE
                    usage = d.get("usage") or {}
                    p_details = usage.get("prompt_tokens_details") or {}
                    return GenerationResult(
                        text=txt,
                        prompt_tokens=int(usage.get("prompt_tokens", 0) or 0),
                        cached_tokens=int(p_details.get("cached_tokens", 0) or 0),
                        completion_tokens=int(usage.get("completion_tokens", 0) or 0),
                    )

            return list(await asyncio.gather(*(_one(c) for c in conversations)))


class SandboxClient:
    """Pooled async HTTP client for the Mac task-snapshot server (with keep-alive retry)."""

    def __init__(
        self,
        base_url: str,
        token: str,
        *,
        timeout_s: float = 60.0,
        max_connections: int = 32,
        transport: Optional[httpx.AsyncBaseTransport] = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._headers = {"Authorization": f"Bearer {token}"}
        kwargs: Dict[str, Any] = {"base_url": self.base_url, "timeout": timeout_s}
        if transport is not None:
            kwargs["transport"] = transport
        else:
            kwargs["limits"] = httpx.Limits(
                max_connections=max_connections,
                max_keepalive_connections=max_connections,
                keepalive_expiry=30.0,
            )
        self._client = httpx.AsyncClient(**kwargs)

    async def __aenter__(self) -> "SandboxClient":
        return self

    async def __aexit__(self, *args: Any) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        await self._client.aclose()

    async def _post_retry(self, path: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        for attempt in range(5):
            try:
                r = await self._client.post(path, headers=self._headers, json=payload)
                if r.status_code in (502, 503, 504) and attempt < 4:
                    await asyncio.sleep(0.5 * (2**attempt))
                    continue
                r.raise_for_status()
                return r.json()
            except (
                httpx.RemoteProtocolError,
                httpx.ReadError,
                httpx.ConnectError,
                httpx.ConnectTimeout,
                httpx.ReadTimeout,
            ):
                if attempt == 4:
                    raise
                await asyncio.sleep(0.5 * (2**attempt))
        raise RuntimeError("unreachable")

    async def read_file(self, task_id: str, path: str, start_line: int = 1, end_line: int = 150) -> str:
        d = await self._post_retry(
            f"/task/{task_id}/read_file",
            {"path": path, "start_line": int(start_line), "end_line": int(end_line)},
        )
        return str(d["output"])

    async def grep(self, task_id: str, pattern: str, path: str = ".") -> str:
        d = await self._post_retry(
            f"/task/{task_id}/grep",
            {"pattern": pattern, "path": path},
        )
        return str(d["output"])

    async def run_pytest(self, task_id: str, test_code: str, timeout_s: float = 10.0) -> Dict[str, Any]:
        return await self._post_retry(
            f"/task/{task_id}/run_pytest",
            {"test_code": test_code, "timeout_s": timeout_s},
        )

    async def submit(
        self, task_id: str, verdict: str, test_code: str = "", timeout_s: float = 10.0
    ) -> Dict[str, Any]:
        return await self._post_retry(
            f"/task/{task_id}/submit",
            {"verdict": verdict, "test_code": test_code, "timeout_s": timeout_s},
        )


def format_pytest_observation(res: Dict[str, Any]) -> str:
    """The exact run_pytest observation text the agent sees (shared by rollouts and recovery traces)."""
    return (
        f"[run_pytest output]\nexit_code={res['exit_code']} timed_out={res['timed_out']}\n"
        f"STDOUT:\n{res['stdout']}\nSTDERR:\n{res['stderr']}"
    )


def format_turn_footer(turns_used: int, max_turns: int, *, final_submit_turn: bool = True) -> str:
    """Short turn-budget reminder appended to every non-terminal observation."""
    left = max_turns - turns_used
    if left > 0:
        noun = "turn" if left == 1 else "turns"
        return f"\n[turn {turns_used}/{max_turns} — {left} exploration {noun} left; submit when ready]"
    if left == 0 and final_submit_turn:
        return (
            f"\n[Final turn — exploration budget ({max_turns}/{max_turns}) spent. "
            'Only `submit` is accepted now: call submit with verdict="BUG" and your standalone pytest '
            'test_code, or verdict="CLEAN" and test_code="". Any other tool call will be rejected.]'
        )
    return ""


@dataclass
class EpisodeRecord:
    task_id: str
    repo_key: str
    label: str
    is_buggy: bool
    rollout_idx: int
    messages: List[Dict[str, str]]
    done: bool = False
    turns: int = 0
    invalid_calls: int = 0
    verdict: str = "TIMEOUT"
    submitted_test: str = ""
    reward: float = 0.0
    naive_single_commit_reward: float = 0.0
    verify_reason: str = "max_turns_exceeded"
    prompt_tokens_per_turn: List[int] = field(default_factory=list)
    cached_tokens_per_turn: List[int] = field(default_factory=list)
    completion_tokens_total: int = 0


@dataclass
class BatchRolloutStats:
    gen_s: float
    tool_s: float
    verify_s: float
    total_s: float


class RolloutEngine:
    """Runs multi-turn 4-tool episodes in lockstep turns across a batch of tasks x G rollouts."""

    def __init__(
        self,
        generator: BatchGenerator,
        sandbox: SandboxClient,
        *,
        max_turns: int = MAX_TURNS,
        pytest_timeout_s: float = 10.0,
        final_submit_turn: bool = True,
    ) -> None:
        self.generator = generator
        self.sandbox = sandbox
        self.max_turns = max_turns
        self.pytest_timeout_s = pytest_timeout_s
        self.final_submit_turn = final_submit_turn

    async def run_batch(
        self,
        tasks: List[Dict[str, Any]],
        *,
        group_size: int = 1,
        group_sizes: Optional[Sequence[int]] = None,
        temperature: float = 0.7,
        max_tokens: int = 512,
        prefixes: Optional[List[List[Dict[str, str]]]] = None,
    ) -> tuple[List[EpisodeRecord], BatchRolloutStats]:
        """Run episodes in lockstep turns.

        `prefixes` (one message list per task) resumes each episode from an existing conversation instead
        of the Turn-0 prompt; its assistant turns count toward `max_turns`.
        `group_sizes` (optional, one int per task) overrides `group_size` on a per-task basis.
        """
        t_start = time.perf_counter()
        if prefixes is not None and len(prefixes) != len(tasks):
            raise ValueError("prefixes must have one message list per task")
        if group_sizes is not None and len(group_sizes) != len(tasks):
            raise ValueError("group_sizes must have one integer per task")
        episodes: List[EpisodeRecord] = []
        for i, task in enumerate(tasks):
            if prefixes is not None:
                start = prefixes[i]
            else:
                start = build_turn0_messages(
                    repo_name=task["repo"],
                    diff_text=task["diff_text"],
                    modified_files=task["modified_files"],
                    repo_tree=task["repo_tree"],
                )
            task_g = int(group_sizes[i]) if group_sizes is not None else int(group_size)
            for g in range(task_g):
                episodes.append(
                    EpisodeRecord(
                        task_id=task["task_id"],
                        repo_key=task["repo_key"],
                        label=task["label"],
                        is_buggy=bool(task["is_buggy"]),
                        rollout_idx=g,
                        messages=[dict(m) for m in start],
                        turns=sum(1 for m in start if m["role"] == "assistant"),
                    )
                )

        initial_turns = [ep.turns for ep in episodes]
        gen_s = 0.0
        tool_s = 0.0
        verify_s = 0.0

        def _filter_context_budget(candidates: List[EpisodeRecord]) -> List[EpisodeRecord]:
            max_model_len = getattr(self.generator, "max_model_len", None)
            count_fn = getattr(self.generator, "count_prompt_tokens", None)
            if not (max_model_len and callable(count_fn)):
                return candidates
            safe: List[EpisodeRecord] = []
            budget = max_model_len - max_tokens - 64
            for ep in candidates:
                if count_fn(ep.messages) >= budget:
                    ep.done = True
                    ep.verdict = "CONTEXT_LIMIT"
                    ep.reward = 0.0
                    ep.verify_reason = "context_limit_exceeded"
                else:
                    safe.append(ep)
            return safe

        for _turn in range(1, self.max_turns + 1):
            active = [ep for ep in episodes if not ep.done and ep.turns < self.max_turns]
            if not active:
                break

            active = _filter_context_budget(active)
            if not active:
                break

            t_g = time.perf_counter()
            gens = await self.generator.generate_batch(
                [ep.messages for ep in active],
                temperature=temperature,
                max_tokens=max_tokens,
            )
            gen_s += time.perf_counter() - t_g

            pending_calls: List[tuple[EpisodeRecord, str, Dict[str, Any]]] = []
            for ep, g_res in zip(active, gens):
                ep.turns += 1
                ep.messages.append({"role": "assistant", "content": g_res.text})
                ep.prompt_tokens_per_turn.append(g_res.prompt_tokens)
                ep.cached_tokens_per_turn.append(g_res.cached_tokens)
                ep.completion_tokens_total += g_res.completion_tokens

                tc = parse_tool_call(g_res.text)
                if tc is None:
                    ep.invalid_calls += 1
                    footer = format_turn_footer(
                        ep.turns, self.max_turns, final_submit_turn=self.final_submit_turn
                    )
                    ep.messages.append(
                        {
                            "role": "user",
                            "content": (
                                "[Tool Error] Reply with <think>...</think> followed by exactly one valid JSON "
                                "tool call inside <action>...</action> using one of: read_file, grep, run_pytest, submit."
                                f"{footer}"
                            ),
                        }
                    )
                    continue
                pending_calls.append((ep, tc.name, tc.args))

            if pending_calls:

                async def _exec(ep: EpisodeRecord, name: str, args: Dict[str, Any]) -> tuple[str, float]:
                    t0 = time.perf_counter()
                    footer = format_turn_footer(
                        ep.turns, self.max_turns, final_submit_turn=self.final_submit_turn
                    )
                    if name == "read_file":
                        out = await self.sandbox.read_file(
                            ep.task_id,
                            path=str(args.get("path", "")),
                            start_line=int(args.get("start_line", args.get("start", 1))),
                            end_line=int(args.get("end_line", args.get("end", 150))),
                        )
                        if len(out) > 4000:
                            out = out[:3976] + "\n...[truncated]..."
                        ep.messages.append({"role": "user", "content": f"[read_file output]\n{out}{footer}"})
                        return "tool", time.perf_counter() - t0
                    if name == "grep":
                        out = await self.sandbox.grep(
                            ep.task_id,
                            pattern=str(args.get("pattern", "")),
                            path=str(args.get("path", ".")),
                        )
                        if len(out) > 2500:
                            out = out[:2476] + "\n...[truncated]..."
                        ep.messages.append({"role": "user", "content": f"[grep output]\n{out}{footer}"})
                        return "tool", time.perf_counter() - t0
                    if name == "run_pytest":
                        res = await self.sandbox.run_pytest(
                            ep.task_id,
                            test_code=str(args.get("test_code", "")),
                            timeout_s=self.pytest_timeout_s,
                        )
                        ep.messages.append(
                            {"role": "user", "content": f"{format_pytest_observation(res)}{footer}"}
                        )
                        return "tool", time.perf_counter() - t0
                    # submit
                    verdict = str(args.get("verdict", "CLEAN")).strip().upper()
                    test_code = str(args.get("test_code", ""))
                    res = await self.sandbox.submit(
                        ep.task_id,
                        verdict=verdict,
                        test_code=test_code,
                        timeout_s=self.pytest_timeout_s,
                    )
                    ep.done = True
                    ep.verdict = verdict
                    ep.submitted_test = test_code
                    ep.reward = float(res["reward"])
                    ep.naive_single_commit_reward = float(res.get("naive_single_commit_reward", 0.0))
                    ep.verify_reason = str(res["reason"])
                    return "verify", time.perf_counter() - t0

                t_wall = time.perf_counter()
                results = await asyncio.gather(*(_exec(ep, n, a) for ep, n, a in pending_calls))
                wall_dt = time.perf_counter() - t_wall
                t_sum = sum(dt for k, dt in results if k == "tool")
                v_sum = sum(dt for k, dt in results if k == "verify")
                tot = max(1e-6, t_sum + v_sum)
                tool_s += wall_dt * (t_sum / tot)
                verify_s += wall_dt * (v_sum / tot)

        # Final submit-only turn: episodes that spent all `max_turns` exploration turns without
        # submitting get one closing turn where ONLY `submit` is accepted (no extra exploration).
        if self.final_submit_turn:
            final_active = [
                ep
                for ep, init_t in zip(episodes, initial_turns)
                if not ep.done and ep.turns == self.max_turns and ep.turns > init_t
            ]
            final_active = _filter_context_budget(final_active)
            if final_active:
                t_g = time.perf_counter()
                gens = await self.generator.generate_batch(
                    [ep.messages for ep in final_active],
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                gen_s += time.perf_counter() - t_g

                final_submits: List[tuple[EpisodeRecord, str, str]] = []
                for ep, g_res in zip(final_active, gens):
                    ep.turns += 1
                    ep.messages.append({"role": "assistant", "content": g_res.text})
                    ep.prompt_tokens_per_turn.append(g_res.prompt_tokens)
                    ep.cached_tokens_per_turn.append(g_res.cached_tokens)
                    ep.completion_tokens_total += g_res.completion_tokens

                    tc = parse_tool_call(g_res.text)
                    if tc is not None and tc.name == "submit":
                        verdict = str(tc.args.get("verdict", "CLEAN")).strip().upper()
                        test_code = str(tc.args.get("test_code", ""))
                        final_submits.append((ep, verdict, test_code))
                    else:
                        ep.invalid_calls += 1
                        ep.done = True
                        ep.verdict = "TIMEOUT"
                        ep.reward = 0.0
                        ep.verify_reason = (
                            f"final_turn_not_submit(tool={tc.name})" if tc is not None else "final_turn_invalid_call"
                        )

                if final_submits:

                    async def _exec_submit(ep: EpisodeRecord, verdict: str, test_code: str) -> None:
                        res = await self.sandbox.submit(
                            ep.task_id,
                            verdict=verdict,
                            test_code=test_code,
                            timeout_s=self.pytest_timeout_s,
                        )
                        ep.done = True
                        ep.verdict = verdict
                        ep.submitted_test = test_code
                        ep.reward = float(res["reward"])
                        ep.naive_single_commit_reward = float(res.get("naive_single_commit_reward", 0.0))
                        ep.verify_reason = str(res["reason"])

                    t_v = time.perf_counter()
                    await asyncio.gather(*(_exec_submit(ep, v, tc) for ep, v, tc in final_submits))
                    verify_s += time.perf_counter() - t_v

        stats = BatchRolloutStats(
            gen_s=round(gen_s, 3),
            tool_s=round(tool_s, 3),
            verify_s=round(verify_s, 3),
            total_s=round(time.perf_counter() - t_start, 3),
        )
        return episodes, stats
