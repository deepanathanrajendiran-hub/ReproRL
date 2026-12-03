"""Build recovery SFT traces: the teacher fixes a deliberately broken test (SFT v2 add-on).

SFT v1 never showed a test failing for the test's own reasons, so the student learned "any pytest
failure -> BUG". For winning v2 traces that ran exactly one test:
  1. keep the conversation up to the teacher's first run_pytest turn;
  2. swap that test for a broken variant (drop a used import -> NameError, or point a repo import at a
     module that does not exist -> ModuleNotFoundError) and run it FOR REAL in the sandbox;
  3. let the teacher continue from the real error output.
The broken turn is stored with "train": False: it stays in the context, but gets no loss, so SFT learns
the fix and never the mistake. Only verified continuations are kept (R = 1.0, v2 format, at least one
test run after the broken one, CLEAN still needs a passing test). Train split only.

Writes data/sft_recovery_train_v2.jsonl and the combined SFT v2 training file data/sft_train_v2.jsonl
(verified v2 traces + recovery traces).

Usage:
  LITELLM_API_KEY=<key> SANDBOX_TOKEN=<token> \\
    uv run python -m data.distill_recovery --model chatgpt/gpt-6.1-sol
"""

from __future__ import annotations

import argparse
import ast
import asyncio
import json
import math
import os
import random
import re
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from data.distill_sft import is_clean_sft_winner
from env.protocol import ACTION_CLOSE, ACTION_OPEN, THINK_CLOSE, THINK_OPEN, parse_tool_call, pytest_exit_codes, split_think, normalize_turn, MAX_TURNS
from env.rollout import OpenAICompatGenerator, RolloutEngine, SandboxClient, format_pytest_observation
from mac_sandbox.runner import ROOT_DIR

_TEST_SIDE_ERROR_RE = re.compile(r"\b(NameError|ModuleNotFoundError|ImportError)\b")


def _replace_statement(lines: List[str], node: ast.stmt, new_text: str) -> str:
    """Replace the source lines of a top-level statement (new_text "" deletes it)."""
    replacement = [new_text + "\n"] if new_text else []
    return "".join(lines[: node.lineno - 1] + replacement + lines[node.end_lineno :])


def broken_variants(test_code: str, repo_packages: set[str]) -> List[Tuple[str, str]]:
    """Realistic broken versions of a working test, as (kind, code), repo-related variants first.

    - missing_import: drop one imported name the test uses -> NameError when it runs;
    - wrong_module:   import a repo symbol from a sibling module that does not exist -> ModuleNotFoundError.
    """
    try:
        tree = ast.parse(test_code)
    except SyntaxError:
        return []
    lines = test_code.splitlines(keepends=True)
    used = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    found: List[Tuple[bool, str, str]] = []  # (is_repo, kind, code)
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            is_repo = node.module.split(".")[0] in repo_packages
            if is_repo:
                parts = node.module.split(".")
                wrong = (
                    ".".join(parts[:-1] + ["utils" if parts[-1] != "utils" else "helpers"])
                    if len(parts) > 1
                    else f"{parts[0]}.core"
                )
                new = ast.unparse(ast.ImportFrom(module=wrong, names=node.names, level=0))
                found.append((True, "wrong_module", _replace_statement(lines, node, new)))
            for alias in node.names:
                name = alias.asname or alias.name
                if name != "*" and name in used:
                    rest = [a for a in node.names if a is not alias]
                    new = ast.unparse(ast.ImportFrom(module=node.module, names=rest, level=0)) if rest else ""
                    found.append((is_repo, "missing_import", _replace_statement(lines, node, new)))
                    break
        elif isinstance(node, ast.Import):
            for alias in node.names:
                name = alias.asname or alias.name.split(".")[0]
                if name in used:
                    rest = [a for a in node.names if a is not alias]
                    new = ast.unparse(ast.Import(names=rest)) if rest else ""
                    is_repo = alias.name.split(".")[0] in repo_packages
                    found.append((is_repo, "missing_import", _replace_statement(lines, node, new)))
                    break
    found.sort(key=lambda f: not f[0])  # stable: repo-related first
    return [(kind, code) for _, kind, code in found if code != test_code]


def repo_packages(modified_files: List[str]) -> set[str]:
    return {f.split("/")[0].removesuffix(".py") for f in modified_files}


def first_test_turn(messages: List[Dict[str, str]]) -> Optional[int]:
    for i, m in enumerate(messages):
        if m["role"] == "assistant":
            call = parse_tool_call(m["content"])
            if call is not None and call.name == "run_pytest":
                return i
    return None


def broken_turn(think: str, test_code: str) -> Dict[str, Any]:
    call = {"name": "run_pytest", "args": {"test_code": test_code}}
    action = json.dumps(call, ensure_ascii=False, separators=(",", ":"))
    content = f"{THINK_OPEN}\n{think}\n{THINK_CLOSE}\n{ACTION_OPEN}{action}{ACTION_CLOSE}"
    return {"role": "assistant", "content": content}


def is_recovery_winner(ep: Dict[str, Any]) -> bool:
    """A verified v2 winner that ran at least one test after the injected broken one."""
    return is_clean_sft_winner(ep) and len(pytest_exit_codes(ep["messages"])) >= 2


async def build_prefix(
    sb: SandboxClient, row: Dict[str, Any], task: Dict[str, Any], prefer: str
) -> Optional[Tuple[List[Dict[str, Any]], int, str]]:
    """Conversation up to and including a broken test and its REAL sandbox output, or None."""
    msgs = row["messages"]
    i = first_test_turn(msgs)
    if i is None:
        return None
    think, _ = split_think(msgs[i]["content"])
    call = parse_tool_call(msgs[i]["content"])
    variants = broken_variants(str(call.args.get("test_code", "")), repo_packages(task["modified_files"]))
    variants.sort(key=lambda v: v[0] != prefer)  # alternate kinds across traces
    for kind, code in variants[:3]:
        res = await sb.run_pytest(task["task_id"], code)
        out = f"{res['stdout']}\n{res['stderr']}"
        if res["exit_code"] != 0 and not res["timed_out"] and _TEST_SIDE_ERROR_RE.search(out):
            prefix = [dict(m) for m in msgs[:i]]
            prefix += [broken_turn(think, code), {"role": "user", "content": format_pytest_observation(res)}]
            return prefix, i, kind
    return None


def _export_row(ep: Dict[str, Any], masked_index: int, kind: str) -> Dict[str, Any]:
    messages = [
        {**m, "content": normalize_turn(m["content"])} if m["role"] == "assistant" else dict(m)
        for m in ep["messages"]
    ]
    messages[masked_index]["train"] = False
    codes = pytest_exit_codes(messages)
    return {
        "task_id": ep["task_id"],
        "repo_key": ep["repo_key"],
        "label": ep["label"],
        "is_buggy": ep["is_buggy"],
        "turns": ep["turns"],
        "verdict": ep["verdict"],
        "pytest_exit_codes": codes,
        "iterated": True,
        "recovery_kind": kind,
        "masked_turn_index": masked_index,
        "messages": messages,
    }


async def run(args: argparse.Namespace) -> Dict[str, Any]:
    splits = json.loads(Path(args.splits).read_text(encoding="utf-8"))
    train_ids = set(splits["task_ids"]["train"])
    train_repos = set(splits["repos"]["train"])
    tasks = {
        d["task_id"]: d
        for d in (json.loads(ln) for ln in Path(args.tasks).read_text(encoding="utf-8").splitlines() if ln.strip())
    }
    verified = [json.loads(ln) for ln in Path(args.verified).read_text(encoding="utf-8").splitlines() if ln.strip()]

    raw_out, rec_out = Path(args.raw_out), Path(args.out)
    done_raw = [json.loads(ln) for ln in raw_out.read_text(encoding="utf-8").splitlines()] if raw_out.exists() else []
    attempted = {d["task_id"] for d in done_raw}

    # One single-test winner per task, train split only; BUG and CLEAN capped separately.
    by_task: Dict[str, Dict[str, Any]] = {}
    for r in verified:
        assert r["task_id"] in train_ids and r["repo_key"] in train_repos, f"Leakage blocked: {r['task_id']}"
        if len(r["pytest_exit_codes"]) == 1 and r["task_id"] not in by_task:
            by_task[r["task_id"]] = r
    rng = random.Random(args.seed)
    picked: List[Dict[str, Any]] = []
    for is_bug, cap in ((True, args.max_bug), (False, args.max_clean)):
        pool = sorted((r for r in by_task.values() if r["is_buggy"] == is_bug), key=lambda r: r["task_id"])
        rng.shuffle(pool)
        picked += pool[:cap]
    todo = [r for r in picked if r["task_id"] not in attempted]
    print(f"[recovery] candidates={len(picked)} already_attempted={len(picked) - len(todo)} todo={len(todo)}")

    gen = OpenAICompatGenerator(
        base_url=args.llm_base_url, model=args.model, api_key=args.api_key, max_concurrent=args.max_concurrent,
        timeout_s=180.0,
    )
    async with SandboxClient(args.sandbox_url, args.sandbox_token, timeout_s=90.0) as sb:
        engine = RolloutEngine(gen, sb, max_turns=args.max_turns, pytest_timeout_s=10.0)
        for b in range(math.ceil(len(todo) / args.batch_size)):
            chunk = todo[b * args.batch_size : (b + 1) * args.batch_size]
            built = []
            for j, row in enumerate(chunk):
                prefer = "missing_import" if (b * args.batch_size + j) % 2 == 0 else "wrong_module"
                out = await build_prefix(sb, row, tasks[row["task_id"]], prefer)
                if out is None:
                    print(f"  [skip] {row['task_id']}: no broken variant produced a test-side error")
                    with raw_out.open("a", encoding="utf-8") as f:
                        f.write(json.dumps({"task_id": row["task_id"], "skipped": "no_variant"}) + "\n")
                    continue
                built.append((row, *out))
            if not built:
                continue
            eps, stats = await engine.run_batch(
                [tasks[row["task_id"]] for row, *_ in built],
                prefixes=[prefix for _, prefix, _, _ in built],
                temperature=args.temperature,
                max_tokens=args.max_tokens,
            )
            wins = 0
            with raw_out.open("a", encoding="utf-8") as f:
                for ep, (_row, _prefix, idx, kind) in zip(eps, built):
                    d = asdict(ep)
                    d.update({"recovery_kind": kind, "masked_turn_index": idx})
                    f.write(json.dumps(d) + "\n")
                    wins += is_recovery_winner(d)
            print(f"  [B{b + 1}] recovery wins={wins}/{len(built)} | time={stats.total_s:.1f}s")

    # Export: one recovery trace per task, then the combined SFT v2 training file.
    raw = [json.loads(ln) for ln in raw_out.read_text(encoding="utf-8").splitlines()] if raw_out.exists() else []
    rec_rows: Dict[str, Dict[str, Any]] = {}
    for d in raw:
        if "messages" in d and d["task_id"] not in rec_rows and is_recovery_winner(d):
            rec_rows[d["task_id"]] = _export_row(d, d["masked_turn_index"], d["recovery_kind"])
    rec_out.write_text("".join(json.dumps(r) + "\n" for r in rec_rows.values()), encoding="utf-8")
    combined = verified + list(rec_rows.values())
    Path(args.combined_out).write_text("".join(json.dumps(r) + "\n" for r in combined), encoding="utf-8")

    rec = list(rec_rows.values())
    summary = {
        "recovery_traces": len(rec),
        "recovery_bug": sum(1 for r in rec if r["is_buggy"]),
        "recovery_clean": sum(1 for r in rec if not r["is_buggy"]),
        "by_kind": {k: sum(1 for r in rec if r["recovery_kind"] == k) for k in ("missing_import", "wrong_module")},
        "attempted": sum(1 for d in raw if "messages" in d),
        "skipped_no_variant": sum(1 for d in raw if d.get("skipped")),
        "combined_traces": len(combined),
    }
    print(json.dumps(summary, indent=2))
    print(f"Saved {rec_out} and combined SFT v2 file {args.combined_out}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build recovery SFT traces from verified v2 winners")
    parser.add_argument("--llm-base-url", default=os.environ.get("LITELLM_BASE_URL", "http://127.0.0.1:4000/v1"))
    parser.add_argument("--api-key", default=os.environ.get("LITELLM_API_KEY") or os.environ.get("OPENAI_API_KEY", ""))
    parser.add_argument("--model", required=True)
    parser.add_argument("--sandbox-url", default=os.environ.get("SANDBOX_URL", "http://127.0.0.1:8000"))
    parser.add_argument("--sandbox-token", default=os.environ.get("SANDBOX_TOKEN", ""))
    parser.add_argument("--tasks", default=str(ROOT_DIR / "data" / "tasks.jsonl"))
    parser.add_argument("--splits", default=str(ROOT_DIR / "data" / "splits.json"))
    parser.add_argument("--verified", default=str(ROOT_DIR / "data" / "sft_verified_train_v2.jsonl"))
    parser.add_argument("--raw-out", default=str(ROOT_DIR / "data" / "sft_recovery_raw_v2.jsonl"))
    parser.add_argument("--out", default=str(ROOT_DIR / "data" / "sft_recovery_train_v2.jsonl"))
    parser.add_argument("--combined-out", default=str(ROOT_DIR / "data" / "sft_train_v2.jsonl"))
    parser.add_argument("--max-bug", type=int, default=40)
    parser.add_argument("--max-clean", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-concurrent", type=int, default=8)
    parser.add_argument("--max-turns", type=int, default=MAX_TURNS)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    if not args.api_key:
        raise SystemExit("Set LITELLM_API_KEY (or pass --api-key)")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
