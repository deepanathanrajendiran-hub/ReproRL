"""Smoke-test the LiteLLM ChatGPT proxy with the exact request OpenAICompatGenerator sends.

Sends the real Turn-0 prompt for one BUG and one CLEAN val task and reports whether the reply
parses as a tool call, whether the turn is a well-formed <think>/<action> pair, whether text runs past </action> (stop is dropped by the backend),
finish_reason, token usage and latency.

Usage:
  set -a; source .env; set +a
  PYTHONPATH=. uv run python scripts/litellm_smoke.py --model chatgpt/gpt-6.1-sol
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import httpx

from env.protocol import ACTION_CLOSE, STOP_SEQUENCES, build_turn0_messages, is_well_formed_turn, parse_tool_call


def _one_task_per_label(tasks_path: Path, splits_path: Path) -> list[dict]:
    val_ids = set(json.loads(splits_path.read_text(encoding="utf-8"))["task_ids"]["val"])
    picked: dict[str, dict] = {}
    with tasks_path.open(encoding="utf-8") as f:
        for line in f:
            task = json.loads(line)
            if task["task_id"] in val_ids and task["label"] not in picked:
                picked[task["label"]] = task
            if len(picked) == 2:
                break
    return list(picked.values())


def main() -> None:
    parser = argparse.ArgumentParser(description="Smoke-test the LiteLLM ChatGPT proxy")
    parser.add_argument("--base-url", default="http://127.0.0.1:4000/v1")
    parser.add_argument("--model", default="chatgpt/gpt-6.1-sol")
    parser.add_argument("--api-key", default=os.environ.get("LITELLM_MASTER_KEY", ""))
    parser.add_argument("--tasks", default="data/tasks.jsonl")
    parser.add_argument("--splits", default="data/splits.json")
    args = parser.parse_args()

    headers = {"Authorization": f"Bearer {args.api_key}"}
    with httpx.Client(base_url=args.base_url, headers=headers, timeout=300.0) as client:
        r = client.get("/models")
        listed = [m["id"] for m in r.json().get("data", [])] if r.is_success else r.text[:300]
        print(f"[models] HTTP {r.status_code}: {listed}")

        for task in _one_task_per_label(Path(args.tasks), Path(args.splits)):
            messages = build_turn0_messages(
                repo_name=task["repo"],
                diff_text=task["diff_text"],
                modified_files=task["modified_files"],
                repo_tree=task["repo_tree"],
            )
            # Same body as OpenAICompatGenerator.generate_batch (env/rollout.py).
            body = {
                "model": args.model,
                "messages": messages,
                "temperature": 0.7,
                "max_tokens": 512,
                "stop": list(STOP_SEQUENCES),
            }
            t0 = time.perf_counter()
            r = client.post("/chat/completions", json=body)
            elapsed = time.perf_counter() - t0
            print(f"\n=== {task['label']} | {task['task_id']} | HTTP {r.status_code} in {elapsed:.1f}s")
            if not r.is_success:
                print(r.text[:2000])
                continue

            data = r.json()
            choice = data["choices"][0]
            text = choice["message"].get("content") or ""
            call = parse_tool_call(text)
            tail = text.split(ACTION_CLOSE, 1)[1].strip() if ACTION_CLOSE in text else ""
            first = text[: text.index(ACTION_CLOSE) + len(ACTION_CLOSE)] if ACTION_CLOSE in text else text
            print(f"finish_reason={choice.get('finish_reason')}  usage={json.dumps(data.get('usage'))}")
            print(f"tool_call={'OK: ' + call.name if call else 'NONE (counts as invalid)'}  "
                  f"well_formed={is_well_formed_turn(first)}  chars_after_action={len(tail)}")
            print("--- reply (first 1500 chars) ---")
            print(text[:1500] if text else "<empty>")


if __name__ == "__main__":
    main()
