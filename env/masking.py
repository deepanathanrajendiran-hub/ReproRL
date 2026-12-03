"""Guardrails #2, #3 & Gen-Train Equivalence: Assistant-only loss/KL masking and zero-truncation checks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Protocol, Sequence

from env.protocol import format_chat_messages


class PromptTruncationError(RuntimeError):
    """Raised when any trajectory exceeds max_seq_len (Guardrail #3: 0% silent truncation)."""


class PrefixDriftError(RuntimeError):
    """Raised when rollout-generation prompt tokens diverge from training-sequence prefix tokens."""


class ChatTokenizer(Protocol):
    def apply_chat_template(
        self,
        conversation: list[dict[str, str]],
        tokenize: bool = False,
        add_generation_prompt: bool = False,
    ) -> str: ...

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]: ...


@dataclass(frozen=True)
class MaskedTrajectory:
    input_ids: list[int]
    loss_mask: list[int]
    seq_len: int
    assistant_tokens: int
    non_assistant_tokens: int
    truncated: bool
    turn_header_ends: tuple[int, ...] = ()


def build_assistant_loss_mask(
    tokenizer: ChatTokenizer,
    messages: list[dict[str, Any]],
    *,
    max_seq_len: int = 5120,
    strict_no_truncation: bool = True,
) -> MaskedTrajectory:
    """Build exact token-level loss_mask where ONLY assistant-generated tokens have mask=1.

    Uses `env.protocol.format_chat_messages` (the exact same `<think>`-preserving renderer used by
    `VLLMLocalGenerator`) and hard-asserts that every turn's generation prompt token IDs are an exact
    prefix of the full training sequence (zero gen-vs-train prefix drift for multi-turn GRPO).

    System prompts, Turn-0 user prompts, chat-template assistant headers
    (e.g. `<|im_start|>assistant\\n` or `<|im_start|>assistant\\n<think>\\n`), and all tool-output
    turns strictly receive mask=0. An assistant message with `"train": False` stays in the context
    but also gets mask=0.
    """
    input_ids: list[int] = []
    loss_mask: list[int] = []
    turn_header_ends: list[int] = []

    prefix: list[dict[str, Any]] = []
    prev_len = 0
    asst_turn_idx = 0

    for msg in messages:
        role = msg["role"]
        if role == "assistant":
            asst_turn_idx += 1
            # 1. Include assistant role header (and auto-opened `<think>\n` if native thinking) with mask=0
            gen_prompt_text = format_chat_messages(
                tokenizer, prefix, add_generation_prompt=True
            )
            gen_prompt_ids = tokenizer.encode(gen_prompt_text, add_special_tokens=False)
            if gen_prompt_ids[:prev_len] != input_ids:
                raise PrefixDriftError(
                    f"Prior prefix drifted before assistant turn {asst_turn_idx}: "
                    f"prev_len={prev_len}, gen_len={len(gen_prompt_ids)}"
                )
            header_delta = gen_prompt_ids[prev_len:]
            input_ids.extend(header_delta)
            loss_mask.extend([0] * len(header_delta))
            header_end = len(gen_prompt_ids)
            turn_header_ends.append(header_end)

            # 2. Include actual assistant completion + turn EOS with mask=1 (0 for "train": False turns)
            prefix.append(msg)
            after_text = format_chat_messages(
                tokenizer, prefix, add_generation_prompt=False
            )
            after_ids = tokenizer.encode(after_text, add_special_tokens=False)
            if after_ids[:header_end] != gen_prompt_ids:
                raise PrefixDriftError(
                    f"Generation prompt drifted from training sequence at assistant turn {asst_turn_idx}: "
                    f"header_end={header_end}, after_len={len(after_ids)}"
                )
            asst_delta = after_ids[header_end:]
            input_ids.extend(asst_delta)
            loss_mask.extend([1 if msg.get("train", True) else 0] * len(asst_delta))
            prev_len = len(after_ids)
        else:
            # System prompt, Turn-0 prompt, and all tool-output turns get mask=0
            prefix.append(msg)
            after_text = format_chat_messages(
                tokenizer, prefix, add_generation_prompt=False
            )
            after_ids = tokenizer.encode(after_text, add_special_tokens=False)
            if after_ids[:prev_len] != input_ids:
                raise PrefixDriftError(
                    f"Non-assistant turn ({role}) mutated earlier token IDs: "
                    f"prev_len={prev_len}, after_len={len(after_ids)}"
                )
            delta = after_ids[prev_len:]
            input_ids.extend(delta)
            loss_mask.extend([0] * len(delta))
            prev_len = len(after_ids)

    assert len(input_ids) == len(loss_mask), "input_ids and loss_mask length mismatch"
    truncated = len(input_ids) > max_seq_len
    if truncated and strict_no_truncation:
        raise PromptTruncationError(
            f"Trajectory length {len(input_ids)} exceeds max_seq_len={max_seq_len} "
            "(Guardrail #3 forbids silent truncation)"
        )
    if truncated:
        input_ids = input_ids[:max_seq_len]
        loss_mask = loss_mask[:max_seq_len]

    asst_toks = sum(loss_mask)
    return MaskedTrajectory(
        input_ids=input_ids,
        loss_mask=loss_mask,
        seq_len=len(input_ids),
        assistant_tokens=asst_toks,
        non_assistant_tokens=len(loss_mask) - asst_toks,
        truncated=truncated,
        turn_header_ends=tuple(turn_header_ends),
    )


def assert_gen_train_equivalence(
    tokenizer: ChatTokenizer,
    messages: list[dict[str, Any]],
    *,
    expected_prompt_lens: Optional[Sequence[int]] = None,
    max_seq_len: int = 16384,
) -> MaskedTrajectory:
    """Hard check proving that generation prompts at every turn match the single-sequence training prefix.

    Raises `PrefixDriftError` if any turn's generation prompt token IDs differ from `mt.input_ids[:end]`,
    or if `expected_prompt_lens` (recorded live by vLLM) differs from the training prefix lengths.
    """
    mt = build_assistant_loss_mask(
        tokenizer, messages, max_seq_len=max_seq_len, strict_no_truncation=True
    )
    prefix: list[dict[str, Any]] = []
    turn_idx = 0
    for msg in messages:
        if msg["role"] == "assistant":
            gen_text = format_chat_messages(tokenizer, prefix, add_generation_prompt=True)
            gen_ids = tokenizer.encode(gen_text, add_special_tokens=False)
            end = mt.turn_header_ends[turn_idx]
            if gen_ids != mt.input_ids[:end]:
                raise PrefixDriftError(
                    f"Gen/train token mismatch at turn {turn_idx + 1}: "
                    f"len(gen_ids)={len(gen_ids)} vs header_end={end}"
                )
            if expected_prompt_lens is not None and turn_idx < len(expected_prompt_lens):
                if expected_prompt_lens[turn_idx] != len(gen_ids):
                    raise PrefixDriftError(
                        f"vLLM recorded prompt_tokens={expected_prompt_lens[turn_idx]} at turn "
                        f"{turn_idx + 1}, but training prefix has {len(gen_ids)} tokens"
                    )
            turn_idx += 1
        prefix.append(msg)
    if expected_prompt_lens is not None and len(expected_prompt_lens) != turn_idx:
        raise PrefixDriftError(
            f"Recorded {len(expected_prompt_lens)} rollout turns, but conversation has {turn_idx} assistant turns"
        )
    return mt


def shift_for_causal_lm(
    input_ids: Sequence[int], loss_mask: Sequence[int]
) -> tuple[list[int], list[int], list[int]]:
    """Return (model_inputs, target_labels, target_mask) aligned for next-token prediction.

    Position t predicts target_labels[t] = input_ids[t+1] weighted by target_mask[t] = loss_mask[t+1].
    """
    if len(input_ids) != len(loss_mask) or len(input_ids) < 2:
        raise ValueError("Need matching sequences of length >= 2")
    return list(input_ids[:-1]), list(input_ids[1:]), list(loss_mask[1:])


def assert_zero_truncation(trajectories: Sequence[MaskedTrajectory]) -> float:
    """Guardrail #3 batch-level check: hard-assert truncated_frac == 0.0."""
    if not trajectories:
        return 0.0
    n_trunc = sum(1 for t in trajectories if t.truncated)
    frac = n_trunc / len(trajectories)
    if frac > 0.0:
        raise PromptTruncationError(
            f"truncated_frac={frac:.4f} ({n_trunc}/{len(trajectories)} trajectories truncated)"
        )
    return 0.0
