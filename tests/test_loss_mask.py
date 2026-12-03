"""Guardrails #2 & #3: Assistant-only loss/KL masking and zero-truncation unit tests."""

from __future__ import annotations

import pytest

from env.masking import (
    PrefixDriftError,
    PromptTruncationError,
    assert_gen_train_equivalence,
    assert_zero_truncation,
    build_assistant_loss_mask,
    shift_for_causal_lm,
)
from env.protocol import format_chat_messages


class FakeQwenChatTokenizer:
    """Deterministic whitespace tokenizer mirroring Qwen2.5 `<|im_start|>` chat template."""

    def __init__(self) -> None:
        self._vocab: dict[str, int] = {}
        self._rev: dict[int, str] = {}

    def _id(self, tok: str) -> int:
        if tok not in self._vocab:
            idx = len(self._vocab) + 1
            self._vocab[tok] = idx
            self._rev[idx] = tok
        return self._vocab[tok]

    def apply_chat_template(
        self,
        conversation: list[dict[str, str]],
        tokenize: bool = False,
        add_generation_prompt: bool = False,
    ) -> str:
        assert not tokenize
        parts = []
        for msg in conversation:
            parts.append(f"<|im_start|> {msg['role']} {msg['content']} <|im_end|>")
        if add_generation_prompt:
            parts.append("<|im_start|> assistant")
        return " ".join(parts)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [self._id(tok) for tok in text.split() if tok]

    def decode_tokens(self, ids: list[int]) -> list[str]:
        return [self._rev[i] for i in ids]


def test_only_assistant_completion_tokens_have_mask_1() -> None:
    tok = FakeQwenChatTokenizer()
    messages = [
        {"role": "system", "content": "SYS_RULE_A SYS_RULE_B"},
        {"role": "user", "content": "DIFF_LINE_1 DIFF_LINE_2"},
        {"role": "assistant", "content": "CALL_READ_FILE"},
        {"role": "user", "content": "TOOL_OUT_SECRET_1 TOOL_OUT_SECRET_2"},
        {"role": "assistant", "content": "CALL_RUN_PYTEST"},
        {"role": "user", "content": "PYTEST_STDERR_LINE"},
        {"role": "assistant", "content": "CALL_SUBMIT_BUG"},
    ]

    masked = build_assistant_loss_mask(tok, messages, max_seq_len=5120)
    decoded = tok.decode_tokens(masked.input_ids)

    masked_on = [t for t, m in zip(decoded, masked.loss_mask) if m == 1]
    masked_off = [t for t, m in zip(decoded, masked.loss_mask) if m == 0]

    # Exact assistant content + <|im_end|> per assistant turn MUST have mask=1
    assert masked_on == [
        "CALL_READ_FILE",
        "<|im_end|>",
        "CALL_RUN_PYTEST",
        "<|im_end|>",
        "CALL_SUBMIT_BUG",
        "<|im_end|>",
    ]

    # Zero system, Turn-0 diff, tool output, or assistant role headers may leak into mask=1
    for forbidden in (
        "SYS_RULE_A",
        "DIFF_LINE_1",
        "TOOL_OUT_SECRET_1",
        "TOOL_OUT_SECRET_2",
        "PYTEST_STDERR_LINE",
        "<|im_start|>",
        "assistant",
        "user",
        "system",
    ):
        assert forbidden not in masked_on, f"Leaked non-assistant token {forbidden} into loss_mask=1"
        assert forbidden in masked_off

    assert masked.truncated is False
    assert assert_zero_truncation([masked]) == 0.0


def test_causal_lm_shift_preserves_exact_tool_output_zero_gradient() -> None:
    tok = FakeQwenChatTokenizer()
    messages = [
        {"role": "system", "content": "SYS"},
        {"role": "user", "content": "PROMPT"},
        {"role": "assistant", "content": "ASST_1"},
        {"role": "user", "content": "TOOL_OUTPUT_TOKEN"},
        {"role": "assistant", "content": "ASST_2"},
    ]
    masked = build_assistant_loss_mask(tok, messages, max_seq_len=5120)
    _, labels, target_mask = shift_for_causal_lm(masked.input_ids, masked.loss_mask)

    label_toks = tok.decode_tokens(labels)
    trained_targets = [t for t, m in zip(label_toks, target_mask) if m == 1]
    assert trained_targets == ["ASST_1", "<|im_end|>", "ASST_2", "<|im_end|>"]
    assert "TOOL_OUTPUT_TOKEN" not in trained_targets


def test_zero_truncation_guardrail_raises_loudly() -> None:
    tok = FakeQwenChatTokenizer()
    messages = [
        {"role": "system", "content": "SYS"},
        {"role": "user", "content": " ".join(f"TOK_{i}" for i in range(100))},
        {"role": "assistant", "content": "RESP"},
    ]

    with pytest.raises(PromptTruncationError):
        build_assistant_loss_mask(tok, messages, max_seq_len=32, strict_no_truncation=True)

    # Even if built non-strictly, batch-level Guardrail #3 MUST still catch and raise
    non_strict = build_assistant_loss_mask(tok, messages, max_seq_len=32, strict_no_truncation=False)
    assert non_strict.truncated is True
    with pytest.raises(PromptTruncationError):
        assert_zero_truncation([non_strict])

def test_assistant_turn_marked_train_false_stays_in_context_without_loss() -> None:
    tok = FakeQwenChatTokenizer()
    messages = [
        {"role": "system", "content": "SYS"},
        {"role": "user", "content": "PROMPT"},
        {"role": "assistant", "content": "BROKEN_TEST", "train": False},
        {"role": "user", "content": "NAME_ERROR"},
        {"role": "assistant", "content": "FIXED_TEST"},
    ]
    masked = build_assistant_loss_mask(tok, messages, max_seq_len=5120)
    toks = tok.decode_tokens(masked.input_ids)
    trained = [t for t, m in zip(toks, masked.loss_mask) if m == 1]
    assert "BROKEN_TEST" in toks  # still in the context the fix is conditioned on
    assert trained == ["FIXED_TEST", "<|im_end|>"]


class FakeQwen35ThinkingTokenizer:
    """Mimics Qwen3.5: native Jinja crashes on system-only & strips <think>, while unified template preserves it."""

    chat_template = "{%- if enable_thinking %}<|im_start|>assistant\n<think>\n{%- endif %}"

    def __init__(self) -> None:
        self._vocab: dict[str, int] = {}
        self._rev: dict[int, str] = {}

    def _id(self, tok: str) -> int:
        if tok not in self._vocab:
            idx = len(self._vocab) + 1
            self._vocab[tok] = idx
            self._rev[idx] = tok
        return self._vocab[tok]

    def apply_chat_template(
        self,
        conversation: list[dict[str, str]],
        tokenize: bool = False,
        add_generation_prompt: bool = False,
    ) -> str:
        raise AssertionError("Qwen3.5 native Jinja must be bypassed by unified format_chat_messages!")

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        # Tokenize special markers cleanly and split remaining text into words/newlines
        import re

        tokens = re.findall(r"<\|im_start\|>|<\|im_end\|>|<think>|</think>|<action>|</action>|\n|[^\s<]+|<", text)
        return [self._id(t) for t in tokens]

    def decode_tokens(self, ids: list[int]) -> list[str]:
        return [self._rev[i] for i in ids]


def test_qwen35_shared_template_preserves_prior_think_and_gen_train_equivalence() -> None:
    tok = FakeQwen35ThinkingTokenizer()
    messages = [
        {"role": "system", "content": "SYS_PROMPT"},
        {"role": "user", "content": "DIFF_PAYLOAD"},
        {
            "role": "assistant",
            "content": "<think>\nREASON_TURN_1\n</think>\n<action>CALL_1</action>",
        },
        {"role": "user", "content": "OBS_TURN_1"},
        {
            "role": "assistant",
            "content": "<think>\nREASON_TURN_2\n</think>\n<action>CALL_2</action>",
        },
    ]

    # Simulate vLLM generation prompt lengths at Turn 1 and Turn 2
    p1 = tok.encode(format_chat_messages(tok, messages[:2], add_generation_prompt=True), add_special_tokens=False)
    p2 = tok.encode(format_chat_messages(tok, messages[:4], add_generation_prompt=True), add_special_tokens=False)

    # Prior <think> block MUST still be present in Turn 2's generation prompt (no stripping!)
    p2_decoded = tok.decode_tokens(p2)
    assert "REASON_TURN_1" in p2_decoded

    mt = assert_gen_train_equivalence(tok, messages, expected_prompt_lens=[len(p1), len(p2)], max_seq_len=5120)
    decoded = tok.decode_tokens(mt.input_ids)
    trained = [t for t, m in zip(decoded, mt.loss_mask) if m == 1]

    # Auto-opened `<think>` header is mask=0; completion tokens after `<think>\n` through `<|im_end|>` are mask=1
    assert "REASON_TURN_1" in trained and "CALL_1" in trained
    assert "REASON_TURN_2" in trained and "CALL_2" in trained
    assert "SYS_PROMPT" not in trained and "DIFF_PAYLOAD" not in trained and "OBS_TURN_1" not in trained
    assert "<think>" not in trained

    # Recorded prompt length mismatch MUST fail loudly
    with pytest.raises(PrefixDriftError):
        assert_gen_train_equivalence(tok, messages, expected_prompt_lens=[len(p1), len(p2) - 1], max_seq_len=5120)

    # Missing `<think>\n` opening on assistant turn MUST fail loudly as PrefixDriftError
    bad_msgs = list(messages[:2]) + [{"role": "assistant", "content": "NO_THINK_HEADER"}]
    with pytest.raises(PrefixDriftError):
        build_assistant_loss_mask(tok, bad_msgs, max_seq_len=5120)
