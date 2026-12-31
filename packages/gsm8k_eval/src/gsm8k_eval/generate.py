"""Greedy generation in batches."""

from collections.abc import Callable, Sequence
from typing import Any

import torch
from transformers import GenerationConfig

from gsm8k_eval.scoring import NEXT_QUESTION


def use_plain_greedy(model: Any) -> None:
    """Replace the generation settings that come with a model.

    Chat models ship with settings such as a repetition penalty, which would also change greedy answers.
    Only the tokens that end an answer are kept.
    """
    old = model.generation_config
    model.generation_config = GenerationConfig(do_sample=False, eos_token_id=old.eos_token_id)  # type: ignore[no-untyped-call]


@torch.inference_mode()
def generate(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str],
    *,
    batch_size: int,
    max_new_tokens: int,
    stop_at_next_question: bool,
    on_batch: Callable[[int], None] = lambda _done: None,
) -> list[tuple[str, bool]]:
    """Return for each prompt the new text and whether it ended before the token limit."""
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    stop: dict[str, Any] = (
        {"stop_strings": list(NEXT_QUESTION), "tokenizer": tokenizer} if stop_at_next_question else {}
    )
    eos = model.generation_config.eos_token_id
    ends = set(eos if isinstance(eos, list) else [eos])

    # Prompts of similar length share a batch, so little of it is padding
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]), reverse=True)
    results: list[tuple[str, bool]] = [("", False)] * len(prompts)
    for start in range(0, len(order), batch_size):
        indices = order[start : start + batch_size]
        # A chat template already wrote the special tokens, and the plain prompt needs none for Qwen
        batch = tokenizer([prompts[i] for i in indices], return_tensors="pt", padding=True).to(model.device)
        output = model.generate(**batch, max_new_tokens=max_new_tokens, pad_token_id=tokenizer.pad_token_id, **stop)
        new_tokens = output[:, batch["input_ids"].shape[1] :]
        for index, tokens in zip(indices, new_tokens, strict=True):
            text = tokenizer.decode(tokens, skip_special_tokens=True)
            ended = (
                len(tokens) < max_new_tokens
                or bool(ends & set(tokens.tolist()))
                or any(mark in text for mark in NEXT_QUESTION)
            )
            results[index] = (text, ended)
        on_batch(min(start + batch_size, len(order)))
    return results
