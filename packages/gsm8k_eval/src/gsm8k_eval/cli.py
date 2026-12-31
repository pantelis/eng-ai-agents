"""Command line: score one model and write results.json and answers.jsonl."""

import argparse
import json
import random
import time
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any

import torch
from datasets import load_dataset
from huggingface_hub import HfApi
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from gsm8k_eval.generate import generate, use_plain_greedy
from gsm8k_eval.prompts import PLAIN, TAGS, plain_prompt, tags_messages
from gsm8k_eval.scoring import extract_answer, reference_answer, wilson_interval


DATASET = "openai/gsm8k"
DATASET_REVISION = "740312add88f781978c0658806c59bc2815b9866"
TEST_PROBLEMS = 1319
EXAMPLE_SEED = 0
# GRPO math reasoning trains with answers of up to 786 tokens
MAX_NEW_TOKENS = {PLAIN: 384, TAGS: 786}


def pinned_revision(name: str, revision: str | None) -> str | None:
    """The commit behind a name on the Hub, so the result says exactly what was scored. None for a folder."""
    if Path(name).is_dir():
        return None
    return HfApi().model_info(name, revision=revision).sha


def summarize(right: int, total: int) -> dict[str, Any]:
    low, high = wilson_interval(right, total)
    return {
        "right": right,
        "percent": round(100 * right / total, 1),
        "interval_95": [round(100 * low, 1), round(100 * high, 1)],
    }


def parse_arguments(arguments: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="gsm8k-eval", description=__doc__)
    parser.add_argument("--model", required=True, help="a model on the Hugging Face Hub, or a folder")
    parser.add_argument("--revision", help="branch, tag or commit of the model (default: newest)")
    parser.add_argument("--adapter", help="a LoRA adapter for the model, on the Hub or in a folder")
    parser.add_argument("--adapter-revision")
    parser.add_argument("--format", choices=[PLAIN, TAGS], default=PLAIN, dest="prompt_format")
    parser.add_argument("--shots", type=int, default=0, help="solved training examples before each problem")
    parser.add_argument("--limit", type=int, help="score only the first problems, to try the command")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-new-tokens", type=int, help="default: 384 for plain, 786 for tags")
    parser.add_argument("--out", type=Path, required=True, help="a new folder for the results")
    options = parser.parse_args(arguments)
    if options.shots < 0 or (options.limit is not None and options.limit < 1):
        parser.error("--shots can't be negative and --limit starts at 1")
    if options.shots and options.prompt_format == TAGS:
        parser.error("--shots works only with --format plain")
    if (options.out / "results.json").exists():
        parser.error(f"{options.out} already holds results")
    return options


def main(arguments: list[str] | None = None) -> None:
    options = parse_arguments(arguments)
    options.out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()

    test = load_dataset(DATASET, "main", split="test", revision=DATASET_REVISION)
    if len(test) != TEST_PROBLEMS:
        message = f"expected {TEST_PROBLEMS} test problems, found {len(test)}"
        raise RuntimeError(message)
    if options.limit:
        test = test.select(range(min(options.limit, len(test))))

    revision = pinned_revision(options.model, options.revision)
    adapter_revision = pinned_revision(options.adapter, options.adapter_revision) if options.adapter else None
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(options.model, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(options.model, revision=revision, dtype="auto").to(device)
    if options.adapter:
        model = PeftModel.from_pretrained(model, options.adapter, revision=adapter_revision).merge_and_unload()
    model.eval()
    use_plain_greedy(model)

    example_rows: list[int] = []
    if options.prompt_format == TAGS:
        prompts = [
            str(tokenizer.apply_chat_template(tags_messages(q), tokenize=False, add_generation_prompt=True))
            for q in test["question"]
        ]
    else:
        examples: list[tuple[str, str]] = []
        if options.shots:
            train = load_dataset(DATASET, "main", split="train", revision=DATASET_REVISION)
            example_rows = random.Random(EXAMPLE_SEED).sample(range(len(train)), options.shots)  # noqa: S311
            examples = [(train[i]["question"], train[i]["answer"]) for i in example_rows]
        prompts = [plain_prompt(q, examples) for q in test["question"]]

    max_new_tokens = options.max_new_tokens or MAX_NEW_TOKENS[options.prompt_format]
    texts = generate(
        model,
        tokenizer,
        prompts,
        batch_size=options.batch_size,
        max_new_tokens=max_new_tokens,
        stop_at_next_question=options.prompt_format == PLAIN,
        # The chat template has already written them
        add_special_tokens=options.prompt_format == PLAIN,
        on_batch=lambda done: print(
            f"{done} of {len(prompts)} problems, {time.monotonic() - started:.0f} s", flush=True
        ),
    )

    counts = {"strict": 0, "lenient": 0, "cut_off": 0}
    with (options.out / "answers.jsonl").open("w") as file:
        for row, (problem, (text, ended)) in enumerate(zip(test, texts, strict=True)):
            wanted = reference_answer(problem["answer"])
            strict = extract_answer(text, strict=True, prompt_format=options.prompt_format)
            lenient = extract_answer(text, strict=False, prompt_format=options.prompt_format)
            strict_right, lenient_right = strict == wanted, lenient == wanted
            record = {
                "problem": row,
                "wanted": str(wanted),
                "strict": None if strict is None else str(strict),
                "lenient": None if lenient is None else str(lenient),
                "strict_right": strict_right,
                "lenient_right": lenient_right,
                "ended": ended,
                "text": text,
            }
            counts["strict"] += strict_right
            counts["lenient"] += lenient_right
            counts["cut_off"] += not ended
            file.write(json.dumps(record) + "\n")

    results = {
        "protocol": "gsm8k",
        "protocol_version": version("gsm8k_eval"),
        "complete": len(test) == TEST_PROBLEMS,
        "problems": len(test),
        "strict": summarize(counts["strict"], len(test)),
        "lenient": summarize(counts["lenient"], len(test)),
        "cut_off": counts["cut_off"],
        "model": {"name": options.model, "revision": revision},
        "adapter": {"name": options.adapter, "revision": adapter_revision} if options.adapter else None,
        "dataset": {"name": DATASET, "revision": DATASET_REVISION, "split": "test"},
        "settings": {
            "format": options.prompt_format,
            "shots": options.shots,
            "example_rows": example_rows,
            "max_new_tokens": max_new_tokens,
            "batch_size": options.batch_size,
            "dtype": str(model.dtype).removeprefix("torch."),
            "device": torch.cuda.get_device_name() if device == "cuda" else "cpu",
        },
        "versions": {name: version(name) for name in ("torch", "transformers", "datasets", "peft")},
        "seconds": round(time.monotonic() - started),
        "finished": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    (options.out / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
