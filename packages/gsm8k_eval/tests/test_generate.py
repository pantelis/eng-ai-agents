from types import SimpleNamespace

import pytest
import torch
from gsm8k_eval.cli import parse_arguments
from gsm8k_eval.generate import generate, use_plain_greedy
from transformers import GenerationConfig


class Batch(dict):
    def to(self, _device):
        return self


class Tokenizer:
    """One token per character. Token 0 pads and token 1 ends an answer."""

    pad_token_id = 0
    padding_side = "right"

    def __call__(self, prompts, *, add_special_tokens, **_options):
        self.added_special_tokens = add_special_tokens
        width = max(map(len, prompts))
        assert self.padding_side == "left"
        return Batch(input_ids=torch.tensor([[0] * (width - len(p)) + [ord(c) for c in p] for p in prompts]))

    def decode(self, tokens, **_options):
        return "".join(chr(t) for t in tokens.tolist() if t > 1)


class Model:
    """Repeats the last character of each prompt; only "b" ends its answer before the limit."""

    device = "cpu"
    generation_config = SimpleNamespace(eos_token_id=[1])

    def generate(self, input_ids, max_new_tokens, **_options):
        rows = [[int(row[-1])] * max_new_tokens for row in input_ids]
        for row in rows:
            if row[0] == ord("b"):
                row[-1] = 1
        return torch.cat([input_ids, torch.tensor(rows)], dim=1)


def test_answers_keep_the_order_of_the_prompts():
    tokenizer = Tokenizer()
    options = {"batch_size": 2, "max_new_tokens": 3, "stop_at_next_question": False, "add_special_tokens": False}
    assert generate(Model(), tokenizer, ["a", "long b", "mid c"], **options) == [
        ("aaa", False),
        ("bb", True),
        ("ccc", False),
    ]
    assert tokenizer.added_special_tokens is False


def test_settings_shipped_with_a_model_are_dropped():
    model = SimpleNamespace(
        generation_config=GenerationConfig(do_sample=True, repetition_penalty=1.1, top_p=0.8, eos_token_id=[1, 2])
    )
    use_plain_greedy(model)
    assert not model.generation_config.do_sample
    assert model.generation_config.repetition_penalty in (None, 1.0)
    assert model.generation_config.eos_token_id == [1, 2]


def test_old_results_are_not_overwritten(tmp_path):
    (tmp_path / "results.json").write_text("{}")
    with pytest.raises(SystemExit):
        parse_arguments(["--model", "m", "--out", str(tmp_path)])
    with pytest.raises(SystemExit):
        parse_arguments(["--model", "m", "--out", str(tmp_path / "new"), "--format", "tags", "--shots", "4"])
