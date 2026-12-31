# gsm8k_eval

Scores a language model on GSM8K, a set of grade school math problems in words. It asks all 1,319 problems
of the test split, takes the most likely token at each step, and compares the final number with the
reference answer. The model never sees these problems while it trains, as long as you train on the `train` split.

You need a GPU. A model of up to 1.5 billion parameters should fit on one with 16 GB.

```bash
cd packages/gsm8k_eval
uv sync
uv run gsm8k-eval --model Qwen/Qwen3-0.6B-Base --out out/base-0-shot
uv run gsm8k-eval --model Qwen/Qwen3-0.6B-Base --shots 4 --out out/base-4-shot
uv run gsm8k-eval --model Qwen/Qwen3-0.6B-Base --adapter <folder or Hub name> --out out/fine-tuned
uv run gsm8k-eval --model Qwen/Qwen2.5-1.5B-Instruct --format tags --out out/instruct-tags
```

To try the command without a GPU, add `--limit 4 --batch-size 4 --max-new-tokens 160`. That takes about a
minute, and `results.json` then says `"complete": false`.

## Two ways to ask

| `--format` | The model gets | The answer belongs |
|---|---|---|
| `plain` | `Question: … Answer:`, with `--shots` solved training problems before it | after `####`, as in the dataset |
| `tags` | the chat prompt of the GRPO math reasoning section | alone between `<answer>` and `</answer>` |

Score a model in the format it was trained with, and compare it with its own starting model in the same format.

## Two scores

- **Strict** counts an answer only where the format wants it.
- **Lenient** takes the last number of the text.

A model that has only learned where to write its answer gains on the strict score and not on the lenient one.
A base model without examples does not know the format, so its strict score is near zero. The fair baseline
for a fine-tuned base model is the same model with `--shots 4`. Base models may also have seen GSM8K in
their own training data, so read a gain over the baseline, not the score alone.

## What it writes

- `results.json`: both scores with their 95% intervals, the exact commits of the model and the dataset, the
  settings, the package versions, and `cut_off`, the number of answers that hit the token limit.
- `answers.jsonl`: for each problem the text of the model, the number read from it, and whether it was right.

The interval says how much the score could move with other problems of the same kind. It says nothing about
another training run: to compare two ways of training, train each several times.

The settings that ship with a model, such as a repetition penalty, are ignored. A different batch size or
GPU can change a few answers, so keep both the same when you compare two models.

## Tests

```bash
uv run pytest
```

They need no GPU and no download.
