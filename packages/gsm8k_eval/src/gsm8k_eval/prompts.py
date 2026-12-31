"""The two ways of asking a problem."""

from collections.abc import Sequence


PLAIN = "plain"
TAGS = "tags"

# The system prompt that the GRPO math reasoning section trains with
TAGS_SYSTEM_PROMPT = """
Respond in the following format:

<reasoning>
...
</reasoning>
<answer>
...
</answer>
"""


def plain_prompt(question: str, examples: Sequence[tuple[str, str]] = ()) -> str:
    """A text prompt, with solved examples before the question if there are any."""
    solved = "".join(f"Question: {q}\nAnswer: {a}\n\n" for q, a in examples)
    return f"{solved}Question: {question}\nAnswer:"


def tags_messages(question: str) -> list[dict[str, str]]:
    return [{"role": "system", "content": TAGS_SYSTEM_PROMPT}, {"role": "user", "content": question}]
