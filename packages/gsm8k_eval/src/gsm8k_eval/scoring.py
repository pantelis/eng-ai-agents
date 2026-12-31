"""Reads the final number of a solution and turns counts into a score. Needs no model and no GPU."""

import math
import re
from decimal import Decimal


# A plain base model often goes on and writes a next question. Nothing after one of these marks counts.
NEXT_QUESTION = ("\nQuestion:", "\n[Question]")

NUMBER = r"-?\$?(?:\d[\d,]*(?:\.\d+)?|\.\d+)"
# The number has to end there: 42/2, 42e3 and 42 + 3 are not the answer 42
NUMBER_ENDS = r"(?=[%.,;:!?)]*(?:\s|$))(?![ \t]*[-+*/^=\u00d7\u00f7][ \t]*[\d(])"
AFTER_HASHES = re.compile(rf"####\s*({NUMBER}){NUMBER_ENDS}")
IN_ANSWER_TAG = re.compile(rf"<answer>\s*({NUMBER})\s*</answer>")
ANY_NUMBER = re.compile(NUMBER)


def to_number(text: str) -> Decimal:
    return Decimal(text.replace(",", "").replace("$", ""))


def extract_answer(text: str, *, strict: bool, prompt_format: str = "plain") -> Decimal | None:
    """Return the answer a solution gives, or None.

    Strict reads only the place where the format puts the answer: after `####` for `plain`, alone between
    the answer tags for `tags`. Lenient takes the last number of the text, wherever it stands.
    """
    if prompt_format == "plain":
        for mark in NEXT_QUESTION:
            text = text.split(mark, maxsplit=1)[0]
    if strict:
        match = (AFTER_HASHES if prompt_format == "plain" else IN_ANSWER_TAG).search(text)
        return to_number(match.group(1)) if match else None
    numbers = ANY_NUMBER.findall(text)
    return to_number(numbers[-1]) if numbers else None


def reference_answer(solution: str) -> Decimal:
    """The number after `####` in a solution of the dataset."""
    answer = extract_answer(solution, strict=True)
    if answer is None:
        message = f"no '####' answer in the reference solution: {solution[-80:]!r}"
        raise ValueError(message)
    return answer


def wilson_interval(right: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """95% interval for a share of right answers. It covers the choice of problems, not a new training."""
    if total == 0:
        message = "no problems were scored"
        raise ValueError(message)
    share = right / total
    scale = 1 + z**2 / total
    center = (share + z**2 / (2 * total)) / scale
    half = z / scale * math.sqrt(share * (1 - share) / total + z**2 / (4 * total**2))
    return max(0.0, center - half), min(1.0, center + half)
