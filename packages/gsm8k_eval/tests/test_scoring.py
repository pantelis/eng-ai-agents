from decimal import Decimal

import pytest
from gsm8k_eval.prompts import plain_prompt
from gsm8k_eval.scoring import extract_answer, reference_answer, wilson_interval


@pytest.mark.parametrize(
    ("text", "strict", "lenient"),
    [
        ("so 3 + 4 = 7\n#### 7", 7, 7),
        ("#### 1,200", 1200, 1200),
        ("#### $1,200.50", Decimal("1200.5"), Decimal("1200.5")),
        ("#### 7.", 7, 7),
        ("#### -2.5", Decimal("-2.5"), Decimal("-2.5")),
        ("#### 20%", 20, 20),
        ("#### 42 apples", 42, 42),
        ("#### 42\n- 3 more lines", 42, 3),
        ("#### 42/2", None, 2),
        ("#### 42 + 3", None, 3),
        ("#### 42e3", None, 3),
        ("the answer is 7", None, 7),
        ("#### 5\nQuestion: next... #### 9", 5, 5),
        ("The answer is 5.\n[Question]A car drives 9 km", None, 5),
        ("no number at all, ####", None, None),
        ("", None, None),
    ],
)
def test_plain_answers(text, strict, lenient):
    assert extract_answer(text, strict=True) == strict
    assert extract_answer(text, strict=False) == lenient


@pytest.mark.parametrize(
    ("text", "strict", "lenient"),
    [
        ("<reasoning>\n2 + 2\n</reasoning>\n<answer>\n4\n</answer>\n", 4, 4),
        ("<answer>$1,000</answer>", 1000, 1000),
        ("<answer>4 apples</answer>", None, 4),
        ("The answer is 4.", None, 4),
        ("<answer>4", None, 4),
    ],
)
def test_answers_in_tags(text, strict, lenient):
    assert extract_answer(text, strict=True, prompt_format="tags") == strict
    assert extract_answer(text, strict=False, prompt_format="tags") == lenient


def test_reference_without_an_answer_is_an_error():
    assert reference_answer("6 * 7 = <<6*7=42>>42\n#### 42") == Decimal(42)
    with pytest.raises(ValueError, match="####"):
        reference_answer("42")


def test_prompt_with_and_without_examples():
    assert plain_prompt("Q2") == "Question: Q2\nAnswer:"
    assert plain_prompt("Q2", [("Q1", "A1\n#### 1")]) == "Question: Q1\nAnswer: A1\n#### 1\n\nQuestion: Q2\nAnswer:"


def test_wilson_interval():
    low, high = wilson_interval(50, 100)
    assert (round(low, 3), round(high, 3)) == (0.404, 0.596)
    assert wilson_interval(0, 10)[0] == 0
    assert wilson_interval(10, 10)[1] == 1
    with pytest.raises(ValueError, match="no problems"):
        wilson_interval(0, 0)
