"""Tests of the reference scores and the card."""

import json

import numpy as np
import pytest

from clawgrab import scores
from clawgrab.card import DATASHEET_HEADINGS, TAGS, dataset_card


@pytest.fixture
def table(tmp_path, monkeypatch):
    """Point the scores module at a small JSON file.

    Args:
        tmp_path: pytest temporary folder.
        monkeypatch: pytest monkeypatch fixture.

    Returns:
        the dict that was written.
    """
    cell = lambda rate: {"delivered_rate": rate, "mean_return": rate, "n": 10, "rate_ci95": [rate - 0.1, rate + 0.1]}
    data = {"n": 10, "split": "test", "reference_start": {"random": cell(0.1), "expert_bins": cell(0.7),
                                                          "expert_exact": cell(0.8)},
            "random_start": {"random": cell(0.2), "expert_bins": cell(0.6), "expert_exact": cell(0.7)}}
    path = tmp_path / "scores.json"
    path.write_text(json.dumps(data))
    monkeypatch.setattr(scores, "SCORES_PATH", path)
    return data


def test_normalized_score_endpoints(table):
    """The random rate maps to 0 and the expert-with-bins rate to 1, per start."""
    assert scores.normalized_score(0.1, "reference_start") == pytest.approx(0.0)
    assert scores.normalized_score(0.7, "reference_start") == pytest.approx(1.0)
    assert scores.normalized_score(0.2, "random_start") == pytest.approx(0.0)
    assert scores.normalized_score(0.6, "random_start") == pytest.approx(1.0)
    assert scores.normalized_score(0.4, "reference_start") == pytest.approx(0.5)


def test_bootstrap_interval_brackets_rate():
    """The interval of a rate contains the rate and lies in [0, 1]."""
    lo, hi = scores.bootstrap_interval(np.array([1] * 30 + [0] * 70))
    assert 0 <= lo <= 0.3 <= hi <= 1


def test_card_has_sections_tags_and_numbers(table):
    """The card holds every datasheet heading, the tags, the license and the scores of the JSON."""
    counts = {"expert": {"episodes": 1400, "frames": 70000}, "expert-all": {"episodes": 2000, "frames": 110000},
              "noisy-expert": {"episodes": 2000, "frames": 100000, "per_rate": 1000, "rates": [0.02, 0.05],
                               "delivered_per_rate": {"0.02": 519, "0.05": 368}}}
    text = dataset_card(table, counts)
    for h in DATASHEET_HEADINGS:
        assert f"## {h}" in text
    for t in TAGS:
        assert f"- {t}" in text
    assert "harbor" not in text.lower()
    assert "license: cc-by-4.0" in text and "lerobot-eval" in text and "@misc" in text
    assert "0.700" in text and "1,400" in text
    assert "\u2014" not in text and "\u2013" not in text


def test_stored_scores_anchor_normalization():
    """The committed reference_scores.json has all cells with n = 500 and normalizes the expert to 1."""
    data = scores.load_scores()
    for start in scores.STARTS:
        assert all(data[start][p]["n"] == 500 for p in scores.POLICIES)
        assert scores.normalized_score(data[start]["expert_bins"]["delivered_rate"], start) == pytest.approx(1.0)
        assert scores.normalized_score(data[start]["random"]["delivered_rate"], start) == pytest.approx(0.0)


def test_card_renders_counts_from_arguments(table):
    """Counts that differ from the real run appear in the card, so none is hardcoded."""
    counts = {"expert": {"episodes": 777, "frames": 31337}, "expert-all": {"episodes": 1234, "frames": 55555},
              "noisy-expert": {"episodes": 888, "frames": 4242, "per_rate": 444, "rates": [0.07, 0.15],
                               "delivered_per_rate": {"0.07": 321, "0.15": 123}}}
    text = dataset_card(table, counts)
    for needle in ("777", "31,337", "1,234 attempts", "55,555", "888", "4,242", "444 episodes", "0.07 and 0.15",
                   "321 delivered at rate 0.07", "123 at rate 0.15"):
        assert needle in text
    assert "2,000" not in text and "1,000" not in text
    assert "0.1 and" not in text and "0.3," not in text and "rates 0.1" not in text and "0.3, where" not in text


def test_normalized_score_below_random_and_degenerate(table, tmp_path, monkeypatch):
    """A score below random is negative, and equal anchors raise ValueError."""
    assert scores.normalized_score(0.0, "reference_start") < 0
    flat = json.loads(scores.SCORES_PATH.read_text())
    flat["reference_start"]["expert_bins"]["delivered_rate"] = flat["reference_start"]["random"]["delivered_rate"]
    copy = tmp_path / "flat.json"
    copy.write_text(json.dumps(flat))
    monkeypatch.setattr(scores, "SCORES_PATH", copy)
    assert scores.load_scores() == flat
    with pytest.raises(ValueError):
        scores.normalized_score(0.5, "reference_start")


def test_card_front_matter_has_configs_and_size(table):
    """The front matter has size_categories from the frame total and one config per subset and eval."""
    import yaml

    counts = {"expert": {"episodes": 1442, "frames": 69537}, "expert-all": {"episodes": 2000, "frames": 103017},
              "noisy-expert": {"episodes": 2000, "frames": 110604, "per_rate": 1000, "rates": [0.02, 0.05],
                               "delivered_per_rate": {"0.02": 519, "0.05": 368}}}
    meta = yaml.safe_load(dataset_card(table, counts).split("---")[1])
    assert meta["size_categories"] == ["100K<n<1M"]
    configs = {c["config_name"]: c for c in meta["configs"]}
    assert list(configs) == ["expert", "expert-all", "noisy-expert", "eval"]
    assert configs["expert"]["default"] is True
    for sub in ("expert", "expert-all", "noisy-expert"):
        assert configs[sub]["data_files"] == [{"split": "train", "path": f"{sub}/data/*/*.parquet"}]
    assert configs["eval"]["data_files"] == [{"split": "validation", "path": "eval/validation.parquet"},
                                             {"split": "test", "path": "eval/test.parquet"}]
    small = {k: dict(v, frames=10) for k, v in counts.items()}
    assert yaml.safe_load(dataset_card(table, small).split("---")[1])["size_categories"] == ["n<1K"]


def test_card_states_the_repeatability_claim(table):
    """The card claims equal data columns on re-recording, not equal files."""
    counts = {"expert": {"episodes": 1, "frames": 1}, "expert-all": {"episodes": 1, "frames": 1},
              "noisy-expert": {"episodes": 1, "frames": 1, "per_rate": 1, "rates": [0.02],
                               "delivered_per_rate": {"0.02": 1}}}
    text = dataset_card(table, counts)
    assert "gives the same files" not in text
    assert "recording again with the same code gives the same data columns" in text
