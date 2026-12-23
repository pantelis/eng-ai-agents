"""Tests of the Space's page: its scores, its recorded episodes and what its publish script uploads."""

import json
import sys
from pathlib import Path

import pytest
from clawgrab.gym_env import instruction
from clawgrab.layout import sample_episode


ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "page"
sys.path.insert(0, str(ROOT / "scripts"))

import publish_page  # noqa: E402
import publish_v6  # noqa: E402


def constant(file, name):
    """The JSON value of a constant in one of the page's scripts."""
    text = (PAGE / file).read_text()
    return json.JSONDecoder().raw_decode(text.split(f"const {name} = ", 1)[1])[0]


def test_every_mean_is_the_interquartile_mean_of_its_seeds():
    """With five seeds, that is the mean of the middle three."""
    for policy in constant("scores.js", "SCORES"):
        for start in ("reference", "random"):
            score = policy[start]
            assert len(score["seeds"]) == 5
            assert score["mean"] == pytest.approx(sum(sorted(score["seeds"])[1:4]) / 3, abs=0.051), policy["model"]
            assert score["low"] <= score["mean"] <= score["high"]


def test_the_expert_line_is_the_reference_score():
    """The page and reference_scores.json agree on the scripted expert."""
    scores = json.loads((ROOT / "envhub" / "reference_scores.json").read_text())
    for start, rate in constant("scores.js", "EXPERT").items():
        assert rate == pytest.approx(100 * scores[start]["test"]["expert_bins"]["delivered_rate"])


def test_the_episodes_are_the_first_test_layouts():
    """36 episodes, and each starts from its published layout with its sentence."""
    episodes = constant("episodes.js", "EPISODES")
    assert len(episodes) == 36
    for e in episodes:
        spec = sample_episode("test", e["layout"], random_start=e["start"] == "random")
        assert e["task"] == instruction(spec)
        assert e["states"][0][:2] == pytest.approx(spec.start, abs=6e-4)
        assert e["states"][0][4::2] == pytest.approx(spec.square_x, abs=6e-4)


def test_the_two_publish_scripts_share_no_file(tmp_path):
    """Publishing the environment leaves the page alone, and the other way round."""
    page = {*publish_page.PAGE_FILES}
    env = {target for _, target in publish_v6.envhub_plan("0" * 40, tmp_path)}
    assert not page & env
    assert not any(target.startswith("episodes/") for target in env)


def test_publishing_needs_the_recordings(tmp_path):
    """A checkout without the recordings can't publish a page whose viewer would find nothing."""
    for name in publish_page.PAGE_FILES:
        (tmp_path / name).write_text((PAGE / name).read_text())
    with pytest.raises(SystemExit, match="record_page"):
        publish_page.page_plan(tmp_path)
