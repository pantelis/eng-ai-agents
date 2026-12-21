"""Tests of scripts/publish_v6.py: the file plans, the checks before upload and the token reader."""

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
COMMIT = "0123456789abcdef0123456789abcdef01234567"


def load_publish():
    """Import scripts/publish_v6.py by path.

    Args:
        None.

    Returns:
        the module.
    """
    spec = importlib.util.spec_from_file_location("publish_v6_test", ROOT / "scripts" / "publish_v6.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fake_output(tmp_path, commit="abc", delivered=None):
    """A small job output folder shaped like the record_v6 output.

    Args:
        tmp_path: pytest temporary folder.
        commit: code_commit written to every clawgrab_info.json.
        delivered: delivered_per_rate of the summary, or None for the real counts.

    Returns:
        the output folder (it holds clawgrab/ and record_v6_summary.json).
    """
    out = tmp_path / "outputs"
    for sub in ("expert", "expert-all", "noisy-expert"):
        meta = out / "clawgrab" / sub / "meta"
        meta.mkdir(parents=True)
        (meta / "clawgrab_info.json").write_text(json.dumps({"code_commit": commit}))
        (meta / "info.json").write_text("{}")
        (out / "clawgrab" / sub / "data").mkdir()
        (out / "clawgrab" / sub / "data" / "file-000.parquet").write_bytes(b"x")
    (out / "clawgrab" / "eval").mkdir()
    (out / "clawgrab" / "eval" / "test.parquet").write_bytes(b"x")
    summary = {"expert": {"episodes": 3, "frames": 30}, "expert-all": {"episodes": 4, "frames": 40},
               "noisy-expert": {"episodes": 2, "frames": 20, "per_rate": 1, "rates": [0.02, 0.05],
                                "delivered_per_rate": delivered or {"0.02": 1, "0.05": 0}}}
    (out / "record_v6_summary.json").write_text(json.dumps(summary))
    return out


def test_dataset_plan_lists_every_file_and_the_card(tmp_path):
    """Every recorded file keeps its path under clawgrab/, and README.md is the rendered card."""
    pub = load_publish()
    out = fake_output(tmp_path)
    plan = pub.dataset_plan(out, tmp_path / "stage")
    targets = {t for _, t in plan}
    assert "README.md" in targets and "expert/meta/info.json" in targets and "eval/test.parquet" in targets
    assert len(plan) == 1 + len(list((out / "clawgrab").rglob("*.*")))
    card = dict((t, s) for s, t in plan)["README.md"].read_text()
    assert "0.02 and 0.05" in card and "1 delivered at rate 0.02" in card


def test_dataset_check_refuses_unknown_commit(tmp_path):
    """A clawgrab_info.json with code_commit "unknown" stops the publish."""
    pub = load_publish()
    with pytest.raises(SystemExit, match="unknown"):
        pub.check_output(fake_output(tmp_path, commit="unknown"))


def test_envhub_plan_renders_the_commit(tmp_path):
    """requirements.txt of the plan pins clawgrab to the given commit, with no placeholder left."""
    pub = load_publish()
    plan = pub.envhub_plan(COMMIT, tmp_path)
    targets = sorted(t for _, t in plan)
    assert targets == ["README.md", "env.py", "reference_scores.json", "requirements.txt"]
    req = dict((t, s) for s, t in plan)["requirements.txt"].read_text()
    assert f"eng-ai-agents@{COMMIT}#subdirectory=packages/clawgrab" in req
    assert pub.PLACEHOLDER not in req


def test_envhub_plan_needs_a_full_commit(tmp_path):
    """A short or missing commit id raises ValueError."""
    pub = load_publish()
    for bad in (None, "abc123", "CLAWGRAB_COMMIT"):
        with pytest.raises(ValueError):
            pub.envhub_plan(bad, tmp_path)


def test_read_token_parses_env_file(tmp_path):
    """read_token finds HF_TOKEN with quotes, export and comments around it."""
    pub = load_publish()
    env = tmp_path / ".env"
    env.write_text("# c\nOTHER=1\nexport HF_TOKEN='hf_secret'\n")
    assert pub.read_token(env) == "hf_secret"
    env.write_text("OTHER=1\n")
    with pytest.raises(SystemExit):
        pub.read_token(env)
