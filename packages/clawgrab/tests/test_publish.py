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


def test_read_token_parses_env_file(tmp_path, monkeypatch):
    """Without HF_TOKEN set, read_token finds it in the file, with quotes, export and comments around it."""
    pub = load_publish()
    monkeypatch.delenv("HF_TOKEN", raising=False)
    env = tmp_path / ".env"
    env.write_text("# c\nOTHER=1\nexport HF_TOKEN='hf_secret'\n")
    assert pub.read_token(env) == "hf_secret"
    env.write_text("OTHER=1\n")
    with pytest.raises(SystemExit):
        pub.read_token(env)


def test_read_token_prefers_the_environment(tmp_path, monkeypatch, capsys):
    """HF_TOKEN in the environment wins over the file, and the file need not exist."""
    pub = load_publish()
    monkeypatch.setenv("HF_TOKEN", "hf_from_env")
    assert pub.read_token(tmp_path / "missing.env") == "hf_from_env"
    out = capsys.readouterr()
    assert "hf_from_env" not in out.out + out.err


def test_envhub_plan_checks_the_template(tmp_path, monkeypatch):
    """A template without the placeholder raises ValueError instead of publishing an unpinned file."""
    pub = load_publish()
    folder = tmp_path / "envhub"
    folder.mkdir()
    for name in pub.ENVHUB_FILES:
        (folder / name).write_text("x")
    (folder / "requirements.txt").write_text("clawgrab==6.0.0\n")
    monkeypatch.setattr(pub, "ENVHUB", folder)
    with pytest.raises(ValueError, match="placeholder"):
        pub.envhub_plan(COMMIT, tmp_path / "stage")


def test_main_dry_run_uploads_nothing(tmp_path, monkeypatch, capsys):
    """main() with --dry-run lists the files and never calls upload or read_token."""
    pub = load_publish()
    out = fake_output(tmp_path)
    called = []
    monkeypatch.setattr(pub, "upload", lambda *a, **k: called.append("upload"))
    monkeypatch.setattr(pub, "read_token", lambda *a, **k: called.append("token"))
    for argv in (["--target", "dataset", "--src", str(out)], ["--target", "envhub", "--code-commit", COMMIT],
                 ["--target", "card", "--src", str(out), "--tag", "v6.1"]):
        monkeypatch.setattr("sys.argv", ["publish_v6.py", *argv, "--dry-run"])
        pub.main()
        assert "dry run: nothing uploaded" in capsys.readouterr().out
    assert called == []


def test_card_plan_is_only_the_readme(tmp_path):
    """--target card plans README.md alone."""
    pub = load_publish()
    plan = pub.card_plan(fake_output(tmp_path), tmp_path / "stage")
    assert [t for _, t in plan] == ["README.md"]


class FakeApi:
    """A stand-in for HfApi that records calls and holds a set of tags.

    Args:
        tags: names of the tags the repository already has.
    """

    def __init__(self, tags):
        """Keep the tags and an empty call log.

        Args:
            tags: tag names.

        Returns:
            None.
        """
        self.tags, self.calls = list(tags), []

    def create_repo(self, *a, **k):
        """Record the call.

        Args:
            *a: positional arguments.
            **k: keyword arguments.

        Returns:
            None.
        """
        self.calls.append("create_repo")

    def list_repo_refs(self, *a, **k):
        """Refs with the current tags.

        Args:
            *a: positional arguments.
            **k: keyword arguments.

        Returns:
            an object with tags, each with name and target_commit.
        """
        from types import SimpleNamespace
        return SimpleNamespace(tags=[SimpleNamespace(name=t, target_commit="tagobj") for t in self.tags])

    def create_commit(self, *a, **k):
        """Record the call.

        Args:
            *a: positional arguments.
            **k: keyword arguments.

        Returns:
            an object with oid.
        """
        from types import SimpleNamespace
        self.calls.append("create_commit")
        return SimpleNamespace(oid="newcommit")

    def create_tag(self, *a, tag, **k):
        """Record the call and add the tag.

        Args:
            *a: positional arguments.
            tag: tag name.
            **k: keyword arguments.

        Returns:
            None.
        """
        self.calls.append("create_tag")
        self.tags.append(tag)


def test_upload_refuses_an_existing_tag(tmp_path, monkeypatch):
    """upload stops before any commit when the tag exists, creates a new tag otherwise, and never deletes one."""
    import huggingface_hub

    pub = load_publish()
    f = tmp_path / "README.md"
    f.write_text("x")
    api = FakeApi(["v6"])
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda token=None: api)
    with pytest.raises(SystemExit, match="already has the tag"):
        pub.upload([(f, "README.md")], "a/b", "dataset", "t", "m")
    assert "create_commit" not in api.calls
    assert pub.upload([(f, "README.md")], "a/b", "dataset", "t", "m", tag="v6.1")[0] == "newcommit"
    assert api.calls[-2:] == ["create_commit", "create_tag"] and api.tags == ["v6", "v6.1"]
    assert "delete_tag" not in api.calls


def test_card_target_needs_a_new_tag(tmp_path, monkeypatch):
    """--target card requires --tag and refuses the tag v6."""
    pub = load_publish()
    out = fake_output(tmp_path)
    for extra in ([], ["--tag", "v6"]):
        monkeypatch.setattr("sys.argv", ["publish_v6.py", "--target", "card", "--src", str(out), *extra, "--dry-run"])
        with pytest.raises(SystemExit):
            pub.main()


def test_envhub_target_takes_a_new_tag(tmp_path, monkeypatch, capsys):
    """--target envhub --tag v6.1 plans the upload under v6.1; without --tag it stays v6."""
    pub = load_publish()
    for extra, tag in ((["--tag", "v6.1"], "v6.1"), ([], "v6")):
        monkeypatch.setattr("sys.argv", ["publish_v6.py", "--target", "envhub", "--code-commit", COMMIT, *extra, "--dry-run"])
        pub.main()
        out = capsys.readouterr().out
        assert f"space:aegean-ai/clawgrab-env@{tag}  env.py" in out and f"tag {tag}\n" in out
