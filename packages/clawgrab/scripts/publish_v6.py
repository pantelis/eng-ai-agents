"""Publish ClawGrab v6 to Hugging Face: the dataset and the LeRobot EnvHub environment.

Two public repositories, each tagged v6:

- dataset aegean-ai/clawgrab: the recorded subsets and evaluation sets of a record_v6 job
  output (--src, the folder that holds clawgrab/ and record_v6_summary.json), with the card as
  README.md.
- --target card: README.md alone to the dataset, with tag v6 moved to the new commit.
- Space aegean-ai/clawgrab-env: env.py, README.md and reference_scores.json of envhub/, and
  requirements.txt with clawgrab pinned to a GitHub commit (--code-commit). lerobot 0.7.1
  downloads an EnvHub hub_path as a Space, so the repository type is "space" (static SDK).

The token is HF_TOKEN in the eng-ai-agents .env file (of the main checkout from a worktree). It is read here and never printed.
With --dry-run nothing is uploaded: every file and its target repository is listed instead.

Usage:
  uv run python scripts/publish_v6.py --target dataset --src DIR [--dry-run]
  uv run python scripts/publish_v6.py --target card --src DIR [--dry-run]
  uv run python scripts/publish_v6.py --target envhub --code-commit SHA [--dry-run]
"""

import argparse
import json
import re
import shutil
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1]
ENVHUB = PACKAGE / "envhub"
# .env of the checkout, or of the main checkout when this runs in .worktrees/<name>
ENV_FILES = (PACKAGE.parents[1] / ".env", PACKAGE.parents[3] / ".env")
DATASET_REPO = "aegean-ai/clawgrab"
ENVHUB_REPO = "aegean-ai/clawgrab-env"
GITHUB_REPO = "pantelis/eng-ai-agents"
TAG = "v6"
PLACEHOLDER = "CLAWGRAB_COMMIT"
ENVHUB_FILES = ("env.py", "README.md", "reference_scores.json")
SUBSETS = ("expert", "expert-all", "noisy-expert")


def read_token(env_file):
    """Read HF_TOKEN from a .env file without printing it.

    Args:
        env_file: path of the .env file.

    Returns:
        the token text.

    Raises:
        SystemExit: when the file has no HF_TOKEN.
    """
    for line in Path(env_file).read_text().splitlines():
        m = re.match(r"\s*(?:export\s+)?HF_TOKEN\s*=\s*(.*)$", line)
        if m:
            value = m.group(1).strip().strip("'\"")
            if value:
                return value
    raise SystemExit(f"HF_TOKEN is missing from {env_file}")


def check_output(src):
    """Check a record_v6 job output before it is published.

    Args:
        src: folder with clawgrab/ and record_v6_summary.json.

    Returns:
        the summary dict.

    Raises:
        SystemExit: when a subset is missing, a code_commit is "unknown", or the summary lacks the
            noise rates or the delivered count of a rate.
    """
    src = Path(src)
    summary = json.loads((src / "record_v6_summary.json").read_text())
    for sub in SUBSETS:
        info_path = src / "clawgrab" / sub / "meta" / "clawgrab_info.json"
        if not info_path.exists():
            raise SystemExit(f"{info_path} is missing")
        if json.loads(info_path.read_text()).get("code_commit", "unknown") == "unknown":
            raise SystemExit(f"code_commit is unknown in {info_path}")
    noisy = summary["noisy-expert"]
    if not noisy.get("rates") or any(str(r) not in noisy.get("delivered_per_rate", {}) for r in noisy["rates"]):
        raise SystemExit("the summary lacks the noise rates or their delivered counts")
    return summary


def dataset_plan(src, stage):
    """Files of the dataset repository: every recorded file and the rendered card.

    Args:
        src: folder with clawgrab/ and record_v6_summary.json.
        stage: folder where README.md (the card) is written.

    Returns:
        list of (local path, path in the repository), sorted by the repository path.
    """
    from clawgrab.card import dataset_card
    from clawgrab.scores import load_scores

    src, stage = Path(src), Path(stage)
    summary = check_output(src)
    stage.mkdir(parents=True, exist_ok=True)
    card = stage / "README.md"
    card.write_text(dataset_card(load_scores(), summary))
    root = src / "clawgrab"
    plan = [(p, p.relative_to(root).as_posix()) for p in root.rglob("*") if p.is_file()]
    plan.append((card, "README.md"))
    return sorted(plan, key=lambda x: x[1])


def card_plan(src, stage):
    """Files of a card-only update of the dataset: README.md alone.

    Args:
        src: folder with clawgrab/ and record_v6_summary.json (the summary gives the counts).
        stage: folder where README.md is written.

    Returns:
        [(local path of README.md, "README.md")].
    """
    return [x for x in dataset_plan(src, stage) if x[1] == "README.md"]


def envhub_plan(commit, stage):
    """Files of the EnvHub Space: envhub/ with clawgrab pinned to a commit in requirements.txt.

    Args:
        commit: full 40-character GitHub commit id of eng-ai-agents that holds packages/clawgrab.
        stage: folder where the rendered requirements.txt is written.

    Returns:
        list of (local path, path in the repository), sorted by the repository path.

    Raises:
        ValueError: when commit is not a full hexadecimal commit id.
    """
    if not commit or not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError(f"--code-commit must be a full 40-character commit id, got {commit!r}")
    stage = Path(stage)
    stage.mkdir(parents=True, exist_ok=True)
    template = (ENVHUB / "requirements.txt").read_text()
    if PLACEHOLDER not in template:
        raise ValueError(f"envhub/requirements.txt has no {PLACEHOLDER} placeholder to pin")
    rendered = template.replace(PLACEHOLDER, commit)
    if f"eng-ai-agents@{commit}#subdirectory=packages/clawgrab" not in rendered:
        raise ValueError("the rendered requirements.txt does not pin clawgrab to the commit")
    req = stage / "requirements.txt"
    req.write_text(rendered)
    plan = [(ENVHUB / name, name) for name in ENVHUB_FILES] + [(req, "requirements.txt")]
    return sorted(plan, key=lambda x: x[1])


def find_env_file():
    """The first .env file of ENV_FILES that exists.

    Args:
        None.

    Returns:
        Path of the file.

    Raises:
        SystemExit: when none exists.
    """
    for path in ENV_FILES:
        if path.exists():
            return path
    raise SystemExit(f"no .env file at {[str(p) for p in ENV_FILES]}")


def commit_on_github(commit):
    """Whether a commit of eng-ai-agents can be fetched from GitHub, so pip can install it.

    Args:
        commit: full commit id.

    Returns:
        True when the GitHub API returns the commit, else False.
    """
    url = f"https://api.github.com/repos/{GITHUB_REPO}/commits/{commit}"
    try:
        with urllib.request.urlopen(url, timeout=30) as r:
            return r.status == 200
    except urllib.error.HTTPError:
        return False


def upload(plan, repo_id, repo_type, token, message, move_tag=False):
    """Create the public repository, upload the files in one commit and tag it.

    Args:
        plan: list of (local path, path in the repository).
        repo_id: Hugging Face repository id.
        repo_type: "dataset" or "space".
        token: Hugging Face token.
        message: commit message.
        move_tag: when True an existing tag is deleted and created again on the new commit
            (the card-only update); when False an existing tag stops the upload.

    Returns:
        (commit id of the upload, id that the tag points at: the annotated tag object).

    Raises:
        SystemExit: when the tag already exists and move_tag is False.
    """
    from huggingface_hub import CommitOperationAdd, HfApi

    api = HfApi(token=token)
    extra = {"space_sdk": "static"} if repo_type == "space" else {}
    api.create_repo(repo_id, repo_type=repo_type, private=False, exist_ok=True, **extra)
    refs = api.list_repo_refs(repo_id, repo_type=repo_type)
    tagged = any(t.name == TAG for t in refs.tags)
    if tagged and not move_tag:
        raise SystemExit(f"{repo_id} already has the tag {TAG}")
    ops = [CommitOperationAdd(path_in_repo=target, path_or_fileobj=str(local)) for local, target in plan]
    info = api.create_commit(repo_id, operations=ops, commit_message=message, repo_type=repo_type)
    if tagged:
        api.delete_tag(repo_id, tag=TAG, repo_type=repo_type)
    api.create_tag(repo_id, tag=TAG, revision=info.oid, repo_type=repo_type, tag_message=f"ClawGrab {TAG}")
    refs = api.list_repo_refs(repo_id, repo_type=repo_type)
    return info.oid, next(t.target_commit for t in refs.tags if t.name == TAG)


def main():
    """Parse the arguments, build the plan, then list it (--dry-run) or publish it.

    Args:
        None.

    Returns:
        None.
    """
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--target", choices=("dataset", "envhub", "card"), required=True)
    p.add_argument("--src", help="record_v6 output folder (holds clawgrab/), for --target dataset or card")
    p.add_argument("--code-commit", help="full eng-ai-agents commit for requirements.txt, for --target envhub")
    p.add_argument("--dry-run", action="store_true", help="list the files and targets, upload nothing")
    args = p.parse_args()
    stage = Path(tempfile.mkdtemp(prefix="clawgrab-publish-"))
    try:
        if args.target in ("dataset", "card"):
            if not args.src:
                raise SystemExit(f"--target {args.target} needs --src")
            make = dataset_plan if args.target == "dataset" else card_plan
            plan, repo_id, repo_type = make(args.src, stage), DATASET_REPO, "dataset"
        else:
            plan, repo_id, repo_type = envhub_plan(args.code_commit, stage), ENVHUB_REPO, "space"
        total = sum(local.stat().st_size for local, _ in plan)
        for local, target in plan:
            print(f"{repo_type}:{repo_id}@{TAG}  {target}  <-  {local}  ({local.stat().st_size} bytes)")
        print(f"{len(plan)} files, {total} bytes, to {repo_type} {repo_id}, tag {TAG}")
        if args.target == "envhub":
            print("requirements.txt:\n" + dict((t, s) for s, t in plan)["requirements.txt"].read_text())
        if args.dry_run:
            print("dry run: nothing uploaded")
            return
        if args.target == "envhub" and not commit_on_github(args.code_commit):
            raise SystemExit(f"commit {args.code_commit} is not on github.com/{GITHUB_REPO}: push it first")
        card = args.target == "card"
        message = f"ClawGrab {TAG}: update the card" if card else f"ClawGrab {TAG}"
        oid, tagged = upload(plan, repo_id, repo_type, read_token(find_env_file()), message, move_tag=card)
        print(f"uploaded commit {oid}; tag {TAG} -> {tagged}")
    finally:
        shutil.rmtree(stage, ignore_errors=True)


if __name__ == "__main__":
    main()
