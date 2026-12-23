"""Publish the page of the Space aegean-ai/clawgrab-env: the files of page/ and nothing else.

The page and the environment share the Space but have their own scripts. This one uploads only the page's
files, and scripts/publish_v6.py uploads only env.py, README.md, reference_scores.json and requirements.txt,
so neither can overwrite the other's files. The page gets no tag, because tags name versions of the
environment.

The recordings are not in Git. Write them with scripts/record_page.py first. The token is found as in
publish_v6.py. With --dry-run nothing is uploaded.

Usage:
  uv run python scripts/publish_page.py [--dry-run]
"""

import argparse
import re
from pathlib import Path

from publish_v6 import ENVHUB_REPO, read_token


PAGE = Path(__file__).resolve().parents[1] / "page"
PAGE_FILES = ("index.html", "style.css", "page.js", "scores.js", "episodes.js")


def page_plan(page=PAGE):
    """Files of the page and their paths in the Space.

    Args:
        page: folder of the page.

    Returns:
        list of (local path, path in the repository).

    Raises:
        SystemExit: when the recording of an episode in episodes.js is missing.
    """
    page = Path(page)
    keys = re.findall(r'"policy":"([^"]+)","start":"([^"]+)","layout":(\d+)', (page / "episodes.js").read_text())
    names = [*PAGE_FILES, *(f"episodes/{'-'.join(k)}.rrd" for k in keys)]
    missing = [n for n in names if not (page / n).exists()]
    if missing or not keys:
        raise SystemExit(f"run scripts/record_page.py first, missing: {missing or 'every episode'}")
    return [(page / n, n) for n in names]


def main():
    """List the files (--dry-run) or upload them in one commit.

    Args:
        None.

    Returns:
        None.
    """
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dry-run", action="store_true", help="list the files, upload nothing")
    args = p.parse_args()
    plan = page_plan()
    for local, target in plan:
        print(f"space:{ENVHUB_REPO}  {target}  ({local.stat().st_size} bytes)")
    if args.dry_run:
        print("dry run: nothing uploaded")
        return
    from huggingface_hub import CommitOperationAdd, HfApi

    ops = [CommitOperationAdd(path_in_repo=target, path_or_fileobj=str(local)) for local, target in plan]
    info = HfApi(token=read_token()).create_commit(ENVHUB_REPO, operations=ops, repo_type="space",
                                                 commit_message="Update the page")
    print(f"uploaded commit {info.oid}")


if __name__ == "__main__":
    main()
