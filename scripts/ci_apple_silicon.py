# SPDX-License-Identifier: Apache-2.0
"""Decide whether this CI run needs a hosted Mac. Linux always runs."""

import json
import os
import re
import subprocess
from pathlib import Path

FULL = ("full", None)
DOCS = ("docs", None)
DOC_PATH = re.compile(r"docs/.+\.md|README(?:\.(?:es|fr|zh))?\.md|CONTRIBUTING\.md")


def docs_only(paths):
    return bool(paths) and all(DOC_PATH.fullmatch(path) for path in paths)


def verified_run(pr, base, tree, get):
    # A pull_request run's head_sha is the contribution, but checkout tests
    # GitHub's temporary merge. Verify that merge, including both parents.
    head = pr["head"]["sha"]
    runs = get(f"actions/workflows/ci.yml/runs?event=pull_request&head_sha={head}")[
        "workflow_runs"
    ]
    if not runs:
        return None
    run = runs[0]
    if (
        run["event"] != "pull_request"
        or run["head_sha"] != head
        or run["conclusion"] != "success"
    ):
        return None
    jobs = get(f"actions/runs/{run['id']}/attempts/{run['run_attempt']}/jobs")["jobs"]
    for job in jobs:
        if job["name"] != "test-apple-silicon" or job["conclusion"] != "success":
            continue
        passed = {s["name"] for s in job["steps"] if s["conclusion"] == "success"}
        if not all(
            f"Test Apple Silicon on Python {v}" in passed for v in ("3.11", "3.13")
        ):
            continue
        for name in passed:
            match = re.fullmatch(
                rf"Verify PR {pr['number']} checkout ([0-9a-f]{{40}})", name
            )
            if match:
                tested = get(f"git/commits/{match[1]}")
                parents = [p["sha"] for p in tested["parents"]]
                if parents == [base, head] and tested["tree"]["sha"] == tree:
                    return run["id"]
    return None


def select(event, payload, changed, tree, get):
    try:
        if event == "pull_request":
            paths = changed(payload["pull_request"]["base"]["sha"])
            return DOCS if docs_only(paths) else FULL
        if event != "push" or payload["ref"] != "refs/heads/main":
            return FULL

        sha = payload["after"]
        for pr in get(f"commits/{sha}/pulls"):
            if (
                pr["merged_at"]
                and pr["merge_commit_sha"] == sha
                and pr["base"]["ref"] == "main"
            ):
                base = payload["before"]
                if docs_only(changed(base)):
                    return DOCS
                run_id = verified_run(pr, base, tree, get)
                if run_id:
                    return "reused", run_id
    except (KeyError, OSError, TypeError, ValueError, subprocess.SubprocessError):
        print(
            "::warning::Could not verify previous coverage. Running Apple Silicon tests."
        )
    return FULL


def changed_files(base):
    # Count both sides of moves so renaming code into docs cannot hide a deletion.
    raw = subprocess.check_output(
        ["git", "diff", "--name-only", "-z", "--no-renames", base, "HEAD", "--"]
    )
    return [os.fsdecode(path) for path in raw.split(b"\0") if path]


def main():
    repo = os.environ["GITHUB_REPOSITORY"]

    def get(path):
        return json.loads(
            subprocess.check_output(["gh", "api", f"repos/{repo}/{path}"], timeout=15)
        )

    mode, run_id = select(
        os.environ["GITHUB_EVENT_NAME"],
        json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text()),
        changed_files,
        subprocess.check_output(["git", "rev-parse", "HEAD^{tree}"], text=True).strip(),
        get,
    )
    with open(os.environ["GITHUB_OUTPUT"], "a") as output:
        print(f"mode={mode}", file=output)
    reason = {
        "docs": "Only documentation changed. Linux checks still run.",
        "full": "Run both Python versions on Apple Silicon.",
        "reused": f"Identical tree passed [both Python versions](https://github.com/{repo}/actions/runs/{run_id}).",
    }[mode]
    with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as summary:
        print(f"Apple Silicon · {reason}", file=summary)


if __name__ == "__main__":
    main()
