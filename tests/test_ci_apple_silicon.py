# SPDX-License-Identifier: Apache-2.0
"""Selection must default to running MLX whenever proof is missing."""

import subprocess

import pytest

from scripts import ci_apple_silicon as ci

HEAD, BASE, MERGE, PUSH, TREE = [c * 40 for c in "abcde"]
PR = {"pull_request": {"base": {"sha": BASE}}}
MAIN = {"ref": "refs/heads/main", "before": BASE, "after": PUSH}


@pytest.fixture
def github():
    return {
        f"commits/{PUSH}/pulls": [
            {
                "number": 913,
                "merged_at": "2026-12-29T21:51:13Z",
                "merge_commit_sha": PUSH,
                "base": {"ref": "main"},
                "head": {"sha": HEAD},
            }
        ],
        f"actions/workflows/ci.yml/runs?event=pull_request&head_sha={HEAD}": {
            "workflow_runs": [
                {
                    "id": 42,
                    "head_sha": HEAD,
                    "event": "pull_request",
                    "conclusion": "success",
                    "run_attempt": 2,
                }
            ]
        },
        "actions/runs/42/attempts/2/jobs": {
            "jobs": [
                {
                    "name": "test-apple-silicon",
                    "conclusion": "success",
                    "steps": [
                        {
                            "name": f"Verify PR 913 checkout {MERGE}",
                            "conclusion": "success",
                        },
                        {
                            "name": "Test Apple Silicon on Python 3.11",
                            "conclusion": "success",
                        },
                        {
                            "name": "Test Apple Silicon on Python 3.13",
                            "conclusion": "success",
                        },
                    ],
                }
            ]
        },
        f"git/commits/{MERGE}": {
            "parents": [{"sha": BASE}, {"sha": HEAD}],
            "tree": {"sha": TREE},
        },
    }


def select(github, paths=("vllm_mlx/server.py",), event="push", payload=MAIN):
    return ci.select(event, payload, lambda base: paths, TREE, github.__getitem__)


def test_only_exact_successful_pr_merge_can_be_reused(github):
    assert select(github) == ("reused", 42)


@pytest.mark.parametrize(
    "case",
    [
        "direct",
        "unmerged",
        "different_merge",
        "wrong_base",
        "failed",
        "stale",
        "different_tree",
        "different_parent",
        "other_pr",
        "unrecorded",
        "skipped_mac",
        "skipped_python",
        "incomplete",
        "newer_failure",
    ],
)
def test_missing_or_unrelated_evidence_requires_full_run(github, case):
    prs = github[f"commits/{PUSH}/pulls"]
    runs = github[f"actions/workflows/ci.yml/runs?event=pull_request&head_sha={HEAD}"][
        "workflow_runs"
    ]
    job = github["actions/runs/42/attempts/2/jobs"]["jobs"][0]
    merge = github[f"git/commits/{MERGE}"]
    if case == "direct":
        prs.clear()
    elif case == "unmerged":
        prs[0]["merged_at"] = None
    elif case == "different_merge":
        prs[0]["merge_commit_sha"] = BASE
    elif case == "wrong_base":
        prs[0]["base"]["ref"] = "feature"
    elif case == "failed":
        runs[0]["conclusion"] = "failure"
    elif case == "stale":
        runs[0]["head_sha"] = BASE
    elif case == "different_tree":
        merge["tree"]["sha"] = HEAD
    elif case == "different_parent":
        merge["parents"][-1]["sha"] = PUSH
    elif case == "other_pr":
        job["steps"][0]["name"] = f"Verify PR 999 checkout {MERGE}"
    elif case == "unrecorded":
        job["steps"].pop(0)
    elif case == "skipped_mac":
        job["conclusion"] = "skipped"
    elif case == "skipped_python":
        job["steps"][-1]["conclusion"] = "skipped"
    elif case == "incomplete":
        job["steps"].pop()
    elif case == "newer_failure":
        runs.insert(0, dict(runs[0], id=43, conclusion="failure"))
    assert select(github) == ("full", None)


def test_docs_only_pr_and_merge(github):
    paths = ["docs/es/intro.md", "README.md", "README.fr.md", "CONTRIBUTING.md"]
    assert select({}, paths, "pull_request", PR) == ("docs", None)
    assert select(github, paths) == ("docs", None)
    assert select({f"commits/{PUSH}/pulls": []}, paths) == ("full", None)


@pytest.mark.parametrize(
    "paths",
    [
        [],
        ["docs/a.md", "tests/test_a.py"],
        ["docs/generate.py"],
        ["pyproject.toml"],
        ["README.md.py"],
        [".github/workflows/ci.yml"],
        ["vllm_mlx/a.py", "docs/a.md"],
    ],
)
def test_unknown_or_mixed_pr_runs_all(paths):
    assert select({}, paths, "pull_request", PR) == ("full", None)


@pytest.mark.parametrize("event", ["schedule", "workflow_dispatch"])
def test_force_full_suite(event):
    assert select({}, ["README.md"], event, {}) == ("full", None)


@pytest.mark.parametrize(
    "error",
    [
        subprocess.CalledProcessError(1, "gh"),
        subprocess.TimeoutExpired("gh", 15),
        FileNotFoundError("gh"),
    ],
)
def test_api_unavailable_runs_all(error):
    def unavailable(path):
        raise error

    assert ci.select("push", MAIN, lambda base: [], TREE, unavailable) == ("full", None)


def test_shallow_checkout_without_base_runs_all():
    def missing(base):
        raise subprocess.CalledProcessError(128, "git")

    assert ci.select("pull_request", PR, missing, TREE, None) == ("full", None)


def test_move_to_docs_counts_deleted_source(monkeypatch):
    def diff(args):
        assert "--no-renames" in args and "-z" in args
        assert args[-3:] == [BASE, "HEAD", "--"]
        return b"docs/intro.md\x00scripts/example.py\x00"

    monkeypatch.setattr(subprocess, "check_output", diff)
    assert ci.select("pull_request", PR, ci.changed_files, TREE, None) == ("full", None)
