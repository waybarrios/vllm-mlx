# SPDX-License-Identifier: Apache-2.0
"""Exercise CI retry decisions without a GitHub token or network calls."""

import json

import pytest

from scripts import retry_apple_silicon as retry


@pytest.fixture
def run():
    return {
        "id": 42,
        "path": ".github/workflows/ci.yml",
        "event": "pull_request",
        "head_branch": "fix/first",
        "head_sha": "a" * 40,
        "head_repository": {"id": 8, "owner": {"login": "contributor"}},
        "conclusion": "failure",
        "run_attempt": 1,
    }


@pytest.fixture
def responses(run):
    return {
        "actions/runs/42/attempts/1/jobs": {
            "jobs": [
                {"name": "lint", "conclusion": "success"},
                {
                    "name": "test-apple-silicon",
                    "id": 123,
                    "labels": ["macos-15"],
                    "runner_id": 0,
                    "steps": [],
                    "conclusion": "cancelled",
                },
                {"name": "tests", "conclusion": "failure"},
            ]
        },
        "check-runs/123/annotations": [
            {
                "annotation_level": "failure",
                "message": "The job was not acquired by Runner of type hosted even after multiple attempts",
            }
        ],
        "pulls?state=open&base=main&head=contributor%3Afix%2Ffirst": [
            {"head": {"sha": run["head_sha"], "repo": {"id": 8}}}
        ],
        "actions/runs/42": dict(run),
    }


def test_retry_only_unassigned_mac_on_current_fork(run, responses):
    assert retry.retry_job_id(run, responses.__getitem__) == 123


@pytest.mark.parametrize("event", ["push", "schedule"])
def test_second_retry_on_main(run, responses, event):
    run.update(event=event, head_branch="main", run_attempt=2)
    responses["actions/runs/42"] = dict(run)
    responses["actions/runs/42/attempts/2/jobs"] = responses.pop(
        "actions/runs/42/attempts/1/jobs"
    )
    responses["actions/runs/42/attempts/2/jobs"]["jobs"][1]["labels"] = ["macos-26"]
    responses["branches/main"] = {"commit": {"sha": run["head_sha"]}}
    assert retry.retry_job_id(run, responses.__getitem__) == 123
    responses["branches/main"]["commit"]["sha"] = "b" * 40
    assert retry.retry_job_id(run, responses.__getitem__) is None


@pytest.mark.parametrize(
    "change",
    [
        {"run_attempt": 3},
        {"conclusion": "cancelled"},
        {"conclusion": "success"},
        {"path": ".github/workflows/other.yml"},
        {"event": "workflow_dispatch"},
        {"event": "push", "head_branch": "other"},
        {"event": "schedule", "head_branch": "other"},
        {"head_repository": None},
    ],
)
def test_ineligible_run(run, change):
    run.update(change)
    assert retry.retry_job_id(run, {}.__getitem__) is None


@pytest.mark.parametrize(
    "change",
    [
        {"conclusion": "failure"},
        {"conclusion": "timed_out"},
        {"runner_id": 17},
        {"steps": [{"name": "Run pytest", "conclusion": "failure"}]},
        {"labels": ["self-hosted"]},
        {"name": "other"},
    ],
)
def test_do_not_retry_work_that_started_or_other_jobs(run, responses, change):
    responses["actions/runs/42/attempts/1/jobs"]["jobs"][1].update(change)
    assert retry.retry_job_id(run, responses.__getitem__) is None


@pytest.mark.parametrize(
    "case", ["closed", "new_sha", "other_fork", "rerun", "lint", "notice"]
)
def test_no_retry_without_current_head_and_confirmed_runner_failure(
    run, responses, case
):
    pulls = responses["pulls?state=open&base=main&head=contributor%3Afix%2Ffirst"]
    if case == "closed":
        pulls.clear()
    elif case == "new_sha":
        pulls[0]["head"]["sha"] = "b" * 40
    elif case == "other_fork":
        pulls[0]["head"]["repo"]["id"] = 9
    elif case == "rerun":
        responses["actions/runs/42"]["run_attempt"] += 1
    elif case == "lint":
        responses["actions/runs/42/attempts/1/jobs"]["jobs"][0][
            "conclusion"
        ] = "failure"
    else:
        responses["check-runs/123/annotations"] = [
            {"annotation_level": "notice", "message": "Due to capacity constraints..."}
        ]
    assert retry.retry_job_id(run, responses.__getitem__) is None


@pytest.mark.parametrize("allocated", [True, False])
def test_workflow_only_posts_to_verified_job(
    run, responses, tmp_path, monkeypatch, allocated
):
    event = tmp_path / "event.json"
    event.write_text(json.dumps({"workflow_run": run}))
    monkeypatch.setenv("GITHUB_EVENT_PATH", str(event))
    monkeypatch.setenv("GITHUB_REPOSITORY", "owner/repo")
    if allocated:
        responses["actions/runs/42/attempts/1/jobs"]["jobs"][1]["runner_id"] = 7

    def read(args):
        assert args[:2] == ["gh", "api"]
        return json.dumps(responses[args[2].removeprefix("repos/owner/repo/")])

    posts = []
    monkeypatch.setattr(retry.subprocess, "check_output", read)
    monkeypatch.setattr(retry.subprocess, "run", lambda args, check: posts.append(args))
    retry.main()
    if allocated:
        assert not posts
    else:
        assert posts == [
            ["gh", "api", "--method", "POST", "repos/owner/repo/actions/jobs/123/rerun"]
        ]
