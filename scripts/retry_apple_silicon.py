# SPDX-License-Identifier: Apache-2.0
"""Retry a CI job only when GitHub could not assign a hosted Mac."""

import json
import os
import subprocess
from pathlib import Path
from urllib.parse import urlencode


def retry_job_id(run, get):
    """Return the unstarted job ID, or None for a stale or ineligible attempt."""
    attempt = run["run_attempt"]
    if (
        run["path"] != ".github/workflows/ci.yml"
        or run["conclusion"] != "failure"
        or attempt >= 3
        or run["event"] not in ("push", "schedule", "pull_request")
        or not run["head_repository"]
        or (run["event"] != "pull_request" and run["head_branch"] != "main")
    ):
        return None

    path = f"actions/runs/{run['id']}"
    jobs = get(f"{path}/attempts/{attempt}/jobs")["jobs"]
    # The final 'tests' gate also fails when the Mac never starts.
    failed = [
        job for job in jobs if job["name"] != "tests" and job["conclusion"] != "success"
    ]
    if len(failed) != 1:
        return None
    job = failed[0]
    if (
        job["name"] != "test-apple-silicon"
        or job["labels"] not in (["macos-15"], ["macos-26"])
        or job["conclusion"] != "cancelled"
        or job["runner_id"]
        or job["steps"]
    ):
        return None

    annotations = get(f"check-runs/{job['id']}/annotations")
    if not any(
        note["annotation_level"] == "failure"
        and note["message"].startswith(
            "The job was not acquired by Runner of type hosted"
        )
        for note in annotations
    ):
        return None

    if run["event"] != "pull_request":
        if get("branches/main")["commit"]["sha"] != run["head_sha"]:
            return None
    else:
        # workflow_run.pull_requests can be empty for forks.
        repo = run["head_repository"]
        head = f"{repo['owner']['login']}:{run['head_branch']}"
        query = urlencode({"state": "open", "base": "main", "head": head})
        if not any(
            pr["head"]["sha"] == run["head_sha"]
            and (pr["head"]["repo"] or {}).get("id") == repo["id"]
            for pr in get(f"pulls?{query}")
        ):
            return None

    # A maintainer may already have rerun this workflow.
    latest = get(path)
    if latest["run_attempt"] == attempt and latest["conclusion"] == "failure":
        return job["id"]
    return None


def main():
    run = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())["workflow_run"]
    root = f"repos/{os.environ['GITHUB_REPOSITORY']}"

    def get(path):
        return json.loads(subprocess.check_output(["gh", "api", f"{root}/{path}"]))

    job_id = retry_job_id(run, get)
    if job_id is None:
        print("No eligible Apple Silicon runner allocation failure.")
        return
    print(f"Retrying job {job_id} after GitHub could not assign a Mac.")
    subprocess.run(
        ["gh", "api", "--method", "POST", f"{root}/actions/jobs/{job_id}/rerun"],
        check=True,
    )


if __name__ == "__main__":
    main()
