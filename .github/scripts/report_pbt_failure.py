"""Open an issue for each test that failed in a run of the property-based testing workflow, or
comment on the open issue that reports the same test.

Usage: report_pbt_failure.py <junit xml> --environment NAME [--log FILE]

A failure is identified by its signature, the pytest node id of the test, so that a test that
keeps failing adds comments to one issue rather than opening an issue every night. A run that
left no failed test in the report (it timed out, crashed, or failed before pytest) is reported
under its environment, with the end of the log.

Run it for one environment at a time: it lists the open issues on each call, so the second
environment comments on the issue that the first one opened for the same test.

DRY_RUN=1 prints the gh commands instead of running them.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

LABEL = "pbt-failure"
ASSIGNEE = "kitagry"
# GitHub rejects bodies over 65,536 characters; the full output is in the run's artifact
MAX_MESSAGE = 20_000
REPRODUCE_FAILURE = re.compile(r"@reproduce_failure\([^)]*\)")


@dataclass(frozen=True)
class Failure:
    test_id: str
    message: str
    # False for the stand-in of a run that left no failed test in the report
    finished: bool = True

    @property
    def marker(self) -> str:
        return f"<!-- pbt-signature: {self.test_id} -->"

    @property
    def reproduce_failure(self) -> str | None:
        match = REPRODUCE_FAILURE.search(self.message)
        return match.group(0) if match else None


@dataclass(frozen=True)
class Create:
    title: str
    body: str


@dataclass(frozen=True)
class Comment:
    number: int
    body: str


def read_failures(junit_xml: str) -> list[Failure]:
    """The tests that failed or raised an error, from a report of pytest --junitxml."""
    try:
        root = ET.fromstring(junit_xml)
    except ET.ParseError:
        # pytest was killed while writing it; the run is reported as unfinished
        return []
    failures = []
    for case in root.iter("testcase"):
        problem = case.find("failure")
        if problem is None:
            problem = case.find("error")
        if problem is None:
            continue
        # The message attribute is only the exception's summary: for several distinct failures
        # Hypothesis raises an ExceptionGroup whose summary has no example or reproduce_failure
        message = problem.text or problem.get("message", "")
        classname = case.get("classname", "")
        name = case.get("name", "")
        if not classname:
            # A module that failed to import: pytest puts its dotted path in name
            failures.append(Failure(name.replace(".", "/") + ".py", message))
            continue
        # pytest writes the module path with dots; the property tests are functions, not methods
        path = classname.replace(".", "/") + ".py"
        failures.append(Failure(f"{path}::{name}", message))
    return failures


def plan(
    failures: Sequence[Failure],
    open_issues: Sequence[dict[str, Any]],
    *,
    run_url: str,
    environment: str,
    log_tail: str = "",
) -> list[Create | Comment]:
    """What to post: a comment on the open issue with a failure's signature, or a new issue."""
    if not failures:
        failures = [Failure(f"the run on {environment} did not finish", log_tail, finished=False)]
    actions: list[Create | Comment] = []
    for failure in failures:
        existing = next((i for i in open_issues if failure.marker in i["body"]), None)
        if existing is not None:
            actions.append(Comment(existing["number"], _comment(failure, run_url, environment)))
        else:
            title = f"Property test failure: {failure.test_id.rpartition('::')[2]}"
            actions.append(Create(title, _issue(failure, run_url, environment)))
    return actions


def _issue(failure: Failure, run_url: str, environment: str) -> str:
    lines = [
        failure.marker,
        "A scheduled run of the property-based tests failed.",
        "",
        f"- Run: {run_url}",
        f"- Environment: {environment}",
        f"- Test: `{failure.test_id}`"
        if failure.finished
        else "- Test: none failed; the run did not finish",
        "",
        "~~~~",
        _cut(failure.message),
        "~~~~",
        "",
    ]
    if failure.finished:
        lines += _reproduction(failure)
    else:
        lines.append("The log is in the run above, and its artifacts when pytest ran.")
    return "\n".join(lines)


def _reproduction(failure: Failure) -> list[str]:
    command = f"pytest {shlex.quote(failure.test_id)}"
    if failure.reproduce_failure is None:
        return [
            "To reproduce, run with the `nightly` profile in the same environment:",
            "",
            f"    HYPOTHESIS_PROFILE=nightly {command}",
        ]
    return [
        f"To reproduce, add `{failure.reproduce_failure}` as a decorator on the test, above "
        "`@given`, and run it with the dependencies of the environment above "
        "(`@reproduce_failure` needs the same Hypothesis version):",
        "",
        f"    {command}",
        "",
        "The minimal example is in the message above. When fixing, add it as a regular test, "
        "or remove the test's exclusion if it refers to this bug.",
    ]


def _comment(failure: Failure, run_url: str, environment: str) -> str:
    if not failure.finished:
        return f"The run on {environment} did not finish again: {run_url}"
    comment = f"The same test failed again on {environment}: {run_url}"
    if failure.reproduce_failure is not None:
        comment += f"\n\nReproduce with `{failure.reproduce_failure}`."
    return comment


def _cut(message: str) -> str:
    if len(message) <= MAX_MESSAGE:
        return message
    # The end has the error and the @reproduce_failure line, the start only Hypothesis' draws
    return (
        "[... cut; the full output is in the artifacts of the run ...]\n" + message[-MAX_MESSAGE:]
    )


def read_open_issues(pages: str) -> list[dict[str, Any]]:
    """The issues, without pull requests, from the pages of the REST listing of issues."""
    return [
        {"number": item["number"], "body": item["body"] or ""}
        for page in json.loads(pages)
        for item in page
        if "pull_request" not in item
    ]


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("junit", type=Path)
    parser.add_argument("--environment", required=True)
    parser.add_argument("--log", type=Path)
    args = parser.parse_args(argv)

    failures = read_failures(args.junit.read_text()) if args.junit.exists() else []
    log_tail = ""
    if args.log is not None and args.log.exists():
        log_tail = "\n".join(args.log.read_text(errors="replace").splitlines()[-30:])
    server = os.environ.get("GITHUB_SERVER_URL", "https://github.com")
    repository = os.environ.get("GITHUB_REPOSITORY", "kitagry/pavise")
    run_url = (
        f"{server}/{repository}/actions/runs/{os.environ.get('GITHUB_RUN_ID', '0')}"
        f"/attempts/{os.environ.get('GITHUB_RUN_ATTEMPT', '1')}"
    )

    dry_run = os.environ.get("DRY_RUN") == "1"
    if dry_run:
        issues = json.loads(os.environ.get("DRY_RUN_OPEN_ISSUES", "[]"))
    else:
        # Fails when the label exists, which is fine
        _gh(
            [
                "label",
                "create",
                LABEL,
                "--color",
                "B60205",
                "--description",
                "Found by the scheduled property-based tests",
            ],
            check=False,
        )
        # The REST listing rather than gh issue list, which searches: the search index lags,
        # so an issue that the previous environment opened seconds ago would be missed
        listed = _gh(
            [
                "api",
                "--paginate",
                "--slurp",
                f"repos/{{owner}}/{{repo}}/issues?labels={LABEL}&state=open&per_page=100",
            ]
        )
        issues = read_open_issues(listed)

    for action in plan(
        failures, issues, run_url=run_url, environment=args.environment, log_tail=log_tail
    ):
        if isinstance(action, Create):
            command = [
                "issue",
                "create",
                "--title",
                action.title,
                "--label",
                LABEL,
                "--assignee",
                ASSIGNEE,
                "--body",
                action.body,
            ]
        else:
            command = ["issue", "comment", str(action.number), "--body", action.body]
        if dry_run:
            print(shlex.join(["gh", *command]))
        else:
            _gh(command)


def _gh(args: list[str], check: bool = True) -> str:
    result = subprocess.run(["gh", *args], capture_output=True, text=True, check=False)
    if check and result.returncode != 0:
        sys.exit(f"gh {args[0]} {args[1]} failed: {result.stderr}")
    return result.stdout


if __name__ == "__main__":
    main()
