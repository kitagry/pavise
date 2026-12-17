"""Open an issue for each test that failed in a run of the property-based testing workflow, or
comment on the open issue that reports the same test.

Usage: report_pbt_failure.py <report dir>...

Each report directory holds the environment's name in ``environment``, and ``junit.xml`` and
``pytest.log`` when pytest ran.

A failure is identified by its signature, the pytest node id of the test, so that a test that
keeps failing adds comments to one issue rather than opening an issue every night. A run that
left no failed test in the report (it timed out, crashed, or failed before pytest) is reported
under its environment, with the end of the log.

It reports every environment in one call and remembers the issues it opens, so a test that
fails in several environments gets one issue and a comment for each other environment. Listing
the issues again would not do: GitHub's listings show a new issue only some seconds later.

DRY_RUN=1 prints the gh commands instead of running them.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import re
import shlex
import subprocess
import sys
import xml.etree.ElementTree as ET
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

LABEL = "pbt-failure"
ASSIGNEE = "kitagry"
# GitHub rejects bodies over 65,536 characters; the full output is in the run's artifact
MAX_MESSAGE = 20_000
ISSUE_URL = re.compile(r"/issues/(\d+)")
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


@dataclass(frozen=True)
class Report:
    environment: str
    failures: list[Failure]
    log_tail: str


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


def report(
    reports: Sequence[Report],
    open_issues: list[dict[str, Any]],
    *,
    run_url: str,
    post: Callable[[list[str]], str],
) -> None:
    """Post the failures of each environment in turn with ``post``, which runs a gh command and
    returns its output. The issues it opens are added to ``open_issues``."""
    for environment_report in reports:
        # One failure at a time, so that a test in the report twice (it failed, then its
        # teardown raised) comments on the issue its first entry opened
        for batch in [[failure] for failure in environment_report.failures] or [[]]:
            actions = plan(
                batch,
                open_issues,
                run_url=run_url,
                environment=environment_report.environment,
                log_tail=environment_report.log_tail,
            )
            for action in actions:
                if isinstance(action, Comment):
                    post(["issue", "comment", str(action.number), "--body", action.body])
                    continue
                url = post(
                    [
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
                )
                # gh issue create prints the URL of the new issue. Without it, the next
                # environments open their own issue rather than not being reported.
                created = ISSUE_URL.search(url)
                if created is not None:
                    open_issues.append({"number": int(created.group(1)), "body": action.body})


def read_report(directory: Path) -> Report:
    junit = directory / "junit.xml"
    log = directory / "pytest.log"
    log_tail = ""
    if log.exists():
        log_tail = "\n".join(log.read_text(errors="replace").splitlines()[-30:])
    return Report(
        (directory / "environment").read_text().strip(),
        read_failures(junit.read_text()) if junit.exists() else [],
        log_tail,
    )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("reports", type=Path, nargs="+")
    args = parser.parse_args(argv)

    reports = [read_report(directory) for directory in args.reports]
    server = os.environ.get("GITHUB_SERVER_URL", "https://github.com")
    repository = os.environ.get("GITHUB_REPOSITORY", "kitagry/pavise")
    run_url = (
        f"{server}/{repository}/actions/runs/{os.environ.get('GITHUB_RUN_ID', '0')}"
        f"/attempts/{os.environ.get('GITHUB_RUN_ATTEMPT', '1')}"
    )

    if os.environ.get("DRY_RUN") == "1":
        issues = json.loads(os.environ.get("DRY_RUN_OPEN_ISSUES", "[]"))
        # Numbers past the given issues, so that a comment on a new issue is told apart
        opened = itertools.count(max((issue["number"] for issue in issues), default=0) + 1)

        def post(command: list[str]) -> str:
            print(shlex.join(["gh", *command]))
            return (
                f"https://github.com/{repository}/issues/{next(opened)}"
                if command[1] == "create"
                else ""
            )

        report(reports, issues, run_url=run_url, post=post)
        return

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
    # The open issues from earlier runs; the REST listing rather than gh issue list, which
    # goes through the search index
    listed = _gh(
        [
            "api",
            "--paginate",
            "--slurp",
            f"repos/{{owner}}/{{repo}}/issues?labels={LABEL}&state=open&per_page=100",
        ]
    )
    report(reports, read_open_issues(listed), run_url=run_url, post=_gh)


def _gh(args: list[str], check: bool = True) -> str:
    result = subprocess.run(["gh", *args], capture_output=True, text=True, check=False)
    if check and result.returncode != 0:
        sys.exit(f"gh {args[0]} {args[1]} failed: {result.stderr}")
    return result.stdout


if __name__ == "__main__":
    main()
