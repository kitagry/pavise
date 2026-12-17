"""The script that reports failures of the scheduled property-based testing workflow."""

import importlib.util
import sys
from pathlib import Path
from xml.sax.saxutils import escape

SCRIPT = Path(__file__).parents[1] / ".github" / "scripts" / "report_pbt_failure.py"
spec = importlib.util.spec_from_file_location("report_pbt_failure", SCRIPT)
assert spec is not None and spec.loader is not None
report_pbt_failure = importlib.util.module_from_spec(spec)
sys.modules["report_pbt_failure"] = report_pbt_failure
spec.loader.exec_module(report_pbt_failure)

Comment = report_pbt_failure.Comment
Create = report_pbt_failure.Create
Failure = report_pbt_failure.Failure
plan = report_pbt_failure.plan
read_failures = report_pbt_failure.read_failures

RUN_URL = "https://github.com/kitagry/pavise/actions/runs/1/attempts/1"
MESSAGE = (
    "assert 10 < 10\n"
    "Failing test case: test_small(\n"
    "    x=10,\n"
    ")\n"
    "\n"
    "You can reproduce this test case by temporarily adding "
    "@reproduce_failure('6.173.2', b'AEEK') as a decorator on your test function"
)
JUNIT = f"""<?xml version="1.0" encoding="utf-8"?>
<testsuites name="pytest tests"><testsuite name="pytest" errors="1" failures="1" tests="3">
<testcase classname="tests.test_properties.test_consistency" name="test_small[pandas]">
<failure message="AssertionError">{escape(MESSAGE)}</failure></testcase>
<testcase classname="tests.test_properties.test_consistency" name="test_ok" />
<testcase classname="tests.test_properties.test_other" name="test_broken">
<error message="TypeError: oops" /></testcase>
<testcase classname="" name="tests.test_properties.test_unimportable">
<error message="collection failure">ImportError: nope</error></testcase>
</testsuite></testsuites>"""


def test_read_failures_gives_the_failed_and_errored_tests_with_their_output():
    assert read_failures(JUNIT) == [
        Failure("tests/test_properties/test_consistency.py::test_small[pandas]", MESSAGE),
        Failure("tests/test_properties/test_other.py::test_broken", "TypeError: oops"),
        Failure("tests/test_properties/test_unimportable.py", "ImportError: nope"),
    ]


def test_read_failures_gives_nothing_for_a_report_cut_short():
    assert read_failures(JUNIT[:200]) == []


def test_a_failure_finds_the_reproduce_failure_decorator_in_its_message():
    failure = Failure("tests/x.py::test_small", MESSAGE)

    assert failure.reproduce_failure == "@reproduce_failure('6.173.2', b'AEEK')"
    assert Failure("tests/x.py::test_small", "boom").reproduce_failure is None


def test_plan_opens_an_issue_with_a_reproduction_for_a_new_failure():
    failure = Failure("tests/test_properties/test_consistency.py::test_small[pandas]", MESSAGE)

    [action] = plan([failure], [], run_url=RUN_URL, environment="Python 3.14")

    assert isinstance(action, Create)
    assert action.title == "Property test failure: test_small[pandas]"
    assert action.body.startswith(
        "<!-- pbt-signature: tests/test_properties/test_consistency.py::test_small[pandas] -->"
    )
    for part in (
        RUN_URL,
        "Python 3.14",
        "@reproduce_failure('6.173.2', b'AEEK')",
        "pytest 'tests/test_properties/test_consistency.py::test_small[pandas]'",
        "Failing test case: test_small(",
    ):
        assert part in action.body


def test_plan_comments_on_the_open_issue_of_the_same_test():
    failure = Failure("tests/x.py::test_small", MESSAGE)
    existing = [
        {"number": 3, "body": "<!-- pbt-signature: tests/x.py::test_other -->"},
        {"number": 7, "body": f"{failure.marker}\nfirst report"},
    ]

    [action] = plan([failure], existing, run_url=RUN_URL, environment="Python 3.14")

    assert isinstance(action, Comment)
    assert action.number == 7
    assert RUN_URL in action.body
    assert "@reproduce_failure('6.173.2', b'AEEK')" in action.body


def test_plan_reports_a_run_that_left_no_failed_test_as_unfinished():
    [action] = plan([], [], run_url=RUN_URL, environment="Python 3.14", log_tail="Error: timed out")

    assert isinstance(action, Create)
    assert action.title == "Property test failure: the run on Python 3.14 did not finish"
    assert "Error: timed out" in action.body
    assert "To reproduce" not in action.body


def test_plan_comments_on_the_open_issue_of_an_unfinished_run():
    [create] = plan([], [], run_url=RUN_URL, environment="Python 3.14")
    existing = [{"number": 5, "body": create.body}]

    [action] = plan([], existing, run_url=RUN_URL, environment="Python 3.14")

    assert isinstance(action, Comment)
    assert action.number == 5
    assert action.body == f"The run on Python 3.14 did not finish again: {RUN_URL}"


def test_plan_cuts_a_long_message_to_fit_an_issue():
    failure = Failure("tests/x.py::test_small", "x" * 100_000 + "\n" + MESSAGE)

    [action] = plan([failure], [], run_url=RUN_URL, environment="Python 3.14")

    assert len(action.body) < 65_536
    assert "@reproduce_failure('6.173.2', b'AEEK')" in action.body


def test_read_open_issues_reads_every_page_of_the_rest_listing_without_pull_requests():
    pages = """[
      [{"number": 7, "body": "first"}, {"number": 8, "body": null}],
      [{"number": 9, "body": "pr", "pull_request": {"url": "x"}}, {"number": 10, "body": "last"}]
    ]"""

    assert report_pbt_failure.read_open_issues(pages) == [
        {"number": 7, "body": "first"},
        {"number": 8, "body": ""},
        {"number": 10, "body": "last"},
    ]


def test_report_comments_on_the_issue_it_opened_for_an_earlier_environment():
    # The second environment must not depend on the API listing the issue that the first one
    # opened seconds before
    failure = Failure("tests/x.py::test_small", MESSAGE)
    reports = [
        report_pbt_failure.Report("Python 3.14", [failure], ""),
        report_pbt_failure.Report("Python 3.11", [failure], ""),
    ]
    posted: list[list[str]] = []

    def post(command: list[str]) -> str:
        posted.append(command)
        return "https://github.com/kitagry/pavise/issues/42\n" if command[1] == "create" else ""

    report_pbt_failure.report(reports, [], run_url=RUN_URL, post=post)

    assert [command[:2] for command in posted] == [["issue", "create"], ["issue", "comment"]]
    assert posted[1][2] == "42"
    assert "Python 3.11" in posted[1][-1]


def test_report_comments_on_the_issue_it_opened_for_a_test_in_the_report_twice():
    # pytest writes a second testcase for a test whose teardown raised after it failed
    reports = [
        report_pbt_failure.Report(
            "Python 3.14",
            [Failure("tests/x.py::test_small", MESSAGE), Failure("tests/x.py::test_small", "oops")],
            "",
        )
    ]
    posted: list[list[str]] = []

    def post(command: list[str]) -> str:
        posted.append(command)
        return "https://github.com/kitagry/pavise/issues/42\n" if command[1] == "create" else ""

    report_pbt_failure.report(reports, [], run_url=RUN_URL, post=post)

    assert [command[:3] for command in posted] == [
        ["issue", "create", "--title"],
        ["issue", "comment", "42"],
    ]


def test_read_report_of_a_run_that_failed_before_pytest(tmp_path: Path):
    (tmp_path / "environment").write_text("Python 3.11")

    assert report_pbt_failure.read_report(tmp_path) == report_pbt_failure.Report(
        "Python 3.11", [], ""
    )


def test_read_report_reads_the_failures_and_the_end_of_the_log(tmp_path: Path):
    (tmp_path / "environment").write_text("Python 3.14")
    (tmp_path / "junit.xml").write_text(JUNIT)
    (tmp_path / "pytest.log").write_text("\n".join(str(i) for i in range(100)))

    read = report_pbt_failure.read_report(tmp_path)

    assert read.environment == "Python 3.14"
    assert read.failures == read_failures(JUNIT)
    assert read.log_tail.splitlines() == [str(i) for i in range(70, 100)]
