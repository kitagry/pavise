import pickle

from pavise import exceptions
from pavise.exceptions import FailureCase, ValidationError, ValidationErrorGroup


def test_validation_error_inherits_pavise_error():
    assert issubclass(ValidationError, exceptions.PaviseError)


def test_patrol_error_is_alias_of_pavise_error():
    assert exceptions.PatrolError is exceptions.PaviseError


def test_validation_error_names_the_nested_path():
    """An error inside a List or Struct column names the path, but keeps the column name"""
    error = ValidationError("expected str, got Int64", column_name="history", path="history[].zip")
    assert str(error) == "Column 'history[].zip': expected str, got Int64"
    assert error.column_name == "history"
    assert error.path == "history[].zip"


def test_validation_error_with_samples_names_the_nested_path():
    error = ValidationError.new_with_samples(
        "tags", "is non-optional but contains null values", [(0, ["a", None])], 1, path="tags[]"
    )
    assert str(error).startswith("Column 'tags[]': is non-optional")
    assert error.path == "tags[]"


def test_validation_error_path_defaults_to_none():
    assert ValidationError("missing", column_name="a").path is None


def _group() -> ValidationErrorGroup:
    return ValidationErrorGroup.from_errors(
        [
            ValidationError("contains duplicate values\n\nSample invalid values ...", "id"),
            ValidationError("is non-optional but contains null values", "name"),
        ]
    )


def test_validation_error_group_is_a_validation_error_and_an_exception_group():
    """Existing `except ValidationError` code keeps catching the errors of fail_fast=False"""
    group = _group()
    assert isinstance(group, ValidationError)
    assert isinstance(group, ExceptionGroup)
    assert [str(e) for e in group.exceptions] == [
        "Column 'id': contains duplicate values\n\nSample invalid values ...",
        "Column 'name': is non-optional but contains null values",
    ]


def test_validation_error_group_message_lists_the_first_line_of_each_error():
    assert str(_group()) == (
        "2 validation errors\n"
        "  Column 'id': contains duplicate values\n"
        "  Column 'name': is non-optional but contains null values"
    )


def test_validation_error_group_message_for_one_error():
    group = ValidationErrorGroup.from_errors([ValidationError("missing", "id")])
    assert str(group) == "1 validation error\n  Column 'id': missing"


def test_validation_error_group_has_no_column():
    group = _group()
    assert group.column_name is None
    assert group.path is None
    assert group.invalid_samples == []


def test_validation_error_group_split_by_except_star_keeps_its_class():
    try:
        raise _group()
    except* ValidationError as caught:
        assert type(caught) is ValidationErrorGroup
        assert str(caught).startswith("2 validation errors\n")


def test_validation_error_group_split_keeps_only_the_matching_errors():
    matched, rest = _group().split(lambda e: getattr(e, "column_name", None) == "id")
    assert type(matched) is ValidationErrorGroup
    assert rest is not None
    assert str(matched) == "1 validation error\n  Column 'id': contains duplicate values"
    assert [getattr(e, "column_name", None) for e in rest.exceptions] == ["name"]


def test_validation_error_group_pickles():
    restored = pickle.loads(pickle.dumps(_group()))
    assert type(restored) is ValidationErrorGroup
    assert str(restored) == str(_group())
    assert [str(e) for e in restored.exceptions] == [str(e) for e in _group().exceptions]


def test_validation_error_group_message_with_an_empty_error_message():
    group = ValidationErrorGroup.from_errors([ValidationError("")])

    assert str(group) == "1 validation error\n  "


def test_failure_case_of_an_error_without_rows_names_its_column():
    error = ValidationError("missing", column_name="id", check="missing")
    assert error.failure_cases == [FailureCase(column="id", path=None, check="missing")]


def test_failure_case_row_and_value_default_to_none():
    case = FailureCase(column=None, path=None, check="strict")
    assert case.row is None
    assert case.value is None


def test_failure_cases_hold_every_failing_row():
    error = ValidationError.new_with_samples(
        "age",
        "values must be >= 0",
        [(0, -1)],
        2,
        check="Ge(value=0)",
        failures=lambda: [(0, -1), (5, -2)],
    )
    assert error.failure_cases == [
        FailureCase(column="age", path=None, check="Ge(value=0)", row=0, value=-1),
        FailureCase(column="age", path=None, check="Ge(value=0)", row=5, value=-2),
    ]


def test_failure_cases_are_computed_once():
    calls = []

    def failures() -> list[tuple[int, int]]:
        calls.append(1)
        return [(0, -1)]

    error = ValidationError("values must be >= 0", "age", check="Ge(value=0)", failures=failures)
    assert calls == []
    assert error.failure_cases is error.failure_cases
    assert calls == [1]


def test_failure_cases_keep_the_nested_path():
    error = ValidationError("bad", "history", check="dtype", failures=lambda: [(1, 2)])
    nested = error._with_path("history[].zip")
    assert nested.failure_cases == [
        FailureCase(column="history", path="history[].zip", check="dtype", row=1, value=2)
    ]


def test_validation_error_pickles_with_its_failure_cases():
    error = ValidationError(
        "values must be >= 0", "age", check="Ge(value=0)", failures=lambda: [(3, -1)]
    )
    restored = pickle.loads(pickle.dumps(error))
    assert str(restored) == str(error)
    assert restored.column_name == "age"
    assert restored.failure_cases == error.failure_cases


def test_validation_error_group_failure_cases_join_those_of_its_errors():
    group = ValidationErrorGroup.from_errors(
        [
            ValidationError("missing", "id", check="missing"),
            ValidationError(
                "values must be >= 0", "age", check="Ge(value=0)", failures=lambda: [(1, -1)]
            ),
        ]
    )
    assert group.failure_cases == [
        FailureCase(column="id", path=None, check="missing"),
        FailureCase(column="age", path=None, check="Ge(value=0)", row=1, value=-1),
    ]
    assert pickle.loads(pickle.dumps(group)).failure_cases == group.failure_cases


def test_validation_error_names_a_column_called_index_as_a_column():
    # Only the pandas backend knows __index__ is the index; on polars it is a column
    error = ValidationError("missing", column_name="__index__")
    assert str(error) == "Column '__index__': missing"
    assert error.failure_cases == [FailureCase("__index__", None, "schema")]


def test_validation_error_label_names_part_of_a_column():
    error = ValidationError(
        "values must be >= 0", column_name="__index__", label="Index level 0 ('id')"
    )
    assert str(error) == "Index level 0 ('id'): values must be >= 0"
    assert str(error._with_path(None)) == str(error)


def test_hidden_is_shown_as_hidden_and_stays_the_same_object_when_pickled():
    import pickle

    from pavise.exceptions import HIDDEN

    assert repr(HIDDEN) == str(HIDDEN) == "<hidden>"
    assert pickle.loads(pickle.dumps(HIDDEN)) is HIDDEN
