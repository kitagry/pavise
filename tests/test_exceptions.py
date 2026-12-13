import pickle

from pavise import exceptions
from pavise.exceptions import ValidationError, ValidationErrorGroup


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
