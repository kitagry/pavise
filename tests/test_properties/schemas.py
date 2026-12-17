"""Random schemas, written in the many ways pavise accepts, with values for their columns."""

from __future__ import annotations

import dataclasses
import types
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Annotated, Any, Literal, NotRequired, Protocol, TypedDict

import pandas as pd
import polars as pl
from hypothesis import strategies as st

from pavise.checks import Check, Checked, Key, UniqueKeys
from pavise.types import NotRequiredColumn
from pavise.validators import Ge, In, Le, MaxLen, MinLen, Range, Unique

Backend = Literal["pandas", "polars"]
Form = Literal["protocol", "subclass", "dataclass", "typeddict"]

# Values that every backend holds exactly: pandas keeps datetimes in nanoseconds from 1677 on
SCALARS: dict[Any, st.SearchStrategy[Any]] = {
    int: st.integers(-(2**63), 2**63 - 1),
    float: st.floats(allow_nan=False, allow_infinity=False),
    str: st.text(max_size=5),
    bool: st.booleans(),
    datetime: st.datetimes(datetime(1700, 1, 1), datetime(2200, 1, 1)),
    date: st.dates(date(1700, 1, 1), date(2200, 1, 1)),
    timedelta: st.timedeltas(timedelta(days=-30_000), timedelta(days=30_000)),
}

# Dtypes that stand for a Python type on one backend only
DTYPES: dict[str, dict[Any, list[Any]]] = {
    "pandas": {
        int: [pd.Int8Dtype, pd.Int64Dtype, pd.UInt16Dtype],
        float: [pd.Float32Dtype, pd.Float64Dtype],
        bool: [pd.BooleanDtype],
        str: [pd.StringDtype],
    },
    "polars": {
        int: [pl.Int8, pl.Int64, pl.UInt32],
        float: [pl.Float32, pl.Float64],
        bool: [pl.Boolean],
        str: [pl.String, pl.Categorical],
        date: [pl.Date],
        datetime: [pl.Datetime],
        timedelta: [pl.Duration],
    },
}

UNIONS: list[tuple[Any, ...]] = [(int, str), (float, str), (int, float), (date, str), (bool, int)]


@dataclass(frozen=True)
class ColumnSpec:
    """A column: its annotation without NotRequiredColumn, and Python values of its type."""

    name: str
    annotation: Any
    values: st.SearchStrategy[Any]
    # Whether the strategies cannot generate the column, so it needs an override
    needs_override: bool = False
    nullable: bool = False
    not_required: bool = False
    # Declared as a property of the Protocol, rather than with an annotation
    as_property: bool = False
    # What the type is: "scalar", "dtype" (a backend's dtype), "literal", "union", "list",
    # "struct" or "any"
    kind: str = "scalar"
    unique: bool = False
    # The Python type of a scalar or dtype column
    python_type: Any = None
    # The values of a Literal column
    literals: tuple[Any, ...] = ()

    @property
    def declared(self) -> Any:
        if self.not_required:
            return NotRequiredColumn[self.annotation]
        return self.annotation


class AlwaysPasses(Check):
    def __call__(self, df: Any) -> Any:
        return True


class EveryRowPasses(Check):
    def __call__(self, df: Any) -> Any:
        if isinstance(df, pd.DataFrame):
            return pd.Series(True, index=df.index)
        return pl.lit(True)


CHECKS: list[type[Check]] = [AlwaysPasses, EveryRowPasses]


@dataclass(frozen=True)
class SchemaSpec:
    columns: tuple[ColumnSpec, ...]
    form: Form = "protocol"
    keys: tuple[tuple[str, ...], ...] = ()
    checks: tuple[type[Check], ...] = ()
    # A pandas index, as the __index__ column
    index: ColumnSpec | None = None
    # The Protocol it extends, for a schema made by adding columns to another
    parent: SchemaSpec | None = field(default=None, compare=False)

    def all_columns(self) -> tuple[ColumnSpec, ...]:
        """The columns, with those of the Protocols it extends."""
        inherited = () if self.parent is None else self.parent.all_columns()
        return inherited + self.columns

    def overrides(self) -> dict[str, st.SearchStrategy[Any]]:
        return {c.name: c.values for c in self.all_columns() if c.needs_override}


@st.composite
def scalar_columns(draw: st.DrawFn, name: str, backend: Backend | None) -> ColumnSpec:
    """A column of a scalar type, with validators, nulls and backend dtypes."""
    kind: Any = draw(st.sampled_from([*SCALARS, "literal", "union", "list", "struct", "any"]))
    validators: list[Any] = []
    literals: list[Any] = []
    needs_override = False
    label = kind if isinstance(kind, str) else "scalar"
    if kind == "literal":
        literals = draw(
            st.lists(
                st.one_of(st.text(max_size=3), st.integers(-3, 3)),
                min_size=1,
                max_size=4,
                unique_by=lambda v: (type(v), v),
            )
        )
        base: Any = Literal[tuple(literals)]
        values: st.SearchStrategy[Any] = st.sampled_from(literals)
        # The strategies generate a Literal of one type only
        needs_override = len({type(v) for v in literals}) > 1
    elif kind == "union":
        members = draw(st.sampled_from(UNIONS))
        base = members[0] | members[1]
        values = st.one_of(*(SCALARS[m] for m in members))
        needs_override = True
    elif kind == "list":
        item = draw(st.sampled_from([int, str, float]))
        base = list[item]
        values = st.lists(SCALARS[item], max_size=3)
        needs_override = True
    elif kind == "struct":
        base, values = draw(structs())
        needs_override = True
    elif kind == "any":
        base = Any
        values = st.integers(-5, 5)
        needs_override = True
    else:
        base = kind
        values = SCALARS[kind]
        if kind in (int, float) and draw(st.booleans()):
            low, high = sorted([draw(SCALARS[kind]), draw(SCALARS[kind])])
            validators.append(draw(st.sampled_from([Range(low, high), Ge(low), Le(high)])))
        elif kind is str and draw(st.booleans()):
            low = draw(st.integers(0, 3))
            validators.append(draw(st.sampled_from([MinLen(low), MaxLen(low + 2)])))
        elif kind is not bool and draw(st.booleans()):
            validators.append(In(draw(st.lists(SCALARS[kind], min_size=1, max_size=4))))
        dtypes = DTYPES[backend].get(kind, []) if backend else []
        if dtypes and draw(st.booleans()):
            base = draw(st.sampled_from(dtypes))
            label = "dtype"
        if not validators and draw(st.integers(0, 4)) == 0:
            validators.append(Unique())
    nullable = draw(st.booleans())
    if nullable:
        base = base | None
    annotation = Annotated[(base, *validators)] if validators else base
    return ColumnSpec(
        name,
        annotation,
        values,
        needs_override=needs_override,
        nullable=nullable,
        not_required=draw(st.integers(0, 4)) == 0,
        kind=label,
        python_type=kind if label in ("scalar", "dtype") else None,
        literals=tuple(literals),
        unique=any(isinstance(v, Unique) for v in validators),
    )


@st.composite
def structs(draw: st.DrawFn) -> tuple[Any, st.SearchStrategy[Any]]:
    """A struct type, declared as a Protocol, TypedDict or dataclass, and dicts for it."""
    fields = {
        f"f{i}": draw(st.sampled_from([int, str, float, bool, date]))
        for i in range(draw(st.integers(1, 3)))
    }
    form = draw(st.sampled_from(["protocol", "typeddict", "dataclass"]))
    if form == "protocol":
        struct: Any = types.new_class(
            "Struct", (Protocol,), {}, lambda ns: ns.update({"__annotations__": fields})
        )
    elif form == "typeddict":
        struct = TypedDict("Struct", fields)  # type: ignore[misc]
    else:
        struct = dataclasses.make_dataclass("Struct", list(fields.items()))
    values = st.fixed_dictionaries({name: SCALARS[t] for name, t in fields.items()})
    return struct, values


@st.composite
def schema_specs(draw: st.DrawFn, backend: Backend | None = None) -> SchemaSpec:
    """A schema of one to five columns, in any form pavise reads.

    ``backend`` allows its dtypes, and with pandas an index; with None the schema is the same
    on both backends.
    """
    columns = [draw(scalar_columns(f"c{i}", backend)) for i in range(draw(st.integers(1, 5)))]
    form: Form = draw(
        st.sampled_from(["protocol", "protocol", "subclass", "dataclass", "typeddict"])
    )
    if form in ("protocol", "subclass"):
        columns = [
            dataclasses.replace(c, as_property=draw(st.integers(0, 3)) == 0) for c in columns
        ]
    keys: tuple[tuple[str, ...], ...] = ()
    checks: tuple[type[Check], ...] = ()
    if form in ("protocol", "subclass"):
        keyable = [c.name for c in columns if not c.needs_override]
        if keyable and draw(st.integers(0, 3)) == 0:
            keys = tuple(
                tuple(sorted(draw(st.lists(st.sampled_from(keyable), min_size=1, unique=True))))
                for _ in range(draw(st.integers(1, 2)))
            )
        checks = tuple(draw(st.lists(st.sampled_from(CHECKS), max_size=2, unique=True)))
    index = None
    if backend == "pandas" and draw(st.integers(0, 3)) == 0:
        kind = draw(st.sampled_from([int, float, str, bool, date, datetime, timedelta]))
        index = ColumnSpec("__index__", kind, SCALARS[kind])
    return SchemaSpec(tuple(columns), form, keys, checks, index)


def build(spec: SchemaSpec) -> type:
    """The schema class that ``spec`` describes."""
    annotations = {c.name: c.declared for c in spec.columns if not c.as_property}
    if spec.index is not None:
        annotations = {"__index__": spec.index.annotation, **annotations}
    if spec.form == "dataclass":
        return dataclasses.make_dataclass("Schema", list(annotations.items()))
    if spec.form == "typeddict":
        annotations = {
            c.name: NotRequired[c.annotation] if c.not_required else c.annotation
            for c in spec.columns
        }
        if spec.index is not None:
            annotations = {"__index__": spec.index.annotation, **annotations}
        return TypedDict("Schema", annotations)  # type: ignore[misc]
    namespace: dict[str, Any] = {"__annotations__": annotations}
    for c in spec.columns:
        if c.as_property:
            namespace[c.name] = _property(c.declared)
    bases: list[Any] = [] if spec.parent is None else [build(spec.parent)]
    if spec.keys:
        keys = [Key[Literal[k]] for k in spec.keys]  # pyright: ignore[reportInvalidTypeArguments]
        bases.append(UniqueKeys[_union(keys)])
    if spec.checks:
        bases.append(Checked[_union(list(spec.checks))])
    schema = types.new_class("Schema", (*bases, Protocol), {}, lambda ns: ns.update(namespace))
    if spec.form == "subclass":
        # A subclass that is no Protocol: its own members are helpers, not columns
        helpers = {"helper": lambda self: 1, "computed": property(_returns(int))}
        return types.new_class("Concrete", (schema,), {}, lambda ns: ns.update(helpers))
    return schema


def _property(annotation: Any) -> property:
    return property(_returns(annotation))


def _returns(annotation: Any) -> Any:
    def getter(self: Any) -> Any: ...

    getter.__annotations__ = {"return": annotation}
    return getter


def _union(members: list[Any]) -> Any:
    union = members[0]
    for m in members[1:]:
        union = union | m
    return union


@st.composite
def supertypes(draw: st.DrawFn, spec: SchemaSpec) -> SchemaSpec:
    """A Protocol that ``spec`` is a structural subtype of, as type checkers see it.

    It has some of the columns, keys and checks. A column may become a property, which is
    read-only, and a property may be widened to Optional, as a read-only member is covariant.
    """
    columns = []
    for c in draw(st.lists(st.sampled_from(spec.all_columns()), unique=True)):
        if not c.as_property and draw(st.booleans()):
            c = dataclasses.replace(c, as_property=True)
        if c.as_property and not c.nullable and not c.not_required and draw(st.booleans()):
            c = dataclasses.replace(c, annotation=c.annotation | None, nullable=True)
        columns.append(c)
    names = {c.name for c in columns}
    keys = tuple(k for k in spec.keys if set(k) <= names and draw(st.booleans()))
    checks = tuple(c for c in spec.checks if draw(st.booleans()))
    return SchemaSpec(tuple(columns), "protocol", keys, checks, spec.index)


@st.composite
def subtypes(draw: st.DrawFn, parent: SchemaSpec, backend: Backend | None) -> SchemaSpec:
    """A Protocol that extends ``parent`` with more columns, keys or checks."""
    # Named apart from the parent's columns, which are c0, c1, ...
    extra = [draw(scalar_columns(f"d{i}", backend)) for i in range(draw(st.integers(0, 3)))]
    keyable = [c.name for c in (*parent.all_columns(), *extra) if not c.needs_override]
    # pavise rejects keys or checks from both the parent and the child, as type checkers keep
    # only one of them
    keys: tuple[tuple[str, ...], ...] = ()
    if keyable and not parent.keys and draw(st.integers(0, 3)) == 0:
        keys = (tuple(sorted(draw(st.lists(st.sampled_from(keyable), min_size=1, unique=True)))),)
    checks: tuple[type[Check], ...] = ()
    if not parent.checks:
        checks = tuple(draw(st.lists(st.sampled_from(CHECKS), max_size=1)))
    return SchemaSpec(tuple(extra), "protocol", keys, checks, None, parent)
