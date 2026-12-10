"""Reuse of the classes that DataFrame[Schema] and LazyFrame[Schema] create."""

import functools
import threading
import weakref
from collections.abc import Callable
from typing import Any

ClassGetitem = Callable[[Any, Any], Any]


def once_per_schema(class_getitem: ClassGetitem) -> ClassGetitem:
    """
    Make ``__class_getitem__`` return the same class each time it gets the same schema.

    Without this, ``isinstance(DataFrame[S](df), DataFrame[S])`` is False, since each
    subscript would create another class.
    """
    # Held weakly so that a schema and its class go away once nothing uses the class
    classes: weakref.WeakValueDictionary[Any, Any] = weakref.WeakValueDictionary()
    lock = threading.Lock()

    @functools.wraps(class_getitem)
    def wrapper(cls: Any, schema: Any) -> Any:
        try:
            return classes[schema]
        except KeyError:
            # Two threads subscripting at once must still get one class between them
            with lock:
                typed = classes.get(schema)
                if typed is None:
                    typed = class_getitem(cls, schema)
                    classes[schema] = typed
                return typed
        except TypeError:
            # An unhashable parameter cannot be a key; such a class is not shared
            return class_getitem(cls, schema)

    return wrapper


def reduce_by_schema(obj: Any, origin: Any, reduced: Any) -> Any:
    """
    Make the pickle of an ``origin[Schema]`` instance refer to ``origin`` and the schema.

    The class that ``__class_getitem__`` creates is local, so pickle cannot find it by
    name. ``reduced`` is what the pandas or polars base class returns from
    ``__reduce_ex__``; its state is kept as is.
    """
    schema = obj._schema
    # A user's own subclass can be found by name, so pickle it the usual way
    if schema is None or type(obj) is not origin[schema]:
        return reduced
    return (new_subscripted, (origin, schema), *reduced[2:])


# Pickles refer to this function by its module and name, so moving or renaming it
# breaks loading the pickles that were already dumped
def new_subscripted(origin: Any, schema: Any) -> Any:
    """
    Create an empty ``origin[schema]`` instance for pickle to restore the state into.

    The state is not validated again, as pickle restores the object that was dumped.
    """
    cls = origin[schema]
    return cls.__new__(cls)
