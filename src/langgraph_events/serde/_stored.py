"""The stored form of a named record that LangGraph writes, and the
compare of two stored payloads by value and type."""

import contextlib
import struct
import warnings
from contextvars import ContextVar
from typing import TYPE_CHECKING, NamedTuple, TypeGuard

import ormsgpack
from langgraph.checkpoint.serde.jsonplus import (
    EXT_CONSTRUCTOR_KW_ARGS,
    EXT_CONSTRUCTOR_POS_ARGS,
    EXT_CONSTRUCTOR_SINGLE_ARG,
    EXT_PYDANTIC_V1,
    EXT_PYDANTIC_V2,
    _option,
)

from langgraph_events.serde._ext_codes import EXT_NAMESPACE_AWARE_EVENT

if TYPE_CHECKING:
    from collections.abc import Iterator

_NAMED_RECORD_CODES = frozenset(
    {
        EXT_CONSTRUCTOR_SINGLE_ARG,
        EXT_CONSTRUCTOR_POS_ARGS,
        EXT_CONSTRUCTOR_KW_ARGS,
        EXT_PYDANTIC_V1,
        EXT_PYDANTIC_V2,
        EXT_NAMESPACE_AWARE_EVENT,
    }
)
"""The ext codes whose payload starts ``[module, name, ...]`` and whose name
can revive a class. A method record is absent: LangGraph allows only
``datetime.datetime.fromisoformat``, so a subclass name holds no fact."""


@contextlib.contextmanager
def no_stored_data_in_warnings(*, active: bool = True) -> Iterator[None]:
    """Ignore, when *active*, the warning that pydantic gives when it
    writes a field whose value is not of its type, for example in a raw
    value. The warning holds the stored value. The filter is process-wide
    while the block runs, so the block must not hold an ``await``. When
    not *active*, the block does not touch the filters."""
    if not active:
        yield
        return
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "Pydantic serializer warnings", UserWarning)
        yield


_WRITES_ACCEPTED_RAW: ContextVar[bool] = ContextVar(
    "writes_accepted_raw", default=False
)


@contextlib.contextmanager
def writing_accepted_raw_values(*, active: bool) -> Iterator[None]:
    """State, when *active*, that a write in this context can hold a raw
    value that the caller accepted. Each asyncio task and each thread has
    its own state, so the block can hold an ``await``."""
    token = _WRITES_ACCEPTED_RAW.set(active)
    try:
        yield
    finally:
        _WRITES_ACCEPTED_RAW.reset(token)


def writes_accepted_raw_values() -> bool:
    """A write in this context can hold a raw value that the caller
    accepted. See :func:`writing_accepted_raw_values`."""
    return _WRITES_ACCEPTED_RAW.get()


def is_pydantic_model(tp: object) -> TypeGuard[type]:
    """Duck-typed the same way the LangGraph serializer decides to write
    a pydantic ext record: a class with a callable ``model_dump`` (v2)
    or a callable ``dict`` (v1). Both decode branches upstream revive by
    ``__name__`` and return the dump dict on a miss."""
    return isinstance(tp, type) and (
        callable(getattr(tp, "model_dump", None)) or callable(getattr(tp, "dict", None))
    )


class StoredValue(NamedTuple):
    """One named record that LangGraph stores, under the ext *code*.

    Its payload is ``[module, name, fields, *tail]``. *tail* holds what
    follows the fields, such as the method name of a pydantic record. A
    record nested in *fields* stays an ``ormsgpack.Ext``.
    """

    code: int
    module: str
    name: str
    fields: object
    tail: tuple[object, ...] = ()

    @classmethod
    def parse(cls, code: int, record: object) -> StoredValue | None:
        """The named record that the decoded payload *record* of an ext
        record with *code* holds, or ``None`` for another record."""
        if (
            code in _NAMED_RECORD_CODES
            and isinstance(record, list)
            and len(record) >= 3
            and isinstance(record[0], str)
            and isinstance(record[1], str)
        ):
            return cls(code, record[0], record[1], record[2], tuple(record[3:]))
        return None

    @classmethod
    def read(cls, code: int, payload: bytes) -> StoredValue:
        """The named record in the packed *payload* of an ext record.

        Raises:
            ValueError: when *payload* holds no named record.
        """
        stored = cls.parse(
            code,
            ormsgpack.unpackb(
                payload, ext_hook=ormsgpack.Ext, option=ormsgpack.OPT_NON_STR_KEYS
            ),
        )
        if stored is None:
            raise ValueError(f"ext {code} holds no named record")
        return stored

    @classmethod
    def written(
        cls, identity: tuple[str, str], live: type, fields: object
    ) -> StoredValue:
        """The record that LangGraph writes for a value of the class *live*
        under *identity*: a pydantic dump, or constructor keywords."""
        if is_pydantic_model(live):
            return cls(EXT_PYDANTIC_V2, *identity, fields, ("model_validate_json",))
        return cls(EXT_CONSTRUCTOR_KW_ARGS, *identity, fields)

    @property
    def identity(self) -> tuple[str, str]:
        return self.module, self.name

    def pack(self) -> bytes:
        """The payload of this record."""
        return ormsgpack.packb(
            [self.module, self.name, self.fields, *self.tail], option=_option
        )

    def ext(self) -> ormsgpack.Ext:
        """This record as the ext record that LangGraph stores."""
        return ormsgpack.Ext(self.code, self.pack())

    def renamed(self, identity: tuple[str, str]) -> StoredValue:
        return self._replace(module=identity[0], name=identity[1])


_SET_NAMES = frozenset({("builtins", "set"), ("builtins", "frozenset")})


def same_stored_value(left: bytes, right: bytes) -> bool:
    """The packed *left* and *right* store the same values with the same
    types. The order of dict keys and of set members does not count. ``1``,
    ``True`` and ``1.0`` differ. A float compares by its stored bits, so a
    NaN is the same as itself, and ``-0.0`` differs from ``0.0``. An event
    and a value use this one rule."""
    return _canonical(left) == _canonical(right)


def _canonical(packed: bytes) -> object:
    """A form of *packed* that compares by stored value and stored type. Each
    node is a tuple that starts with its kind. A decoded node is never a
    tuple, so the form of an ext record cannot be mistaken for data."""
    return _form(
        ormsgpack.unpackb(packed, ext_hook=_ext_form, option=ormsgpack.OPT_NON_STR_KEYS)
    )


def _ext_form(code: int, data: bytes) -> tuple[object, ...]:
    try:
        record = ormsgpack.unpackb(
            data, ext_hook=_ext_form, option=ormsgpack.OPT_NON_STR_KEYS
        )
    except ormsgpack.MsgpackDecodeError:
        return ("ext", code, data)
    stored = StoredValue.parse(code, record)
    if (
        stored is not None
        and code == EXT_CONSTRUCTOR_SINGLE_ARG
        and stored.identity in _SET_NAMES
        and isinstance(stored.fields, list)
    ):
        return ("set", stored.name, tuple(sorted(_form(i) for i in stored.fields)))
    return ("ext", code, _form(record))


def _form(node: object) -> tuple[object, ...]:
    if isinstance(node, tuple):
        return node
    if isinstance(node, dict):
        return ("map", tuple(sorted((_form(k), _form(v)) for k, v in node.items())))
    if isinstance(node, list):
        return ("array", tuple(_form(item) for item in node))
    if isinstance(node, float):
        return ("float", struct.pack(">d", node))
    return (type(node).__name__, node)
