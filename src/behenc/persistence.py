"""Cache persistence for encoding-model results.

Replaces ``neuralib.persistence`` with a stdlib-only implementation that keeps
the same shape: a class decorator plus :func:`field` markers that say which
fields identify a cache (``validator``) and which appear in its filename
(``filename``).
"""
from __future__ import annotations

import dataclasses
import pickle
from pathlib import Path
from typing import Any, Callable, Iterator, TypeVar

import numpy as np

__all__ = [
    'field',
    'cache_class',
    'cache_fields',
    'filename',
    'validate',
    'save',
    'load',
    'as_dict',
]

T = TypeVar('T')

_METADATA_KEY = 'behenc.persistence'

Validator = Callable[[Any, Any], bool]


@dataclasses.dataclass(frozen=True)
class FieldSpec:
    validator: bool | Validator = False
    filename: bool | Callable[[Any], str] = False
    filename_prefix: str = ''


def field(validator: bool | Validator = False,
          filename: bool | Callable[[Any], str] = False,
          filename_prefix: str = '',
          *,
          default: Any = dataclasses.MISSING,
          default_factory: Any = dataclasses.MISSING) -> Any:
    """Mark a cache class field.

    :param validator: Treat this field as part of the cache identity. ``True`` compares
        with equality, or pass a callable ``(ref, other) -> bool``. `bool | Validator`
    :param filename: Include this field's value in the cache filename. ``True`` uses
        ``str(value)``, or pass a callable returning the string. `bool | Callable`
    :param filename_prefix: String placed before the value in the filename. `str`
    :param default: Default value for the field. `Any`
    :param default_factory: Zero-argument callable producing the default. `Any`
    """
    spec = FieldSpec(validator=validator, filename=filename, filename_prefix=filename_prefix)
    return dataclasses.field(
        default=default,
        default_factory=default_factory,
        metadata={_METADATA_KEY: spec},
    )


def cache_class(cls: type | None = None, /, *,
                name: str | None = None,
                splitter: str = '-'):
    """Class decorator turning a class into a cache dataclass.

    Equality is disabled because fields routinely hold arrays; use :func:`validate`
    to compare two instances on their ``validator`` fields instead.

    :param cls: The class to decorate. `type | None`
    :param name: Name used in the filename, defaulting to the class name. `str | None`
    :param splitter: Separator between filename parts. `str`
    """

    def decorator(cls: type):
        cls = dataclasses.dataclass(eq=False, repr=False)(cls)
        cls.__cache_name__ = name or cls.__name__
        cls.__cache_splitter__ = splitter
        if cls.__repr__ is object.__repr__ or '__repr__' not in cls.__dict__:
            cls.__repr__ = _repr
        return cls

    return decorator if cls is None else decorator(cls)


def _repr(self) -> str:
    parts = [f'{f.name}={getattr(self, f.name)!r}'
             for f, spec in cache_fields(self)
             if spec.filename or spec.validator]
    return f'{type(self).__name__}({", ".join(parts)})'


def cache_fields(data: Any) -> Iterator[tuple[dataclasses.Field, FieldSpec]]:
    """Iterate ``(field, spec)`` pairs of a cache class or instance."""
    if not dataclasses.is_dataclass(data):
        raise TypeError(f'{data!r} is not a cache class')

    for f in dataclasses.fields(data):
        yield f, f.metadata.get(_METADATA_KEY, FieldSpec())


def filename(data: Any, **kwargs) -> str:
    """Build the cache filename for an instance or class.

    Produces ``cache-<ClassName>-<field>-<field>``. Fields missing from the instance
    may be supplied as keyword arguments; a field left unresolved becomes ``*`` so the
    result can be used as a glob pattern.

    :param data: Cache instance, or the class itself. `Any`
    :param kwargs: Override values for filename fields. `Any`
    """
    cls = data if isinstance(data, type) else type(data)
    ret = ['cache', getattr(cls, '__cache_name__', cls.__name__)]

    for f, spec in cache_fields(data):
        if not spec.filename:
            continue

        if f.name in kwargs:
            value = kwargs[f.name]
        elif not isinstance(data, type):
            value = getattr(data, f.name, None)
        else:
            value = None

        if value is None:
            ret.append(spec.filename_prefix + '*')
        elif spec.filename is True:
            ret.append(spec.filename_prefix + str(value))
        else:
            ret.append(spec.filename_prefix + str(spec.filename(value)))

    return getattr(cls, '__cache_splitter__', '-').join(ret)


def validate(ref: Any, other: Any) -> bool:
    """Whether two cache instances agree on every ``validator`` field."""
    if type(ref) is not type(other):
        return False

    for f, spec in cache_fields(ref):
        if not spec.validator:
            continue

        a, b = getattr(ref, f.name), getattr(other, f.name)
        ok = spec.validator(a, b) if callable(spec.validator) else _equal(a, b)
        if not ok:
            return False

    return True


def _equal(a: Any, b: Any) -> bool:
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return np.array_equal(a, b)
    return bool(a == b)


def as_dict(data: Any) -> dict[str, Any]:
    """Shallow field-name to value mapping, leaving arrays untouched."""
    return {f.name: getattr(data, f.name) for f, _ in cache_fields(data)}


def save(data: Any, path: str | Path) -> Path:
    """Pickle a cache instance, creating parent directories as needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('wb') as f:
        pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
    return path


def load(data_cls: type[T], path: str | Path) -> T:
    """Unpickle a cache instance and check it is of the expected type."""
    with Path(path).open('rb') as f:
        ret = pickle.load(f)

    if not isinstance(ret, data_cls):
        raise TypeError(f'{path} holds {type(ret).__name__}, expected {data_cls.__name__}')

    return ret
