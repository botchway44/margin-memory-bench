"""Narrowing helpers for parsed JSON: values are `object`, never `Any`; each helper checks the type and says where it was wrong."""

from __future__ import annotations

import json


class ShapeError(ValueError):
    """A JSON value was not the shape the code needs."""


def parse_object(text: str, where: str) -> dict[str, object]:
    try:
        value: object = json.loads(text)
    except json.JSONDecodeError as error:
        raise ShapeError(f"{where}: not JSON ({error})") from error
    return as_dict(value, where)


def as_dict(value: object, where: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise ShapeError(f"{where}: must be an object")
    out: dict[str, object] = {}
    for key, item in value.items():
        if not isinstance(key, str):
            raise ShapeError(f"{where}: keys must be text")
        out[key] = item
    return out


def as_list(value: object, where: str) -> list[object]:
    if not isinstance(value, list):
        raise ShapeError(f"{where}: must be a list")
    return list(value)


def as_str(value: object, where: str) -> str:
    if not isinstance(value, str):
        raise ShapeError(f"{where}: must be text")
    return value


def as_int(value: object, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ShapeError(f"{where}: must be a whole number")
    return value


def get_str(item: dict[str, object], key: str, default: str = "") -> str:
    value = item.get(key)
    return value if isinstance(value, str) else default


def get_int(item: dict[str, object], key: str, default: int = 0) -> int:
    value = item.get(key)
    return value if isinstance(value, int) and not isinstance(value, bool) else default
