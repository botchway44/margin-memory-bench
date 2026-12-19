"""How the parity test compares a product reply with a proxy reply for the same question.

The rule is equality: the same items, in the same order, each with the same fields and the same fused score. `differences` lists what is not equal, one line each, with both sides.
Narrow allowances are written down in ALLOWED (empty means none); each one names the exact field it excuses and why, and `allowed` only excuses a difference of that field.
"""

from __future__ import annotations

from collections.abc import Sequence

from margin_bench.e2e.jsonx import as_dict, as_list

TOP_K = 8

# field name -> why a difference in it is expected. Add an entry only for a difference that was found, understood and judged not a bug of either side.
ALLOWED: dict[str, str] = {}


def items_of(reply: dict[str, object], route: str) -> list[dict[str, object]]:
    key = "found" if route == "notebook" else "items"
    return [as_dict(item, "an item") for item in as_list(reply.get(key), key)]


def key_of(item: dict[str, object]) -> str:
    return f"page {item['page']}" if "page" in item else f"{item.get('kind')}|{item.get('id')}"


def top(reply: dict[str, object], route: str, k: int = TOP_K) -> list[str]:
    return [key_of(item) for item in items_of(reply, route)[:k]]


def allowed(field: str) -> bool:
    return field in ALLOWED


def differences(route: str, product: dict[str, object], proxy: dict[str, object]) -> list[str]:
    """Every way the two replies differ, as plain lines (empty: they are equal)."""
    out: list[str] = []
    for field in sorted(set(product) | set(proxy)):
        if field in ("items", "found"):
            continue
        if product.get(field) != proxy.get(field) and not allowed(field):
            out.append(f"reply field {field!r}: product {product.get(field)!r}, proxy {proxy.get(field)!r}")
    a, b = items_of(product, route), items_of(proxy, route)
    if [key_of(x) for x in a] != [key_of(x) for x in b]:
        out.append(f"order: product {[key_of(x) for x in a]}, proxy {[key_of(x) for x in b]}")
        return out
    for x, y in zip(a, b, strict=True):
        for field in sorted(set(x) | set(y)):
            if x.get(field) != y.get(field) and not allowed(field):
                out.append(f"{key_of(x)} field {field!r}: product {x.get(field)!r}, proxy {y.get(field)!r}")
    return out


def render(items: Sequence[str]) -> str:
    return ", ".join(items)
