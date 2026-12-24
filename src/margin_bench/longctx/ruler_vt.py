"""RULER `vt` (variable tracking), fully synthetic and seeded: chains of assignments hidden among filler lines.

A chain is `VAR A = 48213`, `VAR B = VAR A`, ... (RULER's default: 4 hops, so 5 variables, all assigned the chain's value). The question gives the value and asks for every variable that holds it.
RULER hides the chains among a repeated sentence ("The grass is green ...") or Paul Graham essays; here the filler is made of seeded synthetic sentences, so no external text is used.
A bundle holds 10 chains, one per question, each with its own value; the chain's FIRST line sits at the depth slot of the Latin square (as in the other converters) and its hops follow it, in order, at later random lines inside the SAME slot band: all five lines of a chain lie in one tenth of the feed, so a depth curve is not a recency curve.
"""

from __future__ import annotations

import random
import re
import string

from .convert_litm import BUNDLE, slot_order
from .ruler_common import VT_QUESTION, ConvertError, QSpec

HOPS = 4  # RULER's default `--num_hops`
LINES_PER_TURN = 10
NAME_LENGTH = 5
ADJ = ["quiet", "bright", "old", "narrow", "green", "heavy", "pale", "warm", "distant", "small", "broad", "sharp", "dusty", "calm", "tall", "hidden", "plain", "bitter", "gentle", "rough"]
NOUN = ["river", "lantern", "market", "bridge", "garden", "engine", "harbor", "orchard", "village", "window", "tower", "meadow", "kettle", "ladder", "compass", "mill", "road", "barn", "cloud", "fence"]
VERB = ["crosses", "follows", "circles", "borders", "shelters", "reaches", "overlooks", "joins", "avoids", "faces", "leaves", "meets"]
PLACE = ["the hill", "the shore", "the square", "the valley", "the gate", "the forest", "the station", "the field", "the pier", "the ridge"]
_VALUE = re.compile(r"^VAR ([A-Z]+) = (\d+)$")
_COPY = re.compile(r"^VAR ([A-Z]+) = VAR ([A-Z]+)$")


def filler_line(rng: random.Random) -> str:
    a, b = rng.sample(ADJ, 2)
    n1, n2 = rng.sample(NOUN, 2)
    return f"The {a} {n1} {rng.choice(VERB)} the {b} {n2} near {rng.choice(PLACE)}."


def solve(lines: list[str], value: str) -> set[str]:
    """Brute force: every variable that holds `value`, directly or through copies, whatever the order of the lines."""
    holds: set[str] = set()
    copies: list[tuple[str, str]] = []
    for line in lines:
        direct, copy = _VALUE.match(line), _COPY.match(line)
        if direct and direct.group(2) == value:
            holds.add(direct.group(1))
        if copy:
            copies.append((copy.group(1), copy.group(2)))
    changed = True
    while changed:
        changed = False
        for target, source in copies:
            if source in holds and target not in holds:
                holds.add(target)
                changed = True
    return holds


def chains_for(rng: random.Random, count: int) -> list[tuple[str, list[str], list[str]]]:
    """(value, variable names, assignment lines) per chain; names and values are unique across the bundle."""
    names: list[str] = []
    seen: set[str] = set()
    while len(names) < count * (HOPS + 1):
        name = "".join(rng.choices(string.ascii_uppercase, k=NAME_LENGTH))
        if name not in seen:
            seen.add(name)
            names.append(name)
    values = rng.sample(range(10000, 100000), count)
    out: list[tuple[str, list[str], list[str]]] = []
    for k in range(count):
        mine = names[k * (HOPS + 1) : (k + 1) * (HOPS + 1)]
        lines = [f"VAR {mine[0]} = {values[k]}"] + [f"VAR {mine[j + 1]} = VAR {mine[j]}" for j in range(HOPS)]
        out.append((str(values[k]), mine, lines))
    return out


def build(number: int, seed: int, target_chars: int) -> tuple[list[str], list[QSpec]]:
    """One bundle: the units (turn texts) and the 10 questions. `target_chars` is the size of the whole feed."""
    rng = random.Random(f"{seed}:vt:{number}")
    chains = chains_for(rng, BUNDLE)
    chain_chars = sum(len(line) + 1 for _, _, lines in chains for line in lines)
    filler: list[str] = []
    chars = chain_chars
    while chars < target_chars:
        line = filler_line(rng)
        filler.append(line)
        chars += len(line) + 1
    total = len(filler) + BUNDLE * (HOPS + 1)
    if total < BUNDLE * (2 * HOPS + 1):
        raise ConvertError("the token target leaves too little filler for ten depth slots")
    slots = slot_order(number)
    place: dict[int, str] = {}
    for k, slot in enumerate(slots):  # ALL the lines of a chain sit inside its depth slot's band, in order
        low, high = slot * total // BUNDLE, (slot + 1) * total // BUNDLE - 1
        free = [p for p in range(low, high + 1) if p not in place]
        for p, line in zip(sorted(rng.sample(free, HOPS + 1)), chains[k][2]):
            place[p] = line
    rest = iter(filler)
    lines_all = [place[p] if p in place else next(rest) for p in range(total)]
    units = ["\n".join(lines_all[i : i + LINES_PER_TURN]) for i in range(0, total, LINES_PER_TURN)]
    specs: list[QSpec] = []
    for k, (value, names, lines) in enumerate(chains):
        if solve(lines_all, value) != set(names):
            raise ConvertError(f"chain {k} of bundle {number + 1}: the generator's answer differs from the brute-force solver")
        positions = sorted(p for p, line in place.items() if line in lines)
        flagged = frozenset(p // LINES_PER_TURN for p in positions)
        span = max(total - 1, 1)
        extra: dict[str, object] = {"value": value, "depth_slot": slots[k], "gold_position": positions[0], "lines_in_bundle": total, "depth": round(sum(positions) / len(positions) / span, 3),
                                    "min_depth": round(positions[0] / span, 3), "max_depth": round(positions[-1] / span, 3), "chain_positions": positions}
        decoys = tuple(n for other, (_, others, _) in enumerate(chains) if other != k for n in others)
        specs.append(QSpec(VT_QUESTION.format(query=value), "vt", tuple(names), flagged, decoys, extra))
    return units, specs

