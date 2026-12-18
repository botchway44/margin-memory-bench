"""Text to comparable tokens: lower case, no accents, no punctuation or articles, number words as digits ("twenty-one" -> "21"), dates as one token.

Date tokens: "d:2023-03-05" (full), "d:--03-05" (no year), "d:2023-03" (month and year). Recognised: 2023-03-05, 2023/3/5, "March 5th, 2023", "5 March 2023",
"5th of March", "March 2023". Not recognised on purpose: 03/05/2023 (month first or day first is a guess).
"""

from __future__ import annotations

import re
import unicodedata

UNITS = {w: i for i, w in enumerate(["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"])}
TEENS = {w: 10 + i for i, w in enumerate(["ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"])}
TENS = {w: 20 + 10 * i for i, w in enumerate(["twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"])}
MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"]
MONTH_ALT = "|".join(sorted([*MONTHS, *[m[:3] for m in MONTHS], "sept"], key=len, reverse=True))
ARTICLES = frozenset({"a", "an", "the"})
_MONTH_NUMBER = {name: i + 1 for i, full in enumerate(MONTHS) for name in (full, full[:3])} | {"sept": 9}
_ORD = r"(?:st|nd|rd|th)?"
_MDY = re.compile(rf"\b({MONTH_ALT})\.? (\d{{1,2}}){_ORD}\b(?:,? (\d{{4}})\b)?")
_DMY = re.compile(rf"\b(\d{{1,2}}){_ORD} (?:of )?({MONTH_ALT})\b\.?(?:,? (\d{{4}})\b)?")
_MY = re.compile(rf"\b({MONTH_ALT})\.? (\d{{4}})\b")
_ISO = re.compile(r"\b(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})\b")
_TOKEN = re.compile(r"d:[\d-]+|\d+(?:\.\d+)?|[a-z]+")


def _valid(month: int, day: int) -> bool:
    return 1 <= month <= 12 and 1 <= day <= 31


def _date_token(year: str | None, month: int, day: int | None) -> str:
    if day is None:
        return f" d:{year}-{month:02d} "
    return f" d:{year or '-'}-{month:02d}-{day:02d} "


def _mdy(m: re.Match[str]) -> str:
    day = int(m.group(2))
    return _date_token(m.group(3), _MONTH_NUMBER[m.group(1)], day) if _valid(_MONTH_NUMBER[m.group(1)], day) else m.group(0)


def _dmy(m: re.Match[str]) -> str:
    day = int(m.group(1))
    return _date_token(m.group(3), _MONTH_NUMBER[m.group(2)], day) if _valid(_MONTH_NUMBER[m.group(2)], day) else m.group(0)


def _iso(m: re.Match[str]) -> str:
    month, day = int(m.group(2)), int(m.group(3))
    return _date_token(m.group(1), month, day) if _valid(month, day) else m.group(0)


def canonical_dates(text: str) -> str:
    text = _ISO.sub(_iso, text)
    text = _MDY.sub(_mdy, text)
    text = _DMY.sub(_dmy, text)
    return _MY.sub(lambda m: _date_token(m.group(2), _MONTH_NUMBER[m.group(1)], None), text)


def _kind(word: str) -> str:
    if word in UNITS:
        return "u"
    if word in TEENS:
        return "e"
    if word in TENS:
        return "t"
    return {"hundred": "h", "thousand": "k"}.get(word, "")


_FOLLOWS = {"u": "hk", "e": "hk", "t": "u", "h": "uetk", "k": "uethk"}  # kinds that may follow a kind: "twenty one", "one hundred", "two thousand twenty three"


def _may_follow(previous: str, kind: str) -> bool:
    return kind in _FOLLOWS[previous]


def _value(word: str) -> int:
    return UNITS.get(word, TEENS.get(word, TENS.get(word, 0)))


def number_words(tokens: list[str]) -> list[str]:
    """Runs of number words become one digit token: "twenty one" -> "21", "two hundred and fifty" is read as 200 and 50 (the "and" breaks the run)."""
    out: list[str] = []
    i = 0
    while i < len(tokens):
        kind = _kind(tokens[i])
        if not kind:
            out.append(tokens[i])
            i += 1
            continue
        total = current = 0
        previous = ""
        while i < len(tokens):
            kind = _kind(tokens[i])
            if not kind or (previous and not _may_follow(previous, kind)):
                break
            word = tokens[i]
            if kind == "h":
                current = max(current, 1) * 100
            elif kind == "k":
                total, current = total + max(current, 1) * 1000, 0
            else:
                current += _value(word)
            previous = kind
            i += 1
        out.append(str(total + current))
    return out


def normalise(text: str) -> list[str]:
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c)).lower()
    text = text.replace("'", "").replace("’", "")
    text = canonical_dates(text)
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
    tokens = [t for t in _TOKEN.findall(text) if t not in ARTICLES]
    return number_words(tokens)


def token_match(gold: str, seen: str) -> bool:
    """Equal tokens; a date token also matches a more exact one ("d:--03-05" is inside "d:2023-03-05", "d:2023-03" inside "d:2023-03-05")."""
    if gold == seen:
        return True
    if not (gold.startswith("d:") and seen.startswith("d:")):
        return False
    if gold.startswith("d:--"):
        return seen.endswith(gold[4:]) and len(seen) > len(gold)
    return len(gold) == 9 and seen.startswith(gold + "-")


def contains(response: list[str], gold: list[str]) -> bool:
    """Is `gold` a run of neighbouring tokens inside `response`?"""
    if not gold:
        return False
    return any(all(token_match(g, response[start + k]) for k, g in enumerate(gold)) for start in range(len(response) - len(gold) + 1))
