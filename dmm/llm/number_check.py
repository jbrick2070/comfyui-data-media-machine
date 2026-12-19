"""Does a rewritten narration keep every number exactly? Standard library only.

The rule the LLM rewrite must pass before its text may be spoken:

* every number in the facts appears in the rewrite UNCHANGED, as a whole
  number token ("58%" must stay "58%", "4.5" must not become "4,5" or "four
  and a half", "-3" must not lose its sign, "7:12 PM" keeps "7:12");
* the rewrite introduces NO number that is not in the facts.

The only normalisation is typographic: the unicode minus (U+2212) reads as a
hyphen-minus, and thin / narrow / hair spaces read as an ordinary space.
Nothing else is forgiven -- no rounding, no unit conversion, no spelled-out
numbers -- because a narrated number is a claim about live data.
"""
from __future__ import annotations

import re
from typing import Iterable

#: Typographic stand-ins that are the same character for this check.
_MINUS_LIKE = {"\u2212": "-", "\ufe63": "-", "\uff0d": "-"}
_SPACE_LIKE = {"\u2009": " ", "\u202f": " ", "\u200a": " ", "\u2007": " "}
_TRANSLATE = str.maketrans({**_MINUS_LIKE, **_SPACE_LIKE})

#: A number token: optional sign, digits, grouped or fractional parts joined by
#: "." "," or ":" (each followed by a digit), and an optional percent sign.
_NUMBER = re.compile(r"-?\d+(?:[.,:]\d+)*%?")


def normalise(text: str) -> str:
    """Unicode minus to "-", thin spaces to " ". Nothing else changes."""
    return str(text or "").translate(_TRANSLATE)


def extract_numbers(text: str) -> list:
    """Every number token in ``text``, in order, after :func:`normalise`.

    A leading "-" counts as a sign only when it does not follow a letter or
    digit: "-3" and "(-3" keep it, "COVID-19" and "5-3" do not.
    """
    s = normalise(text)
    out = []
    for m in _NUMBER.finditer(s):
        tok = m.group(0)
        start = m.start()
        if start > 0 and (s[start - 1].isalnum() or s[start - 1] in "._"):
            # Glued to a word or another number: a hyphen here is not a sign,
            # and digits inside a word ("PM2.5") still count as the number.
            if tok.startswith("-"):
                tok = tok[1:]
            elif s[start - 1].isdigit() or s[start - 1] in "._":
                continue
        out.append(tok)
    return out


def number_tokens(numbers: Iterable[str]) -> set:
    """The set of tokens a list of number strings stands for ("7:12 PM" is
    the token "7:12")."""
    tokens: set = set()
    for n in numbers or ():
        found = extract_numbers(n)
        if found:
            tokens.update(found)
        elif str(n).strip():
            tokens.add(normalise(str(n)).strip())
    return tokens


def number_problems(text: str, numbers: Iterable[str]) -> list:
    """Human-readable reasons ``text`` fails the rule; empty when it passes."""
    required = number_tokens(numbers)
    present = extract_numbers(text)
    present_set = set(present)
    problems = []
    missing = sorted(required - present_set)
    if missing:
        problems.append("missing or changed numbers: " + ", ".join(missing))
    added = sorted({t for t in present if t not in required})
    if added:
        problems.append("numbers not in the facts: " + ", ".join(added))
    return problems


def numbers_preserved(text: str, numbers: Iterable[str]) -> bool:
    """True when every number in ``numbers`` appears unchanged in ``text`` and
    ``text`` carries no other number."""
    return not number_problems(text, numbers)


__all__ = ["normalise", "extract_numbers", "number_tokens", "number_problems", "numbers_preserved"]
