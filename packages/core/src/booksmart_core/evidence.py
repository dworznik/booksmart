"""Locating Evidence: where in a chapter's text a quote is, or why it is not.

A model returns the book's own words with each knowledge object, and never says
where they are. This module finds them, by the rule of ADR 0006: containment, on
a fixed ladder of foldings, in exactly one place. There is no fuzzy tier and a
quote is never repaired, because a quote edited to reverse its meaning still
scores near the top of any similarity scale.

Bump LOCATING_VERSION whenever the ladder or the search changes: two shares of
located objects mean the same thing only under the same rule.
"""

import re
import unicodedata
from collections.abc import Iterator
from dataclasses import dataclass
from enum import Enum, IntEnum

LOCATING_VERSION = "1"

# What compatibility normalisation leaves alone: a curly quote and a dash are
# characters of their own to Unicode, not variants of the ones a keyboard types.
# The ellipsis character is absent because normalising already gives three dots.
# Escapes, because half of these cannot be told apart in a diff.
_TYPOGRAPHY = str.maketrans(
    {
        **dict.fromkeys("\u2018\u2019\u201a\u201b", "'"),
        **dict.fromkeys("\u201c\u201d\u201e\u201f", '"'),
        # hyphen, figure dash, en dash, em dash, horizontal bar, minus
        **dict.fromkeys("\u2010\u2012\u2013\u2014\u2015\u2212", "-"),
    }
)

# Emphasis, code and escape characters go wherever they stand. A `#` is a marker
# only where it opens a heading; anywhere else it is a word's own character, and
# dropping it would find "C" in a sentence about "C#".
_MARKER = re.compile(r"[\\*_`]|^ {0,3}#{1,6}(?=\s)", re.MULTILINE)


@dataclass(frozen=True)
class LocatedSpan:
    """Where a quote was found: offsets into the text as it was given, in code
    points and end-exclusive, as a Passage's are."""

    start_char: int
    end_char: int


class Refusal(Enum):
    """Why a quote was not located."""

    NOT_FOUND = "not found"
    AMBIGUOUS = "ambiguous"


class _Tier(IntEnum):
    """The ladder, in the order it is tried. Each tier folds all that the one
    before it did, and something more."""

    EXACT = 0
    WHITESPACE = 1
    TYPOGRAPHY = 2
    MARKERS = 3
    CASE = 4


@dataclass(frozen=True)
class _Folded:
    """A folded text that remembers where it came from: the character at ``i``
    was folded from ``original[starts[i]:ends[i]]``."""

    text: str
    starts: list[int]
    ends: list[int]

    def span_at(self, index: int, length: int) -> LocatedSpan | None:
        """The original stretch behind ``length`` folded characters, or None
        where they begin or end inside something folded from one character."""
        end = index + length
        if index > 0 and self.starts[index - 1] == self.starts[index]:
            return None
        if end < len(self.starts) and self.starts[end] == self.starts[end - 1]:
            return None
        return LocatedSpan(self.starts[index], self.ends[end - 1])


def locate_quote(text: str, quote: str) -> LocatedSpan | Refusal:
    """Find ``quote`` in ``text``, at the first tier where it occurs at all.

    Occurring twice at that tier is a refusal and not a reason to try the next:
    a later tier folds more away, so it can only find more places.
    """
    if not quote.strip():
        return Refusal.NOT_FOUND
    for tier in _Tier:
        places = _places(_fold(text, tier), _fold(quote, tier).text, tier)
        if len(places) > 1:
            return Refusal.AMBIGUOUS
        if places:
            return places[0]
    return Refusal.NOT_FOUND


def _places(folded: _Folded, needle: str, tier: _Tier) -> list[LocatedSpan]:
    """Every place ``needle`` occurs, overlapping ones included."""
    if tier is not _Tier.EXACT:
        needle = needle.strip(" ")
    if not needle:
        return []
    places = []
    index = folded.text.find(needle)
    while index != -1:
        span = folded.span_at(index, len(needle))
        if span is not None:
            places.append(span)
        index = folded.text.find(needle, index + 1)
    return places


def _fold(text: str, tier: _Tier) -> _Folded:
    if tier is _Tier.EXACT:
        return _Folded(text, list(range(len(text))), list(range(1, len(text) + 1)))
    dropped: set[int] = set()
    if tier >= _Tier.MARKERS:
        dropped.update(*(range(*marker.span()) for marker in _MARKER.finditer(text)))
    chars: list[str] = []
    starts: list[int] = []
    ends: list[int] = []
    for start, end in _units(text):
        if start in dropped:
            continue
        unit = text[start:end]
        if tier >= _Tier.TYPOGRAPHY:
            # Decomposed rather than composed (NFKD, not NFKC). The two call the
            # same texts equal, and only this one can be taken a unit at a time.
            unit = unicodedata.normalize("NFKD", unit).translate(_TYPOGRAPHY)
        if tier >= _Tier.CASE:
            unit = unit.casefold()
        for char in unit:
            if char.isspace():
                if chars and chars[-1] == " ":
                    continue
                char = " "
            chars.append(char)
            starts.append(start)
            ends.append(end)
    return _Folded("".join(chars), starts, ends)


def _units(text: str) -> Iterator[tuple[int, int]]:
    """Cut ``text`` into characters, each with the combining marks that follow
    it: the accent belongs to its letter, however the two are encoded."""
    start = 0
    for index in range(1, len(text) + 1):
        if index == len(text) or not unicodedata.combining(text[index]):
            yield start, index
            start = index
