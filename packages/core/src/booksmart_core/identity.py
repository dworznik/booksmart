"""Which new knowledge object is which old one, when a book is extracted again.

The rule is ADR 0007's: two objects of one chapter are the same while their
Evidence shares at least one character. Nothing else about an object is asked
for here, because nothing else counts.
"""

import uuid
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime

# Where an Evidence span starts and ends in the whole parsed markdown. Not a
# LocatedSpan, whose offsets are into one chapter.
Stretch = tuple[int, int]


@dataclass(frozen=True)
class StoredObject:
    """An object the book already has, and the Evidence it rests on."""

    id: uuid.UUID
    created_at: datetime
    evidence: tuple[Stretch, ...]


def match_objects(
    old: Sequence[StoredObject], new: Sequence[Sequence[Stretch]]
) -> list[StoredObject | None]:
    """For the Evidence of each new object, the old object it is, or None.

    Both sides are of one chapter. One to one, greatest overlap first. A tie
    goes to the old object earlier in the book, then the one created first, then
    the lower id; and after that to the new object earlier in the book, then the
    one returned first. The order is total, so the same inputs always give the
    same match.
    """
    old_stretches = [_stretches(candidate.evidence) for candidate in old]
    new_stretches = [_stretches(evidence) for evidence in new]
    pairs = [
        (-overlap, before, old[i].created_at, old[i].id, after, n, i)
        for i, before in enumerate(old_stretches)
        for n, after in enumerate(new_stretches)
        if (overlap := _overlap(before, after))
    ]
    matches: list[StoredObject | None] = [None] * len(new)
    taken: set[int] = set()
    for *_, n, i in sorted(pairs):
        if matches[n] is None and i not in taken:
            matches[n] = old[i]
            taken.add(i)
    return matches


def _stretches(evidence: Iterable[Stretch]) -> list[Stretch]:
    """The characters an object rests on, in book order, each counted once: its
    spans may overlap one another."""
    merged: list[Stretch] = []
    for start, end in sorted(evidence):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _overlap(a: list[Stretch], b: list[Stretch]) -> int:
    """How many characters two objects share."""
    return sum(
        max(0, min(a_end, b_end) - max(a_start, b_start))
        for a_start, a_end in a
        for b_start, b_end in b
    )
