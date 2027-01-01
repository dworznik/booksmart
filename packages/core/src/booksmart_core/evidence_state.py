"""Whether a knowledge object has Evidence, and if not, why.

Only one of the three reasons says anything about the model (ADR 0006), so a
reader has to be told which it is. Nothing records the reason as such: it is
read off what the extraction Stage stored with the object.
"""

from enum import Enum

from booksmart_core.models import KnowledgeObject

# Closed: the next version asked for quotes, and so does every one since.
_PROMPT_VERSIONS_BEFORE_EVIDENCE = frozenset({"1", "2"})


class EvidenceState(Enum):
    """LOCATED has Evidence; each of the others is a reason for having none."""

    LOCATED = "located"
    UNLOCATED = "unlocated"
    PREDATES_EVIDENCE = "predates evidence"
    PARSED_AGAIN = "parsed again"


def evidence_state(obj: KnowledgeObject) -> EvidenceState:
    """The state ``obj`` is in. Reads ``obj.evidence``, so the object must be
    attached to a session or have that loaded.

    An object that predates Evidence does so whether or not its book was parsed
    again since: it had none to lose.

    The last case is what remains, and not a test of the chapter link. The parse
    Stage deletes the spans and only the structure Stage after it clears the
    link, so a run that stopped between the two leaves the link set."""
    if obj.evidence:
        return EvidenceState.LOCATED
    if obj.unlocated:
        return EvidenceState.UNLOCATED
    if obj.extraction_prompt_version in _PROMPT_VERSIONS_BEFORE_EVIDENCE:
        return EvidenceState.PREDATES_EVIDENCE
    return EvidenceState.PARSED_AGAIN
