"""Knowledge object extraction from parsed chapter text.

The LLM must return a strict JSON array; an unusable response raises
ExtractionError rather than persisting objects with broken provenance, while
a single invalid element is dropped with a reason so one mislabeled object
does not cost a whole run. Bump EXTRACTION_PROMPT_VERSION whenever the prompt
wording changes so stored objects record exactly what produced them.
"""

import json
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Literal, get_args

from booksmart_core.errors import ProviderResponseError
from booksmart_core.llm import strip_fences
from booksmart_core.models import Book, Chapter, Section
from booksmart_core.passages import chapter_segments

EXTRACTION_PROMPT_VERSION = "3"

KnowledgeType = Literal[
    "Practice",
    "Principle",
    "Tradeoff",
    "Anti-pattern",
    "Smell",
    "Decision Rule",
    "Definition",
    "Glossary",
    "Checklist",
]

KNOWLEDGE_OBJECT_TYPES: frozenset[str] = frozenset(get_args(KnowledgeType))

EXTRACTION_SYSTEM_PROMPT = (
    "You extract candidate knowledge objects from technical book chapters for "
    "a knowledge repository. Respond with a JSON array only - no prose, no "
    "markdown fences. Each element must be an object with fields: "
    '"type" (one of: ' + ", ".join(sorted(KNOWLEDGE_OBJECT_TYPES)) + "), "
    '"title" (a short name), "content" (the full idea in the book\'s own terms), '
    '"summary" (one sentence), "confidence" (number from 0.0 to 1.0), '
    '"quotes" (array of one to three strings: the book\'s own words that the idea '
    "rests on, copied verbatim from the chapter text). "
    "Each quote must be one unbroken stretch of the chapter, usually a sentence "
    "or two: never join sentences that do not follow one another in the text, and "
    "never shorten a quote with an ellipsis. Where the support sits in separate places, return a "
    "separate quote for each. An idea you cannot quote support for is not one to "
    "return. "
    "Extract only ideas the chapter actually asserts; return [] for a chapter "
    "with none. Use only the listed types, exactly as written - never invent "
    "new type names, even when the book uses its own vocabulary. Classify "
    'warning signs (what some books call "red flags") as Smell.'
)

# Named because the fake provider reads a chapter back out of its prompt.
CHAPTER_TEXT_LABEL = "Chapter text:"
EXTRACTION_INSTRUCTION = "Extract the knowledge objects as JSON."

REQUIRED_FIELDS = ("type", "title", "content", "summary", "confidence", "quotes")


class ExtractionError(ProviderResponseError):
    """The LLM response could not be turned into valid knowledge objects. A
    retriable ProviderResponseError: when it escapes a stage (unparseable even
    after the stage's own retry), a fresh attempt may still succeed."""


@dataclass(frozen=True)
class ExtractedObject:
    type: str
    title: str
    content: str
    summary: str
    confidence: float
    # What the model says the book says: one or more, in the order returned, and
    # nobody has looked for them in the book yet (ADR 0006).
    quotes: tuple[str, ...]


def _quotes(item: dict[str, object], position: int) -> tuple[str, ...]:
    value = item["quotes"]
    if not isinstance(value, list) or not all(isinstance(quote, str) for quote in value):
        raise ExtractionError(f"element {position}: 'quotes' must be an array of strings")
    quotes = tuple(quote for quote in value if quote.strip())
    if not quotes:
        raise ExtractionError(f"element {position} has no text in 'quotes'")
    return quotes


def _parse_element(item: object, position: int) -> ExtractedObject:
    if not isinstance(item, dict):
        raise ExtractionError(f"element {position} is not a JSON object")
    for field in REQUIRED_FIELDS:
        if field not in item:
            raise ExtractionError(f"element {position} is missing {field!r}")
    if item["type"] not in KNOWLEDGE_OBJECT_TYPES:
        raise ExtractionError(f"element {position} has unsupported type {item['type']!r}")
    confidence = item["confidence"]
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        raise ExtractionError(f"element {position}: 'confidence' must be a number")
    return ExtractedObject(
        type=str(item["type"]),
        title=str(item["title"]),
        content=str(item["content"]),
        summary=str(item["summary"]),
        confidence=float(confidence),
        quotes=_quotes(item, position),
    )


def parse_extraction_response(text: str) -> tuple[list[ExtractedObject], list[str]]:
    """The response's valid knowledge objects, plus a drop reason per invalid
    element. An unusable response as a whole (not JSON, not an array) still
    raises ExtractionError; a single bad element only costs that element."""
    payload = strip_fences(text.strip())
    try:
        data = json.loads(payload)
    except json.JSONDecodeError as exc:
        raise ExtractionError(f"response is not valid JSON: {exc}") from exc
    if not isinstance(data, list):
        raise ExtractionError("response must be a JSON array of knowledge objects")

    objects: list[ExtractedObject] = []
    dropped: list[str] = []
    for position, item in enumerate(data):
        try:
            objects.append(_parse_element(item, position))
        except ExtractionError as exc:
            dropped.append(str(exc))
    return objects, dropped


def chapter_body(markdown: str, start_line: int | None, next_start_line: int | None) -> str:
    """The chapter's slice of the parsed markdown, heading line included.

    Line numbers are 1-based, as recorded by structure detection. A chapter
    without a recorded start falls back to the whole document.
    """
    start, end = _chapter_bounds(markdown, start_line, next_start_line)
    return markdown[start:end]


def _chapter_bounds(
    markdown: str, start_line: int | None, next_start_line: int | None
) -> tuple[int, int]:
    """Where the chapter starts and ends in the parsed markdown, without the
    line break it ends on."""
    if start_line is None:
        return 0, len(markdown)
    # A line is whatever `splitlines` says, because structure detection numbered
    # them with it. That is more than the newline: a form feed ends one too.
    lines = markdown.splitlines(keepends=True)
    last = next_start_line - 1 if next_start_line is not None else len(lines)
    body = lines[start_line - 1 : last]
    start = sum(len(line) for line in lines[: start_line - 1])
    if not body:
        return start, start
    line_break = len(body[-1]) - len(body[-1].splitlines()[0])
    return start, start + sum(len(line) for line in body) - line_break


def iter_chapter_bounds(
    chapters: Sequence[Chapter], markdown: str
) -> Iterator[tuple[Chapter, int, int]]:
    """Each chapter with where its text is: ``markdown[start:end]``, an unedited
    slice, so a place found in the chapter is that far past ``start`` in the
    document whatever its lines end with."""
    for index, chapter in enumerate(chapters):
        next_chapter = chapters[index + 1] if index + 1 < len(chapters) else None
        start, end = _chapter_bounds(
            markdown, chapter.source_line, next_chapter.source_line if next_chapter else None
        )
        yield chapter, start, end


def iter_chapter_bodies(
    chapters: Sequence[Chapter], markdown: str
) -> Iterator[tuple[Chapter, str]]:
    """Each chapter paired with its slice of the parsed markdown."""
    for chapter, start, end in iter_chapter_bounds(chapters, markdown):
        yield chapter, markdown[start:end]


def section_at(chapter: Chapter, body: str, offset: int) -> Section | None:
    """The section the character at ``offset`` in the chapter's text falls in, or
    None between the chapter's heading and its first section."""
    start = chapter.source_line - 1 if chapter.source_line is not None else 0
    after = start + len(body[: offset + 1].splitlines())
    # Cut just past the character's own line, so the last segment is the one it is in.
    *_, (section, _, _) = chapter_segments(chapter, start, after)
    return section


def describe_source(chapter: Chapter, section: Section | None) -> str:
    """Where in the book something came from, for a person to read: the chapter,
    and the section within it when there is one."""
    source_location = f"chapter {chapter.position + 1}: {chapter.title}"
    if section is not None:
        source_location += f" > {section.title}"
    return source_location


def build_chapter_prompt(book: Book, chapter: Chapter, body: str, instruction: str) -> str:
    """Shared prompt scaffold for per-chapter stages: book/chapter header, the
    numbered section list (indexes matter - the summary stage's section
    alignment refers to them), the chapter text, and the stage's closing
    instruction."""
    lines = [
        f"Book: {book.title} by {book.author}",
        f"Chapter {chapter.position + 1}: {chapter.title}",
        "",
        "Numbered sections in this chapter:",
    ]
    if chapter.sections:
        lines.extend(f"{index}. {section.title}" for index, section in enumerate(chapter.sections))
    else:
        lines.append("(none detected)")
    lines.extend(["", CHAPTER_TEXT_LABEL, body, "", instruction])
    return "\n".join(lines)


def build_extraction_prompt(book: Book, chapter: Chapter, body: str) -> str:
    return build_chapter_prompt(book, chapter, body, EXTRACTION_INSTRUCTION)
