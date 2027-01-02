"""The ingestion pipeline as public, synchronous Stage functions (ADR 0002).

Each ``run_<stage>(session, book_id, <providers>) -> StageReport`` is a unit of
durability: it takes serializable inputs (ids, never ORM objects or document
text), resolves its own data from the database and the book's parsed artifact,
replaces its output wholesale, and commits its own transaction. Parse and
structure leave output that would come out the same as it is, structure only
for a book that has Evidence, which points into it (ADR 0008). Stages are Run-blind — they never read or write a Run
row; a Runner owns that (booksmart_core.runner) and every consumer brings its own.

Stages do not wrap their failures. A missing book or parsed artifact raises
StagePreconditionError (non-retriable); a bad model response surfaces as a
ProviderResponseError (retriable, via LLMError / ExtractionError /
SummaryError); vendor SDK exceptions pass straight through. The Runner maps
those to its own retry semantics.

A Stage that raises returns no report. A completion that ran out of output
budget was billed all the same, so the OutputBudgetError a Stage lets through
carries the Stage's report up to and including that call, marked failed; a
Runner reads it with ``failed_stage_report``.
"""

import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from typing import Literal, TypeVar

from sqlalchemy import delete, exists, func, select
from sqlalchemy.orm import Session

from booksmart_core.errors import OutputBudgetError, StagePreconditionError
from booksmart_core.evidence import LocatedSpan, Refusal, locate_quote
from booksmart_core.extraction import (
    EXTRACTION_PROMPT_VERSION,
    EXTRACTION_SYSTEM_PROMPT,
    ExtractionError,
    build_extraction_prompt,
    describe_source,
    iter_chapter_bodies,
    iter_chapter_bounds,
    parse_extraction_response,
    section_at,
)
from booksmart_core.identity import StoredObject, Stretch, match_objects
from booksmart_core.llm import (
    EmbeddingProvider,
    EmbeddingResponse,
    LLMProvider,
    LLMResponse,
    embedding_batches,
)
from booksmart_core.models import (
    Book,
    BookProfile,
    Chapter,
    EvidenceSpan,
    KnowledgeObject,
    Passage,
    Section,
)
from booksmart_core.parsing import ExtractorRouter
from booksmart_core.passages import cut_passages
from booksmart_core.profile import PROFILE_PROMPT_VERSION, PROFILE_SYSTEM_PROMPT, build_profile_prompt
from booksmart_core.storage import BookStorage
from booksmart_core.structure import DetectedChapter, detect_structure
from booksmart_core.summaries import (
    SUMMARY_PROMPT_VERSION,
    SUMMARY_SYSTEM_PROMPT,
    SummaryError,
    build_summary_prompt,
    parse_summary_response,
)
from booksmart_core.sparse import SparseEmbeddingProvider
from booksmart_core.vectors import RecordType, VectorRecord, VectorStore

Stage = Literal["parse", "structure", "profile", "extraction", "summaries", "embeddings"]

# Stages that call an LLM provider (used by the Runner to decide what to build
# and which version stamps to record).
LLM_STAGES: frozenset[Stage] = frozenset({"profile", "extraction", "summaries"})

# How many Evidence spans one knowledge object keeps (ADR 0006).
MAX_EVIDENCE_SPANS = 3


@dataclass(frozen=True)
class StageReport:
    """What one Stage did, for the Runner to aggregate into a Run.

    Frozen and self-contained: it replaces the mutable ``log`` callback and
    ``TokenUsage`` the poll-worker threaded through every stage. Token counts
    are honest lower bounds — a provider that reports no usage contributes
    zero and logs '?'.

    Embedding tokens are counted apart from ``input_tokens`` rather than added
    to it: they are billed at a different rate, so a consumer costing a run
    needs the two totals separately.

    The clock is the Stage's own, taken either side of its work rather than by
    the Runner around the call. A Runner that is not this one — a durable
    step-based executor, say — may wait, retry or resume between dispatching a
    Stage and seeing its report, and the interval it could measure would include
    all of that. What a Stage took is a question about the Stage.

    ``failed`` marks the report of a Stage that raised. No Stage returns one:
    it reaches a Runner only on the error, through ``failed_stage_report``. It
    says what the Stage spent and logged before it failed, and counts nothing,
    because a failed Stage's output is not kept."""

    stage: Stage
    log_lines: tuple[str, ...] = ()
    input_tokens: int = 0
    output_tokens: int = 0
    embedding_tokens: int = 0
    counts: Mapping[str, int] = field(default_factory=dict)
    started_at: datetime | None = None
    finished_at: datetime | None = None
    failed: bool = False


def failed_stage_report(error: BaseException) -> StageReport | None:
    """What the Stage that raised ``error`` did before it failed, or None when
    the error carries no report.

    Only an ``OutputBudgetError`` raised inside a Stage carries one today. A
    Runner that asks here rather than of the error's type needs no change when
    another failure starts to."""
    return error.stage_report if isinstance(error, OutputBudgetError) else None


def _show_count(count: int | None) -> str:
    return str(count) if count is not None else "?"


class _ReportBuilder:
    """Mutable accumulator a stage fills, then freezes into a StageReport."""

    def __init__(self, stage: Stage) -> None:
        self.stage = stage
        self._log_lines: list[str] = []
        self.input_tokens = 0
        self.output_tokens = 0
        self.embedding_tokens = 0
        self.counts: dict[str, int] = {}
        # Every Stage builds one of these as its first act and freezes it as its
        # last, so construction and `finish` bracket the Stage's own work.
        self.started_at = datetime.now(UTC)

    def log(self, line: str) -> None:
        self._log_lines.append(f"{datetime.now(UTC).isoformat()} {line}")

    def add_usage(self, response: LLMResponse | OutputBudgetError) -> str:
        """Accumulate one call's usage; returns the log fragment describing it.
        A call that ran out of output budget was billed like any other."""
        self.input_tokens += response.input_tokens or 0
        self.output_tokens += response.output_tokens or 0
        return (
            f"tokens in={_show_count(response.input_tokens)} "
            f"out={_show_count(response.output_tokens)}"
        )

    def add_embedding_usage(self, response: EmbeddingResponse) -> str:
        """Accumulate one embedding batch's usage; returns its log fragment."""
        self.embedding_tokens += response.input_tokens or 0
        return f"tokens in={_show_count(response.input_tokens)}"

    def finish(self) -> StageReport:
        return StageReport(
            stage=self.stage,
            log_lines=tuple(self._log_lines),
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens,
            embedding_tokens=self.embedding_tokens,
            counts=dict(self.counts),
            started_at=self.started_at,
            finished_at=datetime.now(UTC),
        )

    def fail(self) -> StageReport:
        """The report of a Stage that is about to raise: its spend, its log and
        its clock. No counts, because what they count is about to be rolled
        back."""
        return replace(self.finish(), counts={}, failed=True)


def _load_book(session: Session, book_id: uuid.UUID) -> Book:
    book = session.get(Book, book_id)
    if book is None:
        raise StagePreconditionError(f"book {book_id} does not exist")
    return book


def _read_parsed_markdown(book: Book, storage: BookStorage) -> str:
    """The book's current parsed markdown, resolved from Book.parsed_path.

    The stored pointer is relative to the storage root; ``storage`` resolves it
    to an absolute path at read time. A stage that consumes markdown but was run
    before the book was ever parsed (or whose artifact has vanished from
    storage) cannot proceed — that is a precondition failure, not a transient
    one."""
    if book.parsed_path is None:
        raise StagePreconditionError(
            "no parsed markdown for this book; run a full ingest first"
        )
    artifact = storage.resolve(book.parsed_path)
    if not artifact.exists():
        raise StagePreconditionError(
            f"parsed markdown artifact missing from storage: {artifact}"
        )
    return artifact.read_text(encoding="utf-8")


def _book_chapters(session: Session, book: Book) -> list[Chapter]:
    return list(
        session.scalars(
            select(Chapter).where(Chapter.book_id == book.id).order_by(Chapter.position)
        )
    )


def _for_stage(llm: LLMProvider, stage: Stage) -> LLMProvider:
    """``llm`` as this Stage should call it.

    A Provider whose requests depend on the Stage says so by having a
    ``for_stage``, and the Stage names itself there because only a Stage knows
    which one is calling. It is looked for, never declared on the Protocol: a
    Provider with ``complete`` alone is a whole Provider and is called as it is.
    """
    for_stage: Callable[[Stage], LLMProvider] | None = getattr(llm, "for_stage", None)
    return llm if for_stage is None else for_stage(stage)


ParsedT = TypeVar("ParsedT")


def _complete(
    llm: LLMProvider, prompt: str, system: str, label: str, builder: _ReportBuilder
) -> LLMResponse:
    """One LLM call, logged and counted whether or not it gave an answer.

    A completion that ran out of output budget is never sent again, here or by
    the caller: the error goes on up, carrying the Stage's report so far."""
    try:
        response = llm.complete(prompt, system=system)
    except OutputBudgetError as exc:
        builder.log(f"{label} ran out of output budget; {builder.add_usage(exc)}")
        exc.stage_report = builder.fail()
        raise
    builder.log(f"{label} {builder.add_usage(response)}")
    return response


def _complete_and_parse(
    llm: LLMProvider,
    prompt: str,
    system: str,
    parse: Callable[[str], ParsedT],
    label: str,
    builder: _ReportBuilder,
) -> tuple[ParsedT, LLMResponse]:
    """One LLM call plus its parse, retried once on an unparseable response — a
    model's occasional bad sample shouldn't roll back a whole multi-chapter
    run. Both attempts are logged and counted; the second failure propagates as
    a ProviderResponseError. A completion that ran out of output budget is not
    a bad sample and is not retried."""
    for attempt in (1, 2):
        response = _complete(llm, prompt, system, label, builder)
        try:
            return parse(response.text), response
        except (ExtractionError, SummaryError) as exc:
            if attempt == 2:
                raise
            builder.log(f"{label} response unparseable ({exc}); retrying once")
    raise RuntimeError("unreachable")


def run_parse(
    session: Session, book_id: uuid.UUID, *, router: ExtractorRouter, storage: BookStorage
) -> StageReport:
    """Parse the stored original into markdown through the format router and
    point Book.parsed_path / parser_used at the result.

    ``parser_used`` records the *route* the document took, not a library name —
    the column keeps its schema and its old name, and `EXTRACTION_VERSION` is
    what says which vocabulary a row is written in.

    The book's Evidence spans are offsets into the file this replaces, so they
    are deleted, and that is committed, before the file is touched. The chapter
    cascade would only reach them once the structure Stage has run, and a run
    can stop before it. The knowledge objects stay.

    When the file already holds exactly the text this parse produced, there is
    nothing to replace: the file and the spans are both left alone (ADR 0008)."""
    builder = _ReportBuilder("parse")
    book = _load_book(session, book_id)
    result = router.extract(storage.resolve(book.storage_path), book.file_format, builder.log)
    if book.parsed_path is not None and storage.holds_parsed(book.parsed_path, result.markdown):
        builder.log("parse: the text is unchanged; keeping the parsed file and its Evidence")
    else:
        session.execute(
            delete(EvidenceSpan).where(
                EvidenceSpan.knowledge_object_id.in_(
                    select(KnowledgeObject.id).where(KnowledgeObject.book_id == book.id)
                )
            )
        )
        session.commit()
        book.parsed_path = str(storage.save_parsed(book.id, result.markdown))
    book.parser_used = result.route
    builder.counts["characters"] = len(result.markdown)
    session.commit()
    return builder.finish()


def _has_evidence(session: Session, book: Book) -> bool:
    return bool(
        session.scalar(
            select(
                exists()
                .where(EvidenceSpan.knowledge_object_id == KnowledgeObject.id)
                .where(KnowledgeObject.book_id == book.id)
            )
        )
    )


def _is_stored_tree(stored: Sequence[Chapter], detected: Sequence[DetectedChapter]) -> bool:
    """Whether the stored rows say what detection would write in their place."""
    return [
        (row.position, row.title, row.kind, row.source_line)
        + tuple((section.position, section.title, section.source_line) for section in row.sections)
        for row in stored
    ] == [
        (position, chapter.title, chapter.kind, chapter.line)
        + tuple((at, section.title, section.line) for at, section in enumerate(chapter.sections))
        for position, chapter in enumerate(detected)
    ]


def run_structure(session: Session, book_id: uuid.UUID, *, storage: BookStorage) -> StageReport:
    """Replace the book's chapter/section tree from its parsed markdown.

    A tree that would come out the same is kept when the book has Evidence,
    which goes with the chapter row it points into (ADR 0008). Evidence is also
    what says the text has not changed since the book was extracted, because
    the parse Stage deletes it otherwise. Without it the rows are replaced even if they look the same: the
    summaries and passages that hang off them may be of an older text."""
    builder = _ReportBuilder("structure")
    book = _load_book(session, book_id)
    markdown = _read_parsed_markdown(book, storage)
    builder.log("structure: detecting chapters and sections")
    detected = detect_structure(markdown)
    if _has_evidence(session, book) and _is_stored_tree(_book_chapters(session, book), detected):
        builder.log("structure: the chapters and sections are unchanged; keeping them")
    else:
        session.execute(delete(Chapter).where(Chapter.book_id == book.id))
        for chapter_position, chapter in enumerate(detected):
            session.add(
                Chapter(
                    book_id=book.id,
                    position=chapter_position,
                    title=chapter.title,
                    kind=chapter.kind,
                    source_line=chapter.line,
                    sections=[
                        Section(
                            position=section_position,
                            title=section.title,
                            source_line=section.line,
                        )
                        for section_position, section in enumerate(chapter.sections)
                    ],
                )
            )
    section_count = sum(len(chapter.sections) for chapter in detected)
    builder.counts["chapters"] = len(detected)
    builder.counts["sections"] = section_count
    builder.log(f"structure: {len(detected)} chapters, {section_count} sections")
    session.commit()
    return builder.finish()


def run_profile(session: Session, book_id: uuid.UUID, *, llm: LLMProvider) -> StageReport:
    """Append a new versioned profile from metadata, hints, and structure."""
    builder = _ReportBuilder("profile")
    llm = _for_stage(llm, "profile")
    book = _load_book(session, book_id)
    builder.log("profile: generating book profile")
    prompt = build_profile_prompt(book, _book_chapters(session, book))
    response = _complete(llm, prompt, PROFILE_SYSTEM_PROMPT, "profile:", builder)
    session.add(
        BookProfile(
            book_id=book.id,
            content=response.text,
            model=response.model,
            prompt_version=PROFILE_PROMPT_VERSION,
        )
    )
    builder.counts["profiles"] = 1
    builder.log(f"profile: generated by {response.model} (prompt v{PROFILE_PROMPT_VERSION})")
    session.commit()
    return builder.finish()


def _locate_evidence(
    body: str, quotes: Sequence[str]
) -> tuple[list[LocatedSpan], list[Refusal]]:
    """Every distinct place the quotes were found in the chapter, in book order,
    and a refusal for each quote that was not."""
    found: set[LocatedSpan] = set()
    refusals: list[Refusal] = []
    for quote in quotes:
        match locate_quote(body, quote):
            case LocatedSpan() as span:
                found.add(span)
            case refusal:
                refusals.append(refusal)
    return sorted(found, key=lambda span: (span.start_char, span.end_char)), refusals


def _stored_objects(session: Session, book: Book) -> dict[uuid.UUID, list[StoredObject]]:
    """The book's knowledge objects that have Evidence, by the chapter it is in.

    Read as columns: the rows are about to be deleted, and some of their ids
    used again."""
    evidence: dict[tuple[uuid.UUID, uuid.UUID, datetime], list[Stretch]] = {}
    for chapter_id, object_id, created_at, start_char, end_char in session.execute(
        select(
            EvidenceSpan.chapter_id,
            KnowledgeObject.id,
            KnowledgeObject.created_at,
            EvidenceSpan.start_char,
            EvidenceSpan.end_char,
        )
        .join(KnowledgeObject, EvidenceSpan.knowledge_object_id == KnowledgeObject.id)
        .where(KnowledgeObject.book_id == book.id)
    ):
        evidence.setdefault((chapter_id, object_id, created_at), []).append((start_char, end_char))
    stored: dict[uuid.UUID, list[StoredObject]] = {}
    for (chapter_id, object_id, created_at), spans in evidence.items():
        stored.setdefault(chapter_id, []).append(
            StoredObject(object_id, created_at, tuple(spans))
        )
    return stored


def run_extraction(
    session: Session, book_id: uuid.UUID, *, llm: LLMProvider, storage: BookStorage
) -> StageReport:
    """Replace the book's knowledge objects and their Evidence, one LLM call per
    chapter.

    The model returns quotes and this Stage finds them, in the chapter the model
    was shown and nowhere else (ADR 0006). An object none of whose quotes is
    found is stored all the same, marked Unlocated. Its section is the one its
    first span falls in, and an Unlocated object names none. No quote reaches the log or
    the database: one that was found is offsets, and one that was not may be
    words the book never said.

    An object whose Evidence overlaps that of one the book already had is that
    object: it is stored under that id and creation time, with everything else
    new (ADR 0007). Every other object gets an id of its own."""
    builder = _ReportBuilder("extraction")
    llm = _for_stage(llm, "extraction")
    book = _load_book(session, book_id)
    markdown = _read_parsed_markdown(book, storage)
    builder.log("extraction: extracting knowledge objects")
    chapters = _book_chapters(session, book)
    objects_before = (
        session.scalar(
            select(func.count())
            .select_from(KnowledgeObject)
            .where(KnowledgeObject.book_id == book.id)
        )
        or 0
    )
    stored = _stored_objects(session, book)
    session.execute(delete(KnowledgeObject).where(KnowledgeObject.book_id == book.id))
    builder.counts.update(
        knowledge_objects=0,
        objects_located=0,
        objects_unlocated=0,
        quotes_not_found=0,
        quotes_ambiguous=0,
        objects_kept=0,
    )
    if not chapters:
        builder.log("extraction: no chapters detected; nothing to extract")
    for chapter, chapter_start, chapter_end in iter_chapter_bounds(chapters, markdown):
        body = markdown[chapter_start:chapter_end]
        (extracted_objects, dropped), response = _complete_and_parse(
            llm,
            build_extraction_prompt(book, chapter, body),
            EXTRACTION_SYSTEM_PROMPT,
            parse_extraction_response,
            f"extraction: chapter {chapter.position + 1}",
            builder,
        )
        for reason in dropped:
            builder.log(f"extraction: chapter {chapter.position + 1} dropped element — {reason}")
        objects: list[KnowledgeObject] = []
        for extracted in extracted_objects:
            spans, refusals = _locate_evidence(body, extracted.quotes)
            section = section_at(chapter, body, spans[0].start_char) if spans else None
            builder.counts["quotes_not_found"] += refusals.count(Refusal.NOT_FOUND)
            builder.counts["quotes_ambiguous"] += refusals.count(Refusal.AMBIGUOUS)
            if len(extracted.quotes) > MAX_EVIDENCE_SPANS:
                builder.log(
                    f"extraction: warning: chapter {chapter.position + 1} "
                    f"{extracted.title!r} returned {len(extracted.quotes)} quotes; "
                    f"keeping at most the {MAX_EVIDENCE_SPANS} that come first in the book"
                )
            if not spans:
                builder.log(
                    f"extraction: chapter {chapter.position + 1} "
                    f"{extracted.title!r} is Unlocated"
                )
            builder.counts["knowledge_objects"] += 1
            builder.counts["objects_located" if spans else "objects_unlocated"] += 1
            objects.append(
                KnowledgeObject(
                    book_id=book.id,
                    chapter_id=chapter.id,
                    section_id=section.id if section is not None else None,
                    type=extracted.type,
                    title=extracted.title,
                    content=extracted.content,
                    summary=extracted.summary,
                    source_location=describe_source(chapter, section),
                    confidence=extracted.confidence,
                    edition=book.edition,
                    extraction_model=response.model,
                    extraction_prompt_version=EXTRACTION_PROMPT_VERSION,
                    unlocated=not spans,
                    evidence=[
                        EvidenceSpan(
                            chapter_id=chapter.id,
                            position=position,
                            start_char=chapter_start + span.start_char,
                            end_char=chapter_start + span.end_char,
                        )
                        for position, span in enumerate(spans[:MAX_EVIDENCE_SPANS])
                    ],
                )
            )
        matches = match_objects(
            stored.get(chapter.id, []),
            [[(s.start_char, s.end_char) for s in obj.evidence] for obj in objects],
        )
        for obj, match in zip(objects, matches, strict=True):
            if match is not None:
                obj.id = match.id
                obj.created_at = match.created_at
                builder.counts["objects_kept"] += 1
        session.add_all(objects)
    builder.counts["objects_added"] = (
        builder.counts["knowledge_objects"] - builder.counts["objects_kept"]
    )
    builder.counts["objects_removed"] = objects_before - builder.counts["objects_kept"]
    builder.log(
        f"extraction: {builder.counts['knowledge_objects']} knowledge objects from "
        f"{len(chapters)} chapters, {builder.counts['objects_unlocated']} Unlocated, "
        f"{builder.counts['objects_kept']} kept, {builder.counts['objects_added']} added, "
        f"{builder.counts['objects_removed']} removed "
        f"(prompt v{EXTRACTION_PROMPT_VERSION})"
    )
    session.commit()
    return builder.finish()


def run_summaries(
    session: Session, book_id: uuid.UUID, *, llm: LLMProvider, storage: BookStorage
) -> StageReport:
    """One LLM call per chapter fills chapter/section summaries."""
    builder = _ReportBuilder("summaries")
    llm = _for_stage(llm, "summaries")
    book = _load_book(session, book_id)
    markdown = _read_parsed_markdown(book, storage)
    builder.log("summaries: summarizing chapters and sections")
    chapters = _book_chapters(session, book)
    if not chapters:
        builder.log("summaries: no chapters detected; nothing to summarize")
    for chapter, body in iter_chapter_bodies(chapters, markdown):
        section_count = len(chapter.sections)

        def parse_for_chapter(
            text: str, count: int = section_count
        ) -> tuple[str, list[str | None]]:
            return parse_summary_response(text, count)

        (chapter_summary, section_summaries), response = _complete_and_parse(
            llm,
            build_summary_prompt(book, chapter, body),
            SUMMARY_SYSTEM_PROMPT,
            parse_for_chapter,
            f"summaries: chapter {chapter.position + 1}",
            builder,
        )
        chapter.summary = chapter_summary
        chapter.summary_model = response.model
        chapter.summary_prompt_version = SUMMARY_PROMPT_VERSION
        for section, summary in zip(chapter.sections, section_summaries, strict=True):
            # A kept row (ADR 0008) may hold an earlier summary's stamps.
            summarised = summary is not None
            section.summary = summary
            section.summary_model = response.model if summarised else None
            section.summary_prompt_version = SUMMARY_PROMPT_VERSION if summarised else None
    builder.counts["chapters"] = len(chapters)
    builder.log(f"summaries: {len(chapters)} chapters summarized (prompt v{SUMMARY_PROMPT_VERSION})")
    session.commit()
    return builder.finish()


def _new_passages(
    book: Book, chapters: list[Chapter], markdown: str
) -> list[tuple[Passage, str]]:
    """The book's passages as unsaved rows, each with the text it spans.

    Unsaved on purpose: a passage row without its embedding columns is not a
    row the schema accepts, and a session holding one would try to write it at
    its next autoflush. The caller adds them once they are embedded. The id is
    assigned here, rather than left to the column default, because the point's
    payload names it before the row is ever flushed."""
    return [
        (
            Passage(
                id=uuid.uuid4(),
                book_id=book.id,
                chapter_id=span.chapter.id,
                section_id=span.section.id if span.section is not None else None,
                position=position,
                start_char=span.start_char,
                end_char=span.end_char,
                source_location=describe_source(span.chapter, span.section),
            ),
            span.text,
        )
        for position, span in enumerate(cut_passages(chapters, markdown))
    ]


def run_embeddings(
    session: Session,
    book_id: uuid.UUID,
    *,
    embedder: EmbeddingProvider,
    sparse_embedder: SparseEmbeddingProvider,
    vector_store: VectorStore,
    storage: BookStorage | None = None,
    embed_passages: bool = False,
) -> StageReport:
    """Embed chapter/section summaries and knowledge objects, store the vectors
    in Qdrant, and link each row via embedding_id.

    With ``embed_passages`` — a Preference, off unless the caller turns it on —
    the book's own text is embedded too: the parsed markdown is cut into
    passages (``booksmart_core.passages``), each gets a row, and each row a
    point. That happens here rather than in a Stage of its own because the rows
    and the points are one output. This Stage already replaces a book's points
    wholesale; cutting the passages in the same run, in the same transaction,
    is what keeps every passage row matched by a point and every passage point
    by a row (ADR 0002). It needs ``storage``, to read the markdown.

    A book's passages are replaced on every run, including a run with the
    Preference off, which leaves it with none — turning the Preference off and
    re-running is how they are removed.

    Each record gets both vectors — a dense one from the provider and a sparse
    BM25 one computed locally — written together in a single upsert. They are
    two views of the same text, and Qdrant would delete whichever a write left
    out (see ``vectors.py``), so there is no point at which a record has one
    and not the other.

    Only the dense side is stamped onto the relational row (``embedding_model``).
    The sparse recipe is a property of the collection, not of the row: it is
    locked in collection metadata, and every point in the collection shares it
    by construction."""
    if embed_passages and storage is None:
        # A caller bug, not a state of the book: there is nothing to retry and
        # no book that would make this call right.
        raise ValueError(
            "embed_passages needs storage to read the book's parsed markdown; "
            "pass storage, or run the embeddings Stage without embed_passages"
        )
    builder = _ReportBuilder("embeddings")
    book = _load_book(session, book_id)
    builder.log("embeddings: generating embeddings")
    chapters = _book_chapters(session, book)
    objects = list(
        session.scalars(select(KnowledgeObject).where(KnowledgeObject.book_id == book.id))
    )

    items: list[tuple[Chapter | Section | KnowledgeObject | Passage, RecordType, str]] = []
    for chapter in chapters:
        if chapter.summary:
            items.append((chapter, "chapter", chapter.summary))
        for section in chapter.sections:
            if section.summary:
                items.append((section, "section", section.summary))
            else:
                # A kept row (ADR 0008) may name a point this Stage removes.
                section.embedding_id = None
                section.embedding_model = None
                section.embedded_at = None
    for knowledge_object in objects:
        items.append(
            (
                knowledge_object,
                "knowledge_object",
                f"{knowledge_object.type}: {knowledge_object.title}\n"
                f"{knowledge_object.summary}\n{knowledge_object.content}",
            )
        )

    session.execute(delete(Passage).where(Passage.book_id == book.id))
    passages: list[Passage] = []
    if embed_passages:
        assert storage is not None  # guarded at the top
        for passage, text in _new_passages(book, chapters, _read_parsed_markdown(book, storage)):
            passages.append(passage)
            items.append((passage, "passage", text))
        builder.counts["passages"] = len(passages)
        builder.log(f"embeddings: {len(passages)} passages cut from {len(chapters)} chapters")

    if not items:
        vector_store.replace_book_points(
            str(book.id), [], embedder.model, sparse_embedder.recipe
        )
        builder.counts["vectors"] = 0
        builder.log("embeddings: nothing to embed")
        session.commit()
        return builder.finish()

    texts = [text for _, _, text in items]
    embedded_vectors: list[list[float]] = []
    # Batches are cut to the provider's Limits for its model, never a caller
    # guess.
    for batch in embedding_batches(embedder, texts):
        response = embedder.embed(batch)
        embedded_vectors.extend(response.vectors)
        builder.log(f"embeddings: batch of {len(batch)} {builder.add_embedding_usage(response)}")
    # Local computation, so no provider Limit to batch against and no usage to
    # report — the whole corpus goes in one call.
    sparse_vectors = sparse_embedder.embed_documents(texts)
    embedded_at = datetime.now(UTC)
    records: list[VectorRecord] = []
    for (row, record_type, text), vector, sparse_vector in zip(
        items, embedded_vectors, sparse_vectors, strict=True
    ):
        point_id = uuid.uuid4()
        row.embedding_id = point_id
        row.embedding_model = embedder.model
        row.embedded_at = embedded_at
        records.append(
            VectorRecord(
                id=str(point_id),
                vector=vector,
                sparse=sparse_vector,
                payload={
                    "record_type": record_type,
                    "record_id": str(row.id),
                    "book_id": str(book.id),
                    "text": text,
                },
            )
        )
    session.add_all(passages)
    vector_store.replace_book_points(
        str(book.id), records, embedder.model, sparse_embedder.recipe
    )
    builder.counts["vectors"] = len(records)
    builder.log(
        f"embeddings: {len(records)} vectors stored "
        f"({embedder.model} + {sparse_embedder.recipe})"
    )
    session.commit()
    return builder.finish()
