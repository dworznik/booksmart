"""Read queries behind the display commands — the shapes the removed GET routers
served (see docs/api-notes/http-surface.md and the conftest read-model helpers).

Each opens a short session and returns detached ORM rows (or plain dicts for the
chapter/section tree, whose relationship would otherwise lazy-load after the
session closes), so command code can render without holding a session open.
"""

import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from typing import cast

from sqlalchemy import func, select
from sqlalchemy.orm import Session, load_only, selectinload

from booksmart_core.evidence_state import EvidenceState, evidence_state
from booksmart_core.extraction import KNOWLEDGE_OBJECT_TYPES
from booksmart_core.llm import build_embedding_provider
from booksmart_core.models import (
    Book,
    BookProfile,
    Chapter,
    EvidenceSpan,
    KnowledgeObject,
    Run,
)
from booksmart_core.search import SearchMode, SearchResults
from booksmart_core.search import search as core_search
from booksmart_core.sparse import build_sparse_embedding_provider
from booksmart_core.vectors import (
    RECORD_TYPES,
    RecordType,
    build_vector_store,
    unknown_record_types,
)

from booksmart_cli.errors import (
    BookNotFoundError,
    CliError,
    KnowledgeNotFoundError,
    NoProfileError,
    RunNotFoundError,
)
from booksmart_cli.runtime import Runtime


@dataclass(frozen=True)
class SectionView:
    position: int
    title: str


@dataclass(frozen=True)
class ChapterView:
    position: int
    title: str
    kind: str
    sections: list[SectionView]


@dataclass(frozen=True)
class KnowledgeView:
    object: KnowledgeObject
    state: EvidenceState
    # The book's own text, one entry per Evidence span in book order. None when
    # there are spans and the parsed markdown they point into cannot be read.
    evidence: list[str] | None


def _require_book(session: Session, book_id: uuid.UUID) -> Book:
    book = session.get(Book, book_id)
    if book is None:
        raise BookNotFoundError(f"No book with id {book_id}")
    return book


def list_books(runtime: Runtime) -> list[Book]:
    """Every book, oldest first (the old GET /books)."""
    with runtime.session_factory() as session:
        books = list(session.scalars(select(Book).order_by(Book.uploaded_at, Book.id)))
        session.expunge_all()
    return books


def get_book(runtime: Runtime, book_id: uuid.UUID) -> Book:
    with runtime.session_factory() as session:
        book = _require_book(session, book_id)
        session.expunge(book)
    return book


def book_structure(runtime: Runtime, book_id: uuid.UUID) -> list[ChapterView]:
    """The chapter/section tree (the old GET /books/{id}/structure)."""
    with runtime.session_factory() as session:
        _require_book(session, book_id)
        chapters = session.scalars(
            select(Chapter).where(Chapter.book_id == book_id).order_by(Chapter.position)
        )
        return [
            ChapterView(
                position=chapter.position,
                title=chapter.title,
                kind=chapter.kind,
                sections=[
                    SectionView(position=section.position, title=section.title)
                    for section in chapter.sections
                ],
            )
            for chapter in chapters
        ]


def latest_profile(runtime: Runtime, book_id: uuid.UUID) -> BookProfile:
    """The newest generated profile (the old GET /books/{id}/profile)."""
    with runtime.session_factory() as session:
        _require_book(session, book_id)
        profile = session.scalars(
            select(BookProfile)
            .where(BookProfile.book_id == book_id)
            .order_by(BookProfile.created_at.desc(), BookProfile.id.desc())
            .limit(1)
        ).first()
        if profile is None:
            raise NoProfileError(f"Book {book_id} has no profile yet; run an ingest first")
        session.expunge(profile)
    return profile


def list_runs(runtime: Runtime, book_id: uuid.UUID) -> list[Run]:
    """A book's run history, oldest first (the old GET /books/{id}/jobs)."""
    with runtime.session_factory() as session:
        _require_book(session, book_id)
        runs = list(
            session.scalars(
                select(Run).where(Run.book_id == book_id).order_by(Run.created_at, Run.id)
            )
        )
        session.expunge_all()
    return runs


def get_run(runtime: Runtime, run_id: uuid.UUID) -> Run:
    with runtime.session_factory() as session:
        run = session.get(Run, run_id)
        if run is None:
            raise RunNotFoundError(f"No run with id {run_id}")
        session.expunge(run)
    return run


def list_knowledge(
    runtime: Runtime, book_id: uuid.UUID, type_filter: str | None = None
) -> list[KnowledgeObject]:
    """A book's knowledge objects (the old GET /books/{id}/knowledge-objects),
    in book order.

    Not in the order they were created: one that an extraction kept is older
    than the ones it added, wherever in the book they are (ADR 0007). Creation
    decides only among objects that nothing places."""
    if type_filter is not None and type_filter not in KNOWLEDGE_OBJECT_TYPES:
        raise CliError(
            f"Unknown knowledge type {type_filter!r}; expected one of "
            f"{', '.join(sorted(KNOWLEDGE_OBJECT_TYPES))}"
        )
    with runtime.session_factory() as session:
        _require_book(session, book_id)
        starts = (
            select(EvidenceSpan.knowledge_object_id, func.min(EvidenceSpan.start_char).label("at"))
            .group_by(EvidenceSpan.knowledge_object_id)
            .subquery()
        )
        query = (
            select(KnowledgeObject)
            .outerjoin(Chapter, KnowledgeObject.chapter_id == Chapter.id)
            .outerjoin(starts, starts.c.knowledge_object_id == KnowledgeObject.id)
            .where(KnowledgeObject.book_id == book_id)
            .order_by(
                Chapter.position.nulls_last(),
                starts.c.at.nulls_last(),
                KnowledgeObject.created_at,
                KnowledgeObject.id,
            )
        )
        if type_filter is not None:
            query = query.where(KnowledgeObject.type == type_filter)
        objects = list(session.scalars(query))
        session.expunge_all()
    return objects


def missing_evidence(
    runtime: Runtime, book_id: uuid.UUID | None = None
) -> dict[uuid.UUID, EvidenceState]:
    """The books whose objects have no Evidence though extracting again would
    give it to them, each with the reason. One book, or all of them.

    An Unlocated object is not a reason: its quotes were looked for, and may be
    missed again. A book has one reason at most, because an extraction replaces
    its objects together."""
    query = (
        select(KnowledgeObject)
        .where(~KnowledgeObject.evidence.any())
        .options(
            load_only(
                KnowledgeObject.book_id,
                KnowledgeObject.unlocated,
                KnowledgeObject.extraction_prompt_version,
            ),
            selectinload(KnowledgeObject.evidence),
        )
    )
    if book_id is not None:
        query = query.where(KnowledgeObject.book_id == book_id)
    with runtime.session_factory() as session:
        states = ((obj.book_id, evidence_state(obj)) for obj in session.scalars(query))
        return {book: state for book, state in states if state is not EvidenceState.UNLOCATED}


def get_knowledge(runtime: Runtime, object_id: uuid.UUID) -> KnowledgeView:
    """One knowledge object, with the book's text it rests on."""
    with runtime.session_factory() as session:
        obj = session.get(KnowledgeObject, object_id)
        if obj is None:
            raise KnowledgeNotFoundError(f"No knowledge object with id {object_id}")
        view = KnowledgeView(
            object=obj,
            state=evidence_state(obj),
            evidence=_evidence_texts(runtime, session.get_one(Book, obj.book_id), obj),
        )
        session.expunge_all()
    return view


def _evidence_texts(runtime: Runtime, book: Book, obj: KnowledgeObject) -> list[str] | None:
    if not obj.evidence:
        return []
    if book.parsed_path is None:
        return None
    try:
        markdown = runtime.storage.resolve(book.parsed_path).read_text(encoding="utf-8")
    except OSError:
        return None
    return [markdown[span.start_char : span.end_char] for span in obj.evidence]


def search_records(
    runtime: Runtime,
    query: str,
    *,
    mode: SearchMode = "hybrid",
    book_id: uuid.UUID | None = None,
    record_types: Sequence[str] | None = None,
    limit: int = 10,
    score_threshold: float | None = None,
) -> SearchResults:
    """Rank embedded records against a natural-language query (no HTTP ancestor —
    this is the first post-split feature).

    Not ``semantic_search``: retrieval is hybrid by default, and "semantic" names
    only the dense half of it (CONTEXT.md).

    Validates the user's input before building any provider, so a typo'd book id
    or record type never demands an embedding API key. The sparse provider is
    built only for a hybrid search — constructing it downloads the BM25 model,
    which a ``--dense-only`` search has no use for. The embedded Qdrant client is
    closed on the way out: it holds a single-process lock on the on-disk
    directory, and the next command has to be able to open it.

    Core's ``SearchResults`` is passed through whole rather than unwrapped to
    ``.hits``: the `search` command renders hits only, but this is the read
    layer, and dropping the query's usage (or the mode that says what its scores
    mean) here would put it out of reach of anything else built on reads.py."""
    if not query.strip():
        raise CliError("Search query must not be empty")
    if limit < 1:
        raise CliError(f"--limit must be at least 1, got {limit}")
    unknown = unknown_record_types(record_types or ())
    if unknown:
        raise CliError(
            f"Unknown record type {', '.join(repr(name) for name in unknown)}; "
            f"expected one of {', '.join(RECORD_TYPES)}"
        )
    if book_id is not None:
        with runtime.session_factory() as session:
            _require_book(session, book_id)

    embedder = build_embedding_provider(runtime.settings)
    sparse_embedder = (
        build_sparse_embedding_provider(runtime.settings) if mode == "hybrid" else None
    )
    vector_store = build_vector_store(runtime.settings)
    try:
        with runtime.session_factory() as session:
            return core_search(
                session,
                vector_store,
                embedder,
                query,
                sparse_embedder=sparse_embedder,
                mode=mode,
                book_id=book_id,
                # Validated against RECORD_TYPES above.
                record_types=(
                    cast("list[RecordType]", list(record_types)) if record_types else None
                ),
                limit=limit,
                score_threshold=score_threshold,
            )
    finally:
        vector_store.close()
