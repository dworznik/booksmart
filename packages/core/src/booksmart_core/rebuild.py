"""The Rebuild: drop the vector collection, then embed every book again.

The way to move a corpus to another embedding model or sparse Recipe, which the
Model lock refuses to do any other way (ADRs 0001 and 0004), and the way to make
a changed passages Preference reach every book at once. Nothing is lost by
dropping the collection, because it never holds the only copy of anything (ADR
0005). Nothing is parsed or extracted again either: each book that has a
successful Run gets one more, with the embeddings Scope.

A Rebuild always starts over and never resumes. A book it did not finish, after
a failure or an interruption, is finished by a Run of its own with the
embeddings Scope. Until then a search finds nothing in that book and does not
say so, which is why the report names it.
"""

import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from booksmart_core.llm import EmbeddingProvider
from booksmart_core.models import Book, Run
from booksmart_core.runner import execute_run, has_successful_run
from booksmart_core.sparse import SparseEmbeddingProvider
from booksmart_core.vectors import CollectionLock, RecordedLock, VectorStore


@dataclass(frozen=True)
class RebuildBook:
    """One book, as a Rebuild names it."""

    id: uuid.UUID
    title: str


@dataclass(frozen=True)
class RebuildFailure:
    """A book whose embeddings Run failed. ``error`` is the Run's own."""

    book: RebuildBook
    run_id: uuid.UUID
    error: str


@dataclass(frozen=True)
class RebuildPlan:
    """What a Rebuild would do, for a caller to show before it does it.

    ``locked`` is what the collection records, None when there is no collection;
    ``configured`` is what the Rebuild would lock it to. ``skipped`` are the
    books with no successful Run, which have nothing to embed.
    """

    locked: RecordedLock | None
    configured: CollectionLock
    to_embed: list[RebuildBook]
    skipped: list[RebuildBook]


@dataclass(frozen=True)
class RebuildReport:
    """What a Rebuild did with each book: every book is in exactly one list."""

    embedded: list[RebuildBook]
    skipped: list[RebuildBook]
    failed: list[RebuildFailure]


def plan_rebuild(
    session_factory: sessionmaker[Session],
    *,
    embedder: EmbeddingProvider,
    sparse_embedder: SparseEmbeddingProvider,
    vector_store: VectorStore,
) -> RebuildPlan:
    """What ``rebuild`` would do with the same arguments. Changes nothing."""
    to_embed, skipped = _sort_books(session_factory)
    return RebuildPlan(
        locked=vector_store.recorded_lock(),
        configured=CollectionLock(
            embedding_model=embedder.model, sparse_recipe=sparse_embedder.recipe
        ),
        to_embed=to_embed,
        skipped=skipped,
    )


def rebuild(
    session_factory: sessionmaker[Session],
    storage_root: Path,
    *,
    embedder: EmbeddingProvider,
    sparse_embedder: SparseEmbeddingProvider,
    vector_store: VectorStore,
    embed_passages: bool = False,
    on_book: Callable[[RebuildBook], None] | None = None,
) -> RebuildReport:
    """Drop the vector collection, then run the embeddings Scope for every book
    that has a successful Run, oldest book first.

    Runs whether or not the Model lock matches the providers given, and on a
    collection too old for the lock to be verified. It asks nobody: show a
    ``plan_rebuild`` first where there is somebody to ask.

    Each book gets an ordinary Run, so its spend and its failure are recorded
    where they always are, and ``embed_passages`` is the passages Preference as
    ``execute_run`` takes it. A failed Run does not stop the Rebuild.

    The providers are required, unlike ``execute_run``'s, so that one that
    cannot be built fails while there is still a collection.

    ``on_book`` is called with each book just before it is embedded, so a
    foreground caller can stream progress; it never affects the outcome."""
    to_embed, skipped = _sort_books(session_factory)
    vector_store.drop()

    embedded: list[RebuildBook] = []
    failed: list[RebuildFailure] = []
    for book in to_embed:
        if on_book is not None:
            on_book(book)
        run_id = execute_run(
            session_factory,
            storage_root,
            book.id,
            "embeddings",
            embedder=embedder,
            sparse_embedder=sparse_embedder,
            vector_store=vector_store,
            embed_passages=embed_passages,
        )
        with session_factory() as session:
            run = session.get_one(Run, run_id)
            if run.status == "succeeded":
                embedded.append(book)
            else:
                failed.append(RebuildFailure(book, run_id, run.error or ""))
    return RebuildReport(embedded=embedded, skipped=skipped, failed=failed)


def _sort_books(
    session_factory: sessionmaker[Session],
) -> tuple[list[RebuildBook], list[RebuildBook]]:
    """(books to embed, books to skip), each oldest first."""
    to_embed: list[RebuildBook] = []
    skipped: list[RebuildBook] = []
    with session_factory() as session:
        for book in session.scalars(select(Book).order_by(Book.uploaded_at, Book.id)):
            group = to_embed if has_successful_run(session, book.id) else skipped
            group.append(RebuildBook(book.id, book.title))
    return to_embed, skipped
