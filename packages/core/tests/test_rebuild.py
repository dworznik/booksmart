"""The Rebuild: drop the vector collection, then embed every book again.

What a Rebuild promises is read back the way a consumer would: through search,
the collection's lock, each book's Run history, and the report it returns.
"""

import uuid
from collections.abc import Callable

import pytest
from qdrant_client import models as qmodels
from sqlalchemy.orm import Session, sessionmaker

from booksmart_core.config import Settings
from booksmart_core.errors import ProviderConfigError
from booksmart_core.fakes import FakeSparseEmbeddingProvider
from booksmart_core.llm import EmbeddingProvider, EmbeddingResponse
from booksmart_core.rebuild import RebuildBook, RebuildReport, plan_rebuild, rebuild
from booksmart_core.search import search
from booksmart_core.sparse import SparseEmbeddingProvider
from booksmart_core.storage import BookStorage
from booksmart_core.vectors import CollectionLock, RecordedLock, VectorStore

from .conftest import (
    StubEmbeddingProvider,
    StubSparseProvider,
    run_scope,
    runs_for_book,
    store_book,
)
from .test_routing import make_epub_bytes

AddBook = Callable[[str], uuid.UUID]


class OtherEmbedder(StubEmbeddingProvider):
    """Another model, at another size: nothing of the old collection fits it."""

    model = "stub-embed-2"

    def embed(self, texts: list[str]) -> EmbeddingResponse:
        response = super().embed(texts)
        return EmbeddingResponse(
            vectors=[[*vector, 1.0, 2.0] for vector in response.vectors],
            input_tokens=response.input_tokens,
        )


@pytest.fixture()
def add_book(session_factory: sessionmaker[Session], storage: BookStorage) -> AddBook:
    """Factory: register a book without ingesting it."""

    def _add(title: str) -> uuid.UUID:
        return uuid.UUID(
            store_book(
                session_factory,
                storage,
                title=title,
                author="A. N. Author",
                filename="book.epub",
                content=make_epub_bytes(f"What {title} says about sharpening."),
            )
        )

    return _add


@pytest.fixture()
def ingested(
    add_book: AddBook, session_factory: sessionmaker[Session], settings: Settings
) -> AddBook:
    """Factory: a book with one successful full Run, embedded by the stubs."""

    def _ingest(title: str) -> uuid.UUID:
        book_id = add_book(title)
        run = run_scope(session_factory, settings, str(book_id))
        assert run["status"] == "succeeded", run["error"]
        return book_id

    return _ingest


Rebuild = Callable[..., RebuildReport]


@pytest.fixture()
def run_rebuild(
    session_factory: sessionmaker[Session],
    settings: Settings,
    vector_store: VectorStore,
    stub_embedder: StubEmbeddingProvider,
    stub_sparse: StubSparseProvider,
) -> Rebuild:
    def _rebuild(
        *,
        embedder: EmbeddingProvider = stub_embedder,
        sparse_embedder: SparseEmbeddingProvider = stub_sparse,
        embed_passages: bool = False,
    ) -> RebuildReport:
        return rebuild(
            session_factory,
            settings.storage_root,
            embedder=embedder,
            sparse_embedder=sparse_embedder,
            vector_store=vector_store,
            embed_passages=embed_passages,
        )

    return _rebuild


@pytest.fixture()
def hits(
    session_factory: sessionmaker[Session],
    vector_store: VectorStore,
    stub_embedder: StubEmbeddingProvider,
    stub_sparse: StubSparseProvider,
) -> Callable[..., int]:
    """Factory: how many records of one book a search finds."""

    def _hits(
        book_id: uuid.UUID,
        *,
        embedder: EmbeddingProvider = stub_embedder,
        sparse_embedder: SparseEmbeddingProvider = stub_sparse,
        passages: bool = False,
    ) -> int:
        with session_factory() as session:
            return len(
                search(
                    session,
                    vector_store,
                    embedder,
                    "stubbed chapter summary",
                    sparse_embedder=sparse_embedder,
                    book_id=book_id,
                    record_types=["passage"] if passages else None,
                ).hits
            )

    return _hits


def test_a_rebuild_moves_every_book_to_the_configured_embedding_model(
    ingested: AddBook,
    run_rebuild: Rebuild,
    hits: Callable[..., int],
    session_factory: sessionmaker[Session],
    vector_store: VectorStore,
    stub_sparse: StubSparseProvider,
) -> None:
    books = [ingested("First"), ingested("Second")]
    other = OtherEmbedder()

    report = run_rebuild(embedder=other)

    assert [book.id for book in report.embedded] == books
    assert vector_store.verified_lock() == CollectionLock("stub-embed-2", stub_sparse.recipe)
    for book_id in books:
        assert hits(book_id, embedder=other) > 0
        runs = runs_for_book(session_factory, str(book_id))
        assert [(run["scope"], run["status"]) for run in runs] == [
            ("full", "succeeded"),
            ("embeddings", "succeeded"),
        ]
        assert runs[-1]["model_version"] == "embedding=stub-embed-2"
        assert runs[-1]["embedding_tokens"]


def test_a_rebuild_moves_every_book_to_the_configured_recipe(
    ingested: AddBook,
    run_rebuild: Rebuild,
    hits: Callable[..., int],
    session_factory: sessionmaker[Session],
    vector_store: VectorStore,
) -> None:
    books = [ingested("First"), ingested("Second")]
    other = FakeSparseEmbeddingProvider(model="stub-sparse-2")

    report = run_rebuild(sparse_embedder=other)

    assert [book.id for book in report.embedded] == books
    assert vector_store.verified_lock() == CollectionLock("stub-embed-1", other.recipe)
    for book_id in books:
        assert hits(book_id, sparse_embedder=other) > 0
        assert [run["scope"] for run in runs_for_book(session_factory, str(book_id))] == [
            "full",
            "embeddings",
        ]


DENSE = qmodels.VectorParams(size=3, distance=qmodels.Distance.COSINE)


@pytest.mark.parametrize(
    ("vectors", "metadata", "recorded"),
    [
        pytest.param({"dense": DENSE}, None, RecordedLock(None, None), id="no-embedding-model"),
        pytest.param(
            DENSE,
            {"embedding_model": "stub-embed-0"},
            RecordedLock("stub-embed-0", None),
            id="unnamed-vectors",
        ),
        pytest.param(
            {"dense": DENSE},
            {"embedding_model": "stub-embed-1"},
            RecordedLock("stub-embed-1", None),
            id="no-sparse-recipe",
        ),
    ],
)
def test_a_collection_in_an_older_format_is_planned_and_rebuilt(
    vectors: qmodels.VectorParams | dict[str, qmodels.VectorParams],
    metadata: dict[str, str] | None,
    recorded: RecordedLock,
    ingested: AddBook,
    run_rebuild: Rebuild,
    hits: Callable[..., int],
    session_factory: sessionmaker[Session],
    vector_store: VectorStore,
    stub_embedder: StubEmbeddingProvider,
    stub_sparse: StubSparseProvider,
) -> None:
    book_id = ingested("First")
    vector_store.client.delete_collection(vector_store.collection)
    vector_store.client.create_collection(
        vector_store.collection, vectors_config=vectors, metadata=metadata
    )
    with pytest.raises(ProviderConfigError):
        vector_store.verified_lock()

    plan = plan_rebuild(
        session_factory,
        embedder=stub_embedder,
        sparse_embedder=stub_sparse,
        vector_store=vector_store,
    )
    report = run_rebuild()

    assert plan.locked == recorded
    assert [book.id for book in report.embedded] == [book_id]
    assert vector_store.verified_lock() == CollectionLock("stub-embed-1", stub_sparse.recipe)
    assert hits(book_id) > 0


def test_a_book_with_no_successful_run_is_skipped_and_named(
    add_book: AddBook,
    ingested: AddBook,
    run_rebuild: Rebuild,
    session_factory: sessionmaker[Session],
) -> None:
    ingested_id = ingested("Ingested")
    registered_id = add_book("Only registered")

    report = run_rebuild()

    assert [book.id for book in report.embedded] == [ingested_id]
    assert report.skipped == [RebuildBook(registered_id, "Only registered")]
    assert report.failed == []
    assert runs_for_book(session_factory, str(registered_id)) == []


def test_a_failed_book_does_not_stop_the_others(
    ingested: AddBook,
    run_rebuild: Rebuild,
    hits: Callable[..., int],
    session_factory: sessionmaker[Session],
) -> None:
    class FailsFirst(StubEmbeddingProvider):
        def embed(self, texts: list[str]) -> EmbeddingResponse:
            response = super().embed(texts)
            if len(self.batches) == 1:
                raise RuntimeError("embedding service down")
            return response

    failing, other = ingested("First"), ingested("Second")

    report = run_rebuild(embedder=FailsFirst())

    assert [book.id for book in report.embedded] == [other]
    [failure] = report.failed
    assert failure.book == RebuildBook(failing, "First")
    assert "embedding service down" in failure.error
    # Recorded where a failed Run always is.
    last_run = runs_for_book(session_factory, str(failing))[-1]
    assert (last_run["id"], last_run["status"]) == (str(failure.run_id), "failed")
    assert hits(other) > 0
    assert hits(failing) == 0


def test_a_rebuild_with_a_matching_lock_replaces_every_point(
    ingested: AddBook, run_rebuild: Rebuild, vector_store: VectorStore
) -> None:
    def point_ids() -> set[str]:
        points, _ = vector_store.client.scroll(vector_store.collection, limit=1000)
        return {str(point.id) for point in points}

    ingested("First")
    ingested("Second")
    before = point_ids()

    report = run_rebuild()

    assert len(report.embedded) == 2
    after = point_ids()
    assert len(after) == len(before)
    assert after.isdisjoint(before)


def test_a_rebuild_applies_the_passages_preference_to_every_book(
    ingested: AddBook, run_rebuild: Rebuild, hits: Callable[..., int]
) -> None:
    books = [ingested("First"), ingested("Second")]
    assert [hits(book_id, passages=True) for book_id in books] == [0, 0]

    run_rebuild(embed_passages=True)

    assert all(hits(book_id, passages=True) > 0 for book_id in books)


def test_a_rebuild_leaves_other_collections_in_the_store_alone(
    ingested: AddBook, run_rebuild: Rebuild, vector_store: VectorStore
) -> None:
    ingested("First")
    vector_store.client.create_collection("somebody-elses", vectors_config=DENSE)

    run_rebuild()

    assert vector_store.client.collection_exists("somebody-elses")


def test_a_plan_says_what_a_rebuild_would_do_and_changes_nothing(
    add_book: AddBook,
    ingested: AddBook,
    hits: Callable[..., int],
    session_factory: sessionmaker[Session],
    vector_store: VectorStore,
    stub_sparse: StubSparseProvider,
) -> None:
    ingested_id = ingested("Ingested")
    registered_id = add_book("Only registered")

    plan = plan_rebuild(
        session_factory,
        embedder=OtherEmbedder(),
        sparse_embedder=stub_sparse,
        vector_store=vector_store,
    )

    assert plan.locked == RecordedLock("stub-embed-1", stub_sparse.recipe)
    assert plan.configured == CollectionLock("stub-embed-2", stub_sparse.recipe)
    assert plan.to_embed == [RebuildBook(ingested_id, "Ingested")]
    assert plan.skipped == [RebuildBook(registered_id, "Only registered")]
    assert hits(ingested_id) > 0


def test_a_store_with_no_collection_yet_is_rebuilt(
    ingested: AddBook,
    run_rebuild: Rebuild,
    hits: Callable[..., int],
    session_factory: sessionmaker[Session],
    vector_store: VectorStore,
    stub_embedder: StubEmbeddingProvider,
    stub_sparse: StubSparseProvider,
) -> None:
    # What an interrupted Rebuild can leave: books, and no collection.
    book_id = ingested("First")
    vector_store.drop()

    plan = plan_rebuild(
        session_factory,
        embedder=stub_embedder,
        sparse_embedder=stub_sparse,
        vector_store=vector_store,
    )
    run_rebuild()

    assert plan.locked is None
    assert hits(book_id) > 0
