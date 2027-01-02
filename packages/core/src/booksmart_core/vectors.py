"""Qdrant vector storage.

One collection holds every embedded record; payloads link each point back to
its relational row (record_type + record_id) and its book. Postgres and the
filesystem remain the source of truth: Qdrant never holds the sole copy of
anything. That used to be said more strongly — that it held summaries and
extracted content and no raw book text at all — and passages end that on
purpose. A passage point's payload carries the book's own words, because a
search hit that had to go back to the filesystem for its text would not be a
hit. What it carries is a copy; ``Book.parsed_path`` is still where the words
live, and the collection can still be dropped and rebuilt from it (ADR 0005).

Every point carries two vectors: a dense one from the embedding provider and a
sparse (BM25) one computed client-side, the two halves hybrid retrieval fuses.
They are always written together — Qdrant treats an upsert as the full set of
named vectors for that point, so writing one alone *deletes* the other, and a
dense-only rewrite would quietly strip the corpus of its lexical half one
reprocess at a time. ``VectorRecord`` therefore cannot be built with only one.

The collection is locked to both: collection metadata records the dense
embedding model (ADR 0001) and the sparse *recipe* — model plus the parameters
it ran with (ADR 0004) — it was created for, and writes from any other are
rejected even at matching dimensions. Vectors from different dense models are
incomparable, and same-dimension mixing degrades search in a way no operator can
diagnose from symptoms; BM25 parameter drift does the same to recall. Switching
either takes a Rebuild (``booksmart_core.rebuild``): drop the collection, then
embed every book again.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Literal, get_args

from qdrant_client import QdrantClient
from qdrant_client import models as qmodels

from booksmart_core.config import Settings
from booksmart_core.errors import ProviderConfigError
from booksmart_core.sparse import SparseVector, model_of_recipe

COLLECTION_NAME = "booksmart"

# How every refusal below names the Rebuild: in both of its forms, because core
# refuses library callers as well as the CLI's.
_A_REBUILD = (
    "a Rebuild, which drops the collection and embeds every book again "
    "(`booksmart rebuild`, or `booksmart_core.rebuild.rebuild` from Python)"
)

EMBEDDING_MODEL_KEY = "embedding_model"
# Named for what it holds: a Recipe (model plus BM25 parameters), not a bare
# model name — a name alone does not identify the weighting, which is the whole
# reason the sparse side locks against more than one (see booksmart_core.sparse).
SPARSE_RECIPE_KEY = "sparse_recipe"

# The collection's one dense vector, stored under an explicit name so that
# adding further named vectors (e.g. a sparse one for hybrid retrieval) is
# additive rather than a schema pivot.
DENSE_VECTOR_NAME = "dense"

# The sparse companion. Named for what it holds rather than for BM25, so
# swapping the sparse model (miniCOIL, SPLADE) is a recipe change and a
# reprocess rather than another schema pivot.
SPARSE_VECTOR_NAME = "text-sparse"

# The relational row a point was embedded from, recorded in its payload as
# record_type + record_id. The payload is the only link back from a vector to
# the source of truth, so this literal is the collection's contract — writers
# (the embedding stage) and readers (search) both spell it from here.
RecordType = Literal["chapter", "section", "knowledge_object", "passage"]

RECORD_TYPES: tuple[RecordType, ...] = get_args(RecordType)

# What a search covers when the caller names no record types: what a model
# wrote about the book, and not the book's own text. Passages are asked for by
# name. They outnumber everything else in a book by roughly an order of
# magnitude, so a search that included them unasked would return mostly
# passages — a different product from the one a caller who never opted in has —
# and whether that is the better default is a question for an eval, not for the
# change that makes passages exist.
DEFAULT_SEARCH_RECORD_TYPES: tuple[RecordType, ...] = ("chapter", "section", "knowledge_object")


# How many points one upsert request carries. A Qdrant server bounds the size
# of a request (32 MB unless reconfigured), and a point is mostly its dense
# vector: a few tens of kilobytes as JSON at 3072 dimensions. A book's
# summaries never came near that in one request. Its passages do — a long book
# is thousands of points — so the write is split well inside the bound instead
# of sized to it.
UPSERT_BATCH = 256


def unknown_record_types(names: Iterable[str]) -> list[str]:
    """Which of ``names`` are not record types, sorted. Callers phrase the error
    in their own taxonomy — core raises for a caller bug, the CLI for a typo."""
    return sorted(set(names) - set(RECORD_TYPES))


@dataclass(frozen=True)
class VectorRecord:
    """One point: both of its vectors, and the payload linking it to its row.

    ``sparse`` has no default on purpose. A caller that could omit it would emit
    a point Qdrant reads as "this record has no sparse vector", silently deleting
    the one already stored (see the module docstring); making it required turns
    that invariant into something the type checker enforces rather than something
    every future write path has to remember.
    """

    id: str  # UUID string; stored on the relational row as embedding_id
    vector: list[float]
    sparse: SparseVector
    payload: dict[str, Any]


@dataclass(frozen=True)
class CollectionLock:
    """What a collection is locked to — both halves of the retrieval recipe.

    Readers and writers both need the pair, and both must check it, so it comes
    back as one value from one gate (``verified_lock``) rather than as two
    lookups a caller could do only half of.
    """

    embedding_model: str
    sparse_recipe: str


@dataclass(frozen=True)
class RecordedLock:
    """What a collection says it is locked to, unverified: ``None`` for a half it
    does not record, as a collection in an older storage format may not."""

    embedding_model: str | None
    sparse_recipe: str | None


class VectorStore:
    def __init__(self, client: QdrantClient, collection: str = COLLECTION_NAME) -> None:
        self.client = client
        self.collection = collection

    def close(self) -> None:
        """Release the store. Embedded on-disk Qdrant holds a single-process lock
        on its directory, so a command that does not close it locks out the next
        one; against a server this just drops the connection."""
        self.client.close()

    def verified_lock(self) -> CollectionLock | None:
        """Verify the collection matches this code's storage contract, and report
        the models it is locked to — ``None`` when the collection does not exist
        yet (nothing has ever been embedded).

        The contract has a part per vector: the collection records the dense
        model (ADR 0001) and the sparse recipe (ADR 0004) it was created for, and
        it stores each under the name this code reads and writes (``dense``,
        ``text-sparse``). A collection that breaks any part is refused, not
        adopted — its vectors cannot be verified or even addressed as this code
        expects, and reading them anyway is exactly the silent mixing those ADRs
        forbid. Both readers and writers need them, so both come through here and
        get the check for free."""
        if not self.client.collection_exists(self.collection):
            return None
        config = self.client.get_collection(self.collection).config
        metadata = config.metadata or {}

        locked_model = metadata.get(EMBEDDING_MODEL_KEY)
        if locked_model is None:
            raise ProviderConfigError(
                f"vector collection {self.collection!r} predates model locking and "
                f"records no embedding model (ADR 0001); adopting model-locked storage "
                f"takes {_A_REBUILD}"
            )
        vectors = config.params.vectors
        if not isinstance(vectors, dict):
            raise ProviderConfigError(
                f"vector collection {self.collection!r} predates named vectors and "
                f"stores its embeddings under the old unnamed schema (ADR 0001); "
                f"adopting named-vector storage takes {_A_REBUILD}"
            )
        if DENSE_VECTOR_NAME not in vectors:
            # Named, but not with the vector this code reads and writes; without
            # this the miss surfaces as an opaque "not existing vector name"
            # error from the client, deep inside a write or a query.
            defined = ", ".join(repr(name) for name in sorted(vectors)) or "none"
            raise ProviderConfigError(
                f"vector collection {self.collection!r} defines no {DENSE_VECTOR_NAME!r} "
                f"vector (it defines {defined}; ADR 0001); adopting named-vector "
                f"storage takes {_A_REBUILD}"
            )

        locked_recipe = metadata.get(SPARSE_RECIPE_KEY)
        if locked_recipe is None:
            raise ProviderConfigError(
                f"vector collection {self.collection!r} predates hybrid retrieval and "
                f"records no sparse recipe; its points carry no sparse vector, so "
                f"adopting it would leave the corpus lexically invisible (ADR 0004). "
                f"Adopting hybrid storage takes {_A_REBUILD}"
            )
        sparse_vectors = config.params.sparse_vectors or {}
        if SPARSE_VECTOR_NAME not in sparse_vectors:
            defined = ", ".join(repr(name) for name in sorted(sparse_vectors)) or "none"
            raise ProviderConfigError(
                f"vector collection {self.collection!r} defines no {SPARSE_VECTOR_NAME!r} "
                f"sparse vector (it defines {defined}; ADR 0004); adopting hybrid "
                f"storage takes {_A_REBUILD}"
            )
        return CollectionLock(
            embedding_model=str(locked_model), sparse_recipe=str(locked_recipe)
        )

    def require_embedding_model(self, lock: CollectionLock, configured: str) -> None:
        """Refuse a read or a write under any embedding model but the locked one
        (ADR 0001), naming both ways out."""
        if lock.embedding_model == configured:
            return
        raise ProviderConfigError(
            f"vector collection {self.collection!r} is locked to embedding model "
            f"{lock.embedding_model!r} but the configured embedder is {configured!r}, "
            f"and vectors from different models cannot be compared (ADR 0001). To keep "
            f"the collection, set `embedding_model` back to {lock.embedding_model!r}, "
            f"and `embedding_provider` to the provider that serves it. Moving to "
            f"{configured!r} takes {_A_REBUILD}"
        )

    def require_sparse_recipe(self, lock: CollectionLock, configured: str) -> None:
        """Refuse a read or a write under any sparse recipe but the locked one
        (ADR 0004), naming both ways out.

        The recipe, not the model name: a parameter apart is still a different
        weighting of every term in the corpus, and the resulting recall loss has
        no symptom that points back here. Only the name is a setting, though. The
        parameters are the installed library's, so when they alone differ it is
        the library that has to go back."""
        if lock.sparse_recipe == configured:
            return
        raise ProviderConfigError(
            f"vector collection {self.collection!r} is locked to sparse recipe "
            f"{lock.sparse_recipe!r} but the configured sparse embedder is "
            f"{configured!r}, and terms weighted by different recipes cannot be "
            f"compared (ADR 0004). To keep the collection, set `sparse_model` back to "
            f"{model_of_recipe(lock.sparse_recipe)!r}, and `sparse_provider` to the "
            f"provider that serves it; if only the parameters in brackets differ, go "
            f"back to the version of the sparse library that the collection was built "
            f"with. Moving to the configured recipe takes {_A_REBUILD}"
        )

    def recorded_lock(self) -> RecordedLock | None:
        """What the collection records about itself, refusing nothing — ``None``
        when there is no collection.

        For describing a collection, never for reading or writing one: that goes
        through ``verified_lock``, which refuses the collections a Rebuild exists
        to replace."""
        if not self.client.collection_exists(self.collection):
            return None
        metadata = self.client.get_collection(self.collection).config.metadata or {}
        model = metadata.get(EMBEDDING_MODEL_KEY)
        recipe = metadata.get(SPARSE_RECIPE_KEY)
        return RecordedLock(
            embedding_model=None if model is None else str(model),
            sparse_recipe=None if recipe is None else str(recipe),
        )

    def drop(self) -> None:
        """Delete the collection, its points and its lock, whatever format it is
        in. Other collections in the same store are left alone. Nothing to drop
        is not an error.

        The next write creates it again, locked to the models of that write."""
        if self.client.collection_exists(self.collection):
            self.client.delete_collection(self.collection)

    def _ensure_collection(
        self, vector_size: int, embedding_model: str, sparse_recipe: str
    ) -> None:
        """Create the collection for these models, or verify both locks."""
        lock = self.verified_lock()
        if lock is None:
            self.client.create_collection(
                self.collection,
                vectors_config={
                    DENSE_VECTOR_NAME: qmodels.VectorParams(
                        size=vector_size, distance=qmodels.Distance.COSINE
                    )
                },
                sparse_vectors_config={
                    # BM25 is split across the two sides: we weight the document
                    # terms, Qdrant supplies the IDF at query time from the
                    # collection's own statistics. Without this modifier every
                    # term counts alike and BM25 stops being BM25.
                    SPARSE_VECTOR_NAME: qmodels.SparseVectorParams(
                        modifier=qmodels.Modifier.IDF
                    )
                },
                metadata={
                    EMBEDDING_MODEL_KEY: embedding_model,
                    SPARSE_RECIPE_KEY: sparse_recipe,
                },
            )
            return
        self.require_embedding_model(lock, embedding_model)
        self.require_sparse_recipe(lock, sparse_recipe)

    def replace_book_points(
        self,
        book_id: str,
        records: list[VectorRecord],
        embedding_model: str,
        sparse_recipe: str,
    ) -> None:
        """Upsert this run's points, then drop the book's stale points from
        earlier runs. Upsert-first so a mid-replace failure leaves the previous
        vectors in place rather than none.

        Both named vectors go in the same PointStruct. Qdrant reads an upsert as
        the complete set of named vectors for that point, so splitting them into
        two writes would leave a window where one is missing — and a rewrite that
        named only one would delete the other outright.

        The upsert goes out ``UPSERT_BATCH`` points at a time. That does not
        weaken the ordering above: stale points are still dropped only after
        every new one is in, so a failure partway leaves the previous vectors
        whole, plus some new points the next successful run sweeps up as stale."""
        book_filter = qmodels.FieldCondition(
            key="book_id", match=qmodels.MatchValue(value=book_id)
        )
        if records:
            self._ensure_collection(len(records[0].vector), embedding_model, sparse_recipe)
            for start in range(0, len(records), UPSERT_BATCH):
                self.client.upsert(
                    self.collection,
                    points=[
                        qmodels.PointStruct(
                            id=record.id,
                            vector={
                                DENSE_VECTOR_NAME: record.vector,
                                SPARSE_VECTOR_NAME: _sparse(record.sparse),
                            },
                            payload=record.payload,
                        )
                        for record in records[start : start + UPSERT_BATCH]
                    ],
                )
            stale = qmodels.Filter(
                must=[book_filter],
                must_not=[qmodels.HasIdCondition(has_id=[record.id for record in records])],
            )
        elif self.client.collection_exists(self.collection):
            # Deleting a book's points is safe under any model; only writes
            # are model-locked.
            stale = qmodels.Filter(must=[book_filter])
        else:
            return
        self.client.delete(self.collection, points_selector=qmodels.FilterSelector(filter=stale))

    def search(
        self,
        vector: list[float],
        *,
        query_filter: qmodels.Filter | None = None,
        limit: int = 10,
        offset: int = 0,
        score_threshold: float | None = None,
    ) -> list[qmodels.ScoredPoint]:
        """Nearest points to ``vector``, best first (COSINE: higher is closer).

        Dense-only, and scored as it always was; hybrid retrieval is
        ``hybrid_search``. Takes an already-embedded vector, keeping the store
        free of any embedder dependency — verifying the model lock and embedding
        the query belong to the caller (``booksmart_core.search``)."""
        response = self.client.query_points(
            self.collection,
            query=vector,
            using=DENSE_VECTOR_NAME,
            query_filter=query_filter,
            limit=limit,
            offset=offset,
            score_threshold=score_threshold,
        )
        return response.points

    def hybrid_search(
        self,
        vector: list[float],
        sparse: SparseVector,
        *,
        query_filter: qmodels.Filter | None = None,
        limit: int = 10,
        offset: int = 0,
        score_threshold: float | None = None,
    ) -> list[qmodels.ScoredPoint]:
        """Dense and sparse retrieval in one query, fused by Reciprocal Rank
        Fusion, best first.

        Scores are **not** similarities. RRF sums 1/(rank + k) across the
        branches a point appeared in, so the number describes agreement between
        two rankings and is comparable only within one result set. Callers that
        display it have to say so; ``score_threshold`` therefore cannot apply to
        the fused score, and bounds the dense branch instead — where it is still
        a cosine floor. A record the floor excludes can still rank on its lexical
        match alone, which is the point of hybrid retrieval.

        Two constraints here are not obvious and are load-bearing, both verified
        against embedded Qdrant:

        The filter is duplicated onto each prefetch branch rather than set once
        at the root. Embedded Qdrant *silently ignores* a root-level filter on a
        fusion query — it returns other books' records with no error — while the
        server honours it. Per-branch filters behave identically on both, so
        that is the only spelling that is correct everywhere.

        Each branch fetches ``limit + offset`` candidates. A branch that fetched
        only ``limit`` would run out before fusion reached the offset, and later
        pages would come back short for no visible reason.
        """
        candidates = limit + offset
        response = self.client.query_points(
            self.collection,
            prefetch=[
                qmodels.Prefetch(
                    query=vector,
                    using=DENSE_VECTOR_NAME,
                    filter=query_filter,
                    limit=candidates,
                    score_threshold=score_threshold,
                ),
                qmodels.Prefetch(
                    query=_sparse(sparse),
                    using=SPARSE_VECTOR_NAME,
                    filter=query_filter,
                    limit=candidates,
                ),
            ],
            query=qmodels.FusionQuery(fusion=qmodels.Fusion.RRF),
            limit=limit,
            offset=offset,
        )
        return response.points


def _sparse(vector: SparseVector) -> qmodels.SparseVector:
    """Core's sparse vector as the client's. The seam in ``sparse.py`` is
    deliberately store-agnostic, so the conversion lives here, at the boundary."""
    return qmodels.SparseVector(indices=vector.indices, values=vector.values)


def build_vector_store(settings: Settings) -> VectorStore:
    """Connect to Qdrant the way ``settings`` asks: embedded on-disk when
    ``qdrant_path`` is set (the CLI's no-service default, where the on-disk
    format is pinned to the qdrant-client version), else the server at
    ``qdrant_url`` (a server consumer's shape)."""
    if settings.qdrant_path is not None:
        return VectorStore(QdrantClient(path=str(settings.qdrant_path)))
    return VectorStore(QdrantClient(url=settings.qdrant_url))
