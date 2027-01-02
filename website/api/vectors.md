# VectorStore

`VectorStore` is the Qdrant collection every embedded record lives in. The
`embeddings` Stage writes to it and [`search`](search.md) reads from it. The
relational database and the filesystem remain the source of truth: the
collection holds vectors, plus the payloads that link each point back to its
row and its book. A payload also carries a copy of the text that was embedded —
for a passage, the book's own words — but never the only copy.

Every point carries two vectors, a dense one and a sparse (BM25) one, and they
are always written together. `VectorRecord` cannot be built with only one.

The collection is **locked** to the dense embedding model and the sparse recipe
it was created for, and writes from any other are rejected even when the
dimensions match. Mixing vectors from different models degrades search in a way
no operator can diagnose from the results, so switching models takes a
[Rebuild](#rebuild). See
[ADR 0001](https://github.com/dworznik/booksmart/blob/main/docs/adr/0001-model-locked-vector-collection.md)
and [ADR 0004](https://github.com/dworznik/booksmart/blob/main/docs/adr/0004-the-sparse-lock-pins-a-recipe.md).

Build one from configuration with `build_vector_store`, and close it when done:
embedded on-disk Qdrant holds a single-process lock on its directory.

::: booksmart_core.vectors

## Rebuild

A **Rebuild** drops the collection and then runs the `embeddings` Scope for
every book that has a successful Run, one Run per book. It is the way to another
embedding model or sparse recipe, and to a changed passages Preference in every
book. It does not care whether the lock matches, or whether the collection is
old enough that the lock cannot be read.

`rebuild` asks nobody. A caller with somebody to ask calls `plan_rebuild` first,
which says what the collection is locked to, what the providers would lock it
to, and which books would be embedded or skipped.

```python
from booksmart_core.rebuild import rebuild

report = rebuild(
    session_factory,
    storage_root,
    embedder=embedder,
    sparse_embedder=sparse_embedder,
    vector_store=vector_store,
)
for failure in report.failed:
    print(failure.book.title, failure.error)
```

A book that fails does not stop the rest. Finish it with
`execute_run(..., scope="embeddings")`, because a second Rebuild starts over.
Until then a [search](search.md) finds nothing in that book and does not say so.

::: booksmart_core.rebuild
