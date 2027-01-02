# CLI reference

The `booksmart` command is a local, single-user front end over `booksmart-core`.
Everything runs on your machine against an SQLite file and an embedded Qdrant
store under `~/.booksmart` — no Docker and no server.

The commands follow the life of a book through the pipeline:

1. **Configure** — `booksmart config set` stores the API keys the pipeline's
   Stages need.
2. **Register** — `booksmart add` copies a PDF or EPUB into local storage and
   records its metadata. Nothing is parsed yet.
3. **Ingest** — `booksmart ingest` starts a **Run** over the book. The default
   `full` **Scope** covers every Stage, from parsing through embeddings; the
   narrower Scopes redo a slice and reuse the output of the Stages upstream of
   it.
4. **Inspect** — `books`, `runs`, `structure`, `profile` and `knowledge` read
   back what the Run produced: the book's record, its Run history, the chapter
   tree, the book profile and the extracted knowledge objects.
5. **Search** — `booksmart search` asks a question across everything embedded,
   hybrid (dense plus BM25) by default.

## Evidence in the output

`booksmart knowledge show` prints a knowledge object and then its
[Evidence](evidence.md), the book's own text it rests on. Each Evidence span is
numbered, in book order. The book in this example is invented:

```console
$ booksmart knowledge show <object-id>
Practice: Sharpen little and often
Short, regular sharpening keeps blades safe and costs less time.

Sharpen briefly every morning instead of saving the work up, because a dull blade slips.
source: chapter 2: Sharpening · confidence 0.95 · example-model

Evidence 1 of 2
A dull blade needs more force, and force is what makes it slip.
Evidence 2 of 2
Sharpen little and often: two minutes at the stone each morning is cheaper than an hour at the end of the month.
```

An object without Evidence says why in the same place. There are three cases.

It is **Unlocated**, because none of the model's quotes could be located in the
chapter:

```text
Unlocated: what the model quoted for this object could not be located in its chapter, so there is no Evidence to check it against.
```

It was extracted before Evidence existed:

```text
No Evidence: extracted before Evidence existed. Extract the book again to get it: `booksmart ingest <book-id>`
```

Its book was parsed again since extraction, and the text or the chapters came out
different:

```text
No Evidence: the book was parsed again since extraction. Extract the book again to get it: `booksmart ingest <book-id>`
```

The last two apply to a whole book, so `booksmart knowledge list` and `booksmart
books list` also print them, once per book. Neither marks Unlocated objects.

`knowledge list` follows the book: by chapter, then by where each object's
Evidence starts, with Unlocated objects last in their chapter. An id it prints
can [survive a later ingest](evidence.md#what-extracting-a-book-again-keeps).

## Rebuilding the vector collection

`booksmart rebuild` does a **Rebuild**: it drops the vector collection, then
runs the `embeddings` Scope for every book that has a successful Run. Use it
after [changing the embedding model](getting-started/configuration.md#changing-the-embedding-model)
or the sparse one, or to make a changed `embed_passages` reach every book at
once. It works the same on the embedded store and on a Qdrant server, where it
drops only booksmart's own collection.

Before it drops anything it shows what is about to change, and asks. `--yes`
skips the question:

```console
$ booksmart rebuild
The vector collection is locked to
  embedding model: gemini-embedding-001
  sparse Recipe:   Qdrant/bm25(k=1.2,b=0.75,avg_len=256.0,language=english)
The configuration is
  embedding model: gemini-embedding-2
  sparse Recipe:   Qdrant/bm25(k=1.2,b=0.75,avg_len=256.0,language=english)
2 books to embed
Drop the vector collection and embed these books again? [y/N]: y
```

It closes by naming every book it embedded, skipped or failed. A book with no
successful Run is skipped. A book that fails does not stop the others, and the
command then exits non-zero:

```text
Embedded 1 book
  Sharpening by Hand (c146c43a-444d-49ae-949a-1eb865f0bc66)
Failed 1 book: search finds nothing in a failed book until you run its command
  The Quiet Workshop (0b0f6a52-6a0e-4d0c-9a55-2f4b1f3f7f0e): embeddings: APITimeoutError: Request timed out.
    booksmart ingest 0b0f6a52-6a0e-4d0c-9a55-2f4b1f3f7f0e --scope embeddings
```

A Rebuild does not resume: running it again starts over from an empty
collection. To finish a book that failed, or the ones an interrupted Rebuild did
not reach, run the `embeddings` Scope for each. Until then a search finds
nothing in those books and does not say so.

## Help and the generated reference

Every command takes `--help` and prints the same text as below.

!!! note "Generated, not written"
    Everything under *Commands* is generated from the CLI itself each time the
    site is built, so it always matches the CLI in the same commit. To change it,
    change the command's help text in `booksmart_cli`.

<!-- booksmart-cli-reference -->
