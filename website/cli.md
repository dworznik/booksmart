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

## Help and the generated reference

Every command takes `--help` and prints the same text as below.

!!! note "Generated, not written"
    Everything under *Commands* is generated from the CLI itself each time the
    site is built, so it always matches the CLI in the same commit. To change it,
    change the command's help text in `booksmart_cli`.

<!-- booksmart-cli-reference -->
