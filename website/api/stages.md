# Stages

A **Stage** is one step of ingestion and the unit of durability: it takes ids,
loads what it needs itself, replaces its output wholesale and commits.
`run_parse` leaves its output as it is when it would come out the same, and so
does `run_structure` for a book that has Evidence. A completed Stage is permanent, and a failed one never undoes the
Stages before it, so a Runner can retry a single Stage without repeating the
rest.

Stages are **Run-blind**. They never read or write a Run record, which belongs
to whichever Runner is driving them. That is what lets the CLI's foreground
Runner and a durable, step-based executor share the same functions. Each Stage
returns a `StageReport` (its token spend, its counts and its own timings) for
the Runner to keep beside the Run.

The Stages run in a fixed order, each reading what the one before it wrote:

1. `run_parse`: the stored original becomes Markdown.
2. `run_structure`: the Markdown becomes a chapter and section tree.
3. `run_profile`: an LLM characterises the book.
4. `run_extraction`: an LLM pulls knowledge objects out of each chapter, and the
   Stage locates the [Evidence](../evidence.md) each one rests on.
5. `run_summaries`: an LLM summarises each chapter.
6. `run_embeddings`: summaries and knowledge objects are embedded into the
   [`VectorStore`](vectors.md).

Providers (the LLM, the embedders, the vector store) are passed in as keyword
arguments rather than built inside a Stage, so a consumer chooses them and a
test can substitute fakes. See
[ADR 0002](https://github.com/dworznik/booksmart/blob/main/docs/adr/0002-stages-are-the-unit-of-durability.md)
for the reasoning.

## What the extraction Stage reports

`run_extraction` returns these in `StageReport.counts`, and `booksmart runs show`
prints them:

| Count | Counts |
| --- | --- |
| `knowledge_objects` | Objects stored: located and Unlocated together. |
| `objects_located` | Objects with at least one Evidence span. |
| `objects_unlocated` | Objects none of whose quotes was located. |
| `quotes_not_found` | Quotes that could not be found in the chapter. |
| `quotes_ambiguous` | Quotes that match equally well in more than one place, and so are refused. |
| `objects_kept` | Objects stored under the id of one the book already had. |
| `objects_added` | Objects stored under a new id. |
| `objects_removed` | Objects the book had before whose ids are gone. |

An object can have Evidence and still add to the two quote counts, when only some
of its quotes were located. No share of Unlocated objects fails the Stage.

Ids can survive this Stage. An object whose Evidence overlaps that of an earlier
object keeps its id and `created_at`, and everything else about it is rewritten.
They survive a parse before it too, when `run_parse` produces exactly the text
the book already has and `run_structure` detects the same chapters and sections.
Otherwise those Stages delete the book's Evidence, so the extraction after them
has nothing to match and gives every object a new id. Vectors are untouched until
`run_embeddings` runs, so until then a search can return a kept object by its old
text. See
[ADR 0006](https://github.com/dworznik/booksmart/blob/main/docs/adr/0006-evidence-is-a-quote-booksmart-locates-itself.md),
[ADR 0007](https://github.com/dworznik/booksmart/blob/main/docs/adr/0007-a-knowledge-object-is-the-same-one-while-its-evidence-overlaps.md)
and [ADR 0008](https://github.com/dworznik/booksmart/blob/main/docs/adr/0008-a-re-parse-that-changes-nothing-keeps-evidence.md).

::: booksmart_core.stages
