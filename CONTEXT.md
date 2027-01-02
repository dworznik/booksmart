# booksmart

A pipeline that turns uploaded books into queryable knowledge: parsed text,
detected structure, LLM-extracted knowledge objects, summaries, and embeddings.

## Language

### Pipeline

**Stage**:
One unit of the ingestion pipeline (parse, structure, profile, extraction,
summaries, embeddings). The unit of durability and retry: a completed Stage
is permanent, and a failed Stage never undoes earlier Stages. Every Stage
replaces its own output wholesale, so re-running one is safe. Parse and
structure leave theirs alone when it would come out the same and Evidence
points into it (ADR 0008).
_Avoid_: step, phase, task

**Scope**:
The set of Stages a run executes (full, profile, extraction, embeddings).
Incremental Scopes reuse upstream Stage output.

**Run**:
The record of one pipeline execution over a book: its Scope, outcome, and
provenance (models, prompt versions, token spend). Created the moment
execution starts — there is no queued state. Owned by the Runner; Stages
never see it. Its spend is recorded twice over: once as the Run's totals, and
once per Stage, because the total can say what a book cost and never which
Stage to move to a cheaper model.
_Avoid_: job

**Stage report**:
What one Stage did — its token spend, what it got through, and how long it
took. A Stage returns one and the Runner keeps it beside the Run. Embedding
tokens are counted apart from completion tokens throughout, because they are
billed at a different rate and a single total cannot be costed.
_Avoid_: metrics, telemetry (this is provenance a consumer reads back, not a
stream anything watches)

**Runner**:
Whatever executes Stages in order and owns the Run record. Each consumer
brings its own; Stages and Runs are shared, Runners are not.
_Avoid_: worker, orchestrator

### Extraction

**Route**:
How one document is read, chosen by format and evidence: `epub`, `pdf`, or
`pdf-ocr`. One document takes exactly one Route and there is no second attempt
— a failing Route is a failing parse. Recorded on the book as `parser_used`,
readable against the `extraction_version` beside it.
_Avoid_: parser, backend, chain. (The `parse` Stage, `ParseResult` and the
`parsing` module are named for the *Stage* and keep those names; nothing that
serves or selects a Route is called a parser.)

**Extractor**:
What serves one Route. Takes a file, returns a GFM string and a report. May
build any intermediate representation it likes; none of it leaves the parsing
module (ADR 0003).

**Code rule**:
A named predicate that identifies a carrier of code in one format — a `<pre>`
element, a monospace font family, a class of table row. A block records which
rule produced it, and nothing else: a rule either matched or it did not, so
there is no confidence attached to one.

**Declared navigation**:
The chapter tree a container states for itself — a PDF's bookmark outline, an
EPUB's `toc.ncx` or nav document. It is the publisher's own answer to what the
chapters are, so an Extractor reads it in preference to inferring one, and
infers only where there is nothing to read. It answers *structure* and never
reading order, which is the spine's answer and the spine's alone.
_Avoid_: table of contents — that is the authored one a consumer scores
against. Each format's own name for its copy is right where that format is
what is being discussed (a PDF **outline**, an EPUB **NCX** or **nav
document**); Declared navigation is the term for the thing they are both
instances of, and the only one that fits a rule spanning routes.

**Decline**:
An Extractor's report that a signal it needs is not reliable for this document,
with the reason. A declining Extractor still produces a full artifact; it
simply claims nothing it cannot support — no fences where the code signal is
absent, no headings where the structure signal is. Code and structure decline
independently, because they rest on different evidence. Declining is not
failing: the book ingests, and the reason is recorded where the gate can ratchet
it (ADR 0003).
_Avoid_, **for a decline**: skip, fallback, low confidence. (A *skipped* spine
document is a different thing — furniture that was read and discarded, not a
signal that was refused.)

### Knowledge

**Knowledge object**:
One idea a book asserts, stated in the book's own terms and typed as one of a
fixed set of kinds (a Practice, a Principle, a Tradeoff and so on). Written by a
model reading one chapter, and resting on Evidence in that chapter. An idea
with no text behind it is not a knowledge object; a synthesis of a whole
chapter belongs in the chapter's summary.
_Avoid_: claim, fact, insight, note

**Evidence**:
The book's own text that a knowledge object rests on, found by booksmart in the
chapter the object came from and never taken on the model's word (ADR 0006).
One to three Evidence spans. An object keeps its identity across extractions
for as long as its Evidence overlaps (ADR 0007).
_Avoid_: citation, source, provenance (that is the model and prompt an object
records), grounding

**Evidence span**:
One contiguous stretch of the parsed markdown within an object's Evidence,
addressed the way a Passage is. Spans of one object are equal and held in book
order. What the model returns is a *quote*; it becomes a span only once it has
been located, and "quote" is never used for located text.
_Avoid_: run (a Run is an execution of the pipeline), passage (a Passage is a
different record), excerpt, snippet

**Unlocated**:
Said of a knowledge object none of whose quotes could be found in its chapter.
It is kept with its content and has no Evidence. Not said of an object that has
no Evidence for another reason: one extracted before Evidence existed, or one
whose book was parsed again since, into other text or other chapters.
_Avoid_: declined (a Decline is an Extractor's), dropped, unsupported,
ungrounded, unverified

### Model providers

**Provider**:
An adapter for one vendor's model API (LLM completion or embedding), selected
by configuration. The pipeline talks to providers, never to vendors directly.

**Limit**:
A provider-declared fact about its vendor's API — maximum batch size, maximum
output tokens, which reasoning efforts a model accepts, embedding dimensions.
Not configurable; violating one is a booksmart bug.
_Avoid_: capability, constraint, cap

**Preference**:
A user choice about how to use a provider — which model, reasoning effort,
provider selection itself. Set per deployment and validated against Limits
before any call is made.
_Avoid_: setting, option, knob

**Preference Snapshot**:
The Preferences resolved once when a run is triggered and carried with the
run, so every step of a durable run behaves consistently regardless of
config changes or deploys that happen mid-run. Limits are never snapshotted;
they are enforced live.

### Retrieval

**Passage**:
A window of the book's own text — a contiguous run of the parsed markdown, cut
at paragraph boundaries inside one section and sized to about one idea. The
only embedded record whose words are the book's rather than a model's account
of them. Embedding passages is a Preference, off by default, and a search
returns them only when it names them (ADR 0005).
_Avoid_: chunk (it names the cutting, not the thing), snippet (that is the
shortened text a result is displayed with), excerpt, paragraph (a passage is
usually several)

**Dense vector**:
What an embedding Provider returns for a text: a fixed-size array of floats
compared by cosine similarity. Carries meaning, not words — it matches a
paraphrase and misses an unfamiliar proper noun.

**Sparse vector**:
The lexical counterpart, computed locally rather than by a vendor: term ids
with weights, one entry per word the text actually contains. Matches the
words, not the meaning. Stored beside the dense vector on the same point,
never instead of it.

**Recipe**:
A sparse model plus the parameters it ran with (for BM25: k, b, avg_len,
language). The unit the collection is locked to, because the parameters
change every term weight — a Recipe is what a sparse model *is*, and a bare
model name does not identify one.
_Avoid_: sparse model name (it is not enough to identify the weighting)

**Model lock**:
The collection metadata recording the embedding model (ADR 0001) and the
sparse Recipe (ADR 0004) it was created for, and the refusal to read or
write it under any other. Changing either takes a Rebuild.

**Rebuild**:
Dropping the vector collection and then running the embeddings Scope for every
book that has a successful Run, one Run per book. It moves the whole corpus to
the configured embedding model and Recipe, whether or not the Model lock
matches them, and it is also how a changed passages Preference reaches every
book at once. It always starts over: a book it did not finish is finished by a
Run of its own.
_Avoid_: re-ingest (nothing is parsed or extracted again), migration, starting
the collection again

**Hybrid search**:
The default: retrieve by Dense vector and by Sparse vector independently,
then merge the two rankings. Finds both the paraphrase and the exact term.
_Avoid_: semantic search (it names only the dense half)

**Fusion**:
How the two rankings are merged — Reciprocal Rank Fusion, which scores each
record by the sum of 1/(rank + k) over the branches it appeared in. Reads
positions, never scores, so the two branches need no common scale.

**Fused score**:
What Fusion produces. Describes how well the two rankings agreed, not how
close anything is; comparable within one result set and meaningless across
queries. Never call it a similarity — a Fused score of 1.0 and a cosine of
1.0 are unrelated facts.

**Branch**:
One side of a Hybrid search: the dense Branch or the sparse Branch. Filters
apply per Branch, never once at the root, and each Branch fetches at least
limit + offset candidates.
