# Evidence is a quote booksmart locates itself

> Amended by [ADR 0008](./0008-a-re-parse-that-changes-nothing-keeps-evidence.md):
> the parse Stage leaves a book's Evidence alone when the text it produces is the
> text the book already has.

A knowledge object recorded where it came from only as far as the model said:
a section index the model chose, an optional page and paragraph it was told
never to guess, and a confidence it reported about itself. Nothing checked any
of it, so an object could not be traced to the sentence it rests on, and a
reader had no way to tell an idea the book states from one the model supplied.

Extraction asks the model for the book's own words with every object, and
booksmart finds those words in the chapter itself. What it finds is the
object's Evidence: one to three Evidence spans, each a contiguous stretch of
the parsed markdown.

Four choices here are not the obvious ones.

**The model returns a verbatim quote, and never a location.** No offsets, no
line numbers, no start-and-end anchors, and no vendor citation feature. A quote
costs output tokens, and it is the one form whose failure is visible: the
string is in the chapter or it is not. It is also the only form that works the
same on every Provider with a prompt and plain JSON. Each quote is one unbroken
stretch. An idea whose support sits in separate places returns separate quotes,
up to three, and booksmart never repairs a quote that joins sentences or elides
with an ellipsis. An element that returns no quote is dropped with a reason,
like any element missing a required field: an idea with no text behind it is
not a knowledge object.

**Located means contained, on a fixed ladder, in exactly one place.** Each
quote is searched in the chapter text the model was shown and nowhere else, in
five tiers tried in order: exact, whitespace folded, typography folded (quotes,
dashes, the ellipsis character, NFKC), markdown markers dropped, case folded.
The first tier that matches wins, and the span recorded is the matched stretch
of the markdown as it stands. There is no fuzzy tier and no similarity
threshold. A quote that matches in two places at its winning tier is not
located, because a pointer that may be the wrong occurrence is worse than none.
The ladder carries a version, recorded on the Run beside the prompt versions,
because two shares of located objects mean the same thing only under the same
rule.

**An object whose quotes cannot be found is kept, and marked Unlocated.** It
keeps its content and loses only the pointer. The text the model returned is
not stored, the model is not asked again, and no share of Unlocated objects
fails the Stage; the Stage report counts objects, objects located and
unlocated, and quotes not found or ambiguous. An object with several quotes
keeps the spans that were found and is Unlocated only when none was.

**Evidence is offsets, deleted with its chapter.** An Evidence span is a row of
its own holding two character offsets into the parsed markdown and no text, as
a Passage does (ADR 0005), so `Book.parsed_path` stays the one place a book's
words live. The span belongs to a chapter and goes when the chapter goes, and
the structure Stage that follows every re-parse deletes the book's chapters.
That alone does not keep a stale offset from being read. The parse Stage
replaces the file and commits on its own, before structure runs, so a run that
stops between the two would leave old offsets pointing into new text. The parse
Stage therefore deletes the book's Evidence, and commits that, before it
replaces the file. From then on a book has Evidence only for the file it was
located in. The object itself survives a re-parse, as it does today, with no
Evidence until the book is extracted again.

## Consequences

- The model is no longer asked for `section_index`, `page` or `paragraph`. An
  object's section is the one its first Evidence span, in book order, falls in,
  and `source_location` is built from that. An Unlocated object sits in its
  chapter and names no section. The `page` and `paragraph` columns stay and are
  no longer written.
- Evidence spans are equal and held in book order; the model marks none as the
  main one. Two objects may rest on the same or overlapping text.
- Three kinds of object have no Evidence, and a reader is told which: one
  extracted before Evidence existed (told apart by its recorded extraction
  prompt version, which this change bumps), one whose book was parsed again
  since extraction, and an Unlocated one. Only the third says anything about
  the model. A book gains Evidence by being extracted again; nothing backfills
  it by guessing.
- `booksmart knowledge show` prints each Evidence span's text, read from the
  parsed markdown. Search results do not.
- Measured on one contemporary technical book with two models: 98% and 100% of
  verbatim quotes were located, 96% and 99.5% of them exactly, none in two
  places, and none was found in a different chapter of the same book. Every
  miss was separate sentences joined into one quote. Where the model had also
  picked a section, it agreed with the located text about 96% of the time. That
  book has little fenced code, so nothing yet says how listings and tables
  behave.

## Considered Options

- **Line numbers or offsets from the model** — rejected: a wrong answer is a
  valid pointer to the wrong place, and nothing reveals it. Offsets from a model
  are the one form with published evidence of frequent failure.
- **Start and end anchors** — rejected: the cheapest form to return and the
  weakest to find; an anchor is short enough to repeat within a chapter.
- **A vendor's citation feature** — rejected: it exists on some Providers only,
  and it guarantees a valid pointer without guaranteeing the right one.
- **Accepting a near match above a similarity threshold** — rejected: a quote
  edited to reverse its meaning still scores near the top of any such scale. A
  fuzzy score is not a location.
- **Taking the first of several matches, or letting a model-picked section
  break the tie** — rejected: published pipelines that take the first match
  point at the wrong occurrence a few percent of the time, and the tie-break
  would keep a model field for this case alone.
- **Dropping an object that cannot be located, or asking the model again** —
  rejected: the idea may be sound and only the quote mangled, and a second call
  costs a chapter's tokens to recover about one object in a hundred.
- **Storing the quote's text on the row** — rejected for the reason ADR 0005
  gives: a second authoritative copy of the book.
- **Deleting a book's objects on a re-parse** — rejected: simpler to explain,
  and it would empty a book's search results until the next extraction.
- **Relying on the chapter cascade alone to remove Evidence** — rejected: it
  holds only when the structure Stage commits, and Stages commit one at a time
  (ADR 0002). Passages rely on it today and have that window; closing it for
  them is a separate change.
- **Stamping each span with a hash of the file and checking it on every read**
  — rejected: every reader would have to remember the check, where a delete
  needs remembering once.
