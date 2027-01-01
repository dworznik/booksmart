# A re-parse that changes nothing keeps Evidence

ADR 0006 has the parse Stage delete a book's Evidence, and ADR 0007 accepts
that a re-parse therefore ends every identity in the book. Both were written
with a changed text in mind. But the default `booksmart ingest <book-id>` runs
the full Scope, so it parses first even when nothing about the book or the
parser has changed. It then threw away offsets that were still right, and every
object got a new id for no reason a reader could see.

This amends both, and with them what ADR 0002 and ADR 0005 say of the two
Stages. **A re-parse ends the Evidence and the identities in a book
when it changes the text or the chapter tree, and not otherwise.** The matching
rule of ADR 0007 is untouched: it now has something to match after a full
ingest too.

**The parse Stage compares before it deletes.** When the parsed file already
holds exactly the text the parse produced, the Stage leaves the file and the
book's Evidence spans alone. In every other case it does what ADR 0006 says:
the spans are deleted, and that is committed, before the file is replaced. The
comparison is of bytes. Text that differs only in white space or line
separators is changed text, because offsets are all a span has. A missing or
unreadable file is changed text too.

**The structure Stage keeps a tree it would only write again.** Evidence goes
with its chapter, so rewriting identical rows would delete it all the same. The
Stage keeps the stored rows when what it detects is what they hold, in every
column detection writes: the titles, kinds, source lines and order of the
chapters and sections.

**It does so only for a book that has Evidence.** After a changed text the tree
often comes out the same, and its rows must still go, because the summaries and
passages that hang off them were made from the old text. Nothing would replace
those until later Stages ran, and a run can stop before they do. The parse Stage
has already recorded the answer: a book that still has Evidence has the text it
was located in. A book with none has nothing for the rows to keep.

That answer is about the text since the last extraction, and one sequence gets
past it. A run changes the text and stops before structure; the `extraction`
Scope is then run over the old chapter rows, which puts Evidence back; and the
new text happens to have the same headings on the same lines. The next full
ingest keeps those rows, and their chapter summaries are of the old text until
its summaries Stage has run. So are their passages, if the embeddings Stage of
that `extraction` Scope failed, until one succeeds. Both were already stale
before that ingest began,
the listing notices tell a reader in that state to run a full ingest and not the
`extraction` Scope, and the Evidence itself is right throughout. Closing it
would take a record of which text a tree was built from, which is more than
this is worth.

## Consequences

- The guarantee of ADR 0006 holds as it stands: a book has Evidence only for
  the file it was located in, wherever a run stops.
- A full ingest and the `extraction` Scope now keep ids alike when the text and
  the tree are the same. A parser upgrade ends the ids of the books whose text
  or tree it changes, and of no others.
- Replacing output wholesale is no longer the whole of why parse and structure
  are safe to re-run (ADR 0002). Each either replaces its output or finds that
  the replacement would be identical.
- A book's passages survive such a re-parse with its chapters, where ADR 0005
  has a re-parsed book hold none until its embeddings Stage runs again.
- A book with no Evidence, one whose objects are all Unlocated for instance,
  gets new chapter rows at every full ingest, as before. No id is lost by it.
- A chapter or section row can now outlive a full ingest, with the summary and
  embedding stamps of the Run before. The Stages that own those columns
  therefore write them all, and clear them for a section that no longer has a
  summary.

## Considered Options

- **Keeping an identical tree whatever became of the text** — rejected: search
  could return a passage cut from the old text at its offsets in the new one,
  for as long as the embeddings Stage had not run.
- **Recording a hash of the text an object was located in** — rejected: the
  parsed file is already there to compare with, and a second record of it can
  disagree.
- **Comparing after normalising white space** — rejected: it would keep offsets
  that no longer address the same characters.
- **Carrying identity across a changed text** — still rejected, for the reason
  ADR 0007 gives: it takes a second locating pass whose failures nobody has
  measured.
