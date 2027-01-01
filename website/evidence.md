# Evidence

A **knowledge object** is one idea a book asserts, written down by a language
model that read one chapter. Its **Evidence** is the book's own text that the
idea rests on. `booksmart knowledge show` prints that text under the object, so
you can read the two side by side:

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

The book in the examples on this page is invented.

Each numbered piece is an **Evidence span**: one unbroken stretch of the book's
parsed text. An object has up to three, in the order they appear in the book,
and none counts for more than the others.

## booksmart finds it

The model is asked to copy out the words each idea rests on. It is not asked
where they are, and its copy is not taken on trust. booksmart searches for each
quote in the chapter the model was reading, and what it finds there becomes the
Evidence. The text you see is read from the book, not from the model's answer.

The search is strict:

- Differences of form are ignored: whitespace, letter case, typographic
  characters such as curly quotes, dashes and `…`, and the markdown markers for
  emphasis, code and headings.
- The words have to match. A quote that is only close is refused.
- A quote that matches equally well in two places is refused too, because
  booksmart cannot tell which one was meant.

The section named on the `source` line is the one the first Evidence span falls
in.

!!! warning "Located is not the same as supported"
    Evidence shows where the model pointed. It does not show that the object is
    right. The words are in the book, but booksmart does not check that they
    say what the object says. That judgement is yours, and Evidence is there so
    that you can make it.

## When an object has no Evidence

There are three reasons, and `knowledge show` says which one applies. Only the
first says anything about the model.

| Reason | What happened | What to do |
| --- | --- | --- |
| **Unlocated** | None of the model's quotes for the object could be located in its chapter. | Treat the object with care. It keeps its content, but there is no text to check it against. Extracting again may or may not locate it. |
| Extracted before Evidence existed | An older version of booksmart extracted the object and never asked for quotes. | Ingest the book again. |
| Parsed again since extraction | The book's text or its chapters came out different, so its Evidence was removed rather than left pointing into the wrong text. | Ingest the book again. |

To ingest the book again, run every Stage:

```console
$ booksmart ingest <book-id>
```

Nothing fills Evidence in afterwards by guessing. A book gains it only by being
extracted again. Until then its objects stay as they are, and search still finds
them. The [CLI reference](cli.md#evidence-in-the-output) shows what each case
looks like.

## What extracting a book again keeps

Extracting a book again replaces all its knowledge objects. A full `booksmart
ingest <book-id>` does it after parsing the book again. To redo it without
parsing, use the `extraction` Scope:

```console
$ booksmart ingest <book-id> --scope extraction
```

A new object is the same as an old one from the same chapter when their Evidence
overlaps, by even one character. Where several overlap, the greatest overlap
wins. The object **keeps its id**, so an id you saved still works. Its type,
title, content and Evidence are all rewritten, and may differ from before.

The rest changes:

- An old object that nothing matches is removed, and its id stops working.
- A new object that matches nothing gets a new id.
- An Unlocated object gets a new id every time, because it has no Evidence to
  match on.

Expect some objects to come and go even when nothing about the book or the
model has changed: a model does not return the same ideas twice. `booksmart runs
show` counts how many objects were kept, added and removed.

!!! note "When every id in a book ends"
    Ids last as long as the book's parsed text and its chapters stay the same. A
    full ingest parses the book again, and when that gives exactly the text and
    chapters the book already has, ids are kept as above. When either comes out
    different, as it can after a booksmart upgrade, the Evidence that objects
    are matched on is removed and every object gets a new id. If you hold on to
    ids, `--scope extraction` never parses the book.

    The first extraction that gives a book its Evidence has nothing to match, so
    it ends every id too.

## The decisions behind this

- [ADR 0006](https://github.com/dworznik/booksmart/blob/main/docs/adr/0006-evidence-is-a-quote-booksmart-locates-itself.md):
  Evidence is a quote booksmart locates itself.
- [ADR 0007](https://github.com/dworznik/booksmart/blob/main/docs/adr/0007-a-knowledge-object-is-the-same-one-while-its-evidence-overlaps.md):
  a knowledge object is the same one while its Evidence overlaps.
- [ADR 0008](https://github.com/dworznik/booksmart/blob/main/docs/adr/0008-a-re-parse-that-changes-nothing-keeps-evidence.md):
  a re-parse that changes nothing keeps Evidence.
