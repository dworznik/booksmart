# A knowledge object is the same one while its Evidence overlaps

> Amended by [ADR 0008](./0008-a-re-parse-that-changes-nothing-keeps-evidence.md):
> a re-parse ends every identity in the book only when it changes the text or the
> chapter tree.

The extraction Stage replaced a book's knowledge objects wholesale, each under
a fresh random id, so anything that held an id was orphaned by the next
extraction. Once an object has Evidence (ADR 0006) there is something to
recognise it by.

When a book is extracted again, a new object is the same one as the old object
whose Evidence overlaps its own, and it is stored under that object's id.

**Identity rests on Evidence and on nothing else.** Two objects of the same
book match when their Evidence shares at least one character in the same
chapter, measured over all of an object's spans together. Type, title and
content play no part. Each old object matches at most one new object, greatest
overlap first, and a tie goes to the earlier object in book order. Two old
objects may rest on identical Evidence (ADR 0006 allows it), and then book
order does not choose either: the one created first wins, then the lower id, so
the same inputs always give the same match.

**The id is carried, not computed.** It stays a random UUID. A matched object's
row is rewritten under its id with the new type, title, content and Evidence,
and keeps the time it was created, which the rule above reads.
An old object with no match is deleted, and a new object with no match gets a
new id.

This trades away three things, knowingly.

**A re-parse ends every identity in the book.** Evidence is deleted with its
chapter, so the extraction that follows a re-parse finds nothing to match and
every object gets a new id. A parser upgrade therefore changes every id of
every book it re-parses. Carrying identity across a re-parse would mean finding
each old span's text in the new markdown at the moment the old file is
replaced, a second locating pass whose failures nobody has measured. It can be
added later without another break.

**An Unlocated object never keeps its id.** It has no Evidence to match on.

**Identity is not stability.** Matching recognises an object; it does not make
a model return the same objects twice. The Stage report therefore counts
objects kept, added and removed by an extraction, and names none of them.

## Consequences

- Ids change once more, when the first extraction with Evidence replaces
  objects that have none. After that an id survives a re-extraction for as long
  as the model keeps resting an object on the same place.
- Nothing changes for vectors. The embeddings Stage already replaces a book's
  points wholesale, and a point names its object by id.
- Identity holds inside one book. Two editions, or one file uploaded twice, are
  different books and share no ids.
- Measured on one contemporary technical book, three extractions each on two
  models with nothing changed between them: identical Evidence paired 57% to
  65% of objects and any overlap 79% to 81%, against 36% to 48% for type and
  title. About a fifth of one extraction's objects had no counterpart in
  another. On identical Evidence the type differed in one pair of nine and the
  title in about half. No extraction rested two objects on overlapping text, so
  an overlap named at most one counterpart. Each object returned one quote in
  that measurement; how pairing behaves with several is not yet measured.

## Considered Options

- **An id derived from the book and the Evidence offsets** — rejected: the same
  place quoted a little longer or shorter is a different hash, and that is
  about a fifth of objects between two extractions.
- **Identity on type and title, or on Evidence and type together** — rejected:
  they pair half as many objects as Evidence does, and a model relabelling an
  object would end its identity.
- **Requiring identical offsets, or an overlap above a threshold** — rejected:
  most overlapping pairs are one span containing the other, and a threshold of
  one half would discard about half of them.
- **Keeping unmatched old objects, marked as gone** — rejected: every
  extraction would leave behind about a fifth of the one before it.
- **Reporting which objects changed** — rejected: with nothing changed but the
  run, the title differs in half the objects that rest on the same text, so the
  list would mostly describe chance.
