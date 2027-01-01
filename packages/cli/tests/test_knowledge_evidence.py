"""Evidence as a reader meets it: the book's own words under a knowledge object,
or the reason there are none.

Books are ingested through the CLI with the fake providers. What the fakes never
produce (two spans, an older prompt version) is written to the stored rows.
"""

import uuid
from collections.abc import Callable
from pathlib import Path

import pytest
from sqlalchemy import delete, select
from typer.testing import CliRunner

from booksmart_cli.main import app
from booksmart_cli.runtime import Runtime
from booksmart_core.models import Book, EvidenceSpan, KnowledgeObject
from booksmart_core.parsing import ExtractorReport, ParseResult
from booksmart_core.stages import run_parse, run_structure

# Wider than a terminal, and with what rich would rewrite if it were asked to
# render it: markup, an emoji code, a tab, a line break of the book's own.
FIRST = (
    "Call [bold]items[/bold] or items[0] :smile: and mind the\ttab, because this sentence "
    "runs on well past the edge of any terminal a test is likely to have.\nIt has two lines."
)
SECOND = "Deep modules hide complexity."
MARKDOWN = f"# Chapter One\n\n{FIRST}\n\nNot quoted.\n\n{SECOND}\n"

PREDATES = "extracted before Evidence existed"
PARSED_AGAIN = "parsed again since extraction"


class StubRouter:
    """Parses any document into the same text."""

    def __init__(self, markdown: str) -> None:
        self.markdown = markdown

    def extract(self, path: Path, file_format: str, log: object) -> ParseResult:
        return ParseResult(markdown=self.markdown, report=ExtractorReport(route="pdf"))


class Library:
    def __init__(self, runner: CliRunner, add: Callable[[str], str]) -> None:
        self.runner = runner
        self._add = add

    def add(self, name: str = "book") -> str:
        """An ingested book, its objects located."""
        return self._add(name)

    def run(self, *args: str) -> str:
        result = self.runner.invoke(app, list(args))
        assert result.exit_code == 0, result.stdout + result.stderr
        return result.stdout

    def prose(self, *args: str) -> str:
        """The output with the terminal's line wrapping undone."""
        return " ".join(self.run(*args).split())

    def object_id(self, book_id: str) -> str:
        with Runtime.load().session_factory() as session:
            found = session.scalars(
                select(KnowledgeObject.id).where(KnowledgeObject.book_id == uuid.UUID(book_id))
            ).first()
        assert found is not None
        return str(found)

    def parsed_file(self, book_id: str) -> Path:
        runtime = Runtime.load()
        with runtime.session_factory() as session:
            path = session.get_one(Book, uuid.UUID(book_id)).parsed_path
        assert path is not None
        return runtime.storage.resolve(path)

    def rest_on(self, object_id: str, markdown: str, *texts: str) -> None:
        """Give the object these stretches of the markdown, in this order."""
        with Runtime.load().session_factory() as session:
            obj = session.get_one(KnowledgeObject, uuid.UUID(object_id))
            assert obj.chapter_id is not None
            obj.evidence = [
                EvidenceSpan(
                    chapter_id=obj.chapter_id,
                    position=position,
                    start_char=markdown.index(text),
                    end_char=markdown.index(text) + len(text),
                )
                for position, text in enumerate(texts)
            ]
            session.commit()

    def strip(self, book_id: str, *, version: str | None = None, unlocated: bool = False) -> None:
        """Remove the book's Evidence, leaving its objects as described."""
        with Runtime.load().session_factory() as session:
            for obj in session.scalars(
                select(KnowledgeObject).where(KnowledgeObject.book_id == uuid.UUID(book_id))
            ):
                session.execute(
                    delete(EvidenceSpan).where(EvidenceSpan.knowledge_object_id == obj.id)
                )
                obj.unlocated = unlocated
                if version is not None:
                    obj.extraction_prompt_version = version
            session.commit()

    def parse_again(self, book_id: str, *, added: str = "") -> None:
        """What a re-parse leaves when nothing after the structure Stage ran."""
        runtime = Runtime.load()
        router = StubRouter(self.parsed_file(book_id).read_text(encoding="utf-8") + added)
        with runtime.session_factory() as session:
            run_parse(
                session,
                uuid.UUID(book_id),
                router=router,  # type: ignore[arg-type]
                storage=runtime.storage,
            )
            run_structure(session, uuid.UUID(book_id), storage=runtime.storage)


@pytest.fixture()
def library(
    runner: CliRunner,
    home: Path,
    tmp_path: Path,
    make_pdf: Callable[..., Path],
    add_book: Callable[..., str],
    ingest_book: Callable[[str], None],
) -> Library:
    def add(name: str) -> str:
        # The body differs by name, because a file is registered only once.
        book_id = add_book(make_pdf(tmp_path / f"{name}.pdf", f"All about {name}."))
        ingest_book(book_id)
        return book_id

    return Library(runner, add)


# --- knowledge show ----------------------------------------------------------


def test_show_prints_each_span_as_the_book_has_it(library: Library) -> None:
    book_id = library.add()
    object_id = library.object_id(book_id)
    library.parsed_file(book_id).write_text(MARKDOWN, encoding="utf-8")
    library.rest_on(object_id, MARKDOWN, FIRST, SECOND)

    shown = library.run("knowledge", "show", object_id)

    assert f"\n{FIRST}\n" in shown
    assert f"\n{SECOND}\n" in shown
    assert shown.index(FIRST) < shown.index(SECOND)
    assert "Not quoted." not in shown
    assert "source: chapter 1" in shown


def test_show_says_an_object_is_unlocated(library: Library) -> None:
    book_id = library.add()
    library.strip(book_id, unlocated=True)

    shown = library.prose("knowledge", "show", library.object_id(book_id))

    assert "Unlocated" in shown
    assert PREDATES not in shown and PARSED_AGAIN not in shown


def test_show_says_an_object_predates_evidence(library: Library) -> None:
    book_id = library.add()
    library.strip(book_id, version="2")

    shown = library.prose("knowledge", "show", library.object_id(book_id))

    assert PREDATES in shown
    assert f"`booksmart ingest {book_id}`" in shown
    assert "Unlocated" not in shown


def test_show_says_the_book_was_parsed_again(library: Library) -> None:
    book_id = library.add()
    library.parse_again(book_id, added="\nAnother line.\n")

    shown = library.prose("knowledge", "show", library.object_id(book_id))

    assert PARSED_AGAIN in shown
    assert f"`booksmart ingest {book_id}`" in shown
    assert "Unlocated" not in shown


def test_a_parse_into_the_same_text_leaves_nothing_to_report(library: Library) -> None:
    book_id = library.add()
    object_id = library.object_id(book_id)
    shown = library.run("knowledge", "show", object_id)
    assert "Evidence 1 of 1" in shown

    library.parse_again(book_id)

    assert library.run("knowledge", "show", object_id) == shown
    assert "Evidence" not in library.run("knowledge", "list", book_id)
    assert "Evidence" not in library.run("books", "list")


def test_show_survives_a_missing_parsed_file(library: Library) -> None:
    book_id = library.add()
    object_id = library.object_id(book_id)
    library.parsed_file(book_id).unlink()

    shown = library.prose("knowledge", "show", object_id)

    assert "source: chapter" in shown
    assert "text is unavailable" in shown


# --- the listings ------------------------------------------------------------


def test_listings_say_nothing_of_a_book_with_evidence(library: Library) -> None:
    book_id = library.add()

    assert "Evidence" not in library.run("knowledge", "list", book_id)
    assert "Evidence" not in library.run("books", "list")


def test_listings_say_nothing_of_unlocated_objects(library: Library) -> None:
    """Extracting again is no remedy the reader can count on."""
    book_id = library.add()
    library.strip(book_id, unlocated=True)

    assert "Evidence" not in library.run("knowledge", "list", book_id)
    assert "Evidence" not in library.run("books", "list")


@pytest.mark.parametrize("reason", [PREDATES, PARSED_AGAIN])
def test_listings_give_one_notice_per_book(library: Library, reason: str) -> None:
    book_id, located = library.add("one"), library.add("two")
    if reason == PREDATES:
        library.strip(book_id, version="2")
    else:
        library.parse_again(book_id, added="\nAnother line.\n")

    # Two objects, one notice.
    for listing in (["knowledge", "list", book_id], ["books", "list"]):
        shown = library.prose(*listing)
        assert shown.count(reason) == 1
        assert shown.count(f"booksmart ingest {book_id}") == 1
        assert f"booksmart ingest {located}" not in shown


def test_the_notice_is_about_the_book_whatever_the_list_is_filtered_to(library: Library) -> None:
    book_id = library.add()
    library.strip(book_id, version="2")

    shown = library.prose("knowledge", "list", book_id, "--type", "Principle")

    assert shown.count(PREDATES) == 1


# --- search ------------------------------------------------------------------


def test_search_output_does_not_depend_on_evidence(library: Library) -> None:
    book_id = library.add()
    before = library.run("search", "all", "deep modules")
    assert "Fake" in before  # a knowledge object is among the hits

    library.strip(book_id, version="2")

    assert library.run("search", "all", "deep modules") == before
