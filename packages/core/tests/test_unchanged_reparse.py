"""What parsing a book again leaves alone when its text has not changed (ADR 0008).

Driven through the Stage functions and the full Scope over the synthetic book of
test_evidence_spans, with a router that returns whatever text a test says the
parse produced.
"""

import json
import uuid
from datetime import UTC, datetime
from pathlib import Path

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from booksmart_core.evidence_state import EvidenceState, evidence_state
from booksmart_core.models import Book, Chapter, KnowledgeObject, Passage, Run, Section
from booksmart_core.runner import execute_run
from booksmart_core.stages import run_parse
from booksmart_core.storage import BookStorage
from booksmart_core.summaries import SUMMARY_SYSTEM_PROMPT

from .conftest import StubLLMProvider
from .test_evidence_spans import HARBOUR, MARKDOWN, Shelf, StubRouter, answer, element

MOON = "The moon pulls the sea twice a day."
ELEMENTS = [element("Moon", MOON)], [element("Silt", HARBOUR)]
LOCATED = {"Moon": [MOON], "Silt": [HARBOUR]}
STRIPPED: dict[str, list[str]] = {"Moon": [], "Silt": []}

# The same chapters on the same lines, over other words.
SAME_TREE = MARKDOWN.replace("twice a day", "two times daily")
# The same words, in a third chapter of their own.
OTHER_TREE = MARKDOWN.replace("Neap tides come", "# Neaps\n\nNeap tides come")


class Reparsed:
    """A book extracted once, then parsed again into whatever a test says."""

    def __init__(self, shelf: Shelf, llm: StubLLMProvider) -> None:
        self.shelf = shelf
        self.llm = llm

    def parse(self, markdown: str) -> None:
        with self.shelf.session_factory() as session:
            run_parse(
                session,
                self.shelf.book_id,
                router=StubRouter(markdown),  # type: ignore[arg-type]
                storage=self.shelf.storage,
            )

    def parsed_file(self) -> Path:
        with self.shelf.session_factory() as session:
            path = session.get_one(Book, self.shelf.book_id).parsed_path
        assert path is not None
        return self.shelf.storage.resolve(path)

    def ids(self) -> dict[str, uuid.UUID]:
        with self.shelf.session_factory() as session:
            return {row.title: row.id for row in session.scalars(select(KnowledgeObject))}

    def chapter_ids(self) -> list[uuid.UUID]:
        with self.shelf.session_factory() as session:
            return list(session.scalars(select(Chapter.id).order_by(Chapter.position)))


@pytest.fixture()
def book(
    session_factory: sessionmaker[Session], storage: BookStorage, stub_llm: StubLLMProvider
) -> Reparsed:
    shelf = Shelf(session_factory, storage)
    shelf.hold(MARKDOWN)
    answer(stub_llm, *ELEMENTS)
    shelf.extract(stub_llm)
    assert shelf.evidence() == LOCATED
    return Reparsed(shelf, stub_llm)


class TestTheParseStage:
    def test_the_same_text_leaves_the_file_and_the_evidence(self, book: Reparsed) -> None:
        before = book.parsed_file().stat()

        book.parse(MARKDOWN)

        after = book.parsed_file().stat()
        assert (after.st_mtime_ns, after.st_ino) == (before.st_mtime_ns, before.st_ino)
        assert book.shelf.evidence() == LOCATED

    @pytest.mark.parametrize(
        "markdown",
        [
            pytest.param(MARKDOWN.replace("twice", "thrice"), id="a word"),
            pytest.param(MARKDOWN + "\n", id="a trailing newline"),
            pytest.param(MARKDOWN.replace("day. The", "day.  The"), id="a space"),
            pytest.param(MARKDOWN.replace("\n", "\r\n"), id="line separators"),
        ],
    )
    def test_any_difference_removes_the_evidence(self, book: Reparsed, markdown: str) -> None:
        book.parse(markdown)

        assert book.shelf.span_count() == 0
        assert book.parsed_file().read_bytes() == markdown.encode()

    def test_line_separators_in_the_stored_file_count_too(self, book: Reparsed) -> None:
        """Reading it as text would turn them into the ones just parsed."""
        book.parsed_file().write_bytes(MARKDOWN.replace("\n", "\r\n").encode())

        book.parse(MARKDOWN)

        assert book.shelf.span_count() == 0
        assert book.parsed_file().read_bytes() == MARKDOWN.encode()

    def test_a_missing_file_is_changed_text(self, book: Reparsed) -> None:
        book.parsed_file().unlink()

        book.parse(MARKDOWN)

        assert book.shelf.evidence() == STRIPPED

    def test_a_file_that_is_not_text_is_changed_text(self, book: Reparsed) -> None:
        book.parsed_file().write_bytes(b"\xff\xfe\x00")

        book.parse(MARKDOWN)

        assert book.shelf.evidence() == STRIPPED


class TestTheStructureStage:
    def test_the_same_tree_keeps_its_rows_and_the_evidence(self, book: Reparsed) -> None:
        chapters = book.chapter_ids()
        book.parse(MARKDOWN)

        book.shelf.structure()

        assert book.chapter_ids() == chapters
        assert book.shelf.evidence() == LOCATED

    @pytest.mark.parametrize(
        "change",
        [
            pytest.param({"title": "Tide"}, id="title"),
            pytest.param({"kind": "front_matter"}, id="kind"),
            pytest.param({"source_line": 2}, id="line"),
            pytest.param({"sections": [Section(position=0, title="Springs")]}, id="section"),
        ],
    )
    def test_a_tree_detected_differently_is_replaced_and_ends_the_ids(
        self, book: Reparsed, change: dict[str, object]
    ) -> None:
        """What an older detector left for the same text."""
        ids, chapters = book.ids(), book.chapter_ids()
        with book.shelf.session_factory() as session:
            row = session.get_one(Chapter, chapters[0])
            for column, value in change.items():
                setattr(row, column, value)
            session.commit()

        book.parse(MARKDOWN)
        book.shelf.structure()

        assert not set(book.chapter_ids()) & set(chapters)
        assert book.shelf.evidence() == STRIPPED
        answer(book.llm, *ELEMENTS)
        book.shelf.extract(book.llm)
        assert not set(book.ids().values()) & set(ids.values())

    def test_changed_text_replaces_even_an_identical_tree(self, book: Reparsed) -> None:
        """A passage or a summary of the old text would otherwise outlive it."""
        chapters = book.chapter_ids()
        with book.shelf.session_factory() as session:
            session.add(
                Passage(
                    book_id=book.shelf.book_id,
                    chapter_id=chapters[0],
                    position=0,
                    start_char=0,
                    end_char=5,
                    source_location="chapter 1",
                    embedding_id=uuid.uuid4(),
                    embedding_model="m",
                    embedded_at=datetime.now(UTC),
                )
            )
            session.commit()

        book.parse(SAME_TREE)
        book.shelf.structure()

        assert len(book.chapter_ids()) == len(chapters)
        assert not set(book.chapter_ids()) & set(chapters)
        with book.shelf.session_factory() as session:
            assert session.scalars(select(Passage)).all() == []


class TestTheFullScope:
    def ingest(
        self, book: Reparsed, markdown: str, *chapters: list[dict[str, object]]
    ) -> tuple[int, int, int]:
        """Run every Stage. Returns the objects kept, added and removed."""
        answer(book.llm, *chapters)
        run_id = execute_run(
            book.shelf.session_factory,
            book.shelf.storage.resolve(""),
            book.shelf.book_id,
            router=StubRouter(markdown),  # type: ignore[arg-type]
        )
        with book.shelf.session_factory() as session:
            run = session.get_one(Run, run_id)
            assert run.status == "succeeded", run.error
            (counts,) = (stage.counts for stage in run.stages if stage.stage == "extraction")
            return counts["objects_kept"], counts["objects_added"], counts["objects_removed"]

    def test_the_same_text_keeps_every_located_id(self, book: Reparsed) -> None:
        ids = book.ids()

        assert self.ingest(book, MARKDOWN, *ELEMENTS) == (2, 0, 0)

        assert book.ids() == ids
        assert book.shelf.evidence() == LOCATED

    @pytest.mark.parametrize("markdown", [SAME_TREE, OTHER_TREE], ids=["same tree", "other tree"])
    def test_changed_text_ends_every_id(self, book: Reparsed, markdown: str) -> None:
        ids = book.ids()
        elements = [element("Pull", "The sun adds its own")], [element("Silt", HARBOUR)]
        if markdown == OTHER_TREE:
            elements = elements[0], [], elements[1]

        assert self.ingest(book, markdown, *elements) == (0, 2, 2)

        assert not set(book.ids().values()) & set(ids.values())

    def test_a_section_no_longer_summarised_forgets_its_old_summary(
        self, book: Reparsed
    ) -> None:
        """Its row outlives the Run now, so nothing else clears what it says of
        a summary and a vector that are gone."""
        markdown = "# Tides\n\n## Springs\n\nSpring tides come.\n\n# Harbours\n\nSilt.\n"

        def section(summary: str | None) -> tuple[uuid.UUID, tuple[object, ...]]:
            book.llm.queue(
                SUMMARY_SYSTEM_PROMPT,
                json.dumps({"chapter_summary": "Tides.", "section_summaries": [summary]}),
                json.dumps({"chapter_summary": "Harbours.", "section_summaries": []}),
            )
            self.ingest(book, markdown, [element("Spring", "Spring tides come.")], [])
            with book.shelf.session_factory() as session:
                row = session.scalars(select(Section)).one()
                return row.id, (
                    row.summary,
                    row.summary_model,
                    row.summary_prompt_version,
                    row.embedding_id,
                    row.embedding_model,
                    row.embedded_at,
                )

        first, written = section("Springs.")
        assert None not in written

        assert section(None) == (first, (None,) * 6)


def test_an_object_still_has_evidence_after_an_unchanged_parse(book: Reparsed) -> None:
    book.parse(MARKDOWN)

    with book.shelf.session_factory() as session:
        states = {evidence_state(row) for row in session.scalars(select(KnowledgeObject))}
    assert states == {EvidenceState.LOCATED}
