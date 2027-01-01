"""Which ids survive when a book is extracted again (ADR 0007).

Driven through the extraction Stage over the synthetic book of
test_evidence_spans. An object is named here by its title, and what a test
asserts is the id stored under that title.
"""

import json
import uuid
from datetime import UTC, datetime

import pytest
from sqlalchemy import delete, select, update
from sqlalchemy.orm import Session, sessionmaker

from booksmart_core.extraction import EXTRACTION_SYSTEM_PROMPT
from booksmart_core.models import EvidenceSpan, KnowledgeObject
from booksmart_core.stages import run_extraction
from booksmart_core.storage import BookStorage

from .conftest import StubLLMProvider
from .test_evidence_spans import HARBOUR, MARKDOWN, Shelf, element

MOON = "The moon pulls the sea twice a day."
SUN = "The sun adds its own, smaller pull."
SPRING = "Spring tides come when the two line up."
NEAP = "Neap tides come when they do not."


class Extractions:
    """One book extracted again and again, each time with the given answer."""

    def __init__(self, shelf: Shelf, llm: StubLLMProvider) -> None:
        self.shelf = shelf
        self.llm = llm
        self.counts: tuple[int, int, int] = (0, 0, 0)

    def run(self, *chapters: list[dict[str, object]]) -> dict[str, uuid.UUID]:
        """Extract once. Returns the id under each title, and holds the report's
        kept, added and removed in ``counts``."""
        before = len(self.ids())
        self.llm.queue(EXTRACTION_SYSTEM_PROMPT, *(json.dumps(each) for each in chapters))
        report = self.shelf.extract(self.llm)
        kept, added, removed = (
            report.counts[f"objects_{fate}"] for fate in ("kept", "added", "removed")
        )
        ids = self.ids()
        assert kept + added == len(ids) == report.counts["knowledge_objects"]
        assert kept + removed == before
        self.counts = (kept, added, removed)
        return ids

    def ids(self) -> dict[str, uuid.UUID]:
        with self.shelf.session_factory() as session:
            rows = session.scalars(
                select(KnowledgeObject).where(KnowledgeObject.book_id == self.shelf.book_id)
            ).all()
            ids = {row.title: row.id for row in rows}
        assert len(ids) == len(rows), "a test names each object by a title of its own"
        return ids

    def date(self, created_at: datetime, *only: uuid.UUID) -> None:
        """Say when the book's objects were created: all of them, or only these."""
        with self.shelf.session_factory() as session:
            session.execute(
                update(KnowledgeObject)
                .where(KnowledgeObject.id.in_(only or self.ids().values()))
                .values(created_at=created_at)
            )
            session.commit()


@pytest.fixture()
def book(
    session_factory: sessionmaker[Session], storage: BookStorage, stub_llm: StubLLMProvider
) -> Extractions:
    shelf = Shelf(session_factory, storage)
    shelf.hold(MARKDOWN)
    return Extractions(shelf, stub_llm)


class TestAnObjectOnTheSamePlaceKeepsItsId:
    def test_the_same_answer_twice_keeps_every_id(self, book: Extractions) -> None:
        answer = [element("Moon", MOON), element("Spring", SPRING)], [element("Silt", HARBOUR)]
        first = book.run(*answer)
        assert book.counts == (0, 3, 0)

        assert book.run(*answer) == first
        assert book.counts == (3, 0, 0)
        assert book.shelf.span_count() == 3

    @pytest.mark.parametrize(
        ("before", "after"),
        [
            pytest.param(SPRING, "Spring tides come", id="shorter"),
            pytest.param("Spring tides come", SPRING, id="longer"),
            pytest.param("Spring tides come when", "come when the two line up", id="shifted"),
        ],
    )
    def test_a_second_quote_of_another_length_keeps_the_id(
        self, book: Extractions, before: str, after: str
    ) -> None:
        first = book.run([element("Spring", MOON, before)])

        # Only the second quote is returned, so only it can be what matches.
        assert book.run([element("Spring", after)]) == first
        assert book.counts == (1, 0, 0)

    def test_a_new_type_and_title_are_stored_under_the_old_id(self, book: Extractions) -> None:
        first = book.run([element("Moon", MOON)])

        second = book.run(
            [{**element("Lunar pull", MOON), "type": "Definition", "content": "Said anew."}]
        )

        assert second == {"Lunar pull": first["Moon"]}
        with book.shelf.session_factory() as session:
            row = session.get_one(KnowledgeObject, first["Moon"])
            assert (row.type, row.title, row.content) == ("Definition", "Lunar pull", "Said anew.")

    def test_a_kept_object_waits_to_be_embedded_again(self, book: Extractions) -> None:
        """Its vector was made from content that has been replaced."""
        first = book.run([element("Moon", MOON)])
        with book.shelf.session_factory() as session:
            session.execute(
                update(KnowledgeObject).values(
                    embedding_id=uuid.uuid4(), embedding_model="m", embedded_at=datetime.now(UTC)
                )
            )
            session.commit()

        assert book.run([element("Moon", MOON)]) == first
        with book.shelf.session_factory() as session:
            row = session.get_one(KnowledgeObject, first["Moon"])
            assert (row.embedding_id, row.embedding_model, row.embedded_at) == (None, None, None)

    def test_a_caller_may_hold_the_old_objects_in_the_same_session(
        self, book: Extractions, storage: BookStorage
    ) -> None:
        first = book.run([element("Moon", MOON)])
        book.llm.queue(EXTRACTION_SYSTEM_PROMPT, json.dumps([element("Anew", MOON)]))
        with book.shelf.session_factory() as session:
            held = session.get_one(KnowledgeObject, first["Moon"])
            assert len(held.evidence) == 1
            run_extraction(session, book.shelf.book_id, llm=book.llm, storage=storage)

        assert book.ids() == {"Anew": first["Moon"]}


class TestAnObjectOnAnotherPlaceIsAnotherObject:
    def test_one_gone_is_removed_and_one_new_is_added(self, book: Extractions) -> None:
        first = book.run([element("Moon", MOON), element("Spring", SPRING)])

        # The same title and type on other text is not the same object.
        second = book.run([element("Moon", MOON), element("Spring", NEAP)])

        assert book.counts == (1, 1, 1)
        assert second["Moon"] == first["Moon"]
        assert second["Spring"] not in first.values()

    def test_evidence_that_only_touches_is_no_overlap(self, book: Extractions) -> None:
        first = book.run([element("Moon", "The moo")])

        assert book.run([element("Moon", "n pulls")])["Moon"] != first["Moon"]
        assert book.counts == (0, 1, 1)

    def test_an_unlocated_object_gets_a_new_id_every_time(self, book: Extractions) -> None:
        answer = [element("Drift", "Continents wander freely.")]
        first = book.run(answer)

        assert book.run(answer)["Drift"] != first["Drift"]
        assert book.counts == (0, 1, 1)

    def test_new_chapters_end_every_identity(self, book: Extractions) -> None:
        answer = [element("Moon", MOON)], [element("Silt", HARBOUR)]
        first = book.run(*answer)
        book.shelf.other_chapters()

        second = book.run(*answer)

        assert book.counts == (0, 2, 2)
        assert not set(second.values()) & set(first.values())

    def test_objects_without_evidence_are_replaced_as_removed_and_added(
        self, book: Extractions
    ) -> None:
        """What a book extracted before Evidence existed looks like."""
        first = book.run([element("Moon", MOON)])
        with book.shelf.session_factory() as session:
            session.execute(delete(EvidenceSpan))
            session.commit()

        assert book.run([element("Moon", MOON)])["Moon"] != first["Moon"]
        assert book.counts == (0, 1, 1)

    def test_another_book_keeps_its_objects_and_lends_no_ids(
        self, book: Extractions, session_factory: sessionmaker[Session], storage: BookStorage
    ) -> None:
        first = book.run([element("Moon", MOON)])
        other_shelf = Shelf(session_factory, storage)
        other_shelf.hold(MARKDOWN)
        other = Extractions(other_shelf, book.llm)

        second = other.run([element("Moon", MOON)])

        assert other.counts == (0, 1, 0)
        assert second["Moon"] != first["Moon"]
        assert book.ids() == first


class TestWhoTakesAContestedId:
    def test_the_greater_overlap_takes_it(self, book: Extractions) -> None:
        first = book.run([element("Spring", SPRING)])

        second = book.run([element("Less", "Spring tides"), element("More", "when the two line up")])

        assert second["More"] == first["Spring"]
        assert second["Less"] != first["Spring"]
        assert book.counts == (1, 1, 0)

    def test_overlap_is_measured_over_all_spans_together(self, book: Extractions) -> None:
        first = book.run([element("Both", MOON, SPRING)])

        # Twenty characters in one place, against eleven and fourteen in two.
        second = book.run(
            [element("One", "when the two line up"), element("Two", "Spring tide", "The moon pulls")]
        )

        assert second["Two"] == first["Both"]

    def test_text_quoted_twice_in_one_object_counts_once(self, book: Extractions) -> None:
        first = book.run([element("Spring", SPRING)])

        # Twelve characters against fifteen; twenty-two if the shared ten counted twice.
        second = book.run(
            [element("Twice", "Spring tides", "ring tides"), element("Once", "the two line up")]
        )

        assert second["Once"] == first["Spring"]

    def test_a_tie_between_new_objects_goes_to_the_earlier_in_the_book(
        self, book: Extractions
    ) -> None:
        first = book.run([element("Spring", SPRING)])

        second = book.run([element("Later", "line"), element("Earlier", "ring")])

        assert second["Earlier"] == first["Spring"]
        assert book.counts == (1, 1, 0)

    def test_a_tie_on_identical_new_evidence_goes_to_the_one_returned_first(
        self, book: Extractions
    ) -> None:
        first = book.run([element("Moon", MOON)])

        second = book.run([element("Zenith", MOON), element("Apogee", MOON)])

        assert second["Zenith"] == first["Moon"]
        assert book.counts == (1, 1, 0)

    def test_a_tie_between_old_objects_goes_to_the_earlier_in_the_book(
        self, book: Extractions
    ) -> None:
        first = book.run([element("Later", "line"), element("Earlier", "ring")])

        second = book.run([element("Spring", SPRING)])

        assert second["Spring"] == first["Earlier"]
        assert book.counts == (1, 0, 1)

    def test_on_identical_evidence_the_one_created_first_wins(self, book: Extractions) -> None:
        ids = book.run([element("One", MOON), element("Two", MOON), element("Three", MOON)])
        oldest = max(ids.values())
        book.date(datetime(2026, 2, 1, tzinfo=UTC))
        book.date(datetime(2026, 1, 1, tzinfo=UTC), oldest)

        assert book.run([element("Only", MOON)])["Only"] == oldest

    def test_a_kept_object_was_still_created_when_it_first_was(self, book: Extractions) -> None:
        """Or an object would lose its seniority to one added after it."""
        book.run([element("Moon", MOON)])
        book.date(datetime(2026, 1, 1, tzinfo=UTC))

        kept = book.run([element("Moon", MOON)])["Moon"]

        with book.shelf.session_factory() as session:
            created_at = session.get_one(KnowledgeObject, kept).created_at
        # SQLite hands a datetime back without its zone.
        assert created_at.replace(tzinfo=UTC) == datetime(2026, 1, 1, tzinfo=UTC)

    def test_created_at_the_same_moment_the_lower_id_wins(self, book: Extractions) -> None:
        first = book.run([element("One", MOON), element("Two", MOON), element("Three", MOON)])
        book.date(datetime(2026, 1, 1, tzinfo=UTC))

        assert book.run([element("Only", MOON)])["Only"] == min(first.values())
        assert book.counts == (1, 0, 2)
