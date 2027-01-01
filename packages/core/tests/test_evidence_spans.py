"""Evidence as the extraction Stage stores it, and as a re-parse removes it.

Driven through the Stage functions over a synthetic parsed markdown, with the
model's responses queued on the stub. Offsets are asserted by slicing the
markdown the way a reader would, never by repeating the arithmetic.
"""

import json
import uuid
from pathlib import Path

import pytest
from sqlalchemy import select, update
from sqlalchemy.orm import Session, sessionmaker

from booksmart_core.evidence_state import EvidenceState, evidence_state
from booksmart_core.extraction import EXTRACTION_SYSTEM_PROMPT
from booksmart_core.fakes import FakeLLMProvider
from booksmart_core.llm import LLMProvider
from booksmart_core.models import Base, Book, Chapter, EvidenceSpan, KnowledgeObject, Section
from booksmart_core.parsing import ExtractorReport, ParseResult
from booksmart_core.stages import StageReport, run_extraction, run_parse, run_structure
from booksmart_core.storage import BookStorage

from .conftest import StubLLMProvider, store_book

MARKDOWN = """\
# Tides

The moon pulls the sea twice a day. The sun adds its own, smaller pull.

Spring tides come when the two line up.

Neap tides come when they do not.

# Harbours

A harbour silts up when nobody dredges it.
"""

HARBOUR = "A harbour silts up when nobody dredges it."


def element(title: str, *quotes: str) -> dict[str, object]:
    return {
        "type": "Principle",
        "title": title,
        "content": f"All about {title}.",
        "summary": f"{title}, in short.",
        "confidence": 0.9,
        "quotes": list(quotes),
    }


class Shelf:
    """One registered book and the Stages a test drives over it."""

    def __init__(self, session_factory: sessionmaker[Session], storage: BookStorage) -> None:
        self.session_factory = session_factory
        self.storage = storage
        self.book_id = uuid.UUID(
            store_book(
                session_factory,
                storage,
                title="Tides",
                author="Nobody",
                filename="tides.pdf",
                content=b"%PDF-synthetic",
            )
        )

    def hold(self, markdown: str) -> None:
        """Give the book this parsed markdown, and the chapters it has."""
        with self.session_factory() as session:
            book = session.get_one(Book, self.book_id)
            book.parsed_path = str(self.storage.save_parsed(self.book_id, markdown))
            session.commit()
        self.structure()

    def structure(self) -> None:
        with self.session_factory() as session:
            run_structure(session, self.book_id, storage=self.storage)

    def other_chapters(self) -> None:
        """Replace the chapters, as when the ones stored were detected otherwise."""
        with self.session_factory() as session:
            session.execute(update(Chapter).values(title="Detected otherwise"))
            session.commit()
        self.structure()

    def extract(self, llm: LLMProvider) -> StageReport:
        with self.session_factory() as session:
            return run_extraction(session, self.book_id, llm=llm, storage=self.storage)

    def markdown(self) -> str:
        with self.session_factory() as session:
            path = session.get_one(Book, self.book_id).parsed_path
        assert path is not None
        return self.storage.resolve(path).read_text(encoding="utf-8")

    def evidence(self) -> dict[str, list[str]]:
        """Each object's title, with the text its spans address, in position order."""
        markdown = self.markdown()
        with self.session_factory() as session:
            return {
                row.title: [markdown[s.start_char : s.end_char] for s in row.evidence]
                for row in session.scalars(
                    select(KnowledgeObject).where(KnowledgeObject.book_id == self.book_id)
                )
            }

    def origins(self) -> dict[str, tuple[str | None, str | None, str]]:
        """Each object's title, with its chapter's title, its section's, and its
        source location."""
        with self.session_factory() as session:
            return {
                title: (chapter, section, location)
                for title, chapter, section, location in session.execute(
                    select(
                        KnowledgeObject.title,
                        Chapter.title,
                        Section.title,
                        KnowledgeObject.source_location,
                    )
                    .outerjoin(Chapter, KnowledgeObject.chapter_id == Chapter.id)
                    .outerjoin(Section, KnowledgeObject.section_id == Section.id)
                )
            }

    def unlocated(self) -> set[str]:
        with self.session_factory() as session:
            return set(
                session.scalars(select(KnowledgeObject.title).where(KnowledgeObject.unlocated))
            )

    def everything_stored(self) -> str:
        """Every value of every row in the database."""
        with self.session_factory() as session:
            return "\n".join(
                str(tuple(row))
                for table in Base.metadata.sorted_tables
                for row in session.execute(table.select())
            )

    def span_count(self) -> int:
        with self.session_factory() as session:
            return len(session.scalars(select(EvidenceSpan)).all())


@pytest.fixture()
def shelf(session_factory: sessionmaker[Session], storage: BookStorage) -> Shelf:
    return Shelf(session_factory, storage)


def answer(llm: StubLLMProvider, *chapters: list[dict[str, object]]) -> None:
    llm.queue(EXTRACTION_SYSTEM_PROMPT, *(json.dumps(elements) for elements in chapters))


class TestSpansAddressTheParsedMarkdown:
    def test_each_quote_becomes_a_span_in_its_own_chapter(
        self, shelf: Shelf, stub_llm: StubLLMProvider
    ) -> None:
        shelf.hold(MARKDOWN)
        answer(
            stub_llm,
            [element("Pull", "The moon pulls the sea twice a day.")],
            [element("Silt", HARBOUR)],
        )

        shelf.extract(stub_llm)

        assert shelf.evidence() == {
            "Pull": ["The moon pulls the sea twice a day."],
            "Silt": [HARBOUR],
        }
        assert shelf.unlocated() == set()

    @pytest.mark.parametrize("separator", ["\u2028", "\u2029", "\x0b", "\x0c", "\x85"])
    def test_offsets_survive_other_line_separators(
        self, shelf: Shelf, stub_llm: StubLLMProvider, separator: str
    ) -> None:
        markdown = MARKDOWN.replace("day. The", f"day.{separator}The").replace(
            "up.\n\nNeap", f"up.{separator}{separator}Neap"
        )
        shelf.hold(markdown)
        answer(
            stub_llm,
            [element("Neap", "Neap tides come when they do not.")],
            [element("Silt", HARBOUR)],
        )

        shelf.extract(stub_llm)

        assert shelf.evidence() == {
            "Neap": ["Neap tides come when they do not."],
            "Silt": [HARBOUR],
        }

    def test_spans_are_held_in_book_order(self, shelf: Shelf, stub_llm: StubLLMProvider) -> None:
        shelf.hold(MARKDOWN)
        answer(
            stub_llm,
            [element("Both", "Neap tides come", "The moon pulls", "Spring tides come")],
        )

        shelf.extract(stub_llm)

        assert shelf.evidence()["Both"] == [
            "The moon pulls",
            "Spring tides come",
            "Neap tides come",
        ]

    def test_two_objects_may_rest_on_the_same_text(
        self, shelf: Shelf, stub_llm: StubLLMProvider
    ) -> None:
        shelf.hold(MARKDOWN)
        answer(stub_llm, [element("One", "The moon pulls"), element("Two", "The moon pulls")])

        shelf.extract(stub_llm)

        assert shelf.evidence() == {"One": ["The moon pulls"], "Two": ["The moon pulls"]}

    def test_the_fake_provider_rests_every_object_on_its_chapter(self, shelf: Shelf) -> None:
        """What a consumer trying the pipeline without keys sees."""
        shelf.hold(MARKDOWN)

        report = shelf.extract(FakeLLMProvider())

        assert report.counts["knowledge_objects"] == 2
        assert report.counts["objects_located"] == 2
        assert shelf.span_count() == 2


class TestQuotesThatAreNotLocated:
    def test_an_object_with_no_quote_found_is_kept_and_unlocated(
        self, shelf: Shelf, stub_llm: StubLLMProvider
    ) -> None:
        shelf.hold(MARKDOWN)
        answer(stub_llm, [element("Drift", "Continents wander freely.")])

        report = shelf.extract(stub_llm)

        assert shelf.evidence() == {"Drift": []}
        assert shelf.unlocated() == {"Drift"}
        [line] = [line for line in report.log_lines if "Unlocated" in line and "Drift" in line]
        assert "chapter 1" in line
        assert "Continents wander" not in "\n".join(report.log_lines)
        assert "Continents wander" not in shelf.everything_stored()

    def test_an_object_with_one_quote_found_keeps_it_and_is_not_unlocated(
        self, shelf: Shelf, stub_llm: StubLLMProvider
    ) -> None:
        shelf.hold(MARKDOWN)
        answer(stub_llm, [element("Pull", "Continents wander freely.", "The moon pulls")])

        shelf.extract(stub_llm)

        assert shelf.evidence() == {"Pull": ["The moon pulls"]}
        assert shelf.unlocated() == set()

    def test_a_quote_from_another_chapter_is_not_located(
        self, shelf: Shelf, stub_llm: StubLLMProvider
    ) -> None:
        shelf.hold(MARKDOWN)
        answer(stub_llm, [element("Silt", HARBOUR)])

        shelf.extract(stub_llm)

        assert shelf.unlocated() == {"Silt"}
        assert shelf.span_count() == 0

    def test_an_element_without_quotes_costs_only_itself(
        self, shelf: Shelf, stub_llm: StubLLMProvider
    ) -> None:
        shelf.hold(MARKDOWN)
        answer(stub_llm, [element("Bare"), element("Pull", "The moon pulls")])

        report = shelf.extract(stub_llm)

        assert shelf.evidence() == {"Pull": ["The moon pulls"]}
        assert any("dropped element" in line and "quotes" in line for line in report.log_lines)

    def test_the_first_three_of_four_quotes_are_kept_with_a_warning(
        self, shelf: Shelf, stub_llm: StubLLMProvider
    ) -> None:
        shelf.hold(MARKDOWN)
        answer(
            stub_llm,
            [
                element(
                    "Many",
                    "Neap tides come",
                    "Spring tides come",
                    "The sun adds",
                    "The moon pulls",
                )
            ],
        )

        report = shelf.extract(stub_llm)

        assert shelf.evidence()["Many"] == ["The moon pulls", "The sun adds", "Spring tides come"]
        [line] = [line for line in report.log_lines if "warning" in line]
        assert "chapter 1" in line and "Many" in line and "4 quotes" in line

    def test_a_quote_returned_twice_is_one_span(
        self, shelf: Shelf, stub_llm: StubLLMProvider
    ) -> None:
        shelf.hold(MARKDOWN)
        answer(stub_llm, [element("Pull", "The moon pulls", "The moon pulls")])

        shelf.extract(stub_llm)

        assert shelf.evidence() == {"Pull": ["The moon pulls"]}


SECTIONED = """\
# Tides

The sea is never still.

## Spring

The sun and moon line up.

## Neap

The sun and moon disagree.

# Harbours

## Silt

A harbour silts up when nobody dredges it.
"""


class TestAnObjectsSectionIsWhereItsEvidenceIs:
    def test_a_span_inside_a_section_names_that_section(
        self, shelf: Shelf, stub_llm: StubLLMProvider
    ) -> None:
        shelf.hold(SECTIONED)
        answer(
            stub_llm,
            [element("Aligned", "The sun and moon line up.")],
            [element("Silting", HARBOUR)],
        )

        shelf.extract(stub_llm)

        assert shelf.origins() == {
            "Aligned": ("Tides", "Spring", "chapter 1: Tides > Spring"),
            "Silting": ("Harbours", "Silt", "chapter 2: Harbours > Silt"),
        }

    def test_a_span_before_the_first_section_names_the_chapter_only(
        self, shelf: Shelf, stub_llm: StubLLMProvider
    ) -> None:
        shelf.hold(SECTIONED)
        answer(stub_llm, [element("Restless", "The sea is never still.")])

        shelf.extract(stub_llm)

        assert shelf.origins() == {"Restless": ("Tides", None, "chapter 1: Tides")}

    def test_the_earlier_of_two_sections_wins_whatever_order_they_were_quoted_in(
        self, shelf: Shelf, stub_llm: StubLLMProvider
    ) -> None:
        shelf.hold(SECTIONED)
        answer(
            stub_llm,
            [element("Both", "The sun and moon disagree.", "The sun and moon line up.")],
        )

        shelf.extract(stub_llm)

        assert shelf.origins() == {"Both": ("Tides", "Spring", "chapter 1: Tides > Spring")}

    def test_an_unlocated_object_names_its_chapter_and_no_section(
        self, shelf: Shelf, stub_llm: StubLLMProvider
    ) -> None:
        shelf.hold(SECTIONED)
        answer(stub_llm, [element("Drift", "Continents wander freely.")])

        shelf.extract(stub_llm)

        assert shelf.unlocated() == {"Drift"}
        assert shelf.origins() == {"Drift": ("Tides", None, "chapter 1: Tides")}

    def test_a_quoted_heading_is_in_the_section_it_opens(
        self, shelf: Shelf, stub_llm: StubLLMProvider
    ) -> None:
        shelf.hold(SECTIONED)
        answer(stub_llm, [element("Heading", "## Neap")])

        shelf.extract(stub_llm)

        assert shelf.origins() == {"Heading": ("Tides", "Neap", "chapter 1: Tides > Neap")}

    @pytest.mark.parametrize("separator", ["\r\n", "\u2028", "\x0c"])
    def test_sections_are_found_past_other_line_separators(
        self, shelf: Shelf, stub_llm: StubLLMProvider, separator: str
    ) -> None:
        shelf.hold(SECTIONED.replace("\n", separator))
        answer(
            stub_llm,
            [element("Aligned", "The sun and moon line up.")],
            [element("Silting", HARBOUR)],
        )

        shelf.extract(stub_llm)

        assert {title: section for title, (_, section, _) in shelf.origins().items()} == {
            "Aligned": "Spring",
            "Silting": "Silt",
        }

    def test_what_the_model_says_about_the_place_is_ignored(
        self, shelf: Shelf, stub_llm: StubLLMProvider
    ) -> None:
        """A model that answers the older prompt costs nothing and decides nothing."""
        shelf.hold(SECTIONED)
        guess = {"section_index": 1, "page": 4, "paragraph": "the second"}
        answer(stub_llm, [element("Aligned", "The sun and moon line up.") | guess])

        report = shelf.extract(stub_llm)

        assert shelf.origins() == {"Aligned": ("Tides", "Spring", "chapter 1: Tides > Spring")}
        assert not any("dropped" in line for line in report.log_lines)
        with shelf.session_factory() as session:
            row = session.scalars(select(KnowledgeObject)).one()
            assert (row.page, row.paragraph) == (None, None)


class TestTheStageReport:
    def test_it_counts_objects_and_refused_quotes(
        self, shelf: Shelf, stub_llm: StubLLMProvider
    ) -> None:
        shelf.hold(MARKDOWN)
        answer(
            stub_llm,
            [
                element("Found", "The moon pulls", "Continents wander freely."),
                element("Ambiguous", "tides come when"),
                element("Missing", "Continents wander freely."),
            ],
            [element("Silt", HARBOUR)],
        )

        report = shelf.extract(stub_llm)

        assert dict(report.counts) == {
            "knowledge_objects": 4,
            "objects_located": 2,
            "objects_unlocated": 2,
            "quotes_not_found": 2,
            "quotes_ambiguous": 1,
            "objects_kept": 0,
            "objects_added": 4,
            "objects_removed": 0,
        }

    def test_the_model_is_called_once_per_chapter_whatever_was_located(
        self, shelf: Shelf, stub_llm: StubLLMProvider
    ) -> None:
        shelf.hold(MARKDOWN)
        answer(stub_llm, [element("Drift", "Continents wander freely.")], [element("Silt", HARBOUR)])

        shelf.extract(stub_llm)

        assert len(stub_llm.calls) == 2

    def test_running_the_stage_twice_leaves_one_set(
        self, shelf: Shelf, stub_llm: StubLLMProvider
    ) -> None:
        shelf.hold(MARKDOWN)
        for _ in range(2):
            answer(stub_llm, [element("Pull", "The moon pulls")], [element("Silt", HARBOUR)])
            shelf.extract(stub_llm)

        assert shelf.evidence() == {"Pull": ["The moon pulls"], "Silt": [HARBOUR]}
        assert shelf.span_count() == 2


class StubRouter:
    """Stands in for the format router: the Stage under test is what happens to
    the markdown a parse returns, not how a document becomes one."""

    def __init__(self, markdown: str) -> None:
        self.markdown = markdown

    def extract(self, path: Path, file_format: str, log: object) -> ParseResult:
        return ParseResult(markdown=self.markdown, report=ExtractorReport(route="pdf"))


class FailingStorage(BookStorage):
    """A store whose disk fills up just as the parsed markdown is written."""

    def save_parsed(self, book_id: uuid.UUID, markdown: str) -> Path:
        raise OSError("no space left on device")


class TestEvidenceGoesWithTheTextItPointsInto:
    @pytest.fixture()
    def extracted(self, shelf: Shelf, stub_llm: StubLLMProvider) -> Shelf:
        shelf.hold(MARKDOWN)
        answer(stub_llm, [element("Pull", "The moon pulls")], [element("Silt", HARBOUR)])
        shelf.extract(stub_llm)
        assert shelf.span_count() == 2
        return shelf

    def test_replacing_the_chapters_removes_spans_and_keeps_objects(
        self, extracted: Shelf
    ) -> None:
        extracted.other_chapters()

        assert extracted.evidence() == {"Pull": [], "Silt": []}
        assert extracted.span_count() == 0

    def test_a_parse_alone_removes_spans_and_keeps_objects(self, extracted: Shelf) -> None:
        with extracted.session_factory() as session:
            run_parse(
                session,
                extracted.book_id,
                router=StubRouter("# Other\n\nText.\n"),  # type: ignore[arg-type]
                storage=extracted.storage,
            )

        assert extracted.evidence() == {"Pull": [], "Silt": []}
        assert extracted.span_count() == 0
        # No Evidence, and not because the model's quotes were not found.
        assert extracted.unlocated() == set()

    def test_a_parse_that_cannot_write_the_file_has_already_removed_the_spans(
        self, extracted: Shelf, tmp_path: Path
    ) -> None:
        with extracted.session_factory() as session:
            with pytest.raises(OSError, match="no space left"):
                run_parse(
                    session,
                    extracted.book_id,
                    router=StubRouter("# Other\n\nText.\n"),  # type: ignore[arg-type]
                    storage=FailingStorage(tmp_path / "storage"),
                )
            session.rollback()

        assert extracted.evidence() == {"Pull": [], "Silt": []}
        assert extracted.span_count() == 0

    def test_a_parse_leaves_another_books_evidence_alone(
        self, extracted: Shelf, storage: BookStorage
    ) -> None:
        other = Shelf(extracted.session_factory, storage)
        with extracted.session_factory() as session:
            run_parse(
                session,
                other.book_id,
                router=StubRouter("# Other\n\nText.\n"),  # type: ignore[arg-type]
                storage=storage,
            )

        assert extracted.span_count() == 2


class TestEvidenceState:
    """Why an object has no Evidence, told from what is stored."""

    @pytest.fixture()
    def extracted(self, shelf: Shelf, stub_llm: StubLLMProvider) -> Shelf:
        shelf.hold(MARKDOWN)
        answer(
            stub_llm,
            [element("Pull", "The moon pulls"), element("Drift", "Continents wander freely.")],
        )
        shelf.extract(stub_llm)
        return shelf

    def states(self, shelf: Shelf) -> dict[str, EvidenceState]:
        with shelf.session_factory() as session:
            return {row.title: evidence_state(row) for row in session.scalars(select(KnowledgeObject))}

    def test_an_extracted_object_is_located_or_unlocated(self, extracted: Shelf) -> None:
        assert self.states(extracted) == {
            "Pull": EvidenceState.LOCATED,
            "Drift": EvidenceState.UNLOCATED,
        }

    def test_new_chapters_leave_the_book_parsed_again(self, extracted: Shelf) -> None:
        extracted.other_chapters()

        # Drift stays Unlocated: its quote was looked for and not found, and a
        # re-parse does not change that.
        assert self.states(extracted) == {
            "Pull": EvidenceState.PARSED_AGAIN,
            "Drift": EvidenceState.UNLOCATED,
        }

    def test_a_parse_alone_is_enough_to_be_parsed_again(self, extracted: Shelf) -> None:
        """The chapter link is still set here: the structure Stage has not run."""
        with extracted.session_factory() as session:
            run_parse(
                session,
                extracted.book_id,
                router=StubRouter("# Other\n\nText.\n"),  # type: ignore[arg-type]
                storage=extracted.storage,
            )

        assert self.states(extracted)["Pull"] is EvidenceState.PARSED_AGAIN

    @pytest.mark.parametrize("version", ["1", "2"])
    @pytest.mark.parametrize("parsed_again", [False, True])
    def test_an_object_from_an_older_prompt_predates_evidence(
        self, extracted: Shelf, version: str, parsed_again: bool
    ) -> None:
        with extracted.session_factory() as session:
            for row in session.scalars(select(KnowledgeObject)):
                row.extraction_prompt_version = version
                row.unlocated = False
                row.evidence = []
            session.commit()
        if parsed_again:
            extracted.other_chapters()

        # Parsed again or not, it never had Evidence to lose.
        assert set(self.states(extracted).values()) == {EvidenceState.PREDATES_EVIDENCE}
