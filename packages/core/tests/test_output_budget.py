"""A completion that runs out of output budget fails once, and is paid for.

A model can stop because it reached the most output it was allowed: with no
answer at all, when the budget went on thinking, or with an answer cut off part
way. Sending the same call again spends the same budget and stops in the same
place, so it is an error of its own kind and nothing retries it. The call was
billed all the same, so the Run records it.
"""

import json
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from alembic import command
from alembic.config import Config as AlembicConfig
from sqlalchemy import create_engine, func, select, text
from sqlalchemy.orm import Session, sessionmaker

from booksmart_core import MIGRATIONS_PATH
from booksmart_core.config import Settings
from booksmart_core.errors import OutputBudgetError, ProviderResponseError
from booksmart_core.llm import (
    AnthropicProvider,
    GeminiProvider,
    LLMError,
    LLMProvider,
    OpenAIProvider,
)
from booksmart_core.models import BookProfile, Run, RunStage
from booksmart_core.parsing import build_default_router
from booksmart_core.runner import execute_run
from booksmart_core.stages import (
    failed_stage_report,
    run_extraction,
    run_parse,
    run_structure,
    run_summaries,
)
from booksmart_core.storage import BookStorage

from .conftest import StubLLMProvider, knowledge_objects, latest_profile
from .test_knowledge_api import CHAPTER_ONE_OBJECTS, prime_extraction
from .test_profile_api import register_book_with_hints
from .test_structure_api import ingest


def chat_client(*completions: Any) -> Any:
    """A stand-in openai client that answers with ``completions``, in order.

    ``calls`` counts the requests it was sent. It has no answer for a request
    past the last one it was given, so a call nobody expected fails the test.
    """
    answers = list(completions)
    client = SimpleNamespace(calls=0)

    def create(**kwargs: Any) -> Any:
        client.calls += 1
        return answers.pop(0)

    client.chat = SimpleNamespace(completions=SimpleNamespace(create=create))
    return client


def chat_completion(
    content: str | None,
    *,
    finish_reason: str = "stop",
    model: str = "gpt-5.5",
    usage: Any = None,
) -> Any:
    return SimpleNamespace(
        model=model,
        choices=[
            SimpleNamespace(finish_reason=finish_reason, message=SimpleNamespace(content=content))
        ],
        usage=usage,
    )


def message_client(message: Any) -> Any:
    """A stand-in anthropic client whose one answer is ``message``."""
    return SimpleNamespace(messages=SimpleNamespace(create=lambda **kwargs: message))


def anthropic_message(*texts: str, stop_reason: str = "end_turn") -> Any:
    return SimpleNamespace(
        model="claude-opus-4-8",
        stop_reason=stop_reason,
        content=[SimpleNamespace(type="text", text=text) for text in texts],
        usage=SimpleNamespace(input_tokens=1200, output_tokens=20000),
    )


def ran_out(provider: LLMProvider) -> OutputBudgetError:
    """The error ``provider`` raises for the one answer it was given."""
    with pytest.raises(OutputBudgetError) as excinfo:
        provider.complete("Extract.")
    return excinfo.value


# What the compatible endpoint sent when a thinking model was starved, as
# recorded live: no answer, no answer tokens, and the whole budget billed as
# the gap between the total and the prompt.
GEMINI_STARVED_WHILE_THINKING = SimpleNamespace(
    prompt_tokens=900, completion_tokens=0, total_tokens=900 + 65536
)

CUT_OFF = '[{"type": "Principle", "title": "Deep mod'


class TestACompletionThatStoppedOnTheLengthLimit:
    """One rule for every Provider, whether or not there is any answer."""

    @pytest.mark.parametrize("content", [None, "", CUT_OFF])
    def test_openai(self, content: str | None) -> None:
        provider = OpenAIProvider(
            model="gpt-5.5",
            client=chat_client(chat_completion(content, finish_reason="length")),
        )

        with pytest.raises(OutputBudgetError):
            provider.complete("Extract.")

    @pytest.mark.parametrize("content", [None, "", CUT_OFF])
    def test_gemini(self, content: str | None) -> None:
        provider = GeminiProvider(
            model="gemini-helium",
            client=chat_client(chat_completion(content, finish_reason="length")),
        )

        with pytest.raises(OutputBudgetError):
            provider.complete("Extract.")

    @pytest.mark.parametrize("texts", [(), (CUT_OFF,)])
    def test_anthropic(self, texts: tuple[str, ...]) -> None:
        provider = AnthropicProvider(
            model="claude-opus-4-8",
            client=message_client(anthropic_message(*texts, stop_reason="max_tokens")),
        )

        with pytest.raises(OutputBudgetError):
            provider.complete("Extract.")

    def test_it_is_a_provider_response_error_that_is_not_retriable(self) -> None:
        assert issubclass(OutputBudgetError, ProviderResponseError)
        assert OutputBudgetError.retriable is False
        # The rest of the family still is.
        assert ProviderResponseError.retriable is True
        assert LLMError.retriable is True

    def test_an_empty_completion_that_stopped_for_another_reason_is_still_retriable(
        self,
    ) -> None:
        provider = OpenAIProvider(
            model="gpt-5.5",
            client=chat_client(chat_completion(None, finish_reason="content_filter")),
        )

        with pytest.raises(LLMError, match="empty") as excinfo:
            provider.complete("Extract.")

        assert not isinstance(excinfo.value, OutputBudgetError)
        assert excinfo.value.retriable is True


class TestTheErrorCarriesWhatTheCallCost:
    """The call was billed, so whoever catches the error can still count it."""

    def test_gemini_counts_the_thinking_the_endpoint_leaves_out(self) -> None:
        provider = GeminiProvider(
            model="gemini-helium",
            client=chat_client(
                chat_completion(
                    None, finish_reason="length", usage=GEMINI_STARVED_WHILE_THINKING
                )
            ),
        )

        error = ran_out(provider)

        assert error.input_tokens == 900
        assert error.output_tokens == 65536
        assert error.thinking_tokens == 65536

    def test_gemini_thinking_is_the_output_that_was_not_answer(self) -> None:
        provider = GeminiProvider(
            model="gemini-helium",
            client=chat_client(
                chat_completion(
                    CUT_OFF,
                    finish_reason="length",
                    usage=SimpleNamespace(
                        prompt_tokens=900, completion_tokens=536, total_tokens=900 + 65536
                    ),
                )
            ),
        )

        error = ran_out(provider)

        assert error.output_tokens == 65536
        assert error.thinking_tokens == 65000

    def test_gemini_without_a_total_does_not_guess_at_the_thinking(self) -> None:
        provider = GeminiProvider(
            model="gemini-helium",
            client=chat_client(
                chat_completion(
                    CUT_OFF,
                    finish_reason="length",
                    usage=SimpleNamespace(
                        prompt_tokens=900, completion_tokens=536, total_tokens=None
                    ),
                )
            ),
        )

        error = ran_out(provider)

        assert error.output_tokens == 536
        assert error.thinking_tokens is None

    def test_openai_reads_the_reasoning_tokens_it_is_told(self) -> None:
        provider = OpenAIProvider(
            model="gpt-5.5",
            client=chat_client(
                chat_completion(
                    None,
                    finish_reason="length",
                    usage=SimpleNamespace(
                        prompt_tokens=850,
                        completion_tokens=128000,
                        total_tokens=128850,
                        completion_tokens_details=SimpleNamespace(reasoning_tokens=127000),
                    ),
                )
            ),
        )

        error = ran_out(provider)

        assert error.input_tokens == 850
        assert error.output_tokens == 128000
        assert error.thinking_tokens == 127000

    def test_openai_without_token_details_does_not_know_the_thinking(self) -> None:
        provider = OpenAIProvider(
            model="gpt-5.5",
            client=chat_client(
                chat_completion(
                    CUT_OFF,
                    finish_reason="length",
                    usage=SimpleNamespace(
                        prompt_tokens=850,
                        completion_tokens=128000,
                        total_tokens=128850,
                        completion_tokens_details=None,
                    ),
                )
            ),
        )

        error = ran_out(provider)

        assert error.thinking_tokens is None

    def test_anthropic_reports_its_usage_and_no_thinking(self) -> None:
        provider = AnthropicProvider(
            model="claude-opus-4-8",
            client=message_client(anthropic_message(CUT_OFF, stop_reason="max_tokens")),
        )

        error = ran_out(provider)

        assert error.input_tokens == 1200
        assert error.output_tokens == 20000
        assert error.thinking_tokens is None

    def test_a_provider_that_reported_no_usage_leaves_the_cost_unknown(self) -> None:
        provider = OpenAIProvider(
            model="gpt-5.5",
            client=chat_client(chat_completion(CUT_OFF, finish_reason="length")),
        )

        error = ran_out(provider)

        assert error.input_tokens is None
        assert error.output_tokens is None


class TestTheMessageSaysWhatToDo:
    def test_gemini_names_the_model_the_budget_the_thinking_and_both_ways_out(self) -> None:
        provider = GeminiProvider(
            model="gemini-helium",
            client=chat_client(
                chat_completion(
                    None, finish_reason="length", usage=GEMINI_STARVED_WHILE_THINKING
                )
            ),
        )

        error = ran_out(provider)

        message = str(error)
        assert "gemini-helium" in message
        assert "65536 output tokens" in message
        assert "65536 of which went to thinking" in message
        assert "llm_reasoning_effort" in message
        assert "larger output Limit" in message

    def test_gemini_offers_no_lower_effort_when_the_call_was_at_the_lowest(self) -> None:
        """A Stage with no effort set may already call at the lowest one the
        model accepts, and then a lower effort is not a way out."""
        provider = GeminiProvider(
            model="gemini-helium",
            client=chat_client(chat_completion(CUT_OFF, finish_reason="length")),
        ).for_stage("summaries")
        assert provider.reasoning_effort == "none"

        message = str(ran_out(provider))

        assert "llm_reasoning_effort" not in message
        assert "larger output Limit" in message

    def test_openai_names_the_model_the_budget_and_both_ways_out(self) -> None:
        provider = OpenAIProvider(
            model="gpt-5.5",
            client=chat_client(chat_completion(CUT_OFF, finish_reason="length")),
        )

        error = ran_out(provider)

        message = str(error)
        assert "gpt-5.5" in message
        assert "128000 output tokens" in message
        assert "thinking" not in message
        assert "llm_reasoning_effort" in message
        assert "larger output Limit" in message

    def test_anthropic_offers_no_effort_because_the_provider_takes_none(self) -> None:
        provider = AnthropicProvider(
            model="claude-opus-4-8",
            client=message_client(anthropic_message(CUT_OFF, stop_reason="max_tokens")),
        )

        error = ran_out(provider)

        message = str(error)
        assert "claude-opus-4-8" in message
        assert "20000 output tokens" in message
        assert "llm_reasoning_effort" not in message
        assert "larger output Limit" in message


def spent(*, answer: int, thinking: int = 0, prompt: int = 100) -> Any:
    """Usage as Gemini's compatible endpoint reports it: the thinking is
    nowhere but in the total."""
    return SimpleNamespace(
        prompt_tokens=prompt,
        completion_tokens=answer,
        total_tokens=prompt + answer + thinking,
    )


def gemini(*completions: Any) -> GeminiProvider:
    """The real Provider over canned answers, so a Stage under test meets the
    classification a deployment would."""
    return GeminiProvider(model="gemini-helium", client=chat_client(*completions))


def answered(content: str) -> Any:
    """A whole answer: 10 tokens of it after 40 of thinking, 50 billed."""
    return chat_completion(content, model="gemini-helium", usage=spent(answer=10, thinking=40))


def starved() -> Any:
    """No answer: the whole 65536 went on thinking."""
    return chat_completion(
        None,
        finish_reason="length",
        model="gemini-helium",
        usage=spent(answer=0, thinking=65536),
    )


def cut_off(content: str = CUT_OFF) -> Any:
    """Part of an answer: 536 tokens of it after 65000 of thinking."""
    return chat_completion(
        content,
        finish_reason="length",
        model="gemini-helium",
        usage=spent(answer=536, thinking=65000),
    )


@pytest.fixture()
def structured_book(
    session_factory: sessionmaker[Session], storage: BookStorage
) -> uuid.UUID:
    """A two-chapter book, parsed and with its structure detected."""
    book_id = uuid.UUID(register_book_with_hints(session_factory, storage))
    with session_factory() as session:
        run_parse(session, book_id, router=build_default_router(), storage=storage)
    with session_factory() as session:
        run_structure(session, book_id, storage=storage)
    return book_id


class TestAStageDoesNotSendTheCallAgain:
    @pytest.mark.parametrize("ran_out", [starved, cut_off])
    def test_extraction_makes_exactly_one_call(
        self,
        ran_out: Any,
        session_factory: sessionmaker[Session],
        storage: BookStorage,
        structured_book: uuid.UUID,
    ) -> None:
        llm = gemini(ran_out())

        with session_factory() as session, pytest.raises(OutputBudgetError):
            run_extraction(session, structured_book, llm=llm, storage=storage)

        assert llm._client.calls == 1  # type: ignore[attr-defined]

    @pytest.mark.parametrize("ran_out", [starved, cut_off])
    def test_summaries_make_exactly_one_call(
        self,
        ran_out: Any,
        session_factory: sessionmaker[Session],
        storage: BookStorage,
        structured_book: uuid.UUID,
    ) -> None:
        llm = gemini(ran_out())

        with session_factory() as session, pytest.raises(OutputBudgetError):
            run_summaries(session, structured_book, llm=llm, storage=storage)

        assert llm._client.calls == 1  # type: ignore[attr-defined]


class TestAFailedStageStillSaysWhatItSpent:
    """For a consumer that brings its own Runner: the Stage raises, as any
    failing Stage does, and the error it raises carries the Stage's report."""

    def test_the_report_counts_the_failed_call_and_the_calls_before_it(
        self,
        session_factory: sessionmaker[Session],
        storage: BookStorage,
        structured_book: uuid.UUID,
    ) -> None:
        llm = gemini(answered(json.dumps(CHAPTER_ONE_OBJECTS)), starved())

        with session_factory() as session, pytest.raises(OutputBudgetError) as excinfo:
            run_extraction(session, structured_book, llm=llm, storage=storage)

        report = failed_stage_report(excinfo.value)
        assert report is not None
        assert report.stage == "extraction"
        assert report.input_tokens == 100 + 100
        assert report.output_tokens == 50 + 65536

    def test_the_report_cannot_be_taken_for_a_completed_stages(
        self,
        session_factory: sessionmaker[Session],
        storage: BookStorage,
        structured_book: uuid.UUID,
    ) -> None:
        llm = gemini(answered(json.dumps(CHAPTER_ONE_OBJECTS)), starved())

        with session_factory() as session, pytest.raises(OutputBudgetError) as excinfo:
            run_extraction(session, structured_book, llm=llm, storage=storage)

        report = failed_stage_report(excinfo.value)
        assert report is not None
        assert report.failed is True
        # The first chapter's objects were never committed, so there is nothing
        # the Stage can say it got through.
        assert report.counts == {}
        assert report.started_at is not None and report.finished_at is not None

    def test_a_completed_stages_report_is_not_failed(
        self,
        session_factory: sessionmaker[Session],
        storage: BookStorage,
        structured_book: uuid.UUID,
    ) -> None:
        llm = gemini(answered("[]"), answered("[]"))

        with session_factory() as session:
            report = run_extraction(session, structured_book, llm=llm, storage=storage)

        assert report.failed is False

    def test_the_log_names_the_call_that_ran_out(
        self,
        session_factory: sessionmaker[Session],
        storage: BookStorage,
        structured_book: uuid.UUID,
    ) -> None:
        llm = gemini(answered("[]"), starved())

        with session_factory() as session, pytest.raises(OutputBudgetError) as excinfo:
            run_extraction(session, structured_book, llm=llm, storage=storage)

        report = failed_stage_report(excinfo.value)
        assert report is not None
        assert any(
            "chapter 2 ran out of output budget" in line and "out=65536" in line
            for line in report.log_lines
        )

    def test_an_error_no_stage_reported_on_carries_nothing(self) -> None:
        assert failed_stage_report(RuntimeError("provider went down")) is None
        assert failed_stage_report(OutputBudgetError("gemini-helium", 65536)) is None


def run_row(session_factory: sessionmaker[Session], run_id: uuid.UUID) -> Run:
    """The Run with its Stage rows loaded, readable after the session closes."""
    with session_factory() as session:
        run = session.get(Run, run_id)
        assert run is not None
        session.expunge_all()
        return run


class TestTheRunRecordsWhatTheFailedStageSpent:
    """The in-repo Runner: the Run fails, and its spend is still all there."""

    @pytest.fixture()
    def failed_run(
        self,
        session_factory: sessionmaker[Session],
        settings: Settings,
        storage: BookStorage,
    ) -> Run:
        """A full Run over a two-chapter book: the profile and both extraction
        calls answer, and the first summary runs out."""
        book_id = uuid.UUID(register_book_with_hints(session_factory, storage))
        llm = gemini(answered("A profile."), answered("[]"), answered("[]"), starved())
        run_id = execute_run(session_factory, settings.storage_root, book_id, llm=llm)
        return run_row(session_factory, run_id)

    def test_the_run_fails_and_says_why(self, failed_run: Run) -> None:
        assert failed_run.status == "failed"
        assert failed_run.error is not None
        assert failed_run.error.startswith("summaries: OutputBudgetError: gemini-helium")

    def test_the_totals_are_the_sum_of_all_four_calls(self, failed_run: Run) -> None:
        assert failed_run.input_tokens == 100 * 4
        assert failed_run.output_tokens == 50 + 50 + 50 + 65536

    def test_the_failed_stage_has_a_row_with_its_spend(self, failed_run: Run) -> None:
        assert [stage.stage for stage in failed_run.stages] == [
            "parse", "structure", "profile", "extraction", "summaries"
        ]
        summaries = failed_run.stages[-1]
        assert (summaries.input_tokens, summaries.output_tokens) == (100, 65536)

    def test_only_the_failed_stages_row_is_marked_failed(self, failed_run: Run) -> None:
        assert [stage.failed for stage in failed_run.stages] == [
            False, False, False, False, True
        ]

    def test_the_run_log_keeps_the_failed_stages_lines(
        self, failed_run: Run, settings: Settings
    ) -> None:
        log = (settings.storage_root / "logs" / f"{failed_run.id}.log").read_text(
            encoding="utf-8"
        )

        assert "summaries: chapter 1 ran out of output budget" in log
        assert "run failed (retriable=False)" in log

    def test_the_calls_before_it_in_the_same_stage_are_counted(
        self,
        session_factory: sessionmaker[Session],
        settings: Settings,
        storage: BookStorage,
    ) -> None:
        book_id = uuid.UUID(register_book_with_hints(session_factory, storage))
        ingest(session_factory, settings, str(book_id))
        llm = gemini(answered(json.dumps(CHAPTER_ONE_OBJECTS)), cut_off())

        run_id = execute_run(
            session_factory, settings.storage_root, book_id, "extraction", llm=llm
        )

        run = run_row(session_factory, run_id)
        assert run.status == "failed"
        assert (run.input_tokens, run.output_tokens) == (200, 50 + 65536)
        assert [(stage.stage, stage.failed) for stage in run.stages] == [("extraction", True)]
        assert (run.stages[0].input_tokens, run.stages[0].output_tokens) == (200, 50 + 65536)


class TestNothingOfACutOffAnswerIsStored:
    def test_a_chapter_that_runs_out_leaves_the_earlier_knowledge_objects_alone(
        self,
        session_factory: sessionmaker[Session],
        settings: Settings,
        storage: BookStorage,
        stub_llm: StubLLMProvider,
    ) -> None:
        book_id = register_book_with_hints(session_factory, storage)
        prime_extraction(stub_llm)
        ingest(session_factory, settings, book_id)
        before = knowledge_objects(session_factory, book_id)
        assert len(before) == 3
        # The first chapter answers with one object where it had two, so a
        # chapter stored before the failure would show.
        llm = gemini(answered(json.dumps(CHAPTER_ONE_OBJECTS[:1])), cut_off())

        execute_run(
            session_factory, settings.storage_root, uuid.UUID(book_id), "extraction", llm=llm
        )

        assert knowledge_objects(session_factory, book_id) == before

    def test_a_runner_with_a_session_per_stage_keeps_them_too(
        self,
        session_factory: sessionmaker[Session],
        settings: Settings,
        storage: BookStorage,
        stub_llm: StubLLMProvider,
    ) -> None:
        """Nothing here depends on the in-repo Runner's rollback: the Stage
        never committed, so a session that is simply closed keeps nothing."""
        book_id = register_book_with_hints(session_factory, storage)
        prime_extraction(stub_llm)
        ingest(session_factory, settings, book_id)
        before = knowledge_objects(session_factory, book_id)
        llm = gemini(answered(json.dumps(CHAPTER_ONE_OBJECTS[:1])), cut_off())

        with session_factory() as session, pytest.raises(OutputBudgetError):
            run_extraction(session, uuid.UUID(book_id), llm=llm, storage=storage)

        assert knowledge_objects(session_factory, book_id) == before

    def test_the_profile_stage_stores_no_cut_off_profile(
        self,
        session_factory: sessionmaker[Session],
        settings: Settings,
        storage: BookStorage,
    ) -> None:
        book_id = register_book_with_hints(session_factory, storage)
        ingest(session_factory, settings, book_id)
        llm = gemini(cut_off("This book is about the design of sof"))

        run_id = execute_run(
            session_factory, settings.storage_root, uuid.UUID(book_id), "profile", llm=llm
        )

        run = run_row(session_factory, run_id)
        assert run.status == "failed"
        assert run.error is not None and run.error.startswith("profile: OutputBudgetError")
        assert (run.input_tokens, run.output_tokens) == (100, 65536)
        profile = latest_profile(session_factory, book_id)
        assert profile is not None
        assert profile["content"] == "A stubbed book profile."
        with session_factory() as session:
            stored = session.scalar(
                select(func.count())
                .select_from(BookProfile)
                .where(BookProfile.book_id == uuid.UUID(book_id))
            )
        assert stored == 1


def test_a_stage_row_written_before_failed_stages_were_kept_is_a_completed_one(
    tmp_path: Path,
) -> None:
    """Only completed Stages had rows then, so that is what every one of them
    is."""
    url = f"sqlite:///{tmp_path / 'older.db'}"
    config = AlembicConfig()
    config.set_main_option("script_location", str(MIGRATIONS_PATH))
    config.set_main_option("sqlalchemy.url", url)
    command.upgrade(config, "0004")
    engine = create_engine(url)
    with engine.begin() as conn:
        conn.execute(
            text(
                "INSERT INTO books (id, title, author, original_filename, file_format,"
                " storage_path, checksum, file_hash, uploaded_at)"
                " VALUES (:id, 't', 'a', 'f.pdf', 'pdf', 'p', 'c', 'h', '2026-01-01 00:00:00')"
            ),
            {"id": "a" * 32},
        )
        conn.execute(
            text(
                "INSERT INTO runs (id, book_id, scope, status, created_at)"
                " VALUES (:id, :book, 'full', 'succeeded', '2026-01-01 00:00:00')"
            ),
            {"id": "b" * 32, "book": "a" * 32},
        )
        conn.execute(
            text(
                "INSERT INTO run_stages (id, run_id, position, stage, input_tokens,"
                " output_tokens, embedding_tokens, counts)"
                " VALUES (:id, :run, 0, 'profile', 100, 10, 0, '{}')"
            ),
            {"id": "c" * 32, "run": "b" * 32},
        )

    command.upgrade(config, "head")

    with Session(engine) as session:
        assert session.scalars(select(RunStage)).one().failed is False
    engine.dispose()
