"""What reasoning effort each Stage's requests carry.

Driven through the public Stage functions with a real Provider over a canned
SDK client, so what is asserted is the request the vendor would have received.
"""

import logging
import uuid
from types import SimpleNamespace
from typing import Any

import pytest
from sqlalchemy.orm import Session, sessionmaker

from booksmart_core.extraction import EXTRACTION_SYSTEM_PROMPT
from booksmart_core.fakes import FakeLLMProvider
from booksmart_core.llm import GeminiProvider, LLMProvider, LLMResponse, OpenAIProvider
from booksmart_core.parsing import build_default_router
from booksmart_core.profile import PROFILE_SYSTEM_PROMPT
from booksmart_core.stages import (
    run_extraction,
    run_parse,
    run_profile,
    run_structure,
    run_summaries,
)
from booksmart_core.storage import BookStorage
from booksmart_core.summaries import SUMMARY_SYSTEM_PROMPT

from .test_profile_api import register_book_with_hints

STAGE_OF_SYSTEM_PROMPT = {
    PROFILE_SYSTEM_PROMPT: "profile",
    EXTRACTION_SYSTEM_PROMPT: "extraction",
    SUMMARY_SYSTEM_PROMPT: "summaries",
}


def recording_client(requests: list[dict[str, Any]]) -> Any:
    """A chat-completions client that records each request and answers it with
    what the fake Provider would, so every Stage's parser is satisfied."""
    canned = FakeLLMProvider()

    def create(**request: Any) -> Any:
        requests.append(request)
        system, prompt = (message["content"] for message in request["messages"])
        text = canned.complete(prompt, system=system).text
        return SimpleNamespace(
            model=request["model"],
            choices=[
                SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content=text))
            ],
            usage=None,
        )

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


def run_llm_stages(
    session_factory: sessionmaker[Session], storage: BookStorage, llm: LLMProvider
) -> None:
    """Take one book through the three Stages that call a model."""
    book_id = uuid.UUID(register_book_with_hints(session_factory, storage))
    with session_factory() as session:
        run_parse(session, book_id, router=build_default_router(), storage=storage)
        run_structure(session, book_id, storage=storage)
        run_profile(session, book_id, llm=llm)
        run_extraction(session, book_id, llm=llm, storage=storage)
        run_summaries(session, book_id, llm=llm, storage=storage)


def efforts_by_stage(requests: list[dict[str, Any]]) -> dict[str, set[str | None]]:
    """The efforts each Stage's requests carried; None is a request with none."""
    efforts: dict[str, set[str | None]] = {}
    for request in requests:
        stage = STAGE_OF_SYSTEM_PROMPT[request["messages"][0]["content"]]
        effort = (request.get("extra_body") or {}).get("reasoning_effort")
        efforts.setdefault(stage, set()).add(effort)
    return efforts


class TestUnsetEffortOnGemini:
    def test_profile_and_summaries_ask_for_none_and_extraction_for_nothing(
        self, session_factory: sessionmaker[Session], storage: BookStorage
    ) -> None:
        requests: list[dict[str, Any]] = []
        llm = GeminiProvider(model="gemini-3.1-flash-lite", client=recording_client(requests))

        run_llm_stages(session_factory, storage, llm)

        assert efforts_by_stage(requests) == {
            "profile": {"none"},
            "extraction": {None},
            "summaries": {"none"},
        }

    def test_a_model_that_cannot_stop_thinking_is_asked_for_low(
        self, session_factory: sessionmaker[Session], storage: BookStorage
    ) -> None:
        requests: list[dict[str, Any]] = []
        llm = GeminiProvider(model="gemini-3.1-pro-preview", client=recording_client(requests))

        run_llm_stages(session_factory, storage, llm)

        assert efforts_by_stage(requests) == {
            "profile": {"low"},
            "extraction": {None},
            "summaries": {"low"},
        }

    def test_a_model_the_table_does_not_know_is_sent_no_effort(
        self, session_factory: sessionmaker[Session], storage: BookStorage
    ) -> None:
        requests: list[dict[str, Any]] = []
        llm = GeminiProvider(model="gemini-9-experimental", client=recording_client(requests))

        run_llm_stages(session_factory, storage, llm)

        assert efforts_by_stage(requests) == {
            "profile": {None},
            "extraction": {None},
            "summaries": {None},
        }

    def test_the_provider_logs_one_line_for_each_stage_it_fills_in(
        self,
        session_factory: sessionmaker[Session],
        storage: BookStorage,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        llm = GeminiProvider(model="gemini-3.1-flash-lite", client=recording_client([]))

        with caplog.at_level(logging.INFO, logger="booksmart_core.llm"):
            run_llm_stages(session_factory, storage, llm)

        # Two chapters, so summaries made two calls and still logged once.
        messages = [record.getMessage() for record in caplog.records]
        assert len(messages) == 2
        for message, stage in zip(messages, ("profile", "summaries"), strict=True):
            assert stage in message
            assert "'none'" in message
            assert "gemini-3.1-flash-lite" in message


class TestSetEffort:
    def test_every_stage_carries_it_extraction_included(
        self, session_factory: sessionmaker[Session], storage: BookStorage
    ) -> None:
        requests: list[dict[str, Any]] = []
        llm = GeminiProvider(
            model="gemini-3.1-flash-lite",
            reasoning_effort="medium",
            client=recording_client(requests),
        )

        run_llm_stages(session_factory, storage, llm)

        assert efforts_by_stage(requests) == {
            "profile": {"medium"},
            "extraction": {"medium"},
            "summaries": {"medium"},
        }


class TestUnsetEffortOnOpenAI:
    def test_no_request_carries_an_effort(
        self, session_factory: sessionmaker[Session], storage: BookStorage
    ) -> None:
        requests: list[dict[str, Any]] = []
        llm = OpenAIProvider(model="gpt-5.5", client=recording_client(requests))

        run_llm_stages(session_factory, storage, llm)

        assert efforts_by_stage(requests) == {
            "profile": {None},
            "extraction": {None},
            "summaries": {None},
        }


class ConsumerProvider:
    """A Provider as a consumer wrote one before a Stage could name itself:
    a model and ``complete``, nothing else."""

    model = "consumer-llm-1"

    def __init__(self) -> None:
        self.systems: list[str | None] = []
        self._canned = FakeLLMProvider()

    def complete(self, prompt: str, *, system: str | None = None) -> LLMResponse:
        self.systems.append(system)
        return self._canned.complete(prompt, system=system)


class TestConsumerProvider:
    def test_a_provider_with_only_complete_runs_all_three_stages(
        self, session_factory: sessionmaker[Session], storage: BookStorage
    ) -> None:
        llm = ConsumerProvider()

        run_llm_stages(session_factory, storage, llm)

        assert {STAGE_OF_SYSTEM_PROMPT[system or ""] for system in llm.systems} == {
            "profile",
            "extraction",
            "summaries",
        }
