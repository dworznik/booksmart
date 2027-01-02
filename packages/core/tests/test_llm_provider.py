"""Unit tests for the configurable LLM provider layer."""

from types import SimpleNamespace
from typing import Any

import pytest

from booksmart_core.config import Settings
from booksmart_core.errors import MissingAPIKeyError
from booksmart_core.extraction import EXTRACTION_SYSTEM_PROMPT, parse_extraction_response
from booksmart_core.fakes import FakeEmbeddingProvider, FakeLLMProvider
from booksmart_core.profile import PROFILE_SYSTEM_PROMPT
from booksmart_core.summaries import SUMMARY_SYSTEM_PROMPT, parse_summary_response
from booksmart_core.llm import (
    GEMINI_BASE_URL,
    AnthropicProvider,
    GeminiEmbeddingProvider,
    GeminiProvider,
    LLMError,
    OpenAIEmbeddingProvider,
    OpenAIProvider,
    build_embedding_provider,
    build_llm_provider,
)


def _choice(content: str) -> Any:
    """The one choice of a chat completion that ran to its natural end."""
    return SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content=content))


def make_settings(**overrides: Any) -> Settings:
    defaults: dict[str, Any] = {
        "anthropic_api_key": "sk-ant-test",
        "openai_api_key": "sk-openai-test",
        "gemini_api_key": "sk-gemini-test",
    }
    defaults.update(overrides)
    return Settings(**defaults)


class TestProviderSelection:
    def test_default_configuration_builds_anthropic_provider(self) -> None:
        provider = build_llm_provider(make_settings())

        assert isinstance(provider, AnthropicProvider)
        assert provider.model == "claude-opus-4-8"

    def test_openai_provider_selected_via_configuration(self) -> None:
        provider = build_llm_provider(make_settings(llm_provider="openai"))

        assert isinstance(provider, OpenAIProvider)
        assert provider.model == "gpt-5.5"

    def test_gemini_provider_selected_via_configuration(self) -> None:
        provider = build_llm_provider(make_settings(llm_provider="gemini"))

        assert isinstance(provider, GeminiProvider)
        assert provider.model == "gemini-helium"
        assert str(provider._client.base_url) == GEMINI_BASE_URL

    def test_configured_model_overrides_provider_default(self) -> None:
        provider = build_llm_provider(
            make_settings(llm_provider="anthropic", llm_model="claude-sonnet-5")
        )

        assert provider.model == "claude-sonnet-5"

    def test_unknown_provider_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="hal9000"):
            build_llm_provider(make_settings(llm_provider="hal9000"))

    @pytest.mark.parametrize(
        ("provider", "field"),
        [
            ("anthropic", "anthropic_api_key"),
            ("openai", "openai_api_key"),
            ("gemini", "gemini_api_key"),
        ],
    )
    def test_missing_key_raises_before_any_call(self, provider: str, field: str) -> None:
        settings = make_settings(llm_provider=provider, **{field: None})

        with pytest.raises(MissingAPIKeyError, match=field) as excinfo:
            build_llm_provider(settings)

        assert excinfo.value.field == field

    def test_keys_never_come_from_the_environment(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Core reads Settings and nothing else: even the SDKs' conventional
        # variables must not leak in (resolving them is the caller's job).
        monkeypatch.setenv("GEMINI_API_KEY", "sk-ambient")

        with pytest.raises(MissingAPIKeyError):
            build_llm_provider(make_settings(llm_provider="gemini", gemini_api_key=None))

    def test_reasoning_effort_reaches_openai_compatible_providers(self) -> None:
        provider = build_llm_provider(
            make_settings(
                llm_provider="gemini",
                llm_model="gemini-3.6-flash",  # not every model takes "none"
                llm_reasoning_effort="none",
            )
        )

        assert isinstance(provider, GeminiProvider)
        assert provider.model == "gemini-3.6-flash"
        assert provider.reasoning_effort == "none"


class TestReasoningEffort:
    def _provider(self, reasoning_effort: str | None, captured: dict[str, Any]) -> OpenAIProvider:
        def fake_create(**kwargs: Any) -> Any:
            captured.update(kwargs)
            return SimpleNamespace(
                model="gemini-3.6-flash",
                choices=[_choice("ok")],
                usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1),
            )

        return OpenAIProvider(
            model="gemini-3.6-flash",
            reasoning_effort=reasoning_effort,
            client=SimpleNamespace(  # type: ignore[arg-type]
                chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create))
            ),
        )

    def test_configured_effort_is_sent_with_every_call(self) -> None:
        captured: dict[str, Any] = {}

        self._provider("none", captured).complete("Extract.")

        assert captured["extra_body"] == {"reasoning_effort": "none"}

    def test_unset_effort_sends_nothing(self) -> None:
        captured: dict[str, Any] = {}

        self._provider(None, captured).complete("Extract.")

        assert captured.get("extra_body") is None


class TestEmbeddingProviderSelection:
    def test_default_configuration_builds_openai_embeddings(self) -> None:
        provider = build_embedding_provider(make_settings())

        assert isinstance(provider, OpenAIEmbeddingProvider)
        assert provider.model == "text-embedding-3-small"

    def test_gemini_embeddings_selected_via_configuration(self) -> None:
        provider = build_embedding_provider(make_settings(embedding_provider="gemini"))

        assert isinstance(provider, GeminiEmbeddingProvider)
        assert provider.model == "gemini-embedding-001"
        assert str(provider._client.base_url) == GEMINI_BASE_URL

    def test_configured_model_overrides_default(self) -> None:
        provider = build_embedding_provider(
            make_settings(embedding_model="text-embedding-3-large")
        )

        assert provider.model == "text-embedding-3-large"

    def test_unknown_embedding_provider_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="anthropic"):
            build_embedding_provider(make_settings(embedding_provider="anthropic"))

    def test_missing_embedding_key_raises_before_any_call(self) -> None:
        with pytest.raises(MissingAPIKeyError, match="openai_api_key"):
            build_embedding_provider(make_settings(openai_api_key=None))


def embedding_client(
    data: list[Any], usage: Any = None, captured: dict[str, Any] | None = None
) -> Any:
    """A stand-in openai client whose embeddings endpoint answers with `data`.

    `index` is written out per item so a test can say what the endpoint left
    off — that omission is the whole subject of the ordering tests below."""

    calls = captured if captured is not None else {}

    def fake_create(**kwargs: Any) -> Any:
        calls.update(kwargs)
        return SimpleNamespace(data=data, usage=usage)

    return SimpleNamespace(embeddings=SimpleNamespace(create=fake_create))


class TestOpenAIEmbeddingProvider:
    def _provider(
        self, data: list[Any], usage: Any = None, captured: dict[str, Any] | None = None
    ) -> OpenAIEmbeddingProvider:
        return OpenAIEmbeddingProvider(
            model="text-embedding-3-small",
            client=embedding_client(data, usage, captured),  # type: ignore[arg-type]
        )

    def test_embed_returns_vectors_in_input_order(self) -> None:
        captured: dict[str, Any] = {}
        provider = self._provider(
            # Deliberately out of order: the provider must sort by index.
            [
                SimpleNamespace(index=1, embedding=[2.0, 2.0]),
                SimpleNamespace(index=0, embedding=[1.0, 1.0]),
            ],
            usage=SimpleNamespace(prompt_tokens=12),
            captured=captured,
        )

        response = provider.embed(["first", "second"])

        assert response.vectors == [[1.0, 1.0], [2.0, 2.0]]
        assert captured["model"] == "text-embedding-3-small"
        assert captured["input"] == ["first", "second"]

    def test_embed_reports_the_prompt_tokens_the_api_returns(self) -> None:
        provider = self._provider(
            [SimpleNamespace(index=0, embedding=[1.0, 1.0])],
            usage=SimpleNamespace(prompt_tokens=42),
        )

        assert provider.embed(["first"]).input_tokens == 42

    def test_embed_reports_unknown_usage_as_none(self) -> None:
        # OpenAI marks usage required on this response, but the same provider
        # class serves Gemini's compat endpoint, which may omit it.
        provider = self._provider([SimpleNamespace(index=0, embedding=[1.0, 1.0])], usage=None)

        assert provider.embed(["first"]).input_tokens is None

    def test_embed_falls_back_to_response_order_when_an_index_is_missing(self) -> None:
        # Gemini's compat layer is proto3-backed, so it omits any field equal to
        # its default — item 0 comes back with no `index` at all, which the SDK
        # reads back as None. Sorting on that would compare int against None.
        # A batch is either fully numbered or not to be sorted on: one missing
        # index makes the whole ordering untrustworthy, so all of it falls back.
        provider = self._provider(
            [
                SimpleNamespace(index=None, embedding=[1.0, 1.0]),
                SimpleNamespace(index=1, embedding=[2.0, 2.0]),
                SimpleNamespace(index=2, embedding=[3.0, 3.0]),
            ]
        )

        response = provider.embed(["first", "second", "third"])

        assert response.vectors == [[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]]

    def test_embed_keeps_response_order_when_no_index_is_reported(self) -> None:
        # Nothing to sort by: the endpoint answers in input order, so trust it.
        provider = self._provider(
            [
                SimpleNamespace(index=None, embedding=[1.0, 1.0]),
                SimpleNamespace(index=None, embedding=[2.0, 2.0]),
            ]
        )

        assert provider.embed(["first", "second"]).vectors == [[1.0, 1.0], [2.0, 2.0]]

    def test_embed_still_sorts_when_every_index_is_reported(self) -> None:
        # The fallback must not cost us the reordering when the provider does
        # number its items — that pairing is the only thing tying a vector to
        # the text that produced it.
        provider = self._provider(
            [
                SimpleNamespace(index=2, embedding=[3.0, 3.0]),
                SimpleNamespace(index=0, embedding=[1.0, 1.0]),
                SimpleNamespace(index=1, embedding=[2.0, 2.0]),
            ],
            usage=SimpleNamespace(prompt_tokens=12),
        )

        response = provider.embed(["first", "second", "third"])

        assert response.vectors == [[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]]


class TestGeminiEmbeddingProvider:
    def test_embed_survives_the_compat_layers_omitted_index_and_usage(self) -> None:
        # Inherited from OpenAIEmbeddingProvider and covered there, but this is
        # the class the crash was reported against, so pin the live shape of a
        # gemini-embedding-001 batch at the surface a caller actually builds:
        # item 0 carries no `index`, and the endpoint reports no usage at all.
        provider = GeminiEmbeddingProvider(
            model="gemini-embedding-001",
            client=embedding_client(  # type: ignore[arg-type]
                [
                    SimpleNamespace(index=None, embedding=[1.0, 1.0]),
                    SimpleNamespace(index=1, embedding=[2.0, 2.0]),
                ]
            ),
        )

        response = provider.embed(["first", "second"])

        assert response.vectors == [[1.0, 1.0], [2.0, 2.0]]
        assert response.input_tokens is None


class TestFakeProvider:
    def test_fake_provider_selected_via_configuration(self) -> None:
        provider = build_llm_provider(make_settings(llm_provider="fake"))

        assert isinstance(provider, FakeLLMProvider)
        assert provider.model == "fake-llm-1"

    def test_fake_provider_needs_no_api_keys(self) -> None:
        provider = build_llm_provider(Settings(llm_provider="fake"))

        response = provider.complete("anything")

        assert response.text
        assert response.model == "fake-llm-1"

    def test_fake_provider_reports_zero_token_usage(self) -> None:
        provider = build_llm_provider(Settings(llm_provider="fake"))

        response = provider.complete("anything")

        assert response.input_tokens == 0
        assert response.output_tokens == 0

    def test_fake_extraction_response_parses_as_knowledge_objects(self) -> None:
        provider = build_llm_provider(Settings(llm_provider="fake"))

        response = provider.complete("chapter text", system=EXTRACTION_SYSTEM_PROMPT)

        objects, dropped = parse_extraction_response(response.text)
        assert len(objects) == 1
        assert objects[0].type == "Principle"
        assert dropped == []

    def test_fake_provider_answers_profile_stage_deterministically(self) -> None:
        provider = build_llm_provider(Settings(llm_provider="fake"))

        first = provider.complete("prompt", system=PROFILE_SYSTEM_PROMPT)
        second = provider.complete("different prompt", system=PROFILE_SYSTEM_PROMPT)

        assert first.text == second.text
        assert "profile" in first.text.lower()

    def test_fake_summary_response_parses_for_any_section_count(self) -> None:
        provider = build_llm_provider(Settings(llm_provider="fake"))

        response = provider.complete("chapter text", system=SUMMARY_SYSTEM_PROMPT)

        chapter_summary, section_summaries = parse_summary_response(response.text, 3)
        assert chapter_summary
        assert section_summaries == [None, None, None]

    def test_fake_embedding_provider_needs_no_api_keys(self) -> None:
        provider = build_embedding_provider(Settings(embedding_provider="fake"))

        assert isinstance(provider, FakeEmbeddingProvider)
        assert provider.model == "fake-embed-1"

    def test_fake_embeddings_are_deterministic_fixed_size_vectors(self) -> None:
        provider = build_embedding_provider(Settings(embedding_provider="fake"))

        first = provider.embed(["alpha", "a longer text"]).vectors
        second = provider.embed(["alpha", "a longer text"]).vectors

        assert first == second
        assert {len(vector) for vector in first} == {8}

    def test_fake_embedding_provider_reports_zero_token_usage(self) -> None:
        provider = build_embedding_provider(Settings(embedding_provider="fake"))

        assert provider.embed(["alpha"]).input_tokens == 0


class TestAnthropicProvider:
    def test_complete_sends_prompt_and_joins_text_blocks(self) -> None:
        captured: dict[str, Any] = {}

        def fake_create(**kwargs: Any) -> Any:
            captured.update(kwargs)
            return SimpleNamespace(
                model="claude-opus-4-8",
                stop_reason="end_turn",
                content=[
                    SimpleNamespace(type="thinking", thinking=""),
                    SimpleNamespace(type="text", text="Part one. "),
                    SimpleNamespace(type="text", text="Part two."),
                ],
                usage=SimpleNamespace(input_tokens=1200, output_tokens=34),
            )

        provider = AnthropicProvider(
            model="claude-opus-4-8",
            client=SimpleNamespace(messages=SimpleNamespace(create=fake_create)),  # type: ignore[arg-type]
        )

        response = provider.complete("Describe the book.", system="You are a librarian.")

        assert response.text == "Part one. Part two."
        assert response.model == "claude-opus-4-8"
        assert response.input_tokens == 1200
        assert response.output_tokens == 34
        assert captured["model"] == "claude-opus-4-8"
        assert captured["system"] == "You are a librarian."
        assert captured["messages"] == [{"role": "user", "content": "Describe the book."}]

    def test_refusal_stop_reason_raises(self) -> None:
        provider = AnthropicProvider(
            model="claude-opus-4-8",
            client=SimpleNamespace(  # type: ignore[arg-type]
                messages=SimpleNamespace(
                    create=lambda **kwargs: SimpleNamespace(
                        model="claude-opus-4-8", stop_reason="refusal", content=[]
                    )
                )
            ),
        )

        with pytest.raises(LLMError, match="refus"):
            provider.complete("Describe the book.")


class TestOpenAIProvider:
    def test_complete_sends_prompt_and_reads_first_choice(self) -> None:
        captured: dict[str, Any] = {}

        def fake_create(**kwargs: Any) -> Any:
            captured.update(kwargs)
            return SimpleNamespace(
                model="gpt-5.5",
                choices=[_choice("The profile.")],
                usage=SimpleNamespace(prompt_tokens=850, completion_tokens=120),
            )

        provider = OpenAIProvider(
            model="gpt-5.5",
            client=SimpleNamespace(  # type: ignore[arg-type]
                chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create))
            ),
        )

        response = provider.complete("Describe the book.", system="You are a librarian.")

        assert response.text == "The profile."
        assert response.model == "gpt-5.5"
        assert response.input_tokens == 850
        assert response.output_tokens == 120
        assert captured["model"] == "gpt-5.5"
        assert captured["messages"] == [
            {"role": "system", "content": "You are a librarian."},
            {"role": "user", "content": "Describe the book."},
        ]

    def test_missing_usage_yields_unknown_token_counts(self) -> None:
        # The OpenAI SDK types usage as optional; absence must not break calls.
        provider = OpenAIProvider(
            model="gpt-5.5",
            client=SimpleNamespace(  # type: ignore[arg-type]
                chat=SimpleNamespace(
                    completions=SimpleNamespace(
                        create=lambda **kwargs: SimpleNamespace(
                            model="gpt-5.5",
                            choices=[_choice("ok")],
                            usage=None,
                        )
                    )
                )
            ),
        )

        response = provider.complete("Describe the book.")

        assert response.input_tokens is None
        assert response.output_tokens is None

    def test_empty_completion_raises(self) -> None:
        provider = OpenAIProvider(
            model="gpt-5.5",
            client=SimpleNamespace(  # type: ignore[arg-type]
                chat=SimpleNamespace(
                    completions=SimpleNamespace(
                        create=lambda **kwargs: SimpleNamespace(model="gpt-5.5", choices=[])
                    )
                )
            ),
        )

        with pytest.raises(LLMError, match="empty"):
            provider.complete("Describe the book.")


def _chat_client(usage: Any) -> Any:
    """A client whose one completion carries ``usage`` as the vendor sent it."""
    return SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=lambda **kwargs: SimpleNamespace(
                    model=kwargs["model"],
                    choices=[_choice("ok")],
                    usage=usage,
                )
            )
        )
    )


class TestBilledOutputTokens:
    """What a completion is billed for is what a Run records as its output.

    Gemini's compatible endpoint counts only the visible answer in
    ``completion_tokens``; what the model spent thinking is billed as output and
    appears nowhere but as the gap in ``total_tokens``."""

    def test_gemini_output_includes_the_thinking_the_endpoint_leaves_out(self) -> None:
        provider = GeminiProvider(
            model="gemini-3.1-flash-lite",
            client=_chat_client(
                SimpleNamespace(prompt_tokens=13, completion_tokens=2, total_tokens=268)
            ),
        )

        response = provider.complete("How many primes are below 50?")

        assert response.input_tokens == 13
        assert response.output_tokens == 255

    def test_gemini_output_is_the_answer_alone_when_the_model_did_not_think(self) -> None:
        provider = GeminiProvider(
            model="gemini-3.1-flash-lite",
            client=_chat_client(
                SimpleNamespace(prompt_tokens=13, completion_tokens=2, total_tokens=15)
            ),
        )

        assert provider.complete("How many primes are below 50?").output_tokens == 2

    def test_gemini_without_a_total_falls_back_to_the_answer_count(self) -> None:
        provider = GeminiProvider(
            model="gemini-3.1-flash-lite",
            client=_chat_client(
                SimpleNamespace(prompt_tokens=13, completion_tokens=2, total_tokens=None)
            ),
        )

        assert provider.complete("How many primes are below 50?").output_tokens == 2

    def test_gemini_never_records_less_than_the_answer(self) -> None:
        # A total that does not add up is not a reason to under-report.
        provider = GeminiProvider(
            model="gemini-3.1-flash-lite",
            client=_chat_client(
                SimpleNamespace(prompt_tokens=13, completion_tokens=2, total_tokens=10)
            ),
        )

        assert provider.complete("How many primes are below 50?").output_tokens == 2

    def test_openai_output_is_the_completion_count_untouched(self) -> None:
        # OpenAI documents completion_tokens as already including reasoning
        # tokens, so the total must not be used to add them a second time.
        provider = OpenAIProvider(
            model="gpt-5.5",
            client=_chat_client(
                SimpleNamespace(prompt_tokens=13, completion_tokens=258, total_tokens=271)
            ),
        )

        assert provider.complete("How many primes are below 50?").output_tokens == 258
