"""Unit tests for provider-owned Limits and Preference validation.

Vocabulary (CONTEXT.md): a Limit is a provider-declared API fact resolved per
(vendor, model) at construction; a Preference is a user choice validated
against Limits before any call is made.
"""

import logging
from types import SimpleNamespace
from typing import Any

import pytest

from booksmart_core.config import Settings
from booksmart_core.fakes import FakeEmbeddingProvider, FakeLLMProvider
from booksmart_core.llm import (
    _GEMINI_LLM_LIMITS,
    AnthropicProvider,
    GeminiEmbeddingProvider,
    GeminiProvider,
    OpenAIEmbeddingProvider,
    OpenAIProvider,
    ProviderConfigError,
    build_llm_provider,
)


class TestLLMLimitResolution:
    @pytest.mark.parametrize(
        ("model", "max_output_tokens", "efforts"),
        [
            ("gemini-3.1-flash-lite", 65536, "none minimal low medium high"),
            ("gemini-3.5-flash-lite", 65536, "none minimal low medium high"),
            ("gemini-3.6-flash", 65536, "none minimal low medium high"),
            ("gemini-3-flash-preview", 65536, "none minimal low medium high"),
            ("gemini-3.8-flash", 65536, "low medium high"),
            ("gemini-3.1-pro-preview", 65536, "low medium high"),
            ("gemini-4-carbon", 32768, "low medium high"),
            ("gemini-4-neon", 65536, "low medium high xhigh"),
            ("gemini-4-hydrogen", 65536, "low medium high xhigh"),
            ("gemini-helium", 65536, "none minimal low medium high xhigh"),
        ],
    )
    def test_current_gemini_models_resolve_to_their_own_limits(
        self,
        caplog: pytest.LogCaptureFixture,
        model: str,
        max_output_tokens: int,
        efforts: str,
    ) -> None:
        # The values the live probe of 2027-01-01 observed, not the vendor
        # default: a fall-through under-reports output and warns on every run.
        with caplog.at_level(logging.WARNING, logger="booksmart_core.llm"):
            provider = GeminiProvider(model=model, api_key="test")

        assert provider.max_output_tokens == max_output_tokens
        assert provider.valid_reasoning_efforts == tuple(efforts.split())
        assert caplog.records == []

    @pytest.mark.parametrize("model", ["gemini-3.5-flash", "gemini-2.5-flash"])
    def test_gemini_id_served_by_another_model_takes_the_unknown_model_path(
        self, caplog: pytest.LogCaptureFixture, model: str
    ) -> None:
        # Both still answer, but as a different model, so neither has Limits of
        # its own to declare. A deployment that pinned one is told, once.
        with caplog.at_level(logging.WARNING, logger="booksmart_core.llm"):
            provider = GeminiProvider(model=model, api_key="test")

        assert provider.max_output_tokens == 32000
        assert provider.valid_reasoning_efforts is None
        assert len(caplog.records) == 1
        assert f"unknown gemini model {model!r}" in caplog.records[0].message

    def test_the_gemini_default_is_a_stable_model_the_table_knows(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        # Selecting the provider without naming a model must not land on an id
        # the vendor has retired, may retire at two weeks' notice (a preview),
        # or swaps for another model at each release (a -latest alias).
        settings = Settings(llm_provider="gemini", gemini_api_key="test")

        with caplog.at_level(logging.WARNING, logger="booksmart_core.llm"):
            provider = build_llm_provider(settings)

        assert isinstance(provider, GeminiProvider)
        assert provider.valid_reasoning_efforts is not None
        assert caplog.records == []
        assert "preview" not in provider.model
        assert not provider.model.endswith("-latest")

    def test_known_anthropic_model_resolves_max_output_tokens(self) -> None:
        # The SDK's non-streaming ceiling, not the model's 128k API cap.
        provider = AnthropicProvider(model="claude-opus-4-8", api_key="test")

        assert provider.max_output_tokens == 20000

    def test_known_openai_model_resolves_max_output_tokens(self) -> None:
        provider = OpenAIProvider(model="gpt-5.5", api_key="test")

        assert provider.max_output_tokens == 128000

    def test_cheap_tier_models_resolve_from_the_tables_not_the_vendor_default(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        # The cheap tiers are the point here: before they were tabulated they
        # fell through to a vendor default that under-reported OpenAI's output
        # Limit 4x, and said so in a warning on every run.
        with caplog.at_level(logging.WARNING, logger="booksmart_core.llm"):
            mini = OpenAIProvider(model="gpt-5-mini", api_key="test")
            nano = OpenAIProvider(model="gpt-5-nano", api_key="test")
            haiku = AnthropicProvider(model="claude-haiku-4-5", api_key="test")

        assert mini.max_output_tokens == 128000
        assert nano.max_output_tokens == 128000
        # Haiku declares half the output of Opus and Sonnet, but resolves to the
        # same 20000: the SDK's non-streaming threshold binds before the model's
        # own Limit does, and that threshold ignores the model.
        assert haiku.max_output_tokens == 20000
        assert caplog.records == []

    def test_gpt_5_generation_accepts_minimal_effort_and_gpt_5_5_does_not(self) -> None:
        # The two tuples are mirror images: the gpt-5 generation takes "minimal"
        # but predates both "none" (gpt-5.1) and "xhigh" (gpt-5.1-codex-max).
        mini = OpenAIProvider(model="gpt-5-mini", api_key="test")
        nano = OpenAIProvider(model="gpt-5-nano", api_key="test")
        gpt55 = OpenAIProvider(model="gpt-5.5", api_key="test")

        assert mini.valid_reasoning_efforts == ("minimal", "low", "medium", "high")
        assert nano.valid_reasoning_efforts == ("minimal", "low", "medium", "high")
        assert gpt55.valid_reasoning_efforts is not None
        assert "minimal" not in gpt55.valid_reasoning_efforts

    def test_unknown_model_falls_back_to_vendor_defaults_with_log(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.WARNING, logger="booksmart_core.llm"):
            provider = GeminiProvider(model="gemini-9-experimental", api_key="test")

        assert provider.max_output_tokens == 32000
        assert provider.valid_reasoning_efforts is None
        assert any("gemini-9-experimental" in record.message for record in caplog.records)

    def test_unknown_anthropic_model_falls_back_to_vendor_defaults_with_log(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.WARNING, logger="booksmart_core.llm"):
            provider = AnthropicProvider(model="claude-10", api_key="test")

        assert provider.max_output_tokens == 20000
        assert any("claude-10" in record.message for record in caplog.records)

    def test_unknown_openai_model_falls_back_to_vendor_defaults_with_log(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.WARNING, logger="booksmart_core.llm"):
            provider = OpenAIProvider(model="gpt-7", api_key="test")

        assert provider.max_output_tokens == 32000
        assert provider.valid_reasoning_efforts is None
        assert any("gpt-7" in record.message for record in caplog.records)

    def test_complete_sends_the_models_own_output_token_limit(self) -> None:
        captured: dict[str, Any] = {}

        def fake_create(**kwargs: Any) -> Any:
            captured.update(kwargs)
            return SimpleNamespace(
                model="gemini-3.6-flash",
                choices=[
                    SimpleNamespace(
                        finish_reason="stop", message=SimpleNamespace(content="ok")
                    )
                ],
                usage=None,
            )

        provider = GeminiProvider(
            model="gemini-3.6-flash",
            client=SimpleNamespace(  # type: ignore[arg-type]
                chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create))
            ),
        )

        provider.complete("Extract.")

        assert captured["max_completion_tokens"] == 65536

    def test_anthropic_complete_sends_the_models_own_output_token_limit(self) -> None:
        captured: dict[str, Any] = {}

        def fake_create(**kwargs: Any) -> Any:
            captured.update(kwargs)
            return SimpleNamespace(
                model="claude-opus-4-8",
                stop_reason="end_turn",
                content=[SimpleNamespace(type="text", text="ok")],
                usage=SimpleNamespace(input_tokens=1, output_tokens=1),
            )

        provider = AnthropicProvider(
            model="claude-opus-4-8",
            client=SimpleNamespace(messages=SimpleNamespace(create=fake_create)),  # type: ignore[arg-type]
        )

        provider.complete("Describe.")

        assert captured["max_tokens"] == 20000


class TestReasoningEffortValidation:
    def test_invalid_effort_for_known_model_raises_naming_both_sides(self) -> None:
        with pytest.raises(ProviderConfigError) as excinfo:
            GeminiProvider(
                model="gemini-3.1-pro-preview", api_key="test", reasoning_effort="none"
            )

        message = str(excinfo.value)
        assert "'none'" in message
        assert "gemini-3.1-pro-preview" in message
        assert "low, medium, high" in message

    @pytest.mark.parametrize("effort", ["none", "minimal"])
    @pytest.mark.parametrize(
        "model",
        [
            "gemini-3.8-flash",
            "gemini-3.1-pro-preview",
            "gemini-4-carbon",
            "gemini-4-neon",
            "gemini-4-hydrogen",
        ],
    )
    def test_gemini_models_that_cannot_stop_thinking_refuse_to_be_told_to(
        self, model: str, effort: str
    ) -> None:
        # Not a pro-tier trait: the newest Flash refuses both as well.
        with pytest.raises(ProviderConfigError, match=f"'{effort}' is not valid for {model}"):
            GeminiProvider(model=model, api_key="test", reasoning_effort=effort)

    def test_xhigh_is_a_per_model_fact_on_gemini(self) -> None:
        # The endpoint knows "xhigh", but only some of its models take it.
        helium = GeminiProvider(model="gemini-helium", api_key="test", reasoning_effort="xhigh")

        assert helium.reasoning_effort == "xhigh"
        for model in ("gemini-3.1-flash-lite", "gemini-3.8-flash", "gemini-4-carbon"):
            with pytest.raises(ProviderConfigError, match="'xhigh'"):
                GeminiProvider(model=model, api_key="test", reasoning_effort="xhigh")

    def test_efforts_the_current_gemini_tiers_accept_are_accepted(self) -> None:
        # The other half of validation: a Preference the model does take must
        # survive construction rather than being rejected with its neighbours.
        flash_lite = GeminiProvider(
            model="gemini-3.1-flash-lite", api_key="test", reasoning_effort="none"
        )
        pro = GeminiProvider(
            model="gemini-3.1-pro-preview", api_key="test", reasoning_effort="low"
        )

        assert flash_lite.reasoning_effort == "none"
        assert pro.reasoning_effort == "low"

    def test_valid_effort_for_known_model_is_accepted(self) -> None:
        provider = GeminiProvider(
            model="gemini-3.6-flash", api_key="test", reasoning_effort="none"
        )

        assert provider.reasoning_effort == "none"

    def test_effort_the_gpt_5_generation_predates_is_rejected(self) -> None:
        # "none" arrived with gpt-5.1 and "xhigh" after gpt-5.1-codex-max, so a
        # Preference carrying either is a config error on mini/nano — before they
        # both passed through unvalidated for the API to reject at call time.
        for effort in ("none", "xhigh"):
            with pytest.raises(ProviderConfigError) as excinfo:
                OpenAIProvider(model="gpt-5-mini", api_key="test", reasoning_effort=effort)

            message = str(excinfo.value)
            assert f"{effort!r}" in message
            assert "gpt-5-mini" in message
            assert "minimal, low, medium, high" in message

    def test_minimal_effort_is_accepted_on_the_gpt_5_generation(self) -> None:
        provider = OpenAIProvider(model="gpt-5-nano", api_key="test", reasoning_effort="minimal")

        assert provider.reasoning_effort == "minimal"

    def test_effort_on_unknown_model_passes_through_as_logged_gamble(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.WARNING, logger="booksmart_core.llm"):
            provider = GeminiProvider(
                model="gemini-9-experimental", api_key="test", reasoning_effort="none"
            )

        assert provider.reasoning_effort == "none"
        assert any(
            "reasoning_effort" in record.message and "'none'" in record.message
            for record in caplog.records
        )

    def test_build_llm_provider_surfaces_construction_time_validation(self) -> None:
        settings = Settings(
            llm_provider="gemini",
            llm_model="gemini-3.1-pro-preview",
            llm_reasoning_effort="none",
            gemini_api_key="test",
        )

        with pytest.raises(ProviderConfigError):
            build_llm_provider(settings)

    def test_anthropic_ignores_the_effort_preference_rather_than_validating_it(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        # The None in the Anthropic table is not "unknown, so gamble" — it is
        # "nothing to validate": build_llm_provider never forwards the effort to
        # AnthropicProvider, which takes no such argument. So an effort that no
        # Claude model would accept is neither rejected nor warned about; it
        # simply cannot reach the API. Pins the reason the table entry is None.
        settings = Settings(
            llm_provider="anthropic",
            llm_model="claude-haiku-4-5",
            llm_reasoning_effort="xhigh",
            anthropic_api_key="test",
        )

        with caplog.at_level(logging.WARNING, logger="booksmart_core.llm"):
            provider = build_llm_provider(settings)

        assert isinstance(provider, AnthropicProvider)
        assert caplog.records == []


class TestLowestEffort:
    def test_every_gemini_row_lists_its_efforts_lowest_first(self) -> None:
        # The order carries meaning: the first entry is what an unset effort
        # becomes and what a refused "none" is pointed at. The scale is every
        # effort the compatible endpoint defines, least thinking first.
        scale = ("none", "minimal", "low", "medium", "high", "xhigh")

        for model, limits in _GEMINI_LLM_LIMITS.items():
            efforts = limits.valid_reasoning_efforts
            assert efforts is not None, model
            assert list(efforts) == sorted(efforts, key=scale.index), model

    def test_a_refused_none_names_the_lowest_effort_the_model_accepts(self) -> None:
        with pytest.raises(ProviderConfigError) as excinfo:
            GeminiProvider(
                model="gemini-3.1-pro-preview", api_key="test", reasoning_effort="none"
            )

        assert "the lowest it accepts is 'low'" in str(excinfo.value)

    def test_another_refused_effort_is_not_pointed_at_the_lowest(self) -> None:
        # Someone who asked for more thinking than the model has is not helped
        # by being told how little it can do.
        with pytest.raises(ProviderConfigError) as excinfo:
            GeminiProvider(
                model="gemini-3.1-pro-preview", api_key="test", reasoning_effort="xhigh"
            )

        assert "lowest" not in str(excinfo.value)

    def test_openai_refuses_none_as_it_always_has(self) -> None:
        # Only the Gemini rows promise an order, so only Gemini names a lowest.
        with pytest.raises(ProviderConfigError) as excinfo:
            OpenAIProvider(model="gpt-5-mini", api_key="test", reasoning_effort="none")

        assert str(excinfo.value) == (
            "reasoning_effort 'none' is not valid for gpt-5-mini; "
            "valid: minimal, low, medium, high"
        )


class TestEmbeddingLimitResolution:
    def test_known_openai_models_resolve_batch_and_dimensions(self) -> None:
        small = OpenAIEmbeddingProvider(model="text-embedding-3-small", api_key="test")
        large = OpenAIEmbeddingProvider(model="text-embedding-3-large", api_key="test")

        assert small.max_batch == 2048
        assert small.embedding_dimensions == 1536
        assert large.embedding_dimensions == 3072

    def test_openai_caps_the_tokens_one_request_may_carry(self) -> None:
        # Endpoint-wide, so it holds for a model the table has never heard of —
        # which is the case where nothing else about the model is known.
        known = OpenAIEmbeddingProvider(model="text-embedding-3-small", api_key="test")
        unknown = OpenAIEmbeddingProvider(model="text-embedding-9", api_key="test")

        assert known.max_batch_tokens == 300_000
        assert unknown.max_batch_tokens == 300_000

    def test_a_vendor_with_no_known_request_token_cap_declares_none(self) -> None:
        provider = GeminiEmbeddingProvider(model="gemini-embedding-001", api_key="test")

        assert provider.max_batch_tokens is None

    @pytest.mark.parametrize("model", ["gemini-embedding-001", "gemini-embedding-2"])
    def test_known_gemini_models_resolve_batch_and_dimensions(
        self, caplog: pytest.LogCaptureFixture, model: str
    ) -> None:
        with caplog.at_level(logging.WARNING, logger="booksmart_core.llm"):
            provider = GeminiEmbeddingProvider(model=model, api_key="test")

        assert provider.max_batch == 100
        assert provider.embedding_dimensions == 3072
        assert caplog.records == []

    def test_unknown_model_falls_back_to_vendor_defaults_with_log(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.WARNING, logger="booksmart_core.llm"):
            provider = GeminiEmbeddingProvider(model="gemini-embedding-999", api_key="test")

        assert provider.max_batch == 100
        assert provider.embedding_dimensions is None
        assert any("gemini-embedding-999" in record.message for record in caplog.records)


class TestFakeProviderLimits:
    def test_fake_llm_exposes_limits(self) -> None:
        provider = FakeLLMProvider()

        assert provider.max_output_tokens == 32000

    def test_fake_embedder_exposes_limits(self) -> None:
        provider = FakeEmbeddingProvider()

        assert provider.max_batch == 100
        assert provider.embedding_dimensions == 8

    def test_unknown_fake_models_fall_back_to_vendor_defaults_with_log(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.WARNING, logger="booksmart_core.llm"):
            llm = FakeLLMProvider(model="fake-llm-2")
            embedder = FakeEmbeddingProvider(model="fake-embed-2")

        assert llm.max_output_tokens == 32000
        assert embedder.max_batch == 100
        assert embedder.embedding_dimensions is None
        assert len(caplog.records) == 2
