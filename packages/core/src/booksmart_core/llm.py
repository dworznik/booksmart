"""Configurable LLM provider layer.

Providers are selected by ``Settings`` (llm_provider / llm_model), never
hardcoded, so ingestion stages that need a model (profile generation, knowledge
extraction, embeddings) all share one seam. API keys come from ``Settings``
alone — there is no environment fallback; ``build_llm_provider`` /
``build_embedding_provider`` raise ``MissingAPIKeyError`` when the selected
provider's key is absent.

Vendor API facts live here too (see CONTEXT.md): a Limit is a
provider-declared API fact resolved per (vendor, model) at construction and
exposed as plain instance attributes; a Preference is a user choice validated
against Limits before any call is made. Consumers ask the provider
(`embedder.max_batch`), never a vendor. Limits change only via the tables in
this module — an env-overridable Limit would just be a Preference with a
scarier name.
"""

import copy
import logging
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, Protocol, Self, TypeVar

import anthropic
import openai
from openai.types.chat import ChatCompletionMessageParam
from openai.types.completion_usage import CompletionUsage

from booksmart_core.config import Settings

# ProviderConfigError is defined in booksmart_core.errors now; re-exported here because
# provider construction (and booksmart_core.vectors) has always raised it from this seam.
from booksmart_core.errors import (
    MissingAPIKeyError,
    OutputBudgetError,
    ProviderConfigError,
    ProviderResponseError,
)

if TYPE_CHECKING:
    # For annotations only: the stages module imports this one.
    from booksmart_core.stages import Stage

logger = logging.getLogger(__name__)

# Both SDKs retry rate limits and transient errors with exponential backoff,
# honoring Retry-After; the default of 2 attempts gives up too easily for a
# long unattended ingestion run.
CLIENT_MAX_RETRIES = 4

# Gemini is served through Google's OpenAI-compatible endpoint, so the OpenAI
# SDK covers both and Gemini needs no dependency of its own. Both halves stay
# here by choice, not inertia. Completions lose nothing a whole-book ingest
# needs: thinking tokens are recoverable from the total, and effort levels pass
# through. Embeddings cannot send a task type, but the form they get by default
# already scores perfectly on the dense-only eval. What it costs is known: no
# embedding token counts, and a `model` field that echoes the requested id even
# when another model answered. Two things would change this: Google giving the
# layer an end date or dropping a call used here, or a need the route cannot
# carry. Its being "still in beta" is not one. The way out would be plain REST
# calls, not Google's SDK (#43).
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"

DEFAULT_MODELS = {
    "anthropic": "claude-opus-4-8",
    "openai": "gpt-5.5",
    # A stable id, not a preview one: this is what a deployment gets when it
    # names no model, so it should be the entry least likely to move under it.
    # It must have a row in _GEMINI_LLM_LIMITS; losing that row means choosing
    # a new default in the same change.
    "gemini": "gemini-helium",
    # Deterministic canned responses, no keys or network (CI, local dev).
    "fake": "fake-llm-1",
}

# Anthropic offers no embeddings API, so the embedding provider is configured
# separately (BOOKSMART_EMBEDDING_PROVIDER / BOOKSMART_EMBEDDING_MODEL).
DEFAULT_EMBEDDING_MODELS = {
    "openai": "text-embedding-3-small",
    "gemini": "gemini-embedding-001",
    # Deterministic fixed-size vectors, no keys or network (CI, local dev).
    "fake": "fake-embed-1",
}


@dataclass(frozen=True)
class LLMLimits:
    """Provider-declared API facts for one (vendor, model)."""

    max_output_tokens: int
    # None means unknown: reasoning-effort Preferences pass through to the API
    # unvalidated (a logged gamble) instead of being rejected here.
    valid_reasoning_efforts: tuple[str, ...] | None = None


@dataclass(frozen=True)
class EmbeddingLimits:
    """Provider-declared API facts for one (vendor, embedding model)."""

    max_batch: int
    embedding_dimensions: int | None = None  # None means unknown
    # The most tokens one request may carry, summed over all of its inputs.
    # None means no cap is known, and batches are bounded by `max_batch` alone.
    max_batch_tokens: int | None = None


# Per-model Limits tables plus a conservative per-vendor default, so unknown
# (new) models stay usable day one with one log line. If we know the Limit we
# enforce it; if we don't, we say so and defer to the API.

_ANTHROPIC_LLM_LIMITS = {
    # Each model declares a different output Limit (Opus 4.8 and Sonnet 5 at
    # 128k, Haiku 4.5 at 64k), but none of them is the one that binds: this
    # provider calls the API non-streaming, and the SDK refuses non-streaming
    # requests above ~21.3k tokens ("streaming is required for operations that
    # may take longer than 10 minutes"). That threshold is a hardcoded
    # throughput heuristic which never consults the model, so the Limit we can
    # actually use is the same for every Claude model — which is why Haiku 4.5
    # takes the same 20000 despite declaring half the output of the other two.
    # valid_reasoning_efforts stays None: the Anthropic provider does not take
    # the reasoning-effort Preference, so there is nothing to validate.
    "claude-opus-4-8": LLMLimits(max_output_tokens=20000),
    "claude-sonnet-5": LLMLimits(max_output_tokens=20000),
    "claude-haiku-4-5": LLMLimits(max_output_tokens=20000),
}
_ANTHROPIC_LLM_DEFAULT = LLMLimits(max_output_tokens=20000)

_OPENAI_LLM_LIMITS = {
    # gpt-5.5 does not accept "minimal" (unlike earlier gpt-5 models).
    "gpt-5.5": LLMLimits(
        max_output_tokens=128000,
        valid_reasoning_efforts=("none", "low", "medium", "high", "xhigh"),
    ),
    # The gpt-5 generation is the mirror image of gpt-5.5: it takes "minimal",
    # but predates both "none" (gpt-5.1) and "xhigh" (gpt-5.1-codex-max). Its
    # output Limit is the same 128k as gpt-5.5 — 4x what the vendor default
    # guesses for an unknown model.
    "gpt-5-mini": LLMLimits(
        max_output_tokens=128000,
        valid_reasoning_efforts=("minimal", "low", "medium", "high"),
    ),
    "gpt-5-nano": LLMLimits(
        max_output_tokens=128000,
        valid_reasoning_efforts=("minimal", "low", "medium", "high"),
    ),
}
_OPENAI_LLM_DEFAULT = LLMLimits(max_output_tokens=32000)

# Gemini's roster churns faster than a frontier-only table can track, and an id
# the vendor retires does not always stop answering: it may be served by another
# model instead. The compatible endpoint hides that by echoing the requested id,
# so an answer alone proves nothing. Hence the rule: an id earns a row when the
# vendor's native endpoint reports the same id back in `modelVersion`, and loses
# it on the first probe that returns 404 or another model. That leaves out
# routed ids and the `-latest` aliases, which resolve to the vendor default with
# the usual warning. A row records what the vendor accepts, not a
# recommendation, so previews are listed too.
# Output Limits are models.list's outputTokenLimit. Probed 2027-01-01 (#44).
_GEMINI_LLM_LIMITS = {
    # These take every effort short of "xhigh".
    "gemini-3.1-flash-lite": LLMLimits(
        max_output_tokens=65536,
        valid_reasoning_efforts=("none", "minimal", "low", "medium", "high"),
    ),
    "gemini-3.5-flash-lite": LLMLimits(
        max_output_tokens=65536,
        valid_reasoning_efforts=("none", "minimal", "low", "medium", "high"),
    ),
    "gemini-3.6-flash": LLMLimits(
        max_output_tokens=65536,
        valid_reasoning_efforts=("none", "minimal", "low", "medium", "high"),
    ),
    "gemini-3-flash-preview": LLMLimits(
        max_output_tokens=65536,
        valid_reasoning_efforts=("none", "minimal", "low", "medium", "high"),
    ),
    # From here to gemini-4-hydrogen, models that cannot stop thinking: both
    # "none" and "minimal" answer 400 "Thinking level MINIMAL is not supported
    # for this model". It is not a pro-tier trait; the newest Flash is one.
    "gemini-3.8-flash": LLMLimits(
        max_output_tokens=65536,
        valid_reasoning_efforts=("low", "medium", "high"),
    ),
    "gemini-3.1-pro-preview": LLMLimits(
        max_output_tokens=65536,
        valid_reasoning_efforts=("low", "medium", "high"),
    ),
    # Half the output of every other row. The vendor also quotes 65536 for it,
    # but this provider does not stream and 32768 is the non-streaming figure.
    "gemini-4-carbon": LLMLimits(
        max_output_tokens=32768,
        valid_reasoning_efforts=("low", "medium", "high"),
    ),
    "gemini-4-neon": LLMLimits(
        max_output_tokens=65536,
        valid_reasoning_efforts=("low", "medium", "high", "xhigh"),
    ),
    "gemini-4-hydrogen": LLMLimits(
        max_output_tokens=65536,
        valid_reasoning_efforts=("low", "medium", "high", "xhigh"),
    ),
    # Takes every effort the endpoint defines, but "none" and "minimal" are
    # near-off rather than off: a few such calls still spent thinking tokens.
    "gemini-helium": LLMLimits(
        max_output_tokens=65536,
        valid_reasoning_efforts=("none", "minimal", "low", "medium", "high", "xhigh"),
    ),
}
_GEMINI_LLM_DEFAULT = LLMLimits(max_output_tokens=32000)

# Both request caps are endpoint-wide facts, not per-model: 2048 inputs, and
# 300,000 tokens summed across them. The second answers 400
# (`max_tokens_per_request`) and is the one that binds once inputs are a few
# hundred tokens each — a full batch of passages is more than twice over it.
_OPENAI_MAX_BATCH = 2048
_OPENAI_MAX_BATCH_TOKENS = 300_000

_OPENAI_EMBEDDING_LIMITS = {
    "text-embedding-3-small": EmbeddingLimits(
        max_batch=_OPENAI_MAX_BATCH,
        embedding_dimensions=1536,
        max_batch_tokens=_OPENAI_MAX_BATCH_TOKENS,
    ),
    "text-embedding-3-large": EmbeddingLimits(
        max_batch=_OPENAI_MAX_BATCH,
        embedding_dimensions=3072,
        max_batch_tokens=_OPENAI_MAX_BATCH_TOKENS,
    ),
}
_OPENAI_EMBEDDING_DEFAULT = EmbeddingLimits(
    max_batch=_OPENAI_MAX_BATCH, max_batch_tokens=_OPENAI_MAX_BATCH_TOKENS
)

_GEMINI_EMBEDDING_LIMITS = {
    "gemini-embedding-001": EmbeddingLimits(max_batch=100, embedding_dimensions=3072),
    # Sent bare text like the other, without the task prefixes its vendor
    # documents: prefixed and bare vectors under one model name are different
    # vectors, which the Model lock could not tell apart (#46).
    "gemini-embedding-2": EmbeddingLimits(max_batch=100, embedding_dimensions=3072),
}
_GEMINI_EMBEDDING_DEFAULT = EmbeddingLimits(max_batch=100)

LimitsT = TypeVar("LimitsT", LLMLimits, EmbeddingLimits)


def resolve_limits(
    vendor: str, model: str, table: dict[str, LimitsT], default: LimitsT
) -> LimitsT:
    """Look up a model's Limits in its provider module's table, falling back to
    the conservative vendor default (with one log line) for unknown models."""
    limits = table.get(model)
    if limits is not None:
        return limits
    logger.warning(
        "unknown %s model %r: assuming conservative vendor-default limits %s",
        vendor,
        model,
        default,
    )
    return default


def _validate_reasoning_effort(
    vendor: str,
    model: str,
    effort: str | None,
    valid: tuple[str, ...] | None,
    *,
    lowest_first: bool = False,
) -> None:
    """Refuse an effort the model's Limit does not list, before any call.

    ``lowest_first`` says the vendor's rows promise that order, which lets a
    refused "none" be answered with the least thinking the model can do. The
    effort is still refused, never moved there: what to spend is the
    deployment's choice."""
    if effort is None:
        return
    if valid is None:
        logger.warning(
            "cannot validate reasoning_effort %r for unknown %s model %r; "
            "passing it through — the API may reject it",
            effort,
            vendor,
            model,
        )
        return
    if effort not in valid:
        message = f"reasoning_effort {effort!r} is not valid for {model}; valid: {', '.join(valid)}"
        if lowest_first and effort == "none":
            message += f" (the lowest it accepts is {valid[0]!r})"
        raise ProviderConfigError(message)


def strip_fences(text: str) -> str:
    """Models occasionally wrap JSON in ``` fences despite instructions."""
    if not text.startswith("```"):
        return text
    lines = text.splitlines()[1:]
    if lines and lines[-1].strip() == "```":
        lines = lines[:-1]
    return "\n".join(lines)


class LLMError(ProviderResponseError):
    """The provider returned no usable completion (refusal, empty response).

    A descriptive subclass of ProviderResponseError, so it is retriable and a
    Runner classifies it the same way as any other bad model response."""


@dataclass(frozen=True)
class LLMResponse:
    text: str
    model: str
    # Billable token counts as reported by the provider; None when the
    # provider did not report usage.
    input_tokens: int | None = None
    output_tokens: int | None = None


class LLMProvider(Protocol):
    model: str

    def complete(self, prompt: str, *, system: str | None = None) -> LLMResponse: ...


class AnthropicProvider:
    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        client: anthropic.Anthropic | None = None,
    ) -> None:
        self.model = model
        limits = resolve_limits("anthropic", model, _ANTHROPIC_LLM_LIMITS, _ANTHROPIC_LLM_DEFAULT)
        self.max_output_tokens = limits.max_output_tokens
        self._client = client or anthropic.Anthropic(
            api_key=api_key, max_retries=CLIENT_MAX_RETRIES
        )

    def complete(self, prompt: str, *, system: str | None = None) -> LLMResponse:
        response = self._client.messages.create(
            model=self.model,
            max_tokens=self.max_output_tokens,
            system=system if system is not None else anthropic.omit,
            messages=[{"role": "user", "content": prompt}],
        )
        if response.stop_reason == "refusal":
            raise LLMError(f"{self.model} refused the request")
        if response.stop_reason == "max_tokens":
            # No effort to lower: this provider does not take the Preference.
            # Nor thinking to report, which it never asks the model for.
            raise OutputBudgetError(
                self.model,
                self.max_output_tokens,
                input_tokens=response.usage.input_tokens,
                output_tokens=response.usage.output_tokens,
            )
        text = "".join(block.text for block in response.content if block.type == "text")
        return LLMResponse(
            text=text,
            model=response.model,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
        )


class OpenAIProvider:
    # Overridden by OpenAI-compatible subclasses so limit resolution and
    # error messages speak about the actual vendor.
    _vendor: ClassVar[str] = "openai"
    _llm_limits: ClassVar[dict[str, LLMLimits]] = _OPENAI_LLM_LIMITS
    _llm_default_limits: ClassVar[LLMLimits] = _OPENAI_LLM_DEFAULT
    # Whether every row of the table lists its efforts lowest first, so that
    # the first one can be named or sent as the least the model accepts.
    _efforts_lowest_first: ClassVar[bool] = False

    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        base_url: str | None = None,
        client: openai.OpenAI | None = None,
        reasoning_effort: str | None = None,
    ) -> None:
        self.model = model
        limits = resolve_limits(self._vendor, model, self._llm_limits, self._llm_default_limits)
        self.max_output_tokens = limits.max_output_tokens
        self.valid_reasoning_efforts = limits.valid_reasoning_efforts
        _validate_reasoning_effort(
            self._vendor,
            model,
            reasoning_effort,
            limits.valid_reasoning_efforts,
            lowest_first=self._efforts_lowest_first,
        )
        self.reasoning_effort = reasoning_effort
        self._client = client or openai.OpenAI(
            api_key=api_key, base_url=base_url, max_retries=CLIENT_MAX_RETRIES
        )

    def complete(self, prompt: str, *, system: str | None = None) -> LLMResponse:
        messages: list[ChatCompletionMessageParam] = []
        if system is not None:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        # Via extra_body because a Preference is a plain str here, while the
        # SDK's reasoning_effort param is a Literal of the efforts OpenAI itself
        # accepts — too narrow for a seam that also serves Gemini's compat layer,
        # whose valid efforts are its own. The table, not the SDK type, is what
        # validates this value (see _validate_reasoning_effort).
        extra_body = (
            {"reasoning_effort": self.reasoning_effort} if self.reasoning_effort else None
        )
        response = self._client.chat.completions.create(
            model=self.model,
            max_completion_tokens=self.max_output_tokens,
            messages=messages,
            extra_body=extra_body,
        )
        choice = response.choices[0] if response.choices else None
        # Asked before whether there is an answer: a budget that all went on
        # thinking leaves none, and that is not the retriable kind of empty.
        if choice is not None and choice.finish_reason == "length":
            spent = response.usage
            raise OutputBudgetError(
                self.model,
                self.max_output_tokens,
                input_tokens=spent.prompt_tokens if spent else None,
                output_tokens=self._billed_output_tokens(spent) if spent else None,
                thinking_tokens=self._thinking_tokens(spent) if spent else None,
                can_lower_effort=not self._calls_at_lowest_effort(),
            )
        if choice is None or choice.message.content is None:
            raise LLMError(f"{self.model} returned an empty completion")
        usage = response.usage
        return LLMResponse(
            text=choice.message.content,
            model=response.model,
            input_tokens=usage.prompt_tokens if usage else None,
            output_tokens=self._billed_output_tokens(usage) if usage else None,
        )

    def _billed_output_tokens(self, usage: CompletionUsage) -> int | None:
        """The output this completion is billed for. OpenAI's
        ``completion_tokens`` already includes what the model spent reasoning."""
        return usage.completion_tokens

    def _calls_at_lowest_effort(self) -> bool:
        """Whether the effort this provider sends is known to be the lowest its
        model accepts, so that no lower one is left to set."""
        valid = self.valid_reasoning_efforts
        if not self._efforts_lowest_first or not valid:
            return False
        return self.reasoning_effort == valid[0]

    def _thinking_tokens(self, usage: CompletionUsage) -> int | None:
        """How much of the output went to thinking, where the vendor says."""
        details = usage.completion_tokens_details
        return details.reasoning_tokens if details else None


# The Stages that get the lowest effort when none is set. Extraction is left
# out on purpose: thinking is what finds the second tier of a chapter's
# knowledge objects, so there the vendor's default stays.
_GEMINI_LOWEST_EFFORT_STAGES: frozenset["Stage"] = frozenset({"profile", "summaries"})


class GeminiProvider(OpenAIProvider):
    _vendor: ClassVar[str] = "gemini"
    _llm_limits: ClassVar[dict[str, LLMLimits]] = _GEMINI_LLM_LIMITS
    _llm_default_limits: ClassVar[LLMLimits] = _GEMINI_LLM_DEFAULT
    _efforts_lowest_first: ClassVar[bool] = True

    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        client: openai.OpenAI | None = None,
        reasoning_effort: str | None = None,
    ) -> None:
        super().__init__(
            model,
            api_key=api_key,
            base_url=GEMINI_BASE_URL,
            client=client,
            reasoning_effort=reasoning_effort,
        )

    def for_stage(self, stage: "Stage") -> Self:
        """This Provider as ``stage`` should call it.

        With no effort set, the profile and summary Stages get the lowest effort
        the model accepts, which its Limit lists first. What comes back then is
        a copy whose ``reasoning_effort`` is the effort it sends; this one keeps
        the Preference as it was given. A model with no known efforts is sent
        nothing, whatever the Stage."""
        if (
            self.reasoning_effort is not None
            or stage not in _GEMINI_LOWEST_EFFORT_STAGES
            or not self.valid_reasoning_efforts
        ):
            return self
        filled = copy.copy(self)
        filled.reasoning_effort = self.valid_reasoning_efforts[0]
        logger.info(
            "no reasoning effort set: sending %r to %s for the %s stage, the lowest it accepts",
            filled.reasoning_effort,
            self.model,
            stage,
        )
        return filled

    def _billed_output_tokens(self, usage: CompletionUsage) -> int | None:
        """The answer plus the thinking, because Google bills both as output.

        The compatible endpoint's ``completion_tokens`` counts the visible
        answer only and carries no reasoning detail, so the thinking can be read
        nowhere but the gap in ``total_tokens``. A total that is missing, or
        smaller than the answer it is supposed to contain, is not believed: the
        answer count is a lower bound the Run can still record honestly."""
        answer = usage.completion_tokens
        if usage.total_tokens is None or usage.prompt_tokens is None:
            return answer
        billed = usage.total_tokens - usage.prompt_tokens
        return billed if answer is None or billed > answer else answer

    def _thinking_tokens(self, usage: CompletionUsage) -> int | None:
        """The same gap, read the other way: what was billed and is not answer.
        Unknown under a total that is missing or does not add up."""
        if usage.total_tokens is None or usage.prompt_tokens is None:
            return None
        thinking = usage.total_tokens - usage.prompt_tokens - (usage.completion_tokens or 0)
        return thinking if thinking >= 0 else None


@dataclass(frozen=True)
class EmbeddingResponse:
    """One batch of vectors plus what the endpoint billed for producing them.

    The embeddings side of LLMResponse: usage the provider reports is ground
    truth a consumer needs to cost a run, and embedding calls outnumber
    completion calls by far, so dropping it makes any cost estimate a guess.
    ``input_tokens`` is None only when the provider genuinely reported nothing
    — never an estimate of our own."""

    vectors: list[list[float]]
    input_tokens: int | None = None


class EmbeddingProvider(Protocol):
    model: str
    max_batch: int

    def embed(self, texts: list[str]) -> EmbeddingResponse: ...


def embedding_batches(embedder: EmbeddingProvider, texts: Sequence[str]) -> Iterator[list[str]]:
    """``texts``, in order, as the batches the provider's Limits admit.

    Every batch holds at most ``max_batch`` texts. Where the provider also
    declares ``max_batch_tokens``, a batch is closed before it could exceed
    that — measured in UTF-8 bytes, not tokens. No tokenizer emits a token
    shorter than a byte, so a batch within the cap in bytes is within it in
    tokens for any vendor, and nothing here has to know which tokenizer the
    vendor runs or keep up with it. The price is batches a few times smaller
    than the cap strictly allows, which costs requests, not money.

    ``max_batch_tokens`` is read with a default rather than declared on the
    Protocol because it is a Limit a provider may not have. A Protocol cannot
    say "optionally", and requiring it would break every provider written
    against the two attributes that were all there was.

    A single text over the cap by itself still goes out, alone: there is no
    batching that could admit it, and the vendor's refusal is the right error.
    """
    max_tokens: int | None = getattr(embedder, "max_batch_tokens", None)
    batch: list[str] = []
    size = 0
    for text in texts:
        weight = len(text.encode("utf-8"))
        over_tokens = max_tokens is not None and size + weight > max_tokens
        if batch and (len(batch) >= embedder.max_batch or over_tokens):
            yield batch
            batch, size = [], 0
        batch.append(text)
        size += weight
    if batch:
        yield batch


class OpenAIEmbeddingProvider:
    _vendor: ClassVar[str] = "openai"
    _embedding_limits: ClassVar[dict[str, EmbeddingLimits]] = _OPENAI_EMBEDDING_LIMITS
    _embedding_default_limits: ClassVar[EmbeddingLimits] = _OPENAI_EMBEDDING_DEFAULT

    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        base_url: str | None = None,
        client: openai.OpenAI | None = None,
    ) -> None:
        self.model = model
        limits = resolve_limits(
            self._vendor, model, self._embedding_limits, self._embedding_default_limits
        )
        self.max_batch = limits.max_batch
        self.max_batch_tokens = limits.max_batch_tokens
        self.embedding_dimensions = limits.embedding_dimensions
        self._client = client or openai.OpenAI(
            api_key=api_key, base_url=base_url, max_retries=CLIENT_MAX_RETRIES
        )

    def embed(self, texts: list[str]) -> EmbeddingResponse:
        response = self._client.embeddings.create(model=self.model, input=texts)
        # The SDK parses responses leniently — an omitted field reads back as
        # None even where the type says it cannot be — and this class also
        # serves Gemini's compat endpoint, which fronts a protobuf backend.
        # proto3 JSON omits any field equal to its default, so the first item
        # arrives with no `index` (0) and the batch reports no `usage` at all.
        # Hence the two None branches the types say are unreachable.
        items = list(response.data)
        if all(item.index is not None for item in items):
            # Only the provider's own numbering can pair a vector with the text
            # that produced it, so keep the sort wherever it is available. One
            # missing index makes the numbering untrustworthy for the whole
            # batch; then we fall back to the response order, which both
            # endpoints answer in.
            items.sort(key=lambda item: item.index)
        usage = response.usage
        return EmbeddingResponse(
            vectors=[item.embedding for item in items],
            input_tokens=usage.prompt_tokens if usage else None,
        )


class GeminiEmbeddingProvider(OpenAIEmbeddingProvider):
    _vendor: ClassVar[str] = "gemini"
    _embedding_limits: ClassVar[dict[str, EmbeddingLimits]] = _GEMINI_EMBEDDING_LIMITS
    _embedding_default_limits: ClassVar[EmbeddingLimits] = _GEMINI_EMBEDDING_DEFAULT

    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        client: openai.OpenAI | None = None,
    ) -> None:
        super().__init__(
            model,
            api_key=api_key,
            base_url=GEMINI_BASE_URL,
            client=client,
        )


# Which Settings field holds each vendor's key, and the vendor's display name
# for MissingAPIKeyError messages.
_KEY_FIELDS = {
    "anthropic": ("Anthropic", "anthropic_api_key"),
    "openai": ("OpenAI", "openai_api_key"),
    "gemini": ("Gemini", "gemini_api_key"),
}


def _require_key(settings: Settings, vendor: str) -> str:
    display_name, field = _KEY_FIELDS[vendor]
    key: str | None = getattr(settings, field)
    if key is None:
        raise MissingAPIKeyError(display_name, field)
    return key


def build_embedding_provider(settings: Settings) -> EmbeddingProvider:
    if settings.embedding_provider not in DEFAULT_EMBEDDING_MODELS:
        raise ProviderConfigError(
            f"Unknown embedding provider {settings.embedding_provider!r}; "
            f"expected one of {sorted(DEFAULT_EMBEDDING_MODELS)}"
        )
    model = settings.embedding_model or DEFAULT_EMBEDDING_MODELS[settings.embedding_provider]
    if settings.embedding_provider == "fake":
        # Lazy for the same import-cycle reason as in build_llm_provider.
        from booksmart_core.fakes import FakeEmbeddingProvider

        return FakeEmbeddingProvider(model=model)
    if settings.embedding_provider == "gemini":
        return GeminiEmbeddingProvider(model=model, api_key=_require_key(settings, "gemini"))
    return OpenAIEmbeddingProvider(model=model, api_key=_require_key(settings, "openai"))


def build_llm_provider(settings: Settings) -> LLMProvider:
    if settings.llm_provider not in DEFAULT_MODELS:
        raise ProviderConfigError(
            f"Unknown LLM provider {settings.llm_provider!r}; "
            f"expected one of {sorted(DEFAULT_MODELS)}"
        )
    model = settings.llm_model or DEFAULT_MODELS[settings.llm_provider]
    if settings.llm_provider == "fake":
        # Imported lazily: fakes imports stage prompts, whose modules import
        # this one.
        from booksmart_core.fakes import FakeLLMProvider

        return FakeLLMProvider(model=model)
    if settings.llm_provider == "anthropic":
        return AnthropicProvider(model=model, api_key=_require_key(settings, "anthropic"))
    if settings.llm_provider == "gemini":
        return GeminiProvider(
            model=model,
            api_key=_require_key(settings, "gemini"),
            reasoning_effort=settings.llm_reasoning_effort,
        )
    return OpenAIProvider(
        model=model,
        api_key=_require_key(settings, "openai"),
        reasoning_effort=settings.llm_reasoning_effort,
    )
