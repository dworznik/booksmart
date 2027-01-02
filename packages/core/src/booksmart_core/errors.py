"""Booksmart's error taxonomy (API-first).

Every error the pipeline raises on purpose carries a class-level ``retriable``
flag so a Runner can map it to its own retry semantics without parsing message
strings: a durable-execution Runner maps ``retriable=False`` to its runtime's
non-retriable error; the CLI renders one clean line. Vendor SDK exceptions
(anthropic/openai/qdrant network errors and the like) are *not* wrapped — they
pass through untouched, and a Runner treats an unrecognised exception as it
sees fit.

Non-retriable:
- ``ProviderConfigError`` — a Preference conflicts with a Limit, or the
  configuration is otherwise deterministically wrong (``MissingAPIKeyError``
  is its construction-time case of a key absent from ``Settings``).
- ``StagePreconditionError`` — the data a stage needs is absent (missing book
  or parsed artifact, unknown scope). Retrying the same call cannot fix it.
- ``OutputBudgetError`` — a completion stopped because it reached the most
  output it was allowed. The same call spends the same budget again.

Retriable:
- ``ProviderResponseError`` — the model returned nothing usable (a refusal, an
  empty completion, or a response still unparseable after the stage's own
  single retry). A fresh attempt may well succeed. ``OutputBudgetError`` is
  the one kind of it that is not.
"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from booksmart_core.stages import StageReport


class BooksmartError(Exception):
    """Base for every error booksmart raises deliberately.

    ``retriable`` is a class-level fact about the failure mode, not an instance
    detail: a whole subclass is either retriable or it is not.
    """

    retriable: bool = False


class ProviderConfigError(BooksmartError, ValueError):
    """A Preference conflicts with a Limit (or the configuration is otherwise
    deterministically wrong) — at provider construction or at the first write
    the model-locked vector collection rejects. Retrying cannot fix it.

    Also a ``ValueError`` so callers that already catch configuration mistakes
    that way keep working.
    """

    retriable = False


class MissingAPIKeyError(ProviderConfigError):
    """The selected provider needs an API key that ``Settings`` does not carry.

    Raised at provider construction, before any run exists. ``field`` is the
    ``Settings`` field name (e.g. ``anthropic_api_key``) so a front end can
    point at its own remedy (the CLI suggests ``booksmart config set <field>``).
    """

    def __init__(self, provider: str, field: str) -> None:
        super().__init__(f"{provider} API key is not set ({field})")
        self.provider = provider
        self.field = field


class StagePreconditionError(BooksmartError):
    """A stage was asked to run before the data it depends on exists: the book
    row is gone, the parsed markdown artifact is missing, or the scope is
    unknown. A Runner cannot fix this by retrying the same stage."""

    retriable = False


class ProviderResponseError(BooksmartError):
    """A model provider returned no usable result — a refusal, an empty
    completion, or a response still unparseable after the stage's own in-line
    retry. Subsumes the narrower LLMError / ExtractionError / SummaryError,
    which remain as descriptive subclasses. Retriable: a fresh call may
    succeed."""

    retriable = True


class OutputBudgetError(ProviderResponseError):
    """A completion stopped because it reached its output budget: with no answer
    at all, when the whole budget went on thinking, or with an answer cut off
    part way. Not retriable, unlike the rest of its family: the same call spends
    the same budget and stops in the same place.

    The call was billed, so the error carries what it cost. ``input_tokens`` and
    ``output_tokens`` are what the provider reported, thinking included, and
    None where it reported nothing. ``thinking_tokens`` is the part of the
    output that went to thinking, where the provider says.

    ``stage_report`` is set by the Stage the call was made in: what that Stage
    did up to and including this call. Read it with
    ``booksmart_core.stages.failed_stage_report``.
    """

    retriable = False

    def __init__(
        self,
        model: str,
        budget: int,
        *,
        input_tokens: int | None = None,
        output_tokens: int | None = None,
        thinking_tokens: int | None = None,
        takes_reasoning_effort: bool = False,
    ) -> None:
        thinking = (
            f", {thinking_tokens} of which went to thinking"
            if thinking_tokens is not None
            else ""
        )
        ways_out = "use a model with a larger output Limit"
        if takes_reasoning_effort:
            ways_out = f"set a lower llm_reasoning_effort, or {ways_out}"
        super().__init__(
            f"{model} ran out of output budget before it finished its answer "
            f"(the budget is {budget} output tokens{thinking}). "
            f"Sending the same call again would end the same way: {ways_out}"
        )
        self.model = model
        self.budget = budget
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens
        self.thinking_tokens = thinking_tokens
        self.stage_report: StageReport | None = None
