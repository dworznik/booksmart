"""Core configuration.

``Settings`` is a plain model, deliberately: core never reads the process
environment (or any other ambient source) — the caller constructs the whole
configuration explicitly. The CLI resolves its env vars and config file into
one of these; any other consumer does its own resolution the same way.
"""

from pathlib import Path

from pydantic import BaseModel


class Settings(BaseModel):
    database_url: str = "postgresql+psycopg://booksmart:booksmart@localhost:5432/booksmart"
    storage_root: Path = Path("storage")

    # Vector store location. A server URL by default (a service's shape); set
    # qdrant_path to run Qdrant embedded on-disk instead (the CLI's default, no
    # service). When qdrant_path is set it wins and qdrant_url is ignored.
    qdrant_url: str = "http://localhost:6333"
    qdrant_path: Path | None = None

    llm_provider: str = "anthropic"
    llm_model: str | None = None  # None -> the selected provider's default model
    # Reasoning/thinking control for OpenAI-compatible providers ("none",
    # "minimal", "low", "medium", "high", "xhigh" — which subset is valid is the
    # model's Limit). "none" keeps structured stages from spending the completion
    # budget deliberating, on the Gemini models that accept it. Several cannot
    # stop thinking and reject it, the newest Flash as well as the pro tier, and
    # gemini-helium accepts it as near-off rather than off. Ignored by the
    # anthropic and fake providers.
    llm_reasoning_effort: str | None = None
    embedding_provider: str = "openai"  # Anthropic has no embeddings API
    embedding_model: str | None = None
    # The sparse (lexical) half of hybrid retrieval. Computed client-side, so
    # unlike the dense embedder this needs no vendor and no key — "fastembed"
    # runs BM25 locally from core's optional [sparse] extra. The BM25 parameters
    # themselves are deliberately not settings: they are read back off the model
    # and locked into the collection, so drift is caught rather than configured.
    sparse_provider: str = "fastembed"
    sparse_model: str | None = None  # None -> the selected provider's default model
    # Whether the embeddings Stage also embeds the book's own text, cut into
    # passages, beside the summaries and knowledge objects it always embeds. Off
    # by default: a book has roughly ten times as much text as it has summary,
    # so this multiplies what an ingest spends on embedding by about that, and
    # nobody should start paying it because they upgraded. Turning it on (or
    # off) takes effect per book, the next time that book's embeddings Stage
    # runs. Searching passages is a separate choice made per query — see
    # ``booksmart_core.search``.
    embed_passages: bool = False
    # API keys. Required (non-None) by the matching provider at construction;
    # there is no environment fallback — resolving keys is the caller's job.
    anthropic_api_key: str | None = None
    openai_api_key: str | None = None
    gemini_api_key: str | None = None
