"""Retry budget tests for the embedding provider clients."""

from booksmart_core.llm import (
    CLIENT_MAX_RETRIES,
    GeminiEmbeddingProvider,
    OpenAIEmbeddingProvider,
)


def test_openai_embedding_client_uses_the_shared_retry_budget() -> None:
    # The SDK default of 2 attempts gives up too easily on a long ingest, and
    # embedding calls outnumber completion calls in an ingestion run.
    provider = OpenAIEmbeddingProvider(model="text-embedding-3-small", api_key="test")

    assert provider._client.max_retries == CLIENT_MAX_RETRIES


def test_gemini_embedding_client_uses_the_shared_retry_budget() -> None:
    # GeminiEmbeddingProvider inherits the OpenAIEmbeddingProvider constructor.
    provider = GeminiEmbeddingProvider(model="gemini-embedding-001", api_key="test")

    assert provider._client.max_retries == CLIENT_MAX_RETRIES
