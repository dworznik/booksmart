"""The `booksmart rebuild` command, end to end against embedded Qdrant on disk.

Another fake embedding model, or another fake sparse one, stands in for a
changed configuration: the collection is locked to the name, so a new name is a
real refusal and a real way out of it.
"""

import re
from collections.abc import Callable
from pathlib import Path

import pytest
from typer.testing import CliRunner, Result

from booksmart_cli.main import app
from booksmart_core.config import Settings
from booksmart_core.fakes import FakeEmbeddingProvider
from booksmart_core.llm import EmbeddingResponse

Invoke = Callable[..., Result]


@pytest.fixture()
def invoke(runner: CliRunner, home: Path) -> Invoke:
    def _invoke(*args: str, **kwargs: str) -> Result:
        return runner.invoke(app, list(args), env={"COLUMNS": "200"}, **kwargs)

    return _invoke


@pytest.fixture()
def register(
    tmp_path: Path, make_pdf: Callable[..., Path], add_book: Callable[..., str]
) -> Callable[[str], str]:
    """Factory: a registered book of its own, by title."""

    def _register(title: str) -> str:
        pdf = make_pdf(tmp_path / f"{title}.pdf", body=f"{title} is about sharpening.")
        return add_book(pdf, "--title", title)

    return _register


@pytest.fixture()
def ingested(
    register: Callable[[str], str], ingest_book: Callable[[str], None]
) -> Callable[[str], str]:
    def _ingested(title: str) -> str:
        book_id = register(title)
        ingest_book(book_id)
        return book_id

    return _ingested


def finds(invoke: Invoke, book_id: str) -> bool:
    """Whether a search finds something in the book, and is not refused."""
    result = invoke("search", book_id, "deterministic summary")
    return result.exit_code == 0 and "knowledge_object" in result.stdout


@pytest.mark.parametrize(
    ("variable", "value"),
    [
        ("BOOKSMART_EMBEDDING_MODEL", "fake-embed-2"),
        ("BOOKSMART_SPARSE_MODEL", "fake-sparse-2"),
    ],
)
def test_a_rebuild_ends_the_refusal_after_a_changed_configuration(
    variable: str,
    value: str,
    invoke: Invoke,
    ingested: Callable[[str], str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    books = [ingested("First"), ingested("Second")]
    monkeypatch.setenv(variable, value)
    assert not finds(invoke, books[0])

    result = invoke("rebuild", "--yes")

    assert result.exit_code == 0, result.stdout + result.stderr
    assert "Embedded 2 books" in result.stdout
    for book_id in books:
        assert book_id in result.stdout
        assert finds(invoke, book_id)


@pytest.mark.parametrize("command", ["search", "ingest"])
@pytest.mark.parametrize("way_out", ["set it back", "rebuild"])
@pytest.mark.parametrize("setting", ["embedding_model", "sparse_model"])
def test_following_either_way_out_a_refusal_names_ends_it(
    setting: str,
    way_out: str,
    command: str,
    invoke: Invoke,
    ingested: Callable[[str], str],
) -> None:
    book_id = ingested("First")
    refusable = {
        "search": ("search", book_id, "deterministic summary"),
        "ingest": ("ingest", book_id, "--scope", "embeddings"),
    }[command]
    assert invoke("config", "set", setting, "fake-other-9").exit_code == 0

    refused = invoke(*refusable)

    assert refused.exit_code != 0
    message = refused.stdout + refused.stderr
    if way_out == "set it back":
        # Only what the message says: the setting and the value, as quoted there.
        named = re.search(r"set `(\w+)` back to '([^']+)'", message)
        assert named is not None, message
        follow = invoke("config", "set", *named.groups())
    else:
        assert "`booksmart rebuild`" in message
        follow = invoke("rebuild", "--yes")
    assert follow.exit_code == 0, follow.stdout + follow.stderr

    result = invoke(*refusable)
    assert result.exit_code == 0, result.stdout + result.stderr


def test_the_way_back_names_a_model_whose_own_name_has_brackets(
    invoke: Invoke, ingested: Callable[[str], str], monkeypatch: pytest.MonkeyPatch
) -> None:
    # The recipe puts its parameters in brackets too; only those come off.
    monkeypatch.setenv("BOOKSMART_SPARSE_MODEL", "fake-sparse(small)")
    book_id = ingested("First")
    monkeypatch.setenv("BOOKSMART_SPARSE_MODEL", "fake-other-9")

    refused = invoke("search", book_id, "deterministic summary")

    assert "set `sparse_model` back to 'fake-sparse(small)'," in refused.stderr


def test_the_question_shows_both_locks_and_the_book_count_before_dropping_anything(
    invoke: Invoke,
    ingested: Callable[[str], str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    books = [ingested("First"), ingested("Second")]
    monkeypatch.setenv("BOOKSMART_EMBEDDING_MODEL", "fake-embed-2")
    monkeypatch.setenv("BOOKSMART_SPARSE_MODEL", "fake-sparse-2")

    declined = invoke("rebuild", input="n\n")

    assert declined.exit_code == 1
    recipe = "(k=0.0,b=0.0,avg_len=0.0,language=none)"
    locked, _, configured = declined.stdout.partition("The configuration is")
    assert "fake-embed-1" in locked and f"fake-sparse-1{recipe}" in locked
    assert "fake-embed-2" in configured and f"fake-sparse-2{recipe}" in configured
    assert "2 books to embed" in configured
    monkeypatch.delenv("BOOKSMART_EMBEDDING_MODEL")
    monkeypatch.delenv("BOOKSMART_SPARSE_MODEL")
    assert all(finds(invoke, book_id) for book_id in books)


def test_answering_yes_rebuilds(
    invoke: Invoke, ingested: Callable[[str], str], monkeypatch: pytest.MonkeyPatch
) -> None:
    book_id = ingested("First")
    monkeypatch.setenv("BOOKSMART_EMBEDDING_MODEL", "fake-embed-2")

    result = invoke("rebuild", input="y\n")

    assert result.exit_code == 0, result.stdout + result.stderr
    assert finds(invoke, book_id)


def test_no_answer_at_all_drops_nothing(invoke: Invoke, ingested: Callable[[str], str]) -> None:
    # A script that forgot --yes: standard input is empty.
    book_id = ingested("First")

    assert invoke("rebuild").exit_code == 1
    assert finds(invoke, book_id)


def test_a_provider_that_cannot_be_built_drops_nothing(
    invoke: Invoke, ingested: Callable[[str], str], monkeypatch: pytest.MonkeyPatch
) -> None:
    book_id = ingested("First")
    monkeypatch.setenv("BOOKSMART_EMBEDDING_PROVIDER", "openai")

    result = invoke("rebuild", "--yes")

    assert result.exit_code == 1
    assert "booksmart config set openai_api_key" in result.stderr
    monkeypatch.setenv("BOOKSMART_EMBEDDING_PROVIDER", "fake")
    assert finds(invoke, book_id)


def test_the_report_names_skipped_and_failed_books_and_exits_non_zero(
    invoke: Invoke,
    register: Callable[[str], str],
    ingested: Callable[[str], str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FailsFirst(FakeEmbeddingProvider):
        calls = 0

        def embed(self, texts: list[str]) -> EmbeddingResponse:
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("embedding service down")
            return super().embed(texts)

    def build(settings: Settings) -> FailsFirst:
        return FailsFirst()

    failing, other = ingested("First"), ingested("Second")
    registered = register("Only registered")
    with monkeypatch.context() as patched:
        patched.setattr("booksmart_cli.runtime.build_embedding_provider", build)
        result = invoke("rebuild", "--yes")

    assert result.exit_code == 1
    embedded, _, rest = result.stdout.partition("Skipped 1 book")
    skipped, _, failed = rest.partition("Failed 1 book")
    assert other in embedded
    assert registered in skipped and "Only registered" in skipped
    assert "First" in failed and "embedding service down" in failed
    command = f"booksmart ingest {failing} --scope embeddings"
    assert command in [line.strip() for line in failed.splitlines()]
    assert finds(invoke, other)
    assert not finds(invoke, failing)

    # The command it printed finishes the book.
    assert invoke(*command.split()[1:]).exit_code == 0
    assert finds(invoke, failing)


def test_a_rebuild_makes_a_changed_passages_preference_reach_every_book(
    invoke: Invoke, ingested: Callable[[str], str], monkeypatch: pytest.MonkeyPatch
) -> None:
    books = [ingested("First"), ingested("Second")]
    monkeypatch.setenv("BOOKSMART_EMBED_PASSAGES", "true")

    assert invoke("rebuild", "--yes").exit_code == 0

    for book_id in books:
        assert "passage" in invoke("search", book_id, "sharpening", "--type", "passage").stdout
