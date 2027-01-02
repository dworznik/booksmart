"""What the CLI shows for a Run that failed because a completion ran out of
output budget: the reason, on one line, and the failed Stage's spend."""

from collections.abc import Callable
from pathlib import Path

import pytest
from typer.testing import CliRunner

from booksmart_cli.main import app
from booksmart_core.config import Settings
from booksmart_core.errors import OutputBudgetError
from booksmart_core.fakes import FakeLLMProvider
from booksmart_core.llm import LLMResponse
from booksmart_core.summaries import SUMMARY_SYSTEM_PROMPT


class RunsOutOnSummaries(FakeLLMProvider):
    """The fake provider, except that a summary spends its whole budget on
    thinking, as a real Provider reports it."""

    def complete(self, prompt: str, *, system: str | None = None) -> LLMResponse:
        if system == SUMMARY_SYSTEM_PROMPT:
            raise OutputBudgetError(
                self.model,
                32000,
                input_tokens=1234,
                output_tokens=32000,
                thinking_tokens=32000,
                takes_reasoning_effort=True,
            )
        return super().complete(prompt, system=system)


def test_a_run_that_ran_out_of_output_budget_shows_why_and_what_it_spent(
    runner: CliRunner,
    home: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    make_pdf: Callable[..., Path],
    add_book: Callable[..., str],
) -> None:
    def build(settings: Settings) -> RunsOutOnSummaries:
        return RunsOutOnSummaries(model="fake-llm-1")

    monkeypatch.setattr("booksmart_cli.runtime.build_llm_provider", build)
    book_id = add_book(make_pdf(tmp_path / "book.pdf"))

    ingest = runner.invoke(app, ["ingest", book_id], env={"COLUMNS": "400"})

    assert ingest.exit_code == 1
    assert "summaries: OutputBudgetError" in ingest.stderr
    assert "llm_reasoning_effort" in ingest.stderr

    runs = runner.invoke(app, ["runs", "list", book_id], env={"COLUMNS": "200"})
    run_id = runs.stdout.split("│")[1].strip()
    shown = runner.invoke(app, ["runs", "show", run_id], env={"COLUMNS": "400"})
    assert shown.exit_code == 0
    _, _, stage_table = shown.stdout.partition("secs")
    rows = {
        cells[1].strip(): [cell.strip() for cell in cells[2:]]
        for cells in (line.split("│") for line in stage_table.splitlines())
        if len(cells) > 3
    }
    assert "summaries" not in rows
    assert rows["summaries (failed)"][:2] == ["1,234", "32,000"]
    assert "extraction" in rows and "extraction (failed)" not in rows
