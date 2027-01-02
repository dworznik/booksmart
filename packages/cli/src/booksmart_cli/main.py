"""Booksmart CLI — a local, single-user front end over booksmart-core.

Register and ingest books, browse their runs, structure, profile and extracted
knowledge, and search across everything embedded. Everything runs locally against
an auto-migrated SQLite file and embedded Qdrant — no Docker, no Postgres, no
server. Every command but ``search`` and ``rebuild`` mirrors the removed HTTP
surface exactly (docs/api-notes/); those two came after the split."""

import uuid
from pathlib import Path
from typing import Annotated, Optional

import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from booksmart_core.evidence_state import EvidenceState
from booksmart_core.models import Book, Run
from booksmart_core.rebuild import RebuildBook, RebuildPlan, RebuildReport
from booksmart_core.runner import SCOPE_STAGES, has_successful_run
from booksmart_core.search import SearchMode
from booksmart_core.vectors import CollectionLock, RecordedLock

from booksmart_cli import reads, registration
from booksmart_cli.config import config_app
from booksmart_cli.errors import CliError, handle_errors, render_error
from booksmart_cli.runtime import Runtime

app = typer.Typer(
    help="Booksmart — turn books into queryable knowledge, locally.",
    no_args_is_help=True,
    add_completion=False,
)
books_app = typer.Typer(help="Register, list, inspect, and edit books.", no_args_is_help=True)
runs_app = typer.Typer(help="Inspect ingestion run history.", no_args_is_help=True)
knowledge_app = typer.Typer(help="Browse extracted knowledge objects.", no_args_is_help=True)
app.add_typer(books_app, name="books")
app.add_typer(runs_app, name="runs")
app.add_typer(knowledge_app, name="knowledge")
app.add_typer(config_app, name="config")

console = Console()


def _parse_uuid(value: str) -> uuid.UUID:
    try:
        return uuid.UUID(value)
    except ValueError:
        raise CliError(f"Not a valid id: {value}") from None


# --- add / ingest -----------------------------------------------------------


@app.command()
@handle_errors
def add(
    file: Annotated[Path, typer.Argument(help="Path to a .pdf or .epub file.")],
    title: Annotated[str, typer.Option(help="Book title (required).")],
    author: Annotated[str, typer.Option(help="Book author (required).")],
    edition: Annotated[Optional[str], typer.Option()] = None,
    publication_year: Annotated[Optional[int], typer.Option()] = None,
    isbn: Annotated[Optional[str], typer.Option()] = None,
    primary_topic: Annotated[Optional[str], typer.Option()] = None,
    language: Annotated[Optional[str], typer.Option()] = None,
    framework: Annotated[Optional[str], typer.Option()] = None,
    methodology: Annotated[Optional[str], typer.Option()] = None,
    notes: Annotated[Optional[str], typer.Option()] = None,
    trust_level: Annotated[Optional[str], typer.Option()] = None,
    intended_use: Annotated[Optional[str], typer.Option()] = None,
) -> None:
    """Register a book from a local file (validate, dedup, store). Does not
    ingest — run `booksmart ingest <id>` next."""
    runtime = Runtime.load()
    metadata: dict[str, object] = {
        "edition": edition,
        "publication_year": publication_year,
        "isbn": isbn,
        "primary_topic": primary_topic,
        "language": language,
        "framework": framework,
        "methodology": methodology,
        "notes": notes,
        "trust_level": trust_level,
        "intended_use": intended_use,
    }
    book = registration.register_book(
        runtime, file, title=title, author=author, metadata=metadata
    )
    console.print(f"Registered [bold]{book.title}[/bold] as [cyan]{book.id}[/cyan]")


@app.command()
@handle_errors
def ingest(
    book: Annotated[str, typer.Argument(help="Book id.")],
    scope: Annotated[
        str, typer.Option(help="full | profile | extraction | embeddings.")
    ] = "full",
) -> None:
    """Run the pipeline over a book, foreground, streaming stage progress. Exits
    non-zero if the run fails."""
    if scope not in SCOPE_STAGES:
        raise CliError(
            f"Unknown scope {scope!r}; expected one of {', '.join(sorted(SCOPE_STAGES))}"
        )
    book_id = _parse_uuid(book)
    runtime = Runtime.load()

    # Incremental scopes build on a prior successful run (the old reprocess 409).
    if scope != "full" and not _has_prior_success(runtime, book_id):
        raise CliError(
            f"Scope {scope!r} needs a prior successful run; run `ingest {book}` first"
        )

    console.print(f"Ingesting [cyan]{book_id}[/cyan] (scope: {scope})")
    run_id = runtime.ingest(
        book_id,
        scope,
        on_stage=lambda stage: console.print(f"  • {stage}…"),
    )
    run = reads.get_run(runtime, run_id)
    if run.status == "succeeded":
        console.print(f"[green]✓[/green] run [cyan]{run.id}[/cyan] succeeded")
    else:
        render_error(f"run {run.id} failed: {run.error}")
        raise typer.Exit(1)


def _has_prior_success(runtime: Runtime, book_id: uuid.UUID) -> bool:
    with runtime.session_factory() as session:
        return has_successful_run(session, book_id)


# --- rebuild -----------------------------------------------------------------


@app.command()
@handle_errors
def rebuild(
    yes: Annotated[
        bool, typer.Option("--yes", help="Do not ask before dropping the collection.")
    ] = False,
) -> None:
    """Drop the vector collection, then embed every book again with the
    configured models. Nothing is parsed or extracted again.

    Use it after changing the embedding or sparse model, or to make a changed
    `embed_passages` reach every book. Until it finishes, a search finds only the
    books embedded so far. Exits non-zero if any book fails."""

    def confirm(plan: RebuildPlan) -> None:
        _print_rebuild_plan(plan)
        if not yes:
            typer.confirm("Drop the vector collection and embed these books again?", abort=True)

    report = Runtime.load().rebuild(
        confirm=confirm, on_book=lambda book: _print_whole(f"  • {book.title}…")
    )
    _print_rebuild_report(report)
    if report.failed:
        raise typer.Exit(1)


def _print_rebuild_plan(plan: RebuildPlan) -> None:
    # Lines and not a table: rich would elide a long Recipe to fit the terminal.
    if plan.locked is None:
        console.print("There is no vector collection yet.")
    else:
        console.print("The vector collection is locked to")
        _print_lock(plan.locked)
    console.print("The configuration is")
    _print_lock(plan.configured)
    console.print(f"{_count_books(len(plan.to_embed))} to embed")


def _print_lock(lock: RecordedLock | CollectionLock) -> None:
    _print_whole(f"  embedding model: {lock.embedding_model or 'not recorded'}")
    _print_whole(f"  sparse Recipe:   {lock.sparse_recipe or 'not recorded'}")


def _print_rebuild_report(report: RebuildReport) -> None:
    def name(book: RebuildBook) -> str:
        return f"  {book.title} ({book.id})"

    console.print(f"[green]Embedded {_count_books(len(report.embedded))}[/green]")
    for book in report.embedded:
        _print_whole(name(book))
    if report.skipped:
        console.print(
            f"[yellow]Skipped {_count_books(len(report.skipped))}[/yellow] with no successful run"
        )
        for book in report.skipped:
            _print_whole(name(book))
    if report.failed:
        console.print(
            f"[red]Failed {_count_books(len(report.failed))}[/red]: search finds nothing in "
            "a failed book until you run its command",
            soft_wrap=True,
        )
        for failure in report.failed:
            _print_whole(f"{name(failure.book)}: {failure.error}")
            _print_whole(f"    booksmart ingest {failure.book.id} --scope embeddings")


def _count_books(count: int) -> str:
    return f"{count} book" if count == 1 else f"{count} books"


def _print_whole(text: str) -> None:
    """One line as it is: unwrapped, so an id or a command can be copied whole,
    and with no markup read into a title."""
    console.print(escape(text), soft_wrap=True, highlight=False)


# --- books -------------------------------------------------------------------


@books_app.command("list")
@handle_errors
def books_list() -> None:
    """List every registered book, oldest first."""
    runtime = Runtime.load()
    books = reads.list_books(runtime)
    if not books:
        console.print("No books registered yet. Add one with `booksmart add <file>`.")
        return
    table = Table("id", "title", "author", "format")
    for book in books:
        table.add_row(str(book.id), book.title, book.author, book.file_format)
    console.print(table)
    missing = reads.missing_evidence(runtime)
    for book in books:
        if book.id in missing:
            _print_notice(f"{book.title}: {_missing_evidence_notice(book.id, missing[book.id])}")


@books_app.command("show")
@handle_errors
def books_show(book: Annotated[str, typer.Argument(help="Book id.")]) -> None:
    """Show one book's full metadata."""
    runtime = Runtime.load()
    _print_book_detail(reads.get_book(runtime, _parse_uuid(book)))


@books_app.command("update")
@handle_errors
def books_update(
    book: Annotated[str, typer.Argument(help="Book id.")],
    title: Annotated[Optional[str], typer.Option()] = None,
    author: Annotated[Optional[str], typer.Option()] = None,
    edition: Annotated[Optional[str], typer.Option()] = None,
    # A string (not int) so an empty value can clear it, matching the other
    # optional fields; a non-empty value must still parse as an integer.
    publication_year: Annotated[Optional[str], typer.Option()] = None,
    isbn: Annotated[Optional[str], typer.Option()] = None,
    primary_topic: Annotated[Optional[str], typer.Option()] = None,
    language: Annotated[Optional[str], typer.Option()] = None,
    framework: Annotated[Optional[str], typer.Option()] = None,
    methodology: Annotated[Optional[str], typer.Option()] = None,
    notes: Annotated[Optional[str], typer.Option()] = None,
    trust_level: Annotated[Optional[str], typer.Option()] = None,
    intended_use: Annotated[Optional[str], typer.Option()] = None,
) -> None:
    """Edit a book's metadata. Only the flags you pass change; title/author can
    be changed but not cleared; any other field clears with an empty value."""
    if title is not None and not title.strip():
        raise CliError("title may be changed but not cleared")
    if author is not None and not author.strip():
        raise CliError("author may be changed but not cleared")

    # Only the flags the user actually passed become changes; title/author only
    # ever set a new value, other fields also clear on an empty value (-> None).
    provided: dict[str, Optional[str]] = {
        "title": title,
        "author": author,
        "edition": edition,
        "publication_year": publication_year,
        "isbn": isbn,
        "primary_topic": primary_topic,
        "language": language,
        "framework": framework,
        "methodology": methodology,
        "notes": notes,
        "trust_level": trust_level,
        "intended_use": intended_use,
    }
    changes: dict[str, object] = {}
    for field, value in provided.items():
        if value is None:
            continue
        if field in ("title", "author"):
            changes[field] = value
        elif value == "":
            changes[field] = None  # explicit clear of an optional field
        elif field == "publication_year":
            changes[field] = _parse_year(value)
        else:
            changes[field] = value
    if not changes:
        raise CliError("Nothing to update; pass at least one field to change.")

    runtime = Runtime.load()
    _print_book_detail(registration.update_book(runtime, _parse_uuid(book), changes))


def _parse_year(value: str) -> int:
    try:
        return int(value)
    except ValueError:
        raise CliError(f"publication-year must be an integer, got {value!r}") from None


def _print_book_detail(book: Book) -> None:
    table = Table("field", "value", show_header=False)
    table.add_row("id", str(book.id))
    table.add_row("title", book.title)
    table.add_row("author", book.author)
    for field in (*registration.METADATA_FIELDS, "file_format", "parser_used"):
        value = getattr(book, field)
        if value is not None:
            table.add_row(field, str(value))
    console.print(table)


# --- runs --------------------------------------------------------------------


@runs_app.command("list")
@handle_errors
def runs_list(book: Annotated[str, typer.Argument(help="Book id.")]) -> None:
    """A book's run history, oldest first (failures included)."""
    runtime = Runtime.load()
    runs = reads.list_runs(runtime, _parse_uuid(book))
    if not runs:
        console.print("No runs yet for this book.")
        return
    table = Table("id", "scope", "status", "created")
    for run in runs:
        table.add_row(str(run.id), run.scope, _status_markup(run.status), _when(run))
    console.print(table)


@runs_app.command("show")
@handle_errors
def runs_show(run: Annotated[str, typer.Argument(help="Run id.")]) -> None:
    """Show one run's outcome, versions, and token spend — per Stage."""
    runtime = Runtime.load()
    run_row = reads.get_run(runtime, _parse_uuid(run))
    table = Table("field", "value", show_header=False)
    table.add_row("id", str(run_row.id))
    table.add_row("book_id", str(run_row.book_id))
    table.add_row("scope", run_row.scope)
    table.add_row("status", _status_markup(run_row.status))
    for field in (
        "error",
        "parser_used",
        "extraction_version",
        "model_version",
        "prompt_version",
        "input_tokens",
        "output_tokens",
        "embedding_tokens",
    ):
        value = getattr(run_row, field)
        if value is not None:
            table.add_row(field, str(value))
    console.print(table)
    if run_row.stages:
        console.print(_stage_table(run_row))


def _stage_table(run: Run) -> Table:
    """Where the run's spend went, and how long each Stage took.

    Zeros are printed rather than blanked: a Stage that ran and called no
    provider spent nothing, and nothing is a measurement. A blank means the
    Stage reported no such thing at all — no clock, or no items to count.

    A Stage that failed and still has a row says so beside its name: what it
    spent was billed, and nothing it produced was kept.
    """
    table = Table("stage", "in", "out", "embed", "items", "secs")
    for stage in run.stages:
        seconds = stage.seconds
        table.add_row(
            f"[red]{stage.stage} (failed)[/red]" if stage.failed else stage.stage,
            f"{stage.input_tokens:,}",
            f"{stage.output_tokens:,}",
            f"{stage.embedding_tokens:,}",
            ", ".join(f"{name} {count:,}" for name, count in sorted(stage.counts.items())),
            f"{seconds:.1f}" if seconds is not None else "",
        )
    return table


def _status_markup(status: str) -> str:
    colour = {"succeeded": "green", "failed": "red", "running": "yellow"}.get(status, "white")
    return f"[{colour}]{status}[/{colour}]"


def _when(run: Run) -> str:
    return run.created_at.isoformat() if run.created_at else ""


# --- structure / profile -----------------------------------------------------


@app.command()
@handle_errors
def structure(book: Annotated[str, typer.Argument(help="Book id.")]) -> None:
    """Show a book's detected chapter/section tree."""
    runtime = Runtime.load()
    chapters = reads.book_structure(runtime, _parse_uuid(book))
    if not chapters:
        console.print("No structure yet; run an ingest first.")
        return
    for chapter in chapters:
        suffix = "" if chapter.kind == "chapter" else f" [dim]({chapter.kind})[/dim]"
        console.print(f"[bold]{chapter.position + 1}. {chapter.title}[/bold]{suffix}")
        for section in chapter.sections:
            console.print(f"    {section.position + 1}. {section.title}")


@app.command()
@handle_errors
def profile(book: Annotated[str, typer.Argument(help="Book id.")]) -> None:
    """Show a book's latest generated profile."""
    runtime = Runtime.load()
    book_profile = reads.latest_profile(runtime, _parse_uuid(book))
    console.print(book_profile.content)
    console.print(
        f"[dim]— {book_profile.model} (prompt v{book_profile.prompt_version})[/dim]"
    )


# --- knowledge ---------------------------------------------------------------


@knowledge_app.command("list")
@handle_errors
def knowledge_list(
    book: Annotated[str, typer.Argument(help="Book id.")],
    type: Annotated[Optional[str], typer.Option(help="Filter by knowledge type.")] = None,
) -> None:
    """List a book's extracted knowledge objects."""
    runtime = Runtime.load()
    book_id = _parse_uuid(book)
    objects = reads.list_knowledge(runtime, book_id, type)
    if not objects:
        console.print("No knowledge objects for this book.")
        return
    table = Table("id", "type", "title", "confidence")
    for obj in objects:
        table.add_row(str(obj.id), obj.type, obj.title, f"{obj.confidence:.2f}")
    console.print(table)
    state = reads.missing_evidence(runtime, book_id).get(book_id)
    if state is not None:
        _print_notice(_missing_evidence_notice(book_id, state))


@knowledge_app.command("show")
@handle_errors
def knowledge_show(
    object_id: Annotated[str, typer.Argument(help="Knowledge object id.")],
) -> None:
    """Show one knowledge object in full, with the book's own words it rests on
    or the reason it has none."""
    runtime = Runtime.load()
    _print_knowledge_detail(reads.get_knowledge(runtime, _parse_uuid(object_id)))


# --- search ------------------------------------------------------------------

SEARCH_SCOPE_ALL = "all"


@app.command()
@handle_errors
def search(
    scope: Annotated[
        str, typer.Argument(help="Book id to search within, or `all` for every book.")
    ],
    query: Annotated[str, typer.Argument(help="What to look for, in plain language.")],
    type: Annotated[
        Optional[list[str]],
        typer.Option(
            help=(
                "Restrict to a record type: chapter, section, knowledge_object or "
                "passage; repeatable. Passages — the book's own text — are only "
                "searched when named here."
            )
        ),
    ] = None,
    limit: Annotated[int, typer.Option(help="Maximum number of hits.")] = 10,
    dense_only: Annotated[
        bool,
        typer.Option(
            "--dense-only",
            help=(
                "Search meaning only, skipping the keyword half. Scores become "
                "cosine similarities (-1 to 1), comparable across queries."
            ),
        ),
    ] = False,
    score_threshold: Annotated[
        Optional[float],
        typer.Option(
            help=(
                "Drop hits below this cosine similarity (-1 to 1). Always a "
                "similarity floor, never a floor on the score shown: in hybrid "
                "search it bounds the meaning half, so a strong keyword match "
                "can still rank."
            )
        ),
    ] = None,
) -> None:
    """Find the chapters, sections and knowledge objects that best answer a query.

    Searches by meaning and by keyword at once, then merges the two rankings —
    so an exact term or a proper noun is found even when nothing in the book is
    phrased the way you asked. Pass --dense-only for meaning alone.

    The `score` column is not a similarity unless you pass --dense-only: it is
    a merged-rank score, which says how well the two rankings agreed, and only
    compares within one set of results. `rank` is the position, and is what to
    read. Searches the embeddings an ingest produced, so a book has to be
    ingested before it can be found.

    To search the book's own text rather than what was written about it, turn
    on `embed_passages` (`booksmart config set embed_passages true`), re-run
    `booksmart ingest <book> --scope embeddings`, and pass `--type passage`.
    """
    book_id = None if scope == SEARCH_SCOPE_ALL else _parse_uuid(scope)
    runtime = Runtime.load()
    results = reads.search_records(
        runtime,
        query,
        mode="dense" if dense_only else "hybrid",
        book_id=book_id,
        record_types=type,
        limit=limit,
        score_threshold=score_threshold,
    )
    if not results.hits:
        console.print("No matches. Ingest a book first, or try a broader query.")
        if type and "passage" in type and not runtime.settings.embed_passages:
            # The likeliest reason by far, and one the generic line misleads
            # about: the book may be ingested and the query fine.
            console.print(
                "[dim]Passages are not embedded unless embed_passages is on: "
                "`booksmart config set embed_passages true`, then "
                "`booksmart ingest <book> --scope embeddings`.[/dim]"
            )
        return

    table = Table("rank", "score", "type", "title", "match")
    if book_id is None:
        table.add_column("book")
    for hit in results.hits:
        row = [str(hit.rank), f"{hit.score:.3f}", hit.record_type, hit.title, _snippet(hit.text)]
        if book_id is None:
            row.append(str(hit.book_id))
        table.add_row(*row)
    console.print(table)
    console.print(f"[dim]{_score_legend(results.mode)}[/dim]")


def _score_legend(mode: SearchMode) -> str:
    """Say what the score column means, every time, under the table.

    The two modes put different kinds of number in the same column, and a user
    who saw 0.583 without this would reasonably read it as a weak match rather
    than as the strongest hit of the set."""
    if mode == "dense":
        return "meaning only · score is cosine similarity (-1 to 1, higher is closer)"
    return (
        "meaning + keyword · score is a merged-rank score, comparable only "
        "within these results — read the rank"
    )


def _snippet(text: str, width: int = 60) -> str:
    """The embedded text as one line, short enough to sit in a table cell."""
    flattened = " ".join(text.split())
    if len(flattened) <= width:
        return flattened
    return flattened[: width - 1].rstrip() + "…"


def _print_knowledge_detail(view: reads.KnowledgeView) -> None:
    obj = view.object
    console.print(f"[bold]{obj.type}: {obj.title}[/bold]")
    console.print(obj.summary)
    console.print()
    console.print(obj.content)
    console.print(
        f"[dim]source: {obj.source_location} · confidence {obj.confidence:.2f} · "
        f"{obj.extraction_model}[/dim]"
    )
    console.print()
    if view.state is EvidenceState.UNLOCATED:
        _print_notice(
            "Unlocated: what the model quoted for this object could not be located in its "
            "chapter, so there is no Evidence to check it against."
        )
    elif view.state is not EvidenceState.LOCATED:
        _print_notice(_missing_evidence_notice(obj.book_id, view.state))
    elif view.evidence is None:
        _print_notice(
            "This object has Evidence, but its text is unavailable: the book's parsed "
            "markdown is missing from storage."
        )
    else:
        for number, text in enumerate(view.evidence, start=1):
            console.print(f"[bold]Evidence {number} of {len(view.evidence)}[/bold]")
            # Past rich, which would wrap the book's words, expand their tabs and
            # read their brackets as markup.
            typer.echo(text)


def _missing_evidence_notice(book_id: uuid.UUID, state: EvidenceState) -> str:
    """Why a book's objects have no Evidence, and the command that gives it.

    The command is a full ingest, though the extraction Scope costs less. A book
    gets to be parsed again without being extracted when a full Run stops
    part-way, and extraction alone would then read the new text by chapters that
    may be the old ones, and leave the new ones without summaries."""
    reason = (
        "extracted before Evidence existed"
        if state is EvidenceState.PREDATES_EVIDENCE
        else "the book was parsed again since extraction"
    )
    return f"No Evidence: {reason}. Extract the book again to get it: `booksmart ingest {book_id}`"


def _print_notice(text: str) -> None:
    # Unwrapped, so that a command in it can be copied whole.
    console.print(f"[dim]{escape(text)}[/dim]", soft_wrap=True, highlight=False)


if __name__ == "__main__":
    app()
