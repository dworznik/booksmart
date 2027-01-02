"""Compare a vendor's Limits tables with what its live API does today.

A maintainers' tool, run weekly by ``.github/workflows/limits-drift.yml``. To
run it locally, from the repository root, with a key of your own:

    GEMINI_API_KEY=... uv run python scripts/limits_drift.py gemini

That prints what it finds and touches nothing else. It makes about eighty calls
of one output token each and takes a few minutes. ``--file-issue`` is for the
workflow: it also opens or updates the GitHub issue, and needs GITHUB_TOKEN and
GITHUB_REPOSITORY.

Exit status: 0 when the check ran to the end, whether or not it found drift;
1 when it could not. A bad key, a rate limit or an outage says nothing about
the tables, so it is a failure of the check, never drift, and files nothing.

Only ``gemini`` exists for now. The reasons are in #47.
"""

import argparse
import os
import re
import sys
import time
from calendar import monthrange
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime
from html.parser import HTMLParser
from typing import Any

import httpx

from booksmart_core.llm import (
    _GEMINI_EMBEDDING_LIMITS,
    _GEMINI_LLM_LIMITS,
    DEFAULT_EMBEDDING_MODELS,
    DEFAULT_MODELS,
    GEMINI_BASE_URL,
    EmbeddingLimits,
    LLMLimits,
)

# Every effort the compatible endpoint defines, lowest first.
EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh")

ATTEMPTS = 5
FIRST_WAIT_SECONDS = 5.0
LONGEST_WAIT_SECONDS = 60.0


class CheckFailed(Exception):
    """The check could not find out; says nothing about the tables."""


@dataclass(frozen=True)
class Drift:
    """One fact the tables state and the vendor no longer bears out."""

    subject: str
    expected: str
    observed: str

    def __str__(self) -> str:
        return f"{self.subject}: expected {self.expected}, observed {self.observed}"


@dataclass(frozen=True)
class Tables:
    """What booksmart says about one vendor."""

    completions: Mapping[str, LLMLimits]
    default_completion: str
    embeddings: Mapping[str, EmbeddingLimits]
    default_embedding: str


class Vendor:
    """HTTP to a vendor, with the retries that tell an outage from an answer."""

    def __init__(self, http: httpx.Client, sleep: Callable[[float], None]) -> None:
        self._http = http
        self._sleep = sleep

    def ask(self, method: str, url: str, **options: Any) -> httpx.Response:
        """The vendor's answer, whatever its status, once it is not a 429 or 5xx."""
        problem = ""
        for attempt in range(ATTEMPTS):
            wait = FIRST_WAIT_SECONDS * 2**attempt
            try:
                response = self._http.request(method, url, **options)
            except httpx.RequestError as error:
                problem = f"{type(error).__name__}: {error}"
            else:
                if response.status_code != 429 and response.status_code < 500:
                    return response
                problem = f"HTTP {response.status_code}"
                retry_after = response.headers.get("retry-after", "")
                if retry_after.isdigit():
                    wait = float(retry_after)
            if attempt < ATTEMPTS - 1:
                self._sleep(min(wait, LONGEST_WAIT_SECONDS))
        raise CheckFailed(f"{url}: {problem} after {ATTEMPTS} attempts")


def _unexpected(response: httpx.Response) -> CheckFailed:
    return CheckFailed(
        f"{response.request.url}: unexpected HTTP {response.status_code}: {response.text[:500]}"
    )


def _read(response: httpx.Response, *path: str | int) -> Any:
    """A field of a successful JSON answer. One that is not there is a failure:
    an answer this check cannot read is no evidence about a Limit."""
    if response.status_code != 200:
        raise _unexpected(response)
    try:
        value = response.json()
        for step in path:
            value = value[step]
    except (ValueError, LookupError, TypeError):
        raise CheckFailed(
            f"{response.request.url}: no {path} in the answer: {response.text[:500]}"
        ) from None
    return value


# Gemini ---------------------------------------------------------------------

GEMINI_NATIVE_URL = "https://generativelanguage.googleapis.com/v1beta/models/"

# What a 400 says when it is the effort that was refused. A bad key is also a
# 400, so a 400 that matches none of this is not an answer about the effort.
GEMINI_REFUSED_EFFORT = re.compile(r"reasoning_effort|thinking (level|budget|mode)", re.IGNORECASE)


def check_gemini(tables: Tables, vendor: Vendor, key: str, today: date) -> list[Drift]:
    drift: list[Drift] = []
    for model in dict.fromkeys([*tables.completions, tables.default_completion]):
        drift += _gemini_completion(model, tables.completions.get(model), vendor, key)
    for model in dict.fromkeys([*tables.embeddings, tables.default_embedding]):
        drift += _gemini_embedding(model, tables.embeddings.get(model), vendor, key)
    drift += _gemini_shutdown(tables.default_embedding, vendor, today)
    drift += _gemini_compatible_layer(vendor)
    return drift


def _gemini_completion(
    model: str, limits: LLMLimits | None, vendor: Vendor, key: str
) -> list[Drift]:
    native = {"x-goog-api-key": key}
    answer = vendor.ask(
        "POST",
        f"{GEMINI_NATIVE_URL}{model}:generateContent",
        headers=native,
        json={
            "contents": [{"parts": [{"text": "Hi"}]}],
            "generationConfig": {"maxOutputTokens": 1},
        },
    )
    if answer.status_code == 404:
        return [Drift(model, "answers as itself", "no longer answers")]
    drift = []
    served_by = _read(answer, "modelVersion")
    if served_by != model:
        drift.append(Drift(model, "answers as itself", f"served by {served_by}"))
    if limits is None:
        return drift

    # Asked only for the number: the Models API goes on listing retired ids.
    declared = vendor.ask("GET", f"{GEMINI_NATIVE_URL}{model}", headers=native)
    output_limit = _read(declared, "outputTokenLimit")
    if output_limit != limits.max_output_tokens:
        drift.append(
            Drift(f"{model}, max_output_tokens", str(limits.max_output_tokens), str(output_limit))
        )

    if limits.valid_reasoning_efforts is None:
        return drift
    accepted = []
    for effort in EFFORTS:
        reply = vendor.ask(
            "POST",
            f"{GEMINI_BASE_URL}chat/completions",
            headers={"authorization": f"Bearer {key}"},
            json={
                "model": model,
                "messages": [{"role": "user", "content": "Hi"}],
                "max_completion_tokens": 1,
                "reasoning_effort": effort,
            },
        )
        if reply.status_code == 404:
            subject = f"{model}, compatible endpoint"
            return [*drift, Drift(subject, "answers", "no longer answers")]
        # The status alone decides. An accepted effort may well return no text,
        # since thinking can take the one token.
        if reply.status_code == 200:
            accepted.append(effort)
        elif reply.status_code != 400 or not GEMINI_REFUSED_EFFORT.search(reply.text):
            raise _unexpected(reply)
    if set(accepted) != set(limits.valid_reasoning_efforts):
        drift.append(
            Drift(
                f"{model}, valid_reasoning_efforts",
                ", ".join(limits.valid_reasoning_efforts),
                ", ".join(accepted) or "none of them",
            )
        )
    return drift


def _gemini_embedding(
    model: str, limits: EmbeddingLimits | None, vendor: Vendor, key: str
) -> list[Drift]:
    answer = vendor.ask(
        "POST",
        f"{GEMINI_BASE_URL}embeddings",
        headers={"authorization": f"Bearer {key}"},
        json={"model": model, "input": ["Hi"]},
    )
    if answer.status_code == 404:
        return [Drift(model, "answers", "no longer answers")]
    vector = _read(answer, "data", 0, "embedding")
    expected = limits.embedding_dimensions if limits else None
    if expected is None or len(vector) == expected:
        return []
    return [Drift(f"{model}, embedding_dimensions", str(expected), str(len(vector)))]


GEMINI_COMPATIBLE_PAGE = "https://aistudio.google.com/docs/openai"
GEMINI_DEPRECATIONS_PAGE = "https://aistudio.google.com/docs/deprecations"

GEMINI_STILL_IN_BETA = re.compile(r"OpenAI librar[^.]*still in beta")
# Crude on purpose: an occasional false alarm costs less than losing the layer
# unnoticed (#47). Both must match within one sentence, because the page says
# "shut down" of other APIs too.
GEMINI_ENDING = re.compile(
    r"deprecat|sunset|discontinu|end[- ]of[- ]life|shut(ting)?[- ]?down", re.IGNORECASE
)
GEMINI_LAYER = re.compile(
    r"OpenAI|compatib(le|ility) (layer|endpoint|API)|this (layer|endpoint|page|guide)",
    re.IGNORECASE,
)

# Default embedding models already known to have a shutdown date. A date for any
# other default is news and is reported, however far off. After dealing with
# such a report, add the model here.
GEMINI_DATED_DEFAULTS = frozenset({"gemini-embedding-001"})
SHUTDOWN_NOTICE_MONTHS = 6


def _gemini_compatible_layer(vendor: Vendor) -> list[Drift]:
    prose = _prose(_page(vendor, GEMINI_COMPATIBLE_PAGE))
    if "OpenAI" not in prose:
        raise CheckFailed(f"{GEMINI_COMPATIBLE_PAGE}: does not read as the compatibility page")
    drift = []
    if not GEMINI_STILL_IN_BETA.search(prose):
        drift.append(
            Drift(
                "compatible layer",
                'OpenAI library support "still in beta"',
                'no "still in beta" sentence',
            )
        )
    for sentence in re.split(r"(?<=[.!?])\s|\n", prose):
        if GEMINI_ENDING.search(sentence) and GEMINI_LAYER.search(sentence):
            drift.append(Drift("compatible layer", "no notice of an end", f'"{sentence}"'))
    return drift


def _gemini_shutdown(model: str, vendor: Vendor, today: date) -> list[Drift]:
    shutdown = _shutdown_date(_page(vendor, GEMINI_DEPRECATIONS_PAGE), model)
    if shutdown is None:
        return []
    observed = f"default embedding model shuts down on {shutdown}"
    if _months_after(today, SHUTDOWN_NOTICE_MONTHS) > shutdown:
        expected = f"no shutdown within {SHUTDOWN_NOTICE_MONTHS} months"
    elif model not in GEMINI_DATED_DEFAULTS:
        expected = "no shutdown date"
    else:
        return []
    return [Drift(f"{model}, shutdown date", expected, observed)]


def _shutdown_date(page: str, model: str) -> date | None:
    """The date the page's tables give ``model``; None when they say there is none."""
    column: int | None = None
    for row in _table_rows(page):
        if "Shutdown date" in row:
            column = row.index("Shutdown date")
        elif row and row[0].strip("`") == model and column is not None and column < len(row):
            if row[column].startswith("No shutdown date"):
                return None
            try:
                return datetime.strptime(row[column], "%B %d, %Y").date()
            except ValueError:
                raise CheckFailed(
                    f"{GEMINI_DEPRECATIONS_PAGE}: cannot read {row[column]!r} as the "
                    f"shutdown date of {model}"
                ) from None
    raise CheckFailed(f"{GEMINI_DEPRECATIONS_PAGE}: no longer lists {model}")


def _months_after(day: date, months: int) -> date:
    years, month = divmod(day.month - 1 + months, 12)
    year, month = day.year + years, month + 1
    return date(year, month, min(day.day, monthrange(year, month)[1]))


# Documentation pages --------------------------------------------------------


def _page(vendor: Vendor, url: str) -> str:
    """A documentation page. The site serves Markdown to a client that is not a
    browser, with its tables still in HTML."""
    response = vendor.ask("GET", url, headers={"accept": "text/markdown"}, follow_redirects=True)
    if response.status_code != 200:
        raise _unexpected(response)
    return response.text


class _PageParser(HTMLParser):
    """The text of a page, and the cells of its tables."""

    _BLOCKS = frozenset({"p", "div", "li", "td", "th", "tr", "table", "br", "h1", "h2", "h3"})

    def __init__(self) -> None:
        super().__init__()
        self.text = ""
        self.rows: list[list[str]] = []
        self._in_cell = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in self._BLOCKS:
            self.text += "\n\n"
        if tag == "tr":
            self.rows.append([])
        self._in_cell = tag in ("td", "th") or (self._in_cell and tag not in ("tr", "table"))
        if tag in ("td", "th") and self.rows:
            self.rows[-1].append("")

    def handle_endtag(self, tag: str) -> None:
        if tag in self._BLOCKS:
            self.text += "\n\n"
        if tag in ("td", "th", "tr", "table"):
            self._in_cell = False

    def handle_data(self, data: str) -> None:
        self.text += data
        if self._in_cell and self.rows and self.rows[-1]:
            self.rows[-1][-1] += data


def _parse(page: str) -> _PageParser:
    parser = _PageParser()
    parser.feed(page)
    parser.close()
    return parser


def _prose(page: str) -> str:
    """The page's sentences, one paragraph to a line, without the code samples
    and link targets that would match on a name alone."""
    page = re.sub(r"^```.*?^```", "", page, flags=re.DOTALL | re.MULTILINE)
    page = re.sub(r"\]\([^)]*\)", "]", page)
    page = re.sub(r"^[ \t]*>[ \t]?", "", page, flags=re.MULTILINE)
    paragraphs = re.split(r"\n\s*\n", _parse(page).text)
    return "\n".join(" ".join(paragraph.split()) for paragraph in paragraphs)


def _table_rows(page: str) -> list[list[str]]:
    return [[" ".join(cell.split()) for cell in row] for row in _parse(page).rows]


# The issue ------------------------------------------------------------------

GITHUB_API = "https://api.github.com"
ISSUES_PER_PAGE = 100
# Who the workflow's own token writes as. Anyone can open an issue here with our
# marker in it, so the marker alone does not make an issue ours to overwrite.
ISSUE_AUTHOR = "github-actions[bot]"


def file_issue(vendor: str, drift: list[Drift], env: Mapping[str, str], http: httpx.Client) -> str:
    """Put ``drift`` in the vendor's open issue, opening one if there is none.

    The issue is found by a marker in its body, not by title or label, which a
    triager is free to change. Nothing is retried: a second POST after a lost
    answer could open a second issue, and the next run will file it anyway."""
    repository = _require(env, "GITHUB_REPOSITORY")
    issues = f"{GITHUB_API}/repos/{repository}/issues"
    headers = {
        "authorization": f"Bearer {_require(env, 'GITHUB_TOKEN')}",
        "accept": "application/vnd.github+json",
    }

    def call(method: str, url: str, **options: Any) -> Any:
        try:
            response = http.request(method, url, headers=headers, **options)
            response.raise_for_status()
            return response.json()
        except (httpx.HTTPError, ValueError) as error:
            raise CheckFailed(f"found drift but could not file it: {error}") from error

    marker = f"<!-- limits-drift: {vendor} -->"
    body = _issue_body(vendor, drift, marker, env)
    page = 1
    while True:
        batch = call(
            "GET", issues, params={"state": "open", "per_page": ISSUES_PER_PAGE, "page": page}
        )
        for issue in batch:
            if issue["user"]["login"] == ISSUE_AUTHOR and marker in (issue["body"] or ""):
                return str(
                    call("PATCH", f"{issues}/{issue['number']}", json={"body": body})["html_url"]
                )
        if len(batch) < ISSUES_PER_PAGE:
            break
        page += 1
    title = f"The {vendor} Limits tables disagree with the live API"
    opened = call("POST", issues, json={"title": title, "body": body, "labels": ["needs-triage"]})
    return str(opened["html_url"])


def _issue_body(vendor: str, drift: list[Drift], marker: str, env: Mapping[str, str]) -> str:
    rows = "\n".join(
        f"| {_cell(item.subject)} | {_cell(item.expected)} | {_cell(item.observed)} |"
        for item in drift
    )
    run = (
        f"{env.get('GITHUB_SERVER_URL', 'https://github.com')}/{env['GITHUB_REPOSITORY']}"
        f"/actions/runs/{env.get('GITHUB_RUN_ID', '')}"
    )
    return f"""{marker}
The weekly check found these {vendor} facts in `booksmart_core.llm` at odds with the vendor:

| What | Expected | Observed |
| --- | --- | --- |
{rows}

Last seen by [this run]({run}). While this issue is open, each run that finds drift rewrites
this description, so keep notes in comments. Nothing closes it automatically.
"""


def _cell(text: str) -> str:
    """Text a vendor may have written, made safe inside a Markdown table."""
    text = " ".join(text.split())[:300]
    return text.replace("<", "&lt;").replace("|", "\\|").replace("@", "@\u200b")


# Entry point ----------------------------------------------------------------

Check = Callable[[Tables, Vendor, str, date], list[Drift]]

# Each vendor's check, and the environment variable that holds its key.
CHECKS: dict[str, tuple[Check, str]] = {"gemini": (check_gemini, "GEMINI_API_KEY")}

TABLES = {
    "gemini": Tables(
        completions=_GEMINI_LLM_LIMITS,
        default_completion=DEFAULT_MODELS["gemini"],
        embeddings=_GEMINI_EMBEDDING_LIMITS,
        default_embedding=DEFAULT_EMBEDDING_MODELS["gemini"],
    )
}


def _require(env: Mapping[str, str], name: str) -> str:
    # An Actions secret nobody has added arrives as an empty string.
    if not env.get(name):
        raise CheckFailed(f"{name} is not set")
    return env[name]


def main(
    argv: list[str],
    *,
    env: Mapping[str, str],
    http: httpx.Client,
    sleep: Callable[[float], None],
    today: date,
    tables: Mapping[str, Tables] = TABLES,
) -> int:
    parser = argparse.ArgumentParser(description="Compare Limits tables with the live API.")
    parser.add_argument("vendor", choices=sorted(CHECKS))
    parser.add_argument(
        "--file-issue", action="store_true", help="open or update the GitHub issue on drift"
    )
    args = parser.parse_args(argv)
    check, key_name = CHECKS[args.vendor]
    try:
        key = _require(env, key_name)
        drift = check(tables[args.vendor], Vendor(http, sleep), key, today)
        for item in drift:
            print(item)
        if not drift:
            print(f"no drift in the {args.vendor} tables")
        elif args.file_issue:
            print(f"filed in {file_issue(args.vendor, drift, env, http)}")
    except CheckFailed as failure:
        print(f"the check failed: {failure}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    with httpx.Client(timeout=60) as client:
        sys.exit(
            main(
                sys.argv[1:],
                env=os.environ,
                http=client,
                sleep=time.sleep,
                today=datetime.now(UTC).date(),
            )
        )
