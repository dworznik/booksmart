"""The drift check, run whole against canned vendor and GitHub answers."""

from datetime import date
from typing import Any

import httpx
import pytest
from fake_services import KEY, FakeServices
from limits_drift import Tables, main

from booksmart_core.llm import (
    DEFAULT_EMBEDDING_MODELS,
    DEFAULT_MODELS,
    EmbeddingLimits,
    LLMLimits,
)

TABLES = Tables(
    completions={"model-a": LLMLimits(65536, ("low", "high"))},
    default_completion="model-a",
    embeddings={"gemini-embedding-001": EmbeddingLimits(max_batch=100, embedding_dimensions=3072)},
    default_embedding="gemini-embedding-001",
)
TODAY = date(2027, 1, 2)
ENV = {
    "GEMINI_API_KEY": KEY,
    "GITHUB_TOKEN": "gh-token",
    "GITHUB_REPOSITORY": "owner/repo",
    "GITHUB_SERVER_URL": "https://github.com",
    "GITHUB_RUN_ID": "77",
}


def run(services: FakeServices, *flags: str, **overrides: Any) -> int:
    options: dict[str, Any] = {
        "env": ENV,
        "http": services.client(),
        "sleep": lambda seconds: None,
        "today": TODAY,
        "tables": {"gemini": TABLES},
        **overrides,
    }
    return main(["gemini", *flags], **options)


class TestDrift:
    def test_a_vendor_that_agrees_reports_nothing(
        self, services: FakeServices, capsys: pytest.CaptureFixture[str]
    ) -> None:
        assert run(services) == 0
        assert "no drift" in capsys.readouterr().out

    def test_a_retired_id_no_longer_answers(
        self, services: FakeServices, capsys: pytest.CaptureFixture[str]
    ) -> None:
        # Still listed by the Models API, which is why that is never asked.
        services.models["model-a"].retired = True
        assert run(services) == 0
        out = capsys.readouterr().out
        assert "model-a: expected answers as itself, observed no longer answers" in out

    def test_a_routed_id_is_served_by_another_model(
        self, services: FakeServices, capsys: pytest.CaptureFixture[str]
    ) -> None:
        services.models["model-a"].served_by = "model-b"
        assert run(services) == 0
        out = capsys.readouterr().out
        assert "model-a: expected answers as itself, observed served by model-b" in out

    def test_a_changed_output_limit(
        self, services: FakeServices, capsys: pytest.CaptureFixture[str]
    ) -> None:
        services.models["model-a"].output_limit = 32768
        assert run(services) == 0
        out = capsys.readouterr().out
        assert "model-a, max_output_tokens: expected 65536, observed 32768" in out

    @pytest.mark.parametrize(
        ("efforts", "observed"),
        [(("low", "high", "xhigh"), "low, high, xhigh"), (("high",), "high"), ((), "none of them")],
    )
    def test_a_gained_or_lost_effort(
        self,
        services: FakeServices,
        capsys: pytest.CaptureFixture[str],
        efforts: tuple[str, ...],
        observed: str,
    ) -> None:
        services.models["model-a"].efforts = efforts
        assert run(services) == 0
        out = capsys.readouterr().out
        assert f"valid_reasoning_efforts: expected low, high, observed {observed}\n" in out

    @pytest.mark.parametrize(
        "message",
        [
            "Invalid reasoning_effort: high. Valid values are: low",
            "Budget 0 is invalid. This model only works in thinking mode.",
        ],
    )
    def test_every_known_wording_of_a_refused_effort_is_a_refusal(
        self, services: FakeServices, capsys: pytest.CaptureFixture[str], message: str
    ) -> None:
        services.compat_overrides["high"] = httpx.Response(
            400, json=[{"error": {"message": message}}]
        )
        assert run(services) == 0
        assert "expected low, high, observed low\n" in capsys.readouterr().out

    def test_a_model_the_compatible_endpoint_dropped(
        self, services: FakeServices, capsys: pytest.CaptureFixture[str]
    ) -> None:
        services.compat_overrides["none"] = httpx.Response(404, json={})
        assert run(services) == 0
        out = capsys.readouterr().out
        assert "model-a, compatible endpoint: expected answers, observed no longer answers" in out

    def test_changed_embedding_dimensions(
        self, services: FakeServices, capsys: pytest.CaptureFixture[str]
    ) -> None:
        services.embeddings["gemini-embedding-001"] = 768
        assert run(services) == 0
        out = capsys.readouterr().out
        assert "gemini-embedding-001, embedding_dimensions: expected 3072, observed 768" in out

    def test_a_retired_embedding_model(
        self, services: FakeServices, capsys: pytest.CaptureFixture[str]
    ) -> None:
        del services.embeddings["gemini-embedding-001"]
        assert run(services) == 0
        out = capsys.readouterr().out
        assert "gemini-embedding-001: expected answers, observed no longer answers" in out

    def test_the_tables_checked_are_the_ones_core_ships(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        nothing_answers = FakeServices()
        assert (
            main(
                ["gemini"],
                env=ENV,
                http=nothing_answers.client(),
                sleep=lambda seconds: None,
                today=TODAY,
            )
            == 0
        )
        out = capsys.readouterr().out
        for model in (
            DEFAULT_MODELS["gemini"],
            DEFAULT_EMBEDDING_MODELS["gemini"],
            "gemini-3.1-flash-lite",
            "gemini-embedding-2",
        ):
            assert f"{model}: expected answers" in out


class TestFailureOfTheCheck:
    """What must never be read as drift."""

    def test_a_bad_key(self, services: FakeServices, capsys: pytest.CaptureFixture[str]) -> None:
        assert run(services, "--file-issue", env={**ENV, "GEMINI_API_KEY": "bad"}) == 1
        assert services.issues == []
        assert "API key not valid" in capsys.readouterr().err

    def test_a_key_refused_by_the_effort_probe_is_not_a_refused_effort(
        self, services: FakeServices
    ) -> None:
        services.compat_overrides["high"] = httpx.Response(
            400, json=[{"error": {"message": "Please pass a valid API key"}}]
        )
        assert run(services, "--file-issue") == 1
        assert services.issues == []

    def test_a_missing_key(
        self, services: FakeServices, capsys: pytest.CaptureFixture[str]
    ) -> None:
        # How Actions passes a secret nobody has added.
        assert run(services, "--file-issue", env={**ENV, "GEMINI_API_KEY": ""}) == 1
        assert services.requests == []
        assert "GEMINI_API_KEY" in capsys.readouterr().err

    @pytest.mark.parametrize("status", [429, 500, 503])
    def test_a_status_that_outlasts_the_retries(self, services: FakeServices, status: int) -> None:
        services.models["model-a"].served_by = "model-b"
        services.compat_overrides["high"] = httpx.Response(status, json={})
        assert run(services, "--file-issue") == 1
        assert services.issues == []

    def test_a_network_error_that_outlasts_the_retries(self, services: FakeServices) -> None:
        services.outages = [httpx.ConnectError("refused") for _ in range(20)]
        assert run(services, "--file-issue") == 1
        assert services.issues == []

    def test_a_passing_outage_is_retried(
        self, services: FakeServices, capsys: pytest.CaptureFixture[str]
    ) -> None:
        waits: list[float] = []
        services.outages = [
            httpx.Response(429, headers={"retry-after": "7"}),
            httpx.Response(503),
            httpx.ReadTimeout("slow"),
        ]
        assert run(services, sleep=waits.append) == 0
        assert "no drift" in capsys.readouterr().out
        assert waits == [7, 10, 20]

    def test_an_answer_that_makes_no_sense(self, services: FakeServices) -> None:
        services.outages = [httpx.Response(200, text="<html>sign in</html>")]
        assert run(services) == 1


class TestCompatiblePage:
    SENTENCE = "Support for the OpenAI libraries is still in beta while we extend feature support."

    def test_the_beta_sentence_gone(
        self, services: FakeServices, capsys: pytest.CaptureFixture[str]
    ) -> None:
        services.compat_page = services.compat_page.replace(self.SENTENCE, "")
        assert run(services) == 0
        assert 'observed no "still in beta" sentence' in capsys.readouterr().out

    def test_the_beta_sentence_wrapped_or_marked_up_is_still_there(
        self, services: FakeServices, capsys: pytest.CaptureFixture[str]
    ) -> None:
        services.compat_page = services.compat_page.replace(
            self.SENTENCE, "<p>Support for the <b>OpenAI libraries</b> is\n  still in beta.</p>"
        )
        assert run(services) == 0
        assert "no drift" in capsys.readouterr().out

    @pytest.mark.parametrize(
        "notice",
        [
            "OpenAI compatibility is deprecated.",
            "The OpenAI libraries will be shut down on May 1, 2028.",
            "> **Caution:** We will sunset this\n> endpoint next year.",
        ],
    )
    def test_notice_of_an_end_to_the_layer(
        self, services: FakeServices, capsys: pytest.CaptureFixture[str], notice: str
    ) -> None:
        services.compat_page += f"\n{notice}\n"
        assert run(services) == 0
        assert "compatible layer: expected no notice of an end" in capsys.readouterr().out

    def test_a_page_that_is_something_else_is_a_failure(self, services: FakeServices) -> None:
        services.compat_page = "<html><body>Sign in to continue</body></html>"
        assert run(services) == 1


class TestShutdownDate:
    @pytest.mark.parametrize(
        ("today", "reported"),
        [
            (date(2027, 1, 2), False),
            (date(2027, 11, 14), False),  # six months to the day
            (date(2027, 11, 15), True),
            (date(2028, 6, 1), True),
        ],
    )
    def test_the_default_shuts_down_in_less_than_six_months(
        self,
        services: FakeServices,
        capsys: pytest.CaptureFixture[str],
        today: date,
        reported: bool,
    ) -> None:
        assert run(services, today=today) == 0
        notice = "default embedding model shuts down on 2028-05-14"
        assert (notice in capsys.readouterr().out) is reported

    def undated(self, services: FakeServices) -> dict[str, Tables]:
        services.embeddings["embed-undated"] = 3072
        return {
            "gemini": Tables(
                completions=TABLES.completions,
                default_completion="model-a",
                embeddings={"embed-undated": EmbeddingLimits(100, 3072)},
                default_embedding="embed-undated",
            )
        }

    def test_a_default_with_no_date(
        self, services: FakeServices, capsys: pytest.CaptureFixture[str]
    ) -> None:
        assert run(services, tables=self.undated(services)) == 0
        assert "no drift" in capsys.readouterr().out

    def test_a_date_appears_for_a_default_that_had_none(
        self, services: FakeServices, capsys: pytest.CaptureFixture[str]
    ) -> None:
        services.deprecations_page = services.deprecations_page.replace(
            "No shutdown date announced", "June 1, 2030"
        )
        assert run(services, tables=self.undated(services)) == 0
        out = capsys.readouterr().out
        assert "expected no shutdown date, observed default embedding model" in out
        assert "shuts down on 2030-06-01" in out

    @pytest.mark.parametrize(
        ("was", "becomes"),
        [
            ("`gemini-embedding-001`", "`something-else`"),
            ("May 14, 2028", "soon"),
            ("Shutdown date", "Sunset"),
        ],
    )
    def test_a_page_that_cannot_be_read_is_a_failure(
        self, services: FakeServices, was: str, becomes: str
    ) -> None:
        services.deprecations_page = services.deprecations_page.replace(was, becomes)
        assert run(services, "--file-issue") == 1
        assert services.issues == []

    def test_a_page_that_is_gone_is_a_failure(self, services: FakeServices) -> None:
        services.page_status = 404
        assert run(services) == 1


class TestIssue:
    def test_drift_opens_one_issue_for_triage(
        self, services: FakeServices, capsys: pytest.CaptureFixture[str]
    ) -> None:
        services.models["model-a"].served_by = "model-b"
        services.models["model-a"].output_limit = 32768
        assert run(services, "--file-issue") == 0
        [issue] = services.issues
        assert issue["labels"] == [{"name": "needs-triage"}]
        assert "gemini" in issue["title"]
        assert "| model-a | answers as itself | served by model-b |" in issue["body"]
        assert "| model-a, max_output_tokens | 65536 | 32768 |" in issue["body"]
        assert "https://github.com/owner/repo/actions/runs/77" in issue["body"]
        assert issue["html_url"] in capsys.readouterr().out

    def test_a_second_run_updates_the_open_issue(self, services: FakeServices) -> None:
        services.models["model-a"].served_by = "model-b"
        run(services, "--file-issue")
        # A triager relabels it, and a hundred newer issues push it off page one.
        services.issues[0]["labels"] = [{"name": "ready-for-agent"}]
        for _ in range(100):
            services.issues.insert(
                0, {"number": 500, "state": "open", "body": None, "user": {"login": "someone"}}
            )
        services.models["model-a"].served_by = "model-c"
        run(services, "--file-issue")
        assert len(services.issues) == 101
        assert "served by model-c" in services.issues[-1]["body"]
        assert "model-b" not in services.issues[-1]["body"]
        assert services.issues[-1]["labels"] == [{"name": "ready-for-agent"}]

    def test_a_closed_issue_is_left_alone(self, services: FakeServices) -> None:
        services.models["model-a"].served_by = "model-b"
        run(services, "--file-issue")
        services.issues[0]["state"] = "closed"
        run(services, "--file-issue")
        assert [issue["state"] for issue in services.issues] == ["closed", "open"]

    def test_an_issue_someone_else_wrote_is_never_taken_over(self, services: FakeServices) -> None:
        services.models["model-a"].served_by = "model-b"
        run(services, "--file-issue")
        copied = services.issues[0]["body"]
        services.issues.clear()
        services.add_issue(title="copy", body=copied, user={"login": "someone"})
        run(services, "--file-issue")
        assert services.issues[0]["body"] == copied
        assert len(services.issues) == 2

    def test_no_drift_touches_no_issue(self, services: FakeServices) -> None:
        services.models["model-a"].served_by = "model-b"
        run(services, "--file-issue")
        before = dict(services.issues[0])
        services.models["model-a"].served_by = None
        assert run(services, "--file-issue") == 0
        assert services.issues == [before]

    def test_without_the_flag_nothing_is_filed(self, services: FakeServices) -> None:
        services.models["model-a"].served_by = "model-b"
        assert run(services) == 0
        assert services.issues == []

    def test_vendor_text_cannot_break_the_table_or_notify_anyone(
        self, services: FakeServices
    ) -> None:
        services.models["model-a"].served_by = "x | @someone <!-- y"
        run(services, "--file-issue")
        assert "served by x \\| @\u200bsomeone &lt;!-- y |" in services.issues[0]["body"]

    def test_an_issue_that_cannot_be_filed_fails_the_run(self, services: FakeServices) -> None:
        services.models["model-a"].served_by = "model-b"
        services.github_status = 403
        assert run(services, "--file-issue") == 1
