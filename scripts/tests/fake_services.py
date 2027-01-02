"""The two services the drift check talks to, answering from canned state.

The Gemini bodies are the ones the live API gave on 2027-01-02, cut to the
fields that matter. GitHub is reduced to the three issue calls the check makes.
"""

import json
from dataclasses import dataclass, field
from typing import Any

import httpx

KEY = "good-key"
ALL_EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh")

COMPAT_PAGE = """\
# OpenAI compatibility

Gemini models are accessible using the OpenAI libraries.

```python
client = OpenAI(base_url="https://generativelanguage.googleapis.com/v1beta/openai/")
```

> **Note:** Veo 3.1 Preview (`veo-3.1-generate-preview`) in the
> Gemini API was [shut down](/docs/deprecations) on **October 22, 2026**. Migrate
> to [Gemini Omni Flash](/docs/omni).

## Current limitations {#current-limitations}

Support for the OpenAI libraries is still in beta while we extend feature support.
"""

DEPRECATIONS_PAGE = """\
# Gemini deprecations

## Embedding models {#embedding-models}

<table>
<tr>
<th>

Model

</th>
<th>

Release date

</th>
<th>

Shutdown date

</th>
<th>

Recommended replacement

</th>
</tr>
<tr>
<th>

`embed-undated`

</th>
<th>

April 22, 2026

</th>
<th>

No shutdown date announced

</th>
<th></th>
</tr>
<tr>
<td>

`gemini-embedding-001`

</td>
<td>

July 14, 2025

</td>
<td>

May 14, 2028

</td>
<td>

`embed-undated`

</td>
</tr>
</table>
"""


def _refusal(status: int, message: str, name: str) -> httpx.Response:
    return httpx.Response(
        status, json={"error": {"code": status, "message": message, "status": name}}
    )


@dataclass
class Model:
    output_limit: int = 65536
    efforts: tuple[str, ...] = ("low", "high")
    served_by: str | None = None
    retired: bool = False


@dataclass
class FakeServices:
    models: dict[str, Model] = field(default_factory=dict)
    embeddings: dict[str, int] = field(default_factory=dict)
    compat_page: str = COMPAT_PAGE
    deprecations_page: str = DEPRECATIONS_PAGE
    page_status: int = 200
    github_status: int | None = None
    # Responses handed out, in order, before anything else is considered.
    outages: list[httpx.Response | Exception] = field(default_factory=list)
    # Answers to completions through the compatible endpoint, by effort.
    compat_overrides: dict[str, httpx.Response] = field(default_factory=dict)
    issues: list[dict[str, Any]] = field(default_factory=list)
    requests: list[httpx.Request] = field(default_factory=list)

    def client(self) -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(self._answer))

    def _answer(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if request.url.host == "api.github.com":
            return self._github(request)
        if self.outages:
            outage = self.outages.pop(0)
            if isinstance(outage, Exception):
                raise outage
            return outage
        if request.url.host == "aistudio.google.com":
            pages = {
                "/docs/openai": self.compat_page,
                "/docs/deprecations": self.deprecations_page,
            }
            return httpx.Response(self.page_status, text=pages[request.url.path])
        path = request.url.path.removeprefix("/v1beta/")
        if path.startswith("openai/"):
            return self._compatible(path, request)
        return self._native(path, request)

    def _native(self, path: str, request: httpx.Request) -> httpx.Response:
        if request.headers.get("x-goog-api-key") != KEY:
            return _refusal(
                400, "API key not valid. Please pass a valid API key.", "INVALID_ARGUMENT"
            )
        name, _, verb = path.removeprefix("models/").partition(":")
        model = self.models.get(name)
        # The Models API goes on listing retired ids, as the real one does.
        if not verb and model is not None:
            return httpx.Response(200, json={"outputTokenLimit": model.output_limit})
        if model is None or model.retired:
            return self._gone(name)
        assert json.loads(request.content)["generationConfig"] == {"maxOutputTokens": 1}
        return httpx.Response(
            200,
            json={
                "candidates": [{"finishReason": "MAX_TOKENS"}],
                "modelVersion": model.served_by or name,
            },
        )

    def _compatible(self, path: str, request: httpx.Request) -> httpx.Response:
        if request.headers.get("authorization") != f"Bearer {KEY}":
            return _refusal(400, "Please pass a valid API key", "INVALID_ARGUMENT")
        body = json.loads(request.content)
        name = body["model"]
        if path == "openai/embeddings":
            if name not in self.embeddings:
                return self._gone(name)
            vector = [0.5] * self.embeddings[name]
            return httpx.Response(200, json={"data": [{"embedding": vector}]})
        effort = body["reasoning_effort"]
        if effort in self.compat_overrides:
            return self.compat_overrides[effort]
        if name not in self.models or self.models[name].retired:
            return self._gone(name)
        if effort not in self.models[name].efforts:
            level = "MINIMAL" if effort == "none" else effort.upper()
            # This endpoint wraps its errors in a list.
            return httpx.Response(
                400,
                json=[
                    {
                        "error": {
                            "code": 400,
                            "message": f"Thinking level {level} is not supported for this "
                            "model. Please retry with other thinking level.",
                            "status": "INVALID_ARGUMENT",
                        }
                    }
                ],
            )
        # No text: the one token went to thinking.
        return httpx.Response(
            200,
            json={
                "model": name,
                "choices": [{"finish_reason": "length", "message": {"role": "assistant"}}],
            },
        )

    @staticmethod
    def _gone(name: str) -> httpx.Response:
        return _refusal(
            404, f"This model models/{name} is no longer available to new users.", "NOT_FOUND"
        )

    def _github(self, request: httpx.Request) -> httpx.Response:
        assert request.headers["authorization"] == "Bearer gh-token"
        if self.github_status is not None:
            return httpx.Response(self.github_status, json={"message": "refused"})
        prefix = "/repos/owner/repo/issues"
        assert request.url.path.startswith(prefix)
        if request.method == "GET":
            assert request.url.params["state"] == "open"
            size, page = int(request.url.params["per_page"]), int(request.url.params["page"])
            still_open = [i for i in self.issues if i["state"] == "open"]
            return httpx.Response(200, json=still_open[(page - 1) * size : page * size])
        body = json.loads(request.content)
        if request.method == "PATCH":
            number = int(request.url.path.removeprefix(prefix + "/"))
            issue = next(i for i in self.issues if i["number"] == number)
            issue.update(body)
            return httpx.Response(200, json=issue)
        assert request.method == "POST"
        issue = self.add_issue(**{**body, "labels": [{"name": label} for label in body["labels"]]})
        return httpx.Response(201, json=issue)

    def add_issue(self, **fields: Any) -> dict[str, Any]:
        number = len(self.issues) + 1
        issue = {
            "number": number,
            "state": "open",
            "user": {"login": "github-actions[bot]"},
            "html_url": f"https://github.com/owner/repo/issues/{number}",
            **fields,
        }
        self.issues.append(issue)
        return issue
