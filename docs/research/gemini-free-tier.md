# What a free-tier Gemini key allows, and whether a whole book fits — findings

> Research notes for [#82](https://github.com/dworznik/booksmart/issues/82):
> the whole-book ingest recorded in
> [#48](https://github.com/dworznik/booksmart/issues/48#issuecomment-8283469505)
> ran on a key whose tier was not known, and met no rate limiting. This records
> what the vendor says a free-tier key is allowed, what a refusal looks like,
> how a key's tier can be told, and how the measured load compares.
> **Findings only**: no code changed, and nothing here is a decision.
>
> **Frozen** (2027-01-02), gathered against commit `edafc04` (`openai` locked at
> 2.44.0). Vendor pages were read on that date, and every "observed" below is a
> live call made that day with one API key against
> `generativelanguage.googleapis.com/v1beta`. Gemini's roster, tiers and docs
> churn quickly, so treat all of it as refreshable and read `llm.py` for what
> the code enforces (see
> [`docs/agents/domain.md`](../agents/domain.md#living-docs-vs-frozen-docs)).

Terms: **Provider**, **Limit**, **Stage** and **Run** are used as `CONTEXT.md`
defines them. A **rate limit** here is the vendor's quota on a project (requests
a minute, RPM; input tokens a minute, TPM; requests a day, RPD). It is a vendor
fact, but it varies with the project's usage tier and not with the model alone,
so it is not a Limit as the glossary has it today and no Provider declares one.

## 1. Summary

- **The vendor does not publish the numbers the question asks for.** The
  rate-limits page has RPM/TPM/RPD tables for a dozen speech, live, image and
  agent models, and none for `gemini-helium` or `gemini-embedding-001` on any
  tier. It says rate limits "can be viewed in Google AI Studio", which needs a
  signed-in session for the project concerned (§2).
- **Both default models are offered on the free tier** ("Free of charge" on the
  pricing page), so a free-tier key is not refused outright. Free-tier traffic
  is "used to improve our products"; paid traffic is not (§2.3).
- **A refusal is HTTP 429 `RESOURCE_EXHAUSTED`.** The vendor's pages document
  the status and the advice to back off, and nothing else: no body example, no
  retry delay, no `Retry-After` header. Community reports of the native route
  show a body that names the quota and carries a `RetryInfo.retryDelay`; none of
  that is vendor-documented and none was observed here (§3).
- **The API does not say which tier a key is on.** No response header, model
  field or endpoint found reports it. It can be told three ways: in the AI
  Studio console; by one call to a model the free tier does not offer; or from
  the quota id in a 429 body (§4).
- **The key used for the whole-book ingest is on a paid tier.** A model listed
  as "Not available" on the free tier answered it with HTTP 200. So the ingest
  measured a paid project, and says nothing direct about the free tier (§4.2).
- **On a free-tier key, the first Stage refused is extraction or summaries,
  depending on numbers only the console shows.** Extraction ran at about
  15 requests and 160,000 input tokens a minute; summaries at about 37 and
  395,000. A project limited below the extraction pace loses extraction; one
  between the two loses summaries; embeddings are the least exposed (§5).
- **The retry budget does not span a per-minute window.** With no
  `Retry-After` header, four retries add up to 5.6 to 7.5 seconds of waiting.
  A per-minute rate limit can need up to 60. The budget carries a Run through
  only when the overshoot is small (§5.3).
- **A daily limit cannot be retried through at all**, and every failed attempt
  and every re-run of a Stage sends requests again (§5.4).

## 2. What the vendor publishes about rate limits

### 2.1 The rules

From [rate-limits](https://aistudio.google.com/docs/rate-limits), read
2027-01-02 (`ai.google.dev/gemini-api/docs/rate-limits` and `…/docs/quota`
redirect there):

- Three dimensions: requests per minute, **input** tokens per minute, requests
  per day. Exceeding any one refuses the request: "if your RPM limit is 20,
  making 21 requests within a minute will result in an error".
- "Rate limits are applied per project, not per API key." A second key in the
  same project shares the same allowance.
- "Requests per day (RPD) quotas reset at midnight Pacific time."
- "Specified rate limits are not guaranteed and actual capacity may vary."
- "Rate limits are more restricted for experimental and preview models."
- "Rate limits depend on a variety of factors (such as your usage tier) and can
  be viewed in Google AI Studio", at `https://aistudio.google.com/rate-limit`.
  That address redirects to a Google sign-in (observed).
- The page does not mention the OpenAI-compatible endpoint, and does not say
  how an embedding request of many inputs is counted.

Usage tiers, from the same page and
[billing](https://aistudio.google.com/docs/billing):

| Tier | Qualification | Spend limit, rolling 10 minutes |
| --- | --- | --- |
| Free | an active project or free trial; "some projects need verification" | n/a |
| Tier 1 | billing set up; on prepay, the minimum purchase ("usually $5") | $10 |
| Tier 2 | $100 added (prepay), or $100 paid and 3 days since first payment | $200 |
| Tier 3 | $1,000 added (prepay), or $1,000 paid and 30 days | $200 |

Tiers are a property of the billing account: "All projects linked to a Cloud
Billing account inherit the billing account's usage tier and associated rate
limits." Two further statements from
[troubleshooting](https://aistudio.google.com/docs/troubleshooting): "Not all
Google Cloud projects or accounts are eligible for the Gemini API free tier",
and "Upgrading a project to the paid tier doesn't unlock free-tier quota."

### 2.2 The table the question asks for

| Model | Tier | RPM | TPM (input) | RPD | Source |
| --- | --- | --- | --- | --- | --- |
| `gemini-helium` | Free | not published | not published | not published | console only |
| `gemini-helium` | Tier 1 | not published | not published | not published | console only |
| `gemini-embedding-001` | Free | not published | not published | not published | console only |
| `gemini-embedding-001` | Tier 1 | not published | not published | not published | console only |

The rate-limits page was read in full twice, looking for each model by name.
Both appear on it only in the Batch API table of enqueued tokens
(`gemini-helium` 3,000,000 on Tier 1; Gemini Embedding 500,000 on Tier 1; no
free-tier column). The Batch API is not what booksmart calls, and is "Not
available" on the free tier for both models
([pricing](https://aistudio.google.com/docs/pricing)).

For scale only, these are the text-adjacent models the page does give numbers
for. They are different models and are **not** evidence for the two above:

| Model (as the page names it) | Free RPM / TPM / RPD | Tier 1 RPM / TPM / RPD |
| --- | --- | --- |
| Gemini Transcribe 1 | 30 / 100,000 / 300 | 150 / 1,000,000 / 1,500 |
| Gemini Decision 2 | 200 / 50,000 / 10,000 | 4,500 / 3,000,000 / 150,000 |
| Gemini Live 1 | 5 / 65,000 / 20 | 150 / 250,000 / 5,000 |

The only free-tier figure found for a general text model is second-hand and
old: a 429 body quoted on the vendor's developer forum in August 2025 names a
free-tier daily quota of 250 requests for `gemini-2.5-flash`
([forum thread](https://discuss.ai.google.dev/t/429-errors-despite-waiting-after-retrydelay/96899)).
That model is retired and the figure is not carried over to `gemini-helium`
here.

### 2.3 What the free tier includes

From [pricing](https://aistudio.google.com/docs/pricing):

| Model | Free tier, standard | Paid tier, standard (per 1M tokens) | Used to improve products |
| --- | --- | --- | --- |
| `gemini-helium` | input and output "Free of charge" | $1.50 input, $7.50 output including thinking | Free: yes. Paid: no |
| `gemini-embedding-001` | input "Free of charge" | $0.15 input | Free: yes. Paid: no |

So the free tier serves both defaults, and the ingest that cost $0.80 on a paid
key would cost nothing on a free one if it fitted. Text sent on the free tier
may be used by the vendor to improve its products.

## 3. What a refused request looks like

### 3.1 As documented

- The rate-limits page says exceeding a limit "will trigger a rate limit
  error", and names HTTP 429 `RESOURCE_EXHAUSTED` for the spend-based limit.
- [troubleshooting](https://aistudio.google.com/docs/troubleshooting) names
  "`429 RESOURCE_EXHAUSTED` or `503 UNAVAILABLE`" as the errors to retry with
  exponential backoff. It has no error table and no body example.
- [api-errors](https://aistudio.google.com/docs/api-errors) describes the
  Interactions API only. It splits 429 into three string codes:
  `rate_limit_exceeded` ("the per-minute or per-second request or token
  limit"), `quota_exceeded` ("your daily quota") and `too_many_requests`. Those
  codes do not apply to the two endpoints booksmart calls.
- [openai](https://aistudio.google.com/docs/openai), the page for the
  compatible endpoint, says nothing about rate limits, 429 or retrying.
- **No page read states a retry delay, a `Retry-After` header, or a body field
  that carries one.**

### 3.2 As reported, not documented

Posts on the vendor's developer forum quote 429 bodies from the native
`generateContent` route. The one read in full
([thread, August 2025](https://discuss.ai.google.dev/t/429-errors-despite-waiting-after-retrydelay/96899))
has `code: 429`, `status: "RESOURCE_EXHAUSTED"`, the message "You exceeded your
current quota", and three `details`: a `QuotaFailure` naming the quota
(`quotaId: GenerateRequestsPerDayPerProjectPerModel-FreeTier`, with the model
and the quota value), a `Help` link, and a `RetryInfo` with `retryDelay: "1s"`.

Two cautions from the same thread: the 1-second delay was attached to a
**daily** quota, where waiting a second cannot help, and the person answering
for the vendor agreed it was unhelpful. Nobody in the thread mentions a
`Retry-After` header. Other threads report bare 429s with no details at all.
These are user reports from 2025 about another model; treat them as a lead.

### 3.3 Through the route booksmart uses

Not observed. No 429 was provoked, by instruction and because the key is paid
(§4.2). What is known from the earlier route comparison, on the branch
`research/gemini-compat-vs-native`
([file](https://github.com/dworznik/booksmart/blob/research/gemini-compat-vs-native/docs/research/gemini-compat-vs-native.md), §3.7):

- Compatible chat errors arrive as a JSON array wrapping the vendor's error
  object, so the `openai` SDK's `e.code` and `e.type` are `None`. Whether a
  compatible 429 keeps the `details` list, and so the quota id and
  `retryDelay`, is unknown.
- The SDK picks its exception class and its retry decision from the HTTP
  status alone, so a 429 raises `RateLimitError` and is retried whatever the
  body holds.
- None of the compatible responses seen, then or in the three compatible calls made for
  this note, carried a `retry-after` header or any rate-limit header.

## 4. How a key's tier can be told

### 4.1 What the API does not say

Observed 2027-01-02, one call each:

| Call | Anything naming the tier or the remaining allowance |
| --- | --- |
| compatible `POST /openai/chat/completions`, `gemini-helium` | no |
| compatible `POST /openai/embeddings`, `gemini-embedding-001` | no |
| compatible `GET /openai/models` | no |
| native `GET /models/gemini-helium`, `GET /models/gemini-embedding-001` | no |
| native `POST /models/gemini-helium:generateContent` | `x-gemini-service-tier: standard` and `usageMetadata.serviceTier: "standard"` |
| native `GET /batches` | no (HTTP 200, empty list) |

The response headers on every call were the same generic set (`content-type`,
`vary`, `date`, `server`, `server-timing` and three security headers). There is
no counterpart of the `x-ratelimit-*` headers other vendors send.

`serviceTier: "standard"` is the **service** tier of that one request
(standard, as opposed to the priority and flex options priced separately). It
is not the project's **usage** tier and does not distinguish free from paid.

### 4.2 What does tell

1. **The console.** The Projects page shows "your project's tier and billing
   plan under the *Billing Tier* column", and the API key page marks projects
   "Paid" under "Plan" ([billing](https://aistudio.google.com/docs/billing)).
   The per-model rate limits are on the rate-limit page of the same console.
   All three need the project owner's sign-in.
2. **One call to a model the free tier does not offer.** The pricing page
   lists `gemini-3.1-pro-preview` (and `gemini-4-carbon`, `gemini-4-neon`) as
   "Not available" on the free tier. Observed: the key used for the whole-book
   ingest got HTTP 200 from `gemini-3.1-pro-preview` (37 tokens). **That key's
   project is therefore on a paid tier.** Which of Tier 1 to 3 is not
   determined. What a free-tier key gets back from the same call was not
   observed.
3. **A 429 body**, if it keeps the quota id: the reported ids end in
   `-FreeTier` on free projects (§3.2). Unverified on the compatible route.

## 5. The measured load against a free-tier key

### 5.1 The load

From the closing comment of
[#48](https://github.com/dworznik/booksmart/issues/48#issuecomment-8283469505):
one public-domain book of about 159,000 words and 20 chapters, 81 vendor
requests in all across the ingest, a repeated extraction, passages and
searches. The key is now known to be paid (§4.2). Rates below are the recorded
calls and tokens divided by the Stage's recorded seconds.

| Stage | Provider | Requests | Input tokens | Seconds | Requests a minute | Input tokens a minute |
| --- | --- | --- | --- | --- | --- | --- |
| profile | completion | 1 | 394 | 1.7 | n/a | n/a |
| extraction | completion | 20 | 213,800 | 80.3 | 15 | 160,000 |
| summaries | completion | 20 | 210,660 | 32.0 | 37 | 395,000 |
| embeddings | embedding | 2 | not reported | 1.3 | n/a | unknown |
| embeddings, with passages | embedding | 10 | not reported | 9 | 10 in one window | unknown |

- Stages call their Provider one request at a time (`stages.py`), so these
  rates are set by how fast the vendor answers. A slower answer, such as
  extraction with thinking on (395.8 s for the same 20 calls, about 3 a
  minute), lowers them.
- The largest single prompt was 20,363 input tokens; the average completion
  prompt was about 10,600.
- One full ingest is 41 completion requests and 2 embedding requests a day
  (12 with passages) when nothing is retried.
- Completions and embeddings are different models, so by the vendor's
  per-model tables they draw on separate allowances.

### 5.2 Which Stage is refused first

Stages run in the order profile, extraction, summaries, embeddings. Given the
free-tier rate limits for `gemini-helium`, whatever the console shows them to
be:

| If the free-tier rate limit is | First Stage refused |
| --- | --- |
| under 20,363 input tokens a minute | extraction, on its largest chapter, every time |
| under about 15 RPM or 160,000 TPM | extraction |
| between that and about 37 RPM or 395,000 TPM | summaries |
| under 21 requests a day | extraction |
| 21 to 40 requests a day | summaries |
| above all of those | none in one ingest; a second book the same day meets the daily limit first |

Summaries is the most exposed Stage a minute, because its answers are short and
come back fastest. Extraction is the most exposed a day only because it runs
first. The embeddings Stage sends 2 requests for this book, so it is refused
only if the embedding model's own free-tier rate limits are very low, or its
token allowance is below one batch of 100 inputs; embedding token counts are
not reported on this route, so that load is unmeasured.

The ingest ran for about two minutes end to end, so the minute a rate limit
counts can hold the tail of extraction and the head of summaries together.

### 5.3 Whether the retry budget carries a Run through a per-minute refusal

What the code does, read from `llm.py` at `edafc04` and `openai` 2.44.0
(`_base_client.py`, `_constants.py`):

- Both Gemini clients, completion and embedding, are built with
  `max_retries=CLIENT_MAX_RETRIES`, which is 4: five attempts a request.
- The SDK retries 408, 409, 429 and 5xx. It waits for a `retry-after` or
  `retry-after-ms` header when one is present and no more than 60 s. Otherwise
  it waits 0.5 s doubling to a cap of 8 s, each multiplied by a random factor
  between 0.75 and 1.
- With no header, the four waits are 0.5, 1, 2 and 4 s before jitter:
  **5.6 to 7.5 seconds in total**, plus the time each refused attempt takes.
- The SDK does not read a delay from the response body. A `retryDelay` inside
  the JSON (§3.2), if the compatible route sends one, is ignored.
- Nothing above the SDK waits. A Stage re-sends only on an unparseable answer.
  When the fifth attempt is refused the Stage fails, and the Run with it.

What follows, assuming the vendor counts a sliding 60-second window and sends
no `retry-after` header (neither is documented):

- A Stage that sends faster than the rate limit allows is refused once the
  window is full, and must then wait until the oldest request leaves it. For a
  Stage sending one request every *s* seconds against a limit of *R* requests a
  minute, that wait is about 60 − *R* × *s* seconds.
- Summaries sent one request every 1.6 s. The wait fits inside 7.5 s only when
  *R* is about 33 or more. **Below roughly 33 RPM the summaries Stage fails
  partway; at or above the measured 37 it is never refused.** The band in which
  the retry budget is what saves the Run is narrow.
- Extraction sent one request every 4 s. It is refused on requests only below
  15 RPM, and then the wait fits only when *R* is about 13 or more.
- The same holds for tokens: the budget helps only when the Stage's pace is
  within about a tenth of the rate limit.
- If refused attempts themselves count against the window, each retry pushes
  the recovery further away and the bands above are optimistic. Not known.

So the retry budget of 4 is sized for a brief overshoot or a transient 503. It
does not turn a Stage that runs at twice the allowed pace into one that
completes. Whether a free-tier key is in that position depends on the
unpublished numbers in §2.2.

### 5.4 A daily limit

- A daily refusal clears at midnight Pacific time. No retry inside a Run
  reaches that, so the Stage fails after five attempts.
- The five attempts are five requests. Whether refused requests count toward
  the day is not documented.
- A failed Stage does not undo earlier Stages, and a Stage replaces its own
  output wholesale when re-run (`CONTEXT.md`, ADR 0002). A re-run of extraction
  after a failure at chapter 15 therefore sends all 20 chapters again. On a
  small daily allowance a failed Run makes the next one more likely to fail.

## 6. What cannot be known without a free-tier key

1. **The actual free-tier and Tier 1 rate limits for `gemini-helium` and
   `gemini-embedding-001`.** Reading them needs a signed-in look at the AI
   Studio rate-limit page for a free-tier project. No running of a book is
   needed for this one, only the console.
2. **The shape of a 429 on the compatible endpoint**: whether the body is
   array-wrapped like other chat errors, whether it keeps `QuotaFailure` and
   `RetryInfo`, and whether any `retry-after` header is sent.
3. **Whether the vendor's window is sliding or fixed, and whether refused
   requests count against it.** This decides how far the 5.6 to 7.5 seconds
   reach.
4. **Whether per-minute and per-day refusals can be told apart** from what the
   SDK surfaces, given that `e.code` is `None` on this route.
5. **How an embedding request of 100 inputs is counted** against RPM, and what
   the embedding model's token allowance makes of a batch. The route reports no
   embedding token counts, so this cannot be computed from a paid Run either.
6. **Whether free-tier latency matches paid.** The request rates in §5.1 are
   set by response time; a slower free tier would lower the load, and a
   queued-then-refused pattern would not show up in any document.
7. **Whether a free-tier project needs verification** before either default
   model answers at all, and what the refusal is if it does.
8. **What the paid key's own rate limits are.** The ingest shows its project
   allows at least 37 requests and 395,000 input tokens a minute on
   `gemini-helium`; the ceiling, and which paid tier it is, were not read.

## 7. Sources

Vendor pages, read 2027-01-02:

- <https://aistudio.google.com/docs/rate-limits>
- <https://aistudio.google.com/docs/pricing>
- <https://aistudio.google.com/docs/billing>
- <https://aistudio.google.com/docs/troubleshooting>
- <https://aistudio.google.com/docs/api-errors>
- <https://aistudio.google.com/docs/openai>

Community report (not vendor documentation):

- <https://discuss.ai.google.dev/t/429-errors-despite-waiting-after-retrydelay/96899>

Code and records:

- `packages/core/src/booksmart_core/llm.py` and `stages.py` at `edafc04`
- `openai` 2.44.0: `_base_client.py` (`_should_retry`,
  `_calculate_retry_timeout`), `_constants.py`
- [#48, closing comment](https://github.com/dworznik/booksmart/issues/48#issuecomment-8283469505)
- [`docs/research/gemini-compat-vs-native.md`](https://github.com/dworznik/booksmart/blob/research/gemini-compat-vs-native/docs/research/gemini-compat-vs-native.md)
  on the branch `research/gemini-compat-vs-native`

Live calls, 2027-01-02: eight requests in all (the seven in §4.1 and the one in
§4.2), none repeated, none refused.
