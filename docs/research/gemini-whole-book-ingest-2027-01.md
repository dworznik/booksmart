# One whole book on the Gemini Providers (2027-01-01)

Evidence for [Ingest one uncopyrighted book end to end on Gemini](https://github.com/dworznik/booksmart/issues/48),
part of [Map: Gemini as a Provider a whole book can rely on](https://github.com/dworznik/booksmart/issues/39).
Nothing here changes code. The raw record of every vendor call is
[`gemini-whole-book-ingest/calls.jsonl`](./gemini-whole-book-ingest/calls.jsonl).

## What was run

- **Book:** *On the Origin of Species*, first edition (1859), Project Gutenberg
  ebook 1228, EPUB. Public domain. 951,298 characters of markdown, about
  159,000 words, 20 detected chapters (14 numbered chapters plus the
  introduction, front matter, index and the Gutenberg licence), 1 section.
- **Code:** `main` at `1bec288`, through the CLI (`add`, `ingest`, `search`),
  with a throwaway home, SQLite and embedded Qdrant.
- **Providers:** `llm_provider=gemini`, `llm_model=gemini-helium`,
  `embedding_provider=gemini` (default `gemini-embedding-001`). Both on the
  OpenAI-compatible endpoint.
- **Standing in for decisions not built yet.** `gemini-helium` has no Limits
  row on `main`, so it took the unknown-model path: output capped at 32,000,
  effort passed through unchecked, two warnings logged. `llm_reasoning_effort`
  was set to `none` by hand, which is what an unset effort will resolve to on
  this model once the effort decision is built.
- **Recording:** [`record_calls.py`](./gemini-whole-book-ingest/record_calls.py)
  wraps the OpenAI SDK's two `create` methods and writes one line per call
  (latency, raw `usage`, finish reason, sizes), then runs the unmodified CLI.
  `httpx` request logging was on, which is where retries and 429s would show.

Three Runs, all `succeeded`:

| Run | Scope | Effort | Passages | Wall time |
|---|---|---|---|---|
| A | `full` | `none` | off | 2 min 0 s |
| B | `embeddings` | n/a | on | 12 s |
| C | `extraction` | unset (vendor default) | off | 6 min 43 s |

## Run A: the full ingest, effort `none`

| Stage | Calls | Input tokens | Output tokens | Thinking tokens | Items | Seconds |
|---|---|---|---|---|---|---|
| parse | 0 | | | | 951,298 characters | 0.1 |
| structure | 0 | | | | 20 chapters, 1 section | 0.0 |
| profile | 1 | 394 | 185 | 0 | 1 profile | 1.7 |
| extraction | 20 | 213,800 | 19,204 | 0 | 121 knowledge objects | 80.3 |
| summaries | 20 | 210,660 | 2,542 | 0 | 20 chapters | 32.0 |
| embeddings | 2 | not reported | | | 142 vectors | 1.3 |
| **Run** | **43** | **424,854** | **21,931** | **0** | | **115.4** |

- **Spend:** at $1.50 / $7.50 per 1M tokens, $0.64 in and $0.16 out, **$0.80**
  for the completions. Embedding spend is not recorded (below).
- **Errors, retries, rate limiting: none.** All 43 requests answered 200 on the
  first attempt. No call was retried by the SDK and no Stage used its one
  parse retry. No element was dropped and no `section_index` was out of range.
- **Thinking really was off.** `total_tokens` equalled prompt plus completion
  on all 41 completions, so the recorded output is the billed output here and
  the thinking-token spend bug does not bite at `none`.
- **Every completion finished `stop`.** The largest answer was 2,400 tokens
  against the 32,000 cap. The largest prompt was 20,363 tokens.
- **Latency:** extraction 0.8 to 8.6 s a call, summaries 0.8 to 2.7 s.
- **Peak rate the key carried without a 429:** 20 calls and 210,660 input
  tokens in 32 s during summaries, roughly 37 requests and 395,000 tokens a
  minute. Which tier the key is on was not determined.
- **Non-chapters cost input only.** The title page, contents, index and licence
  each returned `[]` from extraction, 2 output tokens apiece.

## Run B: the book's own text as passages

`embed_passages=true`, `--scope embeddings`.

- 843 passages, 985 vectors, 10 embedding requests in 9.3 s, all 200.
- **Batches:** nine of 100 inputs and one of 85, so the 100-input Limit was
  the binding one and was respected.
- **Longest input sent: 1,749 characters** (a passage). The longest summary or
  knowledge object was 940 characters. Both are far below what either Gemini
  embedding model reads, so nothing in this book was truncated.
- **No token count came back** on any of the 12 embedding requests across Runs
  A and B (`usage` absent). The Run records `embedding_tokens = 0` and the log
  says `tokens in=?`.

## Search

All against the ingested book, each a single embedding request for the query.

| Query | Mode | Top hit |
|---|---|---|
| "how do new species arise from varieties" | hybrid | knowledge object "Varieties as Incipient Species" |
| "slave-making ants" | hybrid | chapter summary of "Chapter VII. Instinct" |
| "why are there gaps in the fossil record" | dense only | knowledge object "Imperfection of the Geological Record" (0.797) |
| "slave-making ants" | hybrid, `--type passage` | the passage opening "*Slave-making instinct*" in Chapter VII |

## Run C: extraction again with no effort set

What a deployment gets today on this model, and what the effort decision
replaces. Same book, same prompt, `--scope extraction`.

| | Run A (`none`) | Run C (unset) |
|---|---|---|
| Seconds | 80.3 | 395.8 |
| Input tokens | 213,800 | 213,800 |
| Output tokens the Run recorded | 19,204 | 54,984 |
| Thinking tokens (total minus prompt minus completion) | 0 | 48,472 |
| Billed output | 19,204 | 103,456 |
| Cost of the Stage | $0.46 | $1.10 |
| Cost the Run's numbers imply | $0.46 | $0.73 |
| Knowledge objects | 121 | 286 |
| Distinct titles | 115 | 279 |
| Mean content length | 359 characters | 515 characters |
| Lowest confidence | 0.85 | 0.68 |
| Slowest call | 8.6 s | 34.8 s |

- **The model extracts 2.4 times as many objects when it thinks**, and they are
  longer and more varied in type (11 Tradeoffs and 21 Anti-patterns against 0
  and 2). Whether the extra objects are better was not judged.
- **47% of the billed output was thinking the Run did not record.** Every call
  thought, 57 to 4,498 tokens, including the four that returned `[]`.
- **No call came near the cap.** The largest was 4,811 answer tokens plus
  4,315 thinking, 9,126 of 32,000. No empty completion, all `stop`.
- Still no error, retry or 429 across the 20 calls.

Knowledge objects by type:

| Type | Run A | Run C |
|---|---|---|
| Principle | 90 | 185 |
| Definition | 23 | 34 |
| Anti-pattern | 2 | 21 |
| Decision Rule | 3 | 15 |
| Tradeoff | 0 | 11 |
| Practice | 1 | 10 |
| Smell | 1 | 6 |
| Checklist | 1 | 2 |
| Glossary | 0 | 2 |

## Not Gemini, but seen

Building the sparse embedder downloads the BM25 model from Hugging Face. One
of those unauthenticated requests answered 429 and was retried by the
downloader. It did not fail the Run.

## Limits of this evidence

One book, one key, one day, each configuration run once. The book is prose
with no code and almost no sections, so section summaries and fenced code were
not exercised. The key's tier and quota were not read, so this says nothing
about the free tier.
