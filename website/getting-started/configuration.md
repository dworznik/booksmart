# Configuration

Every setting — which Providers to use, which models, API keys, where data
lives — is read and written with `booksmart config`, and persisted in one file:
`~/.booksmart/config.toml`.

## The `config` commands

| Command | Does |
| --- | --- |
| `booksmart config set <field> [value]` | Validate a value and write it to `config.toml`. |
| `booksmart config get <field>` | Print the value in effect, unredacted. |
| `booksmart config unset <field>` | Remove a value from `config.toml`. |
| `booksmart config list` | Every field, its value in effect, and where that value came from. |

### `set`

```console
$ booksmart config set llm_provider gemini
Set llm_provider = gemini
```

A value is validated before it is written, so a typo fails here rather than at
your next ingest:

```console
$ booksmart config set llm_provider nope
error: llm_provider must be one of anthropic, fake, gemini, openai; got 'nope'
```

**Leave the value off to keep it out of your shell history.** `set` then asks
for it at a prompt — hidden, for API keys — or reads it from standard input
when you pipe it in:

```console
$ booksmart config set anthropic_api_key
Value for anthropic_api_key:
Set anthropic_api_key = sk-a…0000
```

API keys are shown redacted whenever `set` or `list` prints them.

### `get`

`get` prints the value that is actually in effect, after every layer described
[below](#where-a-value-comes-from) has been considered. It is unredacted, so it
is the one to use in a script:

```console
$ booksmart config get llm_provider
gemini
```

A field with no value prints `<field> is not set` and exits non-zero.

### `unset`

`unset` removes a field from `config.toml`. The value does not necessarily
disappear: whatever the next layer down says takes over — an environment
variable, or the default.

```console
$ booksmart config unset llm_provider
Unset llm_provider
```

### `list`

`list` answers *why is this the value?* for every field at once. The `source`
column names the layer that won:

```console
$ booksmart config list
┏━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━┓
┃ field                ┃ value                                 ┃ source           ┃
┡━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━┩
│ database_url         │ sqlite:////home/you/.booksmart/books… │ default          │
│ storage_root         │ /home/you/.booksmart/storage          │ default          │
│ qdrant_url           │ http://localhost:6333                 │ default          │
│ qdrant_path          │ /home/you/.booksmart/qdrant           │ default          │
│ llm_provider         │ gemini                                │ config           │
│ llm_model            │ (unset)                               │                  │
│ llm_reasoning_effort │ (unset)                               │                  │
│ embedding_provider   │ gemini                                │ config           │
│ embedding_model      │ (unset)                               │                  │
│ sparse_provider      │ fastembed                             │ default          │
│ sparse_model         │ (unset)                               │                  │
│ embed_passages       │ False                                 │ default          │
│ anthropic_api_key    │ (unset)                               │                  │
│ openai_api_key       │ (unset)                               │                  │
│ gemini_api_key       │ AIza…xxxx                             │ conventional-env │
└──────────────────────┴───────────────────────────────────────┴──────────────────┘
```

## Where a value comes from

Each field resolves through the same four layers. The highest layer that has a
value wins:

1. **`BOOKSMART_<FIELD>` environment variables** (`source: env`) — for example
   `BOOKSMART_LLM_PROVIDER=fake`. These win over everything, so use them for
   a script or a one-off command.
2. **`config.toml`** (`source: config`) — what `booksmart config set` writes.
3. **The vendors' own variables** (`source: conventional-env`) —
   `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GEMINI_API_KEY`. API keys only. A
   key you already export for other tools just works, but a value you
   deliberately `config set` beats it.
4. **Defaults** (`source: default`).

```console
$ BOOKSMART_LLM_PROVIDER=fake booksmart config get llm_provider
fake
```

## The config file

`config.toml` is plain TOML, one `field = "value"` line per setting:

```toml
llm_provider = "gemini"
embedding_provider = "gemini"
```

It is created with mode `0600`, because it can hold API keys; the CLI warns if
it ever finds the file readable by other users. You can edit it by hand —
`config set` preserves your comments and formatting when it rewrites it. An
unknown field name in the file is an error, so a misspelt setting cannot be
silently ignored.

## Fields

| Field | Default | What it chooses |
| --- | --- | --- |
| `llm_provider` | `anthropic` | The Provider for language-model calls: `anthropic`, `openai`, `gemini`, or `fake`. |
| `llm_model` | the Provider's default | Which model that Provider uses. |
| `llm_reasoning_effort` | unset | How much the model reasons before answering (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`), for the `openai` and `gemini` Providers. Which values a model accepts is fixed by the model. See [Reasoning effort](#reasoning-effort). |
| `embedding_provider` | `openai` | The Provider for embeddings: `openai`, `gemini`, or `fake`. Anthropic has no embeddings API. |
| `embedding_model` | the Provider's default | Which embedding model that Provider uses. |
| `sparse_provider` | `fastembed` | Keyword (BM25) vectors, computed locally — no key needed. `fake` for tests. |
| `sparse_model` | the Provider's default | Which sparse model to use. |
| `embed_passages` | `false` | Whether an ingest also embeds the book's own text, cut into short passages, so search can return the words themselves. Off by default because it embeds roughly ten times as much text per book. Takes effect the next time a book's `embeddings` Stage runs; a [Rebuild](#changing-the-embedding-model) runs it for every book. Search passages with `--type passage`. |
| `anthropic_api_key` | unset | Needed when `llm_provider` is `anthropic`. |
| `openai_api_key` | unset | Needed when either Provider is `openai`. |
| `gemini_api_key` | unset | Needed when either Provider is `gemini`. |
| `database_url` | `~/.booksmart/booksmart.db` (SQLite) | Where books, Runs and knowledge are stored. |
| `storage_root` | `~/.booksmart/storage` | Where added book files are kept. |
| `qdrant_path` | `~/.booksmart/qdrant` | The embedded vector store's directory. |
| `qdrant_url` | `http://localhost:6333` | A Qdrant server. Ignored until you set it: while neither `qdrant_url` nor `qdrant_path` is set, the embedded store is used. Setting `qdrant_path` makes the embedded store win again. |

The `fake` Providers return deterministic canned output with no key, no network
and no cost. They are for trying the pipeline's mechanics and for tests — their
knowledge and search results are placeholders, not readings of your book.

## Reasoning effort

Left unset, `llm_reasoning_effort` means something different for each Provider:

| Provider | Unset means |
| --- | --- |
| `openai` | The vendor's default, for every Stage. |
| `gemini` | The lowest effort the model accepts for the `profile` and `summaries` Stages, and the vendor's default for `extraction`. For a model booksmart does not know, the vendor's default everywhere. |
| `anthropic` | Nothing. This Provider ignores the field, set or not. |

Once set, the effort applies to every Stage that calls the language model. A
value the model refuses is a configuration error. `config set` does not check
the effort against the model, so the error comes from the next ingest that uses
the language model, before any Stage runs:

```console
$ booksmart ingest <book-id>
Ingesting c146c43a-444d-49ae-949a-1eb865f0bc66 (scope: full)
error: reasoning_effort 'xhigh' is not valid for gemini-3.6-flash; valid: none, minimal, low, medium, high
```

For a model booksmart does not know, it logs a warning and sends the value
anyway, and the vendor may refuse it.

**A low effort costs you knowledge.** On the texts measured, extraction at
`none` found about a third of the knowledge objects that it found with the
effort unset, for about a quarter of the price and a sixth of the wait. That was
two texts on one model, `gemini-helium`, so expect other books and models to
differ.

### When a completion runs out of output budget

Thinking and the answer share one output budget. If a model reaches the end of
it before finishing its answer, the Stage fails with an error that names the
model and the budget, and booksmart does not send the same call again. Do one of
these, then ingest again:

- **Lower the effort**: set `llm_reasoning_effort` to a lower value the model
  accepts. This applies to every Stage, at the cost described above.
- **Choose a model with a larger output Limit**: set `llm_model`.

## Gemini embeddings

The `gemini` Provider embeds with `gemini-embedding-001` unless you choose
another model. `gemini-embedding-2` is also available:

```console
$ booksmart config set embedding_model gemini-embedding-2
```

If you have already ingested books, read
[Changing the embedding model](#changing-the-embedding-model) first.

Gemini reports no token counts for embeddings, so a Run's embedding spend on
Gemini is not recorded. `booksmart runs show` prints `0` embedding tokens for
such a Run, which does not mean that the embeddings were free.

## Changing the embedding model

!!! warning "Changing the embedding model takes a Rebuild"

    The vector collection is locked to the embedding model, and the keyword
    model, it was built with. Searching and embedding are both refused under a
    different one, rather than return rankings that look plausible and are
    silently wrong. Switching `embedding_provider`, `embedding_model`,
    `sparse_provider` or `sparse_model` after books are ingested takes a
    **Rebuild**.

There are two ways out of that refusal, and the message names both.

**Keep the collection** by setting the configuration back to what the collection
was built with. The message gives the exact value:

```console
$ booksmart config set embedding_model text-embedding-3-small
```

For the keyword model, the setting is `sparse_model`. If you also changed
`embedding_provider` or `sparse_provider`, set that back too. The keyword model's
parameters are locked as well, and no setting changes them: if the message shows
the same model with different parameters in brackets, a different version of
`fastembed` is installed, and reinstalling the earlier one keeps the collection.

**Move to the new configuration** with a Rebuild, which drops the vector
collection and embeds every book again with the configured models. Nothing is
parsed or extracted again, so it costs embedding calls and no language-model
calls:

```console
$ booksmart config set embedding_model gemini-embedding-2
$ booksmart rebuild
```

It shows what the collection is locked to, what is configured and how many books
it will embed, and asks before it drops anything. Until it finishes, a search
finds only the books embedded so far and does not say that others are missing.
See [Rebuilding the vector collection](../cli.md#rebuilding-the-vector-collection)
for what it reports and what to do about a book that failed.

## Moving the whole installation

`BOOKSMART_HOME` is the one setting that is not a field: it moves the directory
everything above lives in, `config.toml` included. Point it somewhere else to
keep a separate set of books — a throwaway one for experiments, say:

```console
$ BOOKSMART_HOME=/tmp/booksmart-scratch booksmart books list
No books registered yet. Add one with `booksmart add <file>`.
```

To use a Qdrant server instead of the embedded store, set `qdrant_url`:

```console
$ booksmart config set qdrant_url http://localhost:6333
```
