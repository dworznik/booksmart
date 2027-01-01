# What thinking buys the extraction Stage on Gemini (2027-01-01)

Evidence for [Does the lowest effort extract enough to be what an unset effort means?](https://github.com/dworznik/booksmart/issues/52),
part of [Map: Gemini as a Provider a whole book can rely on](https://github.com/dworznik/booksmart/issues/39).
Nothing here changes code. The harness and the per-call record are in
[`gemini-effort-levels/`](./gemini-effort-levels/).

## Summary

- **Effort is a recall dial, at a nearly flat price per knowledge object.**
  `none` returned 141 objects for $0.58, the vendor's default 401 for $2.31:
  2.8 times the objects for 4 times the money and 6 times the waiting.
- **The extra objects are new material, not the same material cut finer.**
  The default run's Evidence covers 4.5 times as much of the text, overlaps
  93% of what `none` found, and almost never rests two objects on the same
  words.
- **They are no worse supported.** A second model, checking each object
  against its own quotes, found 26% fully supported at the default against
  17% at `none`. It is an unchecked judge, so only the direction counts.
- **`low` buys almost nothing**: 156 objects, inside the spread of two `none`
  runs (141 and 152).
- **Summaries barely care.** Thinking made them 50% longer for 22% more money;
  nothing here says which are better.

## What was run

- **Texts, both free of copyright:** *On the Origin of Species*, first edition
  (Project Gutenberg ebook 1228), its introduction and 14 chapters; and NIST
  Special Publication 800-204, a US government work on microservice security,
  cut by hand into four parts because structure detection found one chapter.
  19 units, about 223,000 input tokens per pass.
- **Model:** `gemini-helium` on the OpenAI-compatible endpoint, called the way
  `GeminiProvider.complete` calls it (32,000 output cap, effort in
  `extra_body`, nothing sent when unset).
- **Prompt:** extraction prompt **version 3** and `locate_quote`, from the
  unmerged branch `feat/store-evidence` at `b9e8d2c`. Version 3 asks for one to
  three verbatim quotes per object. The whole-book ingest used the prompt on
  `main`, so its counts are not comparable with these.
- **Passes:** extraction at `none` (twice), `low`, `medium` and unset; summaries
  at `none` and unset. Each pass once, apart from `none`. Two units were also
  run at `high`.
- **Judge:** `gemini-4-neon`, default effort, shown each object's `content` and
  the quotes that were located, arm hidden, ten objects a call. Verdict
  `supported` only when the quotes state or entail everything the content
  claims. Twelve verdicts were read by hand and all twelve were right.

## Extraction

| | `none` | `none` again | `low` | `medium` | unset |
|---|---|---|---|---|---|
| Knowledge objects | 141 | 152 | 156 | 249 | 401 |
| of them Unlocated | 2 | 4 | 5 | 5 | 6 |
| Quotes returned | 224 | 213 | 229 | 379 | 692 |
| Characters of text under Evidence | 45,534 | 46,678 | 53,267 | 96,230 | 205,965 |
| Objects sharing text with another in the run | 0% | 1% | 1% | 1% | 1% |
| Answer tokens | 32,311 | 35,478 | 35,693 | 61,328 | 112,183 |
| Thinking tokens | 0 | 0 | 12,508 | 53,853 | 150,792 |
| Cost | $0.58 | $0.60 | $0.70 | $1.20 | $2.31 |
| Cost per object | $0.0041 | $0.0039 | $0.0045 | $0.0048 | $0.0058 |
| Seconds, summed over calls | 147 | 148 | 202 | 386 | 883 |
| Slowest call | | | | | 88 s |
| Fully supported (judge) | 17% | 18% | 18% | 22% | 26% |
| Unsupported (judge) | 1 | 1 | 1 | 2 | 1 |

Costs at $1.50 / $7.50 per million tokens, thinking billed as output. Input was
about 223,000 tokens in every pass.

- **Every unit moved the same way.** The default returned more objects than
  `none` in all 19 units, from 1.4 to 4.8 times as many.
- **The software text behaves like the prose.** On the NIST parts: 35 objects
  at `none`, 37 at `low`, 60 at `medium`, 93 unset; fully supported 9%, 16%,
  33%, 39%.
- **What the default adds** is the second tier of a chapter. At `none` the
  model returns the five to nine ideas a chapter is known for and stops. In
  the chapter on the struggle for existence the default added, among others,
  that food sets the ceiling while predation sets the average, and three
  errors of reasoning the chapter warns against. None of the ten additions
  read there was filler.
- **Types widen.** Anti-pattern, Decision Rule and Tradeoff together: 6 at
  `none`, 72 unset.
- **Confidence spreads.** The lowest confidence was 0.85 at `none` and 0.5
  unset, on objects the model itself marks as secondary.
- **No call failed.** All 97 extraction calls finished `stop` and parsed first
  time; no element was dropped.
- **The budget is closer than it was.** The largest call spent 18,931 of the
  32,000 cap, 12,819 of it thinking. On `main`'s prompt the largest was 9,126.
- **Unset behaves as `high`** on the two units tried: 10 and 20 objects against
  9 and 18.
- **Most content says more than its quotes, at every effort.** Three objects
  in four were judged `partly`. That is a finding about the prompt, not about
  effort.

## Summaries

| | `none` | unset |
|---|---|---|
| Mean chapter summary | 734 characters | 1,100 characters |
| Thinking tokens | 0 | 10,781 |
| Cost | $0.35 | $0.43 |
| Seconds, summed over calls | 39 | 76 |

All 38 calls parsed. Nobody judged the summaries.

## Limits of this evidence

Two texts, one of them 19th-century prose and neither a contemporary software
book. One pass per effort, so a difference the size of `none` against `low` is
noise. The judge was never checked against hand labels beyond twelve verdicts.
Nothing measured whether a fuller extraction makes search better. The prompt
is an unmerged version. The key's tier was not determined.
