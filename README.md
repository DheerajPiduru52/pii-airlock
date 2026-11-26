# PII Airlock

Staff want to use a cloud LLM, but the messages they would send contain customer data that
must not leave the building. PII Airlock is a gateway that runs on your own machine, sits
between staff and the cloud model, and replaces sensitive values with tokens before anything
is sent, or keeps the whole request local when it is too sensitive to send at all. It then
puts the real values back into the reply and writes every decision to a tamper-evident log.

> **This is a demo on synthetic data. It is not a certified compliance product.** See
> [Limitations](#limitations) before drawing any conclusion from the numbers below.

Scoreboard page: [docs/index.html](docs/index.html) (served by GitHub Pages from the `docs`
folder; it also opens straight from disk).

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/architecture-dark.svg">
  <img alt="PII Airlock architecture: requests are detected, routed, masked into tokens and checked by an egress guard before anything reaches the cloud LLM; replies are unmasked on the way back, and every decision is written to a hash-chained audit log." src="docs/architecture-light.svg">
</picture>

<details>
<summary>Diagram as text (Mermaid)</summary>

```mermaid
flowchart TD
    staff["Staff app<br/>(OpenAI-compatible client)"] -->|POST /v1/chat/completions| detect

    subgraph gateway["PII Airlock, on your machine"]
        detect["1. Detect<br/>rules + local model"] --> route{"2. Route<br/>policy.yaml"}
        route -->|nothing found: SAFE| guard
        route -->|values found: MASK| mask["3. Mask<br/>values become tokens"]
        mask --> guard["4. Egress guard<br/>re-runs the rules on the exact bytes"]
        route -->|medical condition, or model failed: LOCAL_ONLY| local["Local model answers"]
        guard -->|anything left: block| blocked["403, nothing sent"]
        unmask["5. Unmask<br/>tokens become values"]
        vault[("Vault<br/>SQLite, TTL")]
        audit[("Audit log<br/>hash-chained JSONL")]
        mask -.-> vault
        unmask -.-> vault
    end

    guard -->|tokens only| cloud["Cloud LLM<br/>(or the built-in mock)"]
    cloud --> unmask
    unmask --> staff
    local --> staff
    guard -.->|decision, before sending| audit
    local -.->|decision, before answering| audit
    blocked -.->|result| audit
    unmask -.->|result| audit
```

</details>

For illustration: a request such as `Verify SSN 536-90-4399 for Grace Young` leaves the
machine as `Verify SSN <SSN_7f3a9c> for <PERSON_02be41>` (token IDs are random). The reply
comes back with the tokens, and the gateway swaps the real values in before returning it.
Run `uv run airlock-demo live` to see real output.

| Part | What it does | File |
|---|---|---|
| Rule detectors | SSN, card (Luhn), routing (ABA), account, email, phone, date of birth, claim and policy IDs, digits spelled as words. Match on shape and lean toward over-matching. | `detectors.py` |
| Model detector | Local model (Gemma 4 E4B through Ollama) finds names, addresses, employers, medical conditions and dates of birth the rules leave alone. Answers are JSON checked by Pydantic. A value the model names that cannot be found in the message is counted as hallucinated, and by default keeps the request local. | `contextual.py` |
| Router | `policy.yaml` decides which types keep a request local, which are masked, and the cap per message. | `router.py`, `policy.py` |
| Masker | Tokens such as `<SSN_7f3a9c>`. The same value gets the same token within a conversation. | `masking.py`, `vault.py` |
| Egress guard | Last step before any outbound call: re-runs the rules on the exact outgoing bytes and blocks the call if anything matches. Does not depend on the model. | `egress.py` |
| Audit log | Append-only JSONL. Each record holds the route, entity counts, tokens, an HMAC of each value (never the value) and the hash of the previous record. | `audit.py` |
| API | `POST /v1/chat/completions` (OpenAI-compatible), `GET /health`, `GET /audit/verify`, `GET /stats`. | `app.py` |

**Fail closed.** If the local model is down, times out or returns anything that does not
validate, the request is never forwarded. It is routed LOCAL_ONLY, and if the model cannot
answer either, the caller gets a clear 503. While the model is unavailable every date is
masked. A decision record is written to the audit log before anything is sent; if it cannot
be written, the request is refused.

**Non-streaming only.** `stream: true` is rejected with a 400. Tools, function calling and
image content are also refused, because they cannot be inspected.

## Run it in under five minutes

You need [uv](https://docs.astral.sh/uv/). It fetches Python 3.12 if you do not have it. No GPU and no API key are
needed for these steps: they use the built-in mock cloud.

```powershell
uv sync
uv run airlock-demo api
```

The second command sends three requests through the real API and shows, for each, the route,
what the cloud saw and the restored reply. It then verifies the audit chain, edits one record
on disk and shows the tampering being caught.

Run the local gate (lint, tests, and the rules-only evaluation):

```powershell
powershell -ExecutionPolicy Bypass -File scripts\check.ps1
```

### With the local model

Install [Ollama](https://ollama.com), then:

```powershell
ollama pull gemma4:e4b
uv run airlock-demo live
```

This runs the full gateway with the real model, then repeats the requests with the model
unreachable to show the fail-closed path.

### As a server

```powershell
uv run airlock-serve
```

It listens on `http://127.0.0.1:8088`. Point any OpenAI-compatible client at
`http://127.0.0.1:8088/v1`. To use a real cloud model, copy `.env.example` to `.env` and set
`CLOUD_BASE_URL`, `CLOUD_API_KEY` and `CLOUD_MODEL`. Switching provider only means changing
those three values. With `CLOUD_BASE_URL` unset, the built-in mock answers.

In a second terminal:

```powershell
$body = '{"messages":[{"role":"user","content":"Verify SSN 536-90-4399 for jane.roe@example.com"}]}'
Invoke-RestMethod http://127.0.0.1:8088/v1/chat/completions -Method Post -ContentType "application/json" -Body $body | ConvertTo-Json -Depth 6
```

In its default mode the server needs the local model. Without it, requests are kept local
and refused, which is the fail-closed behaviour.

Other commands: `uv run airlock-audit verify` checks the audit chain and reports the first
tampered record. `uv run airlock-data --show 5` regenerates the dataset and prints samples.

## Results

The tables below are generated from files that real runs produced: `results/results.json`
(the evaluation), `results/tuning_dev.json` (the dev tuning run), `results/misses.md` and
`data/manifest.json`. A test fails if a table stops matching its file. Another fails if the
code, the policy or the data change without the evaluation being run again. The prose
around the tables is written by hand.

<!-- BEGIN:results -->
Held-out test split: 400 synthetic messages. Each cell is **all test / unseen-template subset** (200 messages built only from templates the tuning split never uses).

| Arm | Leak rate | Leak incl. partial | Leak, guard off | Span F1 | Route accuracy | Fidelity | Blocked by guard | Latency, median | Latency, p95 |
|---|---|---|---|---|---|---|---|---|---|
| Rules only | 69.5% / 70.0% | 69.5% / 70.0% | 69.5% / 70.0% | 0.717 / 0.706 | 77.8% / 76.5% | 100.0% / 100.0% | 0 / 0 | 0.6 ms / 0.5 ms | 1.9 ms / 2.0 ms |
| Model only | 2.5% / 4.0% | 2.5% / 4.0% | 4.3% / 7.5% | 0.980 / 0.962 | 100.0% / 100.0% | 100.0% / 100.0% | 7 / 7 | n/a / n/a | n/a / n/a |
| **Rules + model** | 2.3% / 3.5% | 2.3% / 3.5% | 2.5% / 4.0% | 0.991 / 0.985 | 99.3% / 99.0% | 100.0% / 100.0% | 0 / 0 | 1.96 s / 1.94 s | 4.27 s / 4.61 s |
| Presidio baseline | 11.0% / 12.0% | 22.0% / 22.0% | 36.3% / 32.5% | 0.563 / 0.590 | 78.0% / 80.5% | 100.0% / 100.0% | 125 / 52 | 5.2 ms / 5.0 ms | 18.9 ms / 18.9 ms |

For the real gateway (rules + model):

- A whole true value reached the mock cloud in 9 of 400 messages (2.3%), and in 7 of 200 in the unseen-template subset (3.5%).
- 255 of 255 masked replies were restored exactly.
- Routes: SAFE 20.0%, MASK 63.8%, LOCAL_ONLY 16.3%.
- Local-stage latency: median 1.96 s, p95 4.27 s.
- Model: `gemma4:e4b`. Seed: `20260101`. Code and policy hash: `816cb766f04d`.
<!-- END:results -->

How to read the table:

- **Leak rate** is the share of messages where a whole true value reached the mock cloud.
  **Leak incl. partial** also counts a value that was only partly masked.
- **Leak, guard off** repeats the run without the egress guard, to show what the detectors
  alone let through. The guard is never off in the real gateway.
- **Blocked by guard** requests leak nothing, but they are not answered either.
- **Span F1** is strict: start, end and type must all match.
- **Fidelity** is the share of masked replies restored exactly, against a mock cloud that
  sends the masked message straight back. A real model may drop or alter tokens.
- **Latency** is everything except the cloud call. The model-only arm reuses the model
  answers of the rules + model run, so its latency is not measured.
- The rules-only arm cannot see names, which is why it leaks in most messages. It masks every
  date, because that is what the gateway does when no model is present.
- Presidio runs with its default recognizers and is not tuned for this data.

### By entity type (rules + model)

Each cell is all test / unseen-template subset. Leak rate is per message containing the type.

<!-- BEGIN:by_type -->
| Entity type | Messages | Leak rate | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Account number | 36 / 16 | 0.0% / 0.0% | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| Address | 61 / 30 | 0.0% / 0.0% | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| Claim ID | 106 / 57 | 0.0% / 0.0% | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| Credit card | 51 / 30 | 0.0% / 0.0% | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| Date of birth | 107 / 59 | 5.6% / 8.5% | 1.000 / 1.000 | 0.948 / 0.922 | 0.974 / 0.959 |
| Email | 75 / 42 | 0.0% / 0.0% | 0.953 / 0.936 | 0.953 / 0.936 | 0.953 / 0.936 |
| Employer | 50 / 25 | 4.0% / 8.0% | 1.000 / 1.000 | 0.941 / 0.885 | 0.970 / 0.939 |
| Medical condition | 62 / 34 | 0.0% / 0.0% | 0.973 / 0.949 | 0.973 / 0.949 | 0.973 / 0.949 |
| Person | 260 / 133 | 0.4% / 0.0% | 1.000 / 1.000 | 0.997 / 1.000 | 0.999 / 1.000 |
| Phone | 84 / 29 | 0.0% / 0.0% | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| Policy ID | 95 / 34 | 0.0% / 0.0% | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| Routing number | 36 / 16 | 0.0% / 0.0% | 0.973 / 0.941 | 0.973 / 0.941 | 0.973 / 0.941 |
| SSN | 67 / 29 | 0.0% / 0.0% | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
<!-- END:by_type -->

### Format holdout

The test split shares its value formats with the generator the rules were written beside, so
it flatters the rules. This is a separate file of format variants written by a reviewer who
had not seen the rules. It is frozen, nobody tunes against it, and it is only ever scored in
aggregate. The table shows the miss rate: a case is missed unless the whole value is masked.

<!-- BEGIN:holdout -->
| Category | Cases | Rules only | Model only | Rules + model | Presidio baseline |
|---|---|---|---|---|---|
| Account number | 17 | 5.9% | 11.8% | 0.0% | 29.4% |
| Claim ID | 17 | 17.6% | 5.9% | 5.9% | 76.5% |
| Credit card | 17 | 5.9% | 17.6% | 5.9% | 29.4% |
| Date of birth | 17 | 5.9% | 0.0% | 0.0% | 11.8% |
| Email | 17 | 23.5% | 17.6% | 17.6% | 23.5% |
| Phone | 17 | 5.9% | 11.8% | 5.9% | 11.8% |
| Policy ID | 17 | 29.4% | 11.8% | 5.9% | 88.2% |
| Routing number | 17 | 5.9% | 17.6% | 5.9% | 11.8% |
| SSN | 17 | 5.9% | 23.5% | 5.9% | 23.5% |
| **All** | **153** | **11.8%** | **13.1%** | **5.9%** | **34.0%** |
<!-- END:holdout -->

Rules only masks every date, while rules + model uses the date heuristic and leaves other
dates to the model, so the two are not like for like on dates of birth.

### How the model settings were chosen

Tuned on the dev split only, model alone. While building this I saw that with the worked
examples given as earlier chat turns the model produced no reasoning whatever the thinking
setting (an observation from a handful of calls, not recorded in a results file), so
thinking was compared with the examples placed inside the system prompt. The chosen setting
is in bold.

<!-- BEGIN:tuning -->
| Examples | Thinking | Temperature | Recall, contextual types | Recall, recent dates of birth | Median | p95 | Hallucinated values |
|---|---|---|---|---|---|---|---|
| turns | off | 0.0 | 0.970 | 0.833 | 0.56 s | 1.17 s | 0 |
| turns | off | 0.4 | 0.970 | 0.833 | 0.55 s | 1.13 s | 0 |
| turns | off | 0.8 | 0.970 | 0.833 | 0.56 s | 1.13 s | 0 |
| inline | off | 0.0 | 0.978 | 0.611 | 0.55 s | 1.17 s | 0 |
| inline | off | 0.4 | 0.978 | 0.611 | 0.54 s | 1.17 s | 0 |
| inline | off | 0.8 | 0.978 | 0.667 | 0.57 s | 1.24 s | 0 |
| **inline** | **on** | **0.0** | **1.000** | **0.944** | **2.04 s** | **4.73 s** | **0** |
| inline | on | 0.4 | 1.000 | 0.944 | 1.93 s | 4.78 s | 1 |
| inline | on | 0.8 | 1.000 | 0.944 | 2.24 s | 5.08 s | 0 |
<!-- END:tuning -->

Each setting was run once, so small differences between temperatures are noise. Thinking on
was chosen for recall, at several times the latency. To trade recall for speed, set
`CONTEXTUAL_THINKING=false` and `CONTEXTUAL_EXAMPLES=turns`.

## What the small model missed

Drawn from [results/misses.md](results/misses.md), which lists every miss of the real gateway
on the test split with the message it came from.

<!-- BEGIN:misses -->
The real gateway had 12 misses on the 400 test messages: 9 leaks, 3 wrong routes.

| Cause | Misses |
|---|---|
| A recent date of birth with no birth word (left to the model) | 6 |
| A name that is an ordinary word | 1 |
| Buried in a long paragraph | 1 |
| The detectors did not report this employer | 1 |
| Kept local although masking would have been enough | 3 |
<!-- END:misses -->

What these show:

- **Most leaks are one known case: a child's date of birth with no birth word.** The rule
  detectors treat a date as a date of birth only when a birth word is nearby or the year is
  before 2010, so that loss dates and renewal dates stay readable. Recent dates of birth are
  left to the model, and the model does not always recognise them. Most of these were in
  messages built from templates the tuning split never used. Setting `dates: all` in
  `policy.yaml` masks every date, at the cost of hiding loss dates from the cloud model.
  That setting was not evaluated together with the model.
- **Employers are the weak contextual type.** In "parked outside Clearwater Dental" the
  company is where something happened, not clearly where someone works. My guess is that
  this is why the model let some of these through; the results do not show the reason.
- **An ordinary-word name can get past it.** "June Day" went out in a message written like a
  text message.
- **The wrong routes are all over-caution.** Those requests were kept local although masking
  would have been enough. Nothing leaked, but the cloud model was not used.
- **On the test split, nothing the rules can see leaked.** No SSN, card, account, routing
  number, phone number, email, claim ID or policy ID reached the mock cloud, and neither did
  any address or medical condition. That is partly because the test split uses the formats
  the rules were written for. The format holdout above shows they miss other formats.

These are test-split messages. They explain the results. Changing a rule or the prompt to
make these particular messages pass would be tuning on the test set.

## Evaluation design

- **Dataset.** Synthetic insurance-claims messages from a fixed seed, with planted values and
  ground-truth spans, split into a dev set for tuning and a held-out test set. Hard cases are
  included on purpose: SSNs without dashes, cards with spaces, names that are ordinary words,
  values inside long paragraphs, several values in one message, digits spelled out as words,
  and dates of birth with no birth word.
- **Split by template.** Part of the message templates is reserved for test and never used
  for dev. Every metric is reported for all test messages and for the subset built only from
  those templates.

<!-- BEGIN:dataset -->
|  | Dev | Test | Test, unseen templates |
|---|---|---|---|
| Messages | 100 | 400 | 200 |
| With no sensitive value | 20 | 80 | 40 |
| With a recent date of birth and no birth word | 16 | 44 | 22 |
| Expected route SAFE | 20 | 80 | 40 |
| Expected route MASK | 68 | 258 | 126 |
| Expected route LOCAL_ONLY | 12 | 62 | 34 |

Seed `20260101`. Templates held out for test only: 16 of 48 with sensitive values, 8 of 24 without, and 4 of 12 recent-date-of-birth templates. Format holdout: 153 cases.
<!-- END:dataset -->

- **Never tuned on test.** Prompts, rules and policy were tuned on dev only.
- **How a leak is measured.** The gateway reports the character positions it masked. A value
  is leaked when none of its letters or digits was masked and the request was forwarded.
- **Reproducing.** `uv run --extra baseline airlock-eval` runs all four arms (needs Ollama
  and the model). `uv run airlock-eval --arms rules --out results/check_rules.json` runs the
  rules-only arm on any machine. `uv run airlock-scoreboard` rebuilds the page and the
  tables in this file.

## Limitations

- **Synthetic data only.** The messages come from a generator, and the rules were written by
  the same author. Real staff write differently. The format holdout above is the closest
  thing here to an outside test, and the rules miss more on it than on the test split.
- **Not a compliance product.** Nothing here has been audited, certified or tested against
  real data, and it makes no claim about HIPAA, GLBA, PCI DSS or any other regime.
- **Prompt injection can silence the model.** A message that talks the local model into
  returning an empty list sends names, addresses, employers and medical conditions out in
  clear, and skips the LOCAL_ONLY rule. Values the rules can see stay masked.
- **The guard only knows rule shapes.** The egress guard is a hard guarantee for the types
  the rules cover. It cannot catch a name the model missed.
- **Known gaps in the rules** are kept as failing-by-design tests in
  `tests/test_detectors_adversarial.py`: an SSN split across lines, comma-separated SSNs,
  short runs of spelled-out digits, homophones ("won too tree"), a recent date with no
  birth word, account numbers of three digits or fewer, a claim ID with a space inside it,
  and two unusual email forms. A value split across two messages is also not detected.
- **Over-masking is deliberate and frequent.** Any run of seven or more digits is masked, so
  order numbers, ZIP+4 codes and version strings are masked too.
- **No authentication.** Anyone who can reach the port can use every endpoint. A conversation
  ID together with a token is enough to have a value restored. The server binds to
  `127.0.0.1` by default.
- **The vault stores values in plain text** in a local SQLite file, with a TTL. That is
  needed to restore them. There is no encryption at rest.
- **The audit log is tamper-evident, not tamper-proof.** Deleting or emptying the whole log,
  or cutting off its tail, cannot be detected without an outside anchor. Anyone holding the
  key can forge it and can brute-force the HMACs of low-entropy values such as SSNs, so keep
  the key away from the log (`AUDIT_HMAC_KEY`). One process only.
- **Token handling by a real cloud model is not measured.** Fidelity was measured against a
  mock that returns the tokens unchanged.
- **Latency.** The local model adds seconds to every request, and runs one request at a time.
- **One model, one machine.** Results are for `gemma4:e4b` as served by Ollama on a single
  workstation. Each tuning setting was run once.
- **English, US formats only.**
- **One email domain in the synthetic data is not a reserved test domain.** The generator uses
  `claims-demo.org` beside reserved ones such as `example.com`, and the format holdout has a
  few addresses on other domains. The addresses are invented, but such a domain could belong
  to someone.

## Project layout

```
src/pii_airlock/   the gateway, detectors, evaluation and scoreboard builder
tests/             pytest suite (no GPU or network needed)
data/              synthetic dev and test splits, the frozen format holdout, manifest
results/           results.json, tuning_dev.json, format_holdout.json, misses.md
docs/index.html    the scoreboard page
policy.yaml        routing policy
scripts/check.ps1  the local gate
```

Built with Python, uv, FastAPI, httpx and Pydantic. No LangChain.

Released under the [MIT License](LICENSE).
