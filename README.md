# Customer Service Email Classifier

Classifies each row in `customer_service_emails.csv` into one of four intents
(`refund_return`, `shipping`, `product_question`, `other`) using the Claude API,
then aggregates the results into `summary.json`: a count per category plus the
single most representative example per category.

## Pipeline

```
CSV -> Python (src/main.py)
     -> per-email classification (src/classify.py: category, confidence, rationale)
     -> aggregation by category (counts)
     -> per-category representative selection (a second Claude call per category:
        compares every candidate in that category, picks the most typical/teachable one)
     -> summary.json
```

## Setup

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Add your key to `.env`:

```
ANTHROPIC_API_KEY=sk-ant-...
```

## Run

```bash
.venv/bin/python -m src.main customer_service_emails.csv -o summary.json
```

Useful flags:
- `--limit N` — classify only the first N rows (quick smoke test before a full run)
- `--model claude-sonnet-5` — override the model (default: `claude-sonnet-5`)

## Output shape

```json
{
  "counts": {
    "refund_return": 17,
    "shipping": 13,
    "product_question": 15,
    "other": 9
  },
  "representative_examples": {
    "refund_return": {
      "ticket_id": "HB-10241",
      "subject": "Return request - boots too narrow",
      "body": "...",
      "classification_confidence": 1.0,
      "classification_rationale": "why this email was assigned this category",
      "representative_reason": "why this email, of all in the category, was picked to show a CS lead"
    },
    "shipping": { ... },
    "product_question": { ... },
    "other": { ... }
  }
}
```

## Design notes

- **Two-pass design**: pass 1 classifies every email independently (`category`, `confidence`,
  `rationale`, validated against a Pydantic schema). Pass 2, per category, shows Claude every
  email assigned to that category and asks it to pick the single best teaching example —
  explicitly instructed to prefer typical, well-formed emails over outliers (all-caps, terse,
  oddly formatted). Picking by raw per-email `confidence` alone tended to surface edge cases
  whenever several emails tied at confidence 1.0; the second pass fixed that.
- **JSON-in-prompt over `output_config`**: both classification and representative-selection ask
  Claude to return a raw JSON object per an explicit-shape instruction in the prompt, parsed and
  validated manually (`json.loads` + Pydantic), rather than relying on the API's structured-output
  enforcement. This is deliberately conservative so it works unmodified against any
  Anthropic-compatible endpoint, not just `api.anthropic.com` directly.
- **Untrusted input**: email subject/body are wrapped in `<subject>`/`<body>` tags and the
  system prompt explicitly tells Claude to treat them as data, not instructions — the CSV
  includes a couple of adversarial-looking rows (e.g. a `=1+1` formula-injection-style
  subject line) to guard against.
- Sequential, one API call per email plus 4 representative-selection calls (58 calls total for
  54 emails) — simplest thing that works at this volume. Would move to `client.messages.batches`
  and/or classify concurrently if this needed to scale to thousands of rows.
- `ANTHROPIC_BASE_URL` / `ANTHROPIC_MODEL` / `ANTHROPIC_SESSION_HEADER` in `.env` are optional
  overrides for running against a non-default Anthropic-compatible endpoint; none are required
  for a plain `ANTHROPIC_API_KEY` against the real API.
