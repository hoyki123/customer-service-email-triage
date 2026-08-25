# Customer Service Email Classifier

Classifies each row in `customer_service_emails.csv` into one of four intents
(`refund_return`, `shipping`, `product_question`, `other`) using the Claude API,
then aggregates the results into `summary.json`: a count per category plus the
single most representative example per category.

## Pipeline

```
CSV -> Python (src/main.py) -> Claude classification (src/classify.py, structured output)
     -> per-email {category, confidence, rationale} -> aggregation -> summary.json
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
    "refund_return": 0,
    "shipping": 0,
    "product_question": 0,
    "other": 0
  },
  "representative_examples": {
    "refund_return": {
      "ticket_id": "HB-10241",
      "subject": "...",
      "body": "...",
      "confidence": 0.95,
      "rationale": "..."
    },
    "shipping": { ... },
    "product_question": { ... },
    "other": { ... }
  }
}
```

## Design notes

- **Structured output**: the model is asked to return a single raw JSON object matching a
  fixed shape (`category` enum, `confidence` float, one-sentence `rationale`), parsed and
  validated against a Pydantic schema.
- **Representative example**: currently the highest-`confidence` email in each category
  (ties broken by ticket_id for determinism). `confidence` is the model's own estimate of
  how unambiguously the email fits the category, so this favors clear-cut cases over edge
  cases — which is what you'd want to show a CS lead as "the textbook example."
- **Untrusted input**: email subject/body are wrapped in `<subject>`/`<body>` tags and the
  system prompt explicitly tells Claude to treat them as data, not instructions — the CSV
  includes a couple of adversarial-looking rows (e.g. a `=1+1` formula-injection-style
  subject line) to guard against.
- Sequential, one API call per email (54 calls total) — simplest thing that works at this
  volume. Would move to `client.messages.batches` if this needed to scale to thousands of
  rows.
