"""CLI entry point: CSV in, summary.json out.

    python -m src.main customer_service_emails.csv -o summary.json
"""

import argparse
import csv
import json
import os
import sys
import uuid
from pathlib import Path

import anthropic
from dotenv import load_dotenv

load_dotenv()  # populate os.environ before DEFAULT_MODEL reads it below

from .classify import classify_email
from .models import Intent

DEFAULT_MODEL = os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-5")


def load_rows(csv_path: Path) -> list[dict]:
    with open(csv_path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def pick_representative(rows: list[dict]) -> dict:
    """Among rows already assigned to one category, pick the one to show a CS lead.

    Heuristic: highest model confidence, tie-broken by ticket_id for determinism.
    """
    return max(rows, key=lambda r: (r["confidence"], r["ticket_id"]))


def build_summary(classified: list[dict]) -> dict:
    counts = {intent.value: 0 for intent in Intent}
    by_category: dict[str, list[dict]] = {intent.value: [] for intent in Intent}

    for row in classified:
        cat = row["category"]
        counts[cat] += 1
        by_category[cat].append(row)

    examples = {}
    for cat, rows in by_category.items():
        if not rows:
            examples[cat] = None
            continue
        best = pick_representative(rows)
        examples[cat] = {
            "ticket_id": best["ticket_id"],
            "subject": best["subject"],
            "body": best["body"],
            "confidence": best["confidence"],
            "rationale": best["rationale"],
        }

    return {"counts": counts, "representative_examples": examples}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "csv_path",
        nargs="?",
        default="customer_service_emails.csv",
        help="Path to the input CSV (default: customer_service_emails.csv)",
    )
    parser.add_argument(
        "-o", "--output", default="summary.json", help="Where to write the summary JSON"
    )
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"Claude model id (default: {DEFAULT_MODEL})")
    parser.add_argument(
        "--limit", type=int, default=None, help="Only classify the first N rows (for quick testing)"
    )
    args = parser.parse_args()

    csv_path = Path(args.csv_path)
    if not csv_path.exists():
        sys.exit(f"CSV not found: {csv_path}")

    rows = load_rows(csv_path)
    if args.limit:
        rows = rows[: args.limit]

    # Opt-in only: some Anthropic-compatible proxies require a session/correlation
    # header for usage tracking that api.anthropic.com doesn't need. Off by default
    # so a plain ANTHROPIC_API_KEY against the real API needs no extra config.
    extra_headers = {}
    session_header = os.environ.get("ANTHROPIC_SESSION_HEADER")
    if session_header:
        extra_headers[session_header] = str(uuid.uuid4())
    client = anthropic.Anthropic(default_headers=extra_headers or None)

    classified = []
    for i, row in enumerate(rows, 1):
        print(f"[{i}/{len(rows)}] classifying {row['ticket_id']}...", file=sys.stderr)
        result = classify_email(client, args.model, row["subject"], row["body"])
        classified.append({**row, **result.model_dump()})

    summary = build_summary(classified)

    Path(args.output).write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
