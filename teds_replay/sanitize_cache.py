"""Project the measured logs to the fields required by the released analyses."""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

COMMON = {"id", "page", "condition", "deployment", "status", "response_model",
          "finish", "answers", "usage", "errors", "skipped"}
STUDY_FIELDS = {
    "reader": COMMON | {"reader", "page_index", "question_count", "context_chars"},
    "extension": COMMON | {"items", "repair_pair", "supersedes", "max_output", "context_chars"},
    "metrics": {"page", "system", "tables", "error"},
}
OMIT = {"start", "end", "rate_headers", "interval_s", "read_timeout_s", "max_attempts", "message"}
SENSITIVE = re.compile(
    r"(?i)(?:[\w.+-]+@[\w-]+(?:\.[\w-]+)+|https?://|[A-Z]:\\|/home/|/Users/|"
    r"\b(?:sk-(?:proj-)?[A-Z0-9_-]{20,}|gh[pousr]_[A-Z0-9]{20,}|github_pat_[A-Z0-9_]{20,})\b|"
    r"\bbearer\s+[A-Z0-9.=_-]{15,}|(?:api[_-]?key|authorization|sig|token)\s*[:=]\s*[^\s,]+)"
)


def projection(row, family):
    keep = STUDY_FIELDS[family]
    if set(row) - keep - OMIT:
        raise ValueError("Unexpected fields in input row; inspect locally before releasing")
    selected = {k: v for k, v in row.items() if k in keep}
    if SENSITIVE.search(json.dumps(selected, ensure_ascii=False)):
        raise ValueError("A retained field matches a sensitive-data pattern; inspect locally")
    answers = selected.get("answers")
    if answers is not None and (
        not isinstance(answers, dict) or any(not key.isdecimal() for key in answers)
        or any(x is not None and type(x) not in (int, float, str) for x in answers.values())
    ):
        raise ValueError("Unexpected shape in decoded answers")
    return selected


def sanitize(source, output, family):
    with source.open(encoding="utf-8") as stream:
        original = [json.loads(line) for line in stream]
    retained = [projection(row, family) for row in original]
    rendered = "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in retained)
    if [json.loads(line) for line in rendered.split("\n") if line] != retained:
        raise ValueError("Cache write would change evidence")
    output.write_text(rendered, encoding="utf-8", newline="\n")
    omitted = Counter(k for row in original for k in row if k not in STUDY_FIELDS[family])
    return {"rows": len(retained), "omitted_field_occurrences": dict(sorted(omitted.items()))}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("family", choices=STUDY_FIELDS)
    cli.add_argument("source", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    if args.source.resolve() == args.output.resolve():
        cli.error("Choose a new output file")
    print(json.dumps(sanitize(args.source, args.output, args.family), indent=2))
