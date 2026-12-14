"""Recover and verify the exact upstream bytes listed in data/sources.json."""
import argparse
import concurrent.futures
import csv
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def sources():
    return json.loads((DATA / "sources.json").read_text(encoding="utf-8"))


def fetch(entry, *, check_only=False):
    path = ROOT / entry["path"]
    expected = entry["sha256"]
    if path.exists() or check_only:
        if sha256(path) != expected:
            raise ValueError(f"Incorrect SHA-256 for {entry['path']}; move the file aside before recovery")
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False) as stream:
        temp = Path(stream.name)
        try:
            if entry.get("github_api"):
                subprocess.run(["gh", "api", entry["github_api"], "-H", "Accept: application/vnd.github.raw+json"],
                               check=True, stdout=stream)
            else:
                with requests.get(entry["url"], stream=True, timeout=(15, 120)) as response:
                    response.raise_for_status()
                    for chunk in response.iter_content(1 << 20):
                        stream.write(chunk)
            stream.close()
            if sha256(temp) != expected:
                raise ValueError(f"Incorrect SHA-256 from upstream for {entry['path']}")
            temp.replace(path)
        finally:
            stream.close()
            temp.unlink(missing_ok=True)
    return path


def lines(path):
    with path.open(encoding="utf-8") as stream:
        yield from (json.loads(line) for line in stream if line.strip())


def verify_shortlist():
    with (DATA / "leaderboard.csv").open(encoding="utf-8-sig", newline="") as stream:
        scores = {r["Provider"]: float(r["Tables"]) for r in csv.DictReader(stream)
                  if r["Tables"] not in ("", "-", "—", "N/A")}
    eligible = [dict(row, gtrm=scores[row["display_name"]]) for row in lines(DATA / "pipelines.jsonl")
                if row["display_name"] in scores and row["documents"].get("table", 0)]
    chosen = {}
    for row in sorted(eligible, key=lambda x: (-x["gtrm"], x["pipeline"])):
        chosen.setdefault(row["provider_name"], row)
    offline = list(chosen.values())[:20]
    azure = next(row for row in eligible if row["pipeline"] == "azure_di_layout")
    if azure not in offline:
        offline.append(azure)
    qa = offline[:10]
    if azure not in qa:
        qa = [*qa, azure]
    measured = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    if measured["offline"] != offline or measured["qa"] != [row["pipeline"] for row in qa]:
        raise ValueError("Frozen shortlist no longer matches the published leaderboard join")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", choices=("bundled", "case", "qa", "all", "ohr"), default="bundled")
    parser.add_argument("--check", action="store_true", help="Check existing files; do not download")
    args = parser.parse_args()
    groups = {
        "bundled": {"bundled"}, "case": {"bundled", "case"},
        "qa": {"bundled", "case", "qa"}, "all": {"bundled", "case", "qa", "offline"}, "ohr": {"ohr"},
    }
    entries = [x for x in sources()["files"] if x["scope"] in groups[args.scope]]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda entry: fetch(entry, check_only=args.check), entries))
    if args.scope != "ohr":
        verify_shortlist()
    print(f"Verified {len(entries)} pinned upstream files for scope {args.scope}.")


if __name__ == "__main__":
    main()
