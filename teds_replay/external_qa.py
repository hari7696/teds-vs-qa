"""Small external validity check on released OHR-Bench table-evidence questions."""
import argparse
import hashlib
import json
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dotenv import dotenv_values

from .analyse import external_page_counts
from .download import ROOT, fetch, lines, sources
from .questions import RUN, SYSTEM, prompt
from .reader import MODEL_KEYS, Foundry


def prepare():
    paths = {Path(entry["path"]).name: fetch(entry) for entry in sources()["files"] if entry["scope"] == "ohr"}
    return paths["qas_v2.json"], paths["retrieval.zip"]


def grouped(ann, archive, n):
    with zipfile.ZipFile(archive) as zf:
        names = defaultdict(dict)
        for path in zf.namelist():
            pieces = path.split("/")
            for source in ("MinerU", "Qwen2.5-VL", "gt"):
                if source in pieces and pieces[-1].endswith(".json"):
                    relative = "/".join(pieces[pieces.index(source) + 1:])
                    names[source][relative.removesuffix(".json")] = path
        if not all(names[s] for s in ("MinerU", "Qwen2.5-VL", "gt")):
            raise ValueError(f"Missing OHR archives: {[(s, len(n)) for s, n in names.items()]}")
        rows = json.loads(ann.read_text(encoding="utf-8"))
        groups = defaultdict(list)
        for q in rows:
            if q.get("evidence_source") != "table":
                continue
            ref = q["answers"]
            page = q.get("evidence_page_no")
            if isinstance(ref, list):
                ref = ref[0] if len(ref) == 1 else None
            if isinstance(page, list):
                page = page[0] if len(page) == 1 else None
            if page is None or not isinstance(ref, str) or not ref.strip():
                continue
            doc = q["doc_name"]
            question = q.get("question") or q.get("questions")
            if not isinstance(question, str) or not all(doc in names[s] for s in ("MinerU", "Qwen2.5-VL", "gt")):
                continue
            groups[(doc, int(page))].append((question, ref))
        order = sorted(groups, key=lambda k: hashlib.sha256(f"ohr-qa-v1:{k}".encode()).digest())
        for doc, page in order[:n]:
            contexts = {}
            for s in ("MinerU", "Qwen2.5-VL", "gt"):
                entries = json.loads(zf.read(names[s][doc]))
                match = next((x for i, x in enumerate(entries) if x.get("page_idx", i) == page), {})
                contexts[s] = match.get("text") or ""
            qs = [{"id": str(i + 1), "question": q, "answer": a} for i, (q, a) in enumerate(groups[(doc, page)])]
            yield (doc, page), qs, contexts


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pages", type=int, default=48)
    ap.add_argument("--reader", choices=MODEL_KEYS)
    ap.add_argument("--env", type=Path, default=ROOT / ".env")
    ap.add_argument("--score-cache", type=Path, help="Project a permitted local OHR ledger without inference")
    ap.add_argument("--output", type=Path, help="File for text-free page counts (requires --score-cache)")
    args = ap.parse_args()
    if args.score_cache:
        if not args.output or args.reader:
            ap.error("--score-cache requires --output and cannot be combined with --reader")
        args.output.write_text(json.dumps(external_page_counts(args.score_cache), indent=2) + "\n",
                               encoding="utf-8", newline="\n")
        return
    if args.output:
        ap.error("--output requires --score-cache")
    ann, arc = prepare()
    rows = list(grouped(ann, arc, args.pages))
    if not rows:
        raise ValueError("No eligible OHR-Bench groups joined")
    print(f"{len(rows)} external pages, {sum(len(q) for _, q, _ in rows)} questions", flush=True)
    RUN.mkdir(exist_ok=True)
    if not args.reader:
        return
    client = Foundry(dotenv_values(args.env), args.reader, 1.3)
    path = RUN / f"ohr-{args.reader}.jsonl"
    done = {(tuple(x["page"]), x["condition"]) for x in lines(path)
            if x.get("status") == 200 or x.get("skipped")} if path.exists() else set()

    def evaluate(task):
        key, qs, source, context = task
        raw = prompt(qs, context)
        base = {"page": key, "condition": source, "questions": qs, "deployment": client.model}
        if not context or len(raw) > 180000:
            return dict(base, skipped="empty_or_oversize", answers={})
        return dict(base, **client.post(SYSTEM, raw, 1024))

    jobs = [(key, qs, s, ctx) for key, qs, data in rows for s, ctx in data.items() if (key, s) not in done]
    with path.open("a", encoding="utf-8") as out, ThreadPoolExecutor(2) as pool:
        for result in pool.map(evaluate, jobs):
            out.write(json.dumps(result, ensure_ascii=False) + "\n")
            out.flush()


if __name__ == "__main__":
    main()
