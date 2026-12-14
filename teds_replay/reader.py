"""Azure Foundry inference: bounded per-deployment execution and resumable logs."""
import argparse
import hashlib
import json
import random
import re
import threading
import time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlsplit

import requests
from dotenv import dotenv_values

from .download import DATA, ROOT, lines
from .questions import RUN, SYSTEM, expand, prompt, render, tables

MODEL_KEYS = {
    "flash": "AZURE_DEEPSEEK_MODEL", "terra": "AZURE_OPENAI_MODEL_NAME",
    "grok": "AZURE_GROK_MODEL", "claude": "AZURE_CLUADE_SONNET_5_5",
    "astra": "AZURE_OPENAI_ASTRA_6_2", "sol": "AZURE_OPENAI_SOL_6_2",
    "sol56": "AZURE_OPENAI_SOL_5_6",
}


def timestamp():
    return datetime.now(UTC).isoformat()


def parse_answer(text):
    if not isinstance(text, str):
        return None
    text = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", text, flags=re.IGNORECASE)
    try:
        parsed = json.loads(text)
    except ValueError:
        # Some providers surround a single keyed object with prose. Accept it
        # only if precisely one JSON object with numeric question IDs is present.
        decoder = json.JSONDecoder()
        candidates = []
        for match in re.finditer(r"\{", text):
            try:
                found, _ = decoder.raw_decode(text[match.start():])
            except ValueError:
                continue
            if isinstance(found, dict) and found and all(re.fullmatch(r"\d+", k) for k in found):
                candidates.append(found)
        return candidates[0] if len(candidates) == 1 else None
    return parsed if isinstance(parsed, dict) else None


class Foundry:
    def __init__(self, env, label, interval, *, attempts=4, read_timeout=55):
        self.model = env[MODEL_KEYS[label]]
        self.endpoint = env["AZURE_OPENAI_ENDPOINT"].rstrip("/")
        self.key = env["AZURE_OPENAI_API_KEY"]
        hostname = urlsplit(self.endpoint)
        if (hostname.scheme != "https" or hostname.username or hostname.password
                or not (hostname.hostname or "").endswith(
                    (".azure.com", ".azure.us", ".azure.cn"))):
            raise ValueError("Expected an HTTPS Azure Foundry endpoint")
        self.label = label
        self.interval = interval
        self.attempts = attempts
        self.read_timeout = read_timeout
        self.next = 0.0
        self.blocked = False
        self.lock = threading.Lock()
        self.local = threading.local()

    def post(self, system, user, max_output):
        if not hasattr(self.local, "session"):
            self.local.session = requests.Session()
        session = self.local.session
        if self.label == "claude":
            url = self.endpoint + "/anthropic/v1/messages"
            payload = {"model": self.model, "system": system, "max_tokens": max_output,
                           "messages": [{"role": "user", "content": user}]}
            headers = {"x-api-key": self.key, "anthropic-version": "2023-06-01"}
        else:
            url = self.endpoint + "/openai/v1/chat/completions"
            payload = {"model": self.model, "max_completion_tokens": max_output,
                           "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
            if self.label in ("terra", "astra", "sol", "sol56"):
                payload["reasoning_effort"] = "low"
            headers = {"api-key": self.key}
        errors = []
        rate = {}
        for attempt in range(self.attempts):
            with self.lock:
                if self.blocked:
                    errors.append("provider_cooldown")
                    break
                slot = max(self.next, time.monotonic())
                self.next = slot + self.interval
            time.sleep(max(0, slot - time.monotonic()))
            try:
                response = session.post(url, headers=headers, json=payload, timeout=(10, self.read_timeout),
                                        allow_redirects=False)
                status = response.status_code
                obj = response.json()
            except (requests.RequestException, ValueError) as exc:
                errors.append(type(exc).__name__)
                if attempt < self.attempts - 1:
                    time.sleep(1.5 * (attempt + 1))
                continue
            rate = {key: response.headers[key] for key in
                    ("Retry-After", "retry-after-ms", "x-ratelimit-remaining-tokens",
                     "x-ratelimit-remaining-requests", "x-ratelimit-limit-tokens",
                     "x-ratelimit-limit-requests")
                    if key in response.headers and re.fullmatch(r"\d+(?:\.\d+)?", response.headers[key])}
            if status == 200:
                choices = obj.get("choices") or []
                if self.label == "claude":
                    text = "".join(m["text"] for m in obj.get("content", []) if m.get("type") == "text")
                    finish = obj.get("stop_reason")
                elif choices:
                    choice = choices[0]
                    text = choice.get("message", {}).get("content")
                    finish = choice.get("finish_reason")
                else:
                    text, finish = None, "no_choice"
                usage = {k: v for k, v in obj.get("usage", {}).items()
                         if k in ("total_tokens", "prompt_tokens", "completion_tokens", "input_tokens", "output_tokens")}
                return {"status": status, "response_model": obj.get("model"), "finish": finish,
                            "answers": parse_answer(text), "usage": usage, "errors": errors, "rate_headers": rate}
            code = (obj.get("error") or {}).get("code")
            code = code if isinstance(code, (int, str)) and re.fullmatch(r"[\w.-]{1,80}", str(code)) else None
            errors.append(f"{status}:{code}")
            if status not in (408, 429, 500, 502, 503, 504):
                break
            minimum = max(float(rate.get("Retry-After", 0)), float(rate.get("retry-after-ms", 0))/1000, 2**attempt)
            with self.lock:
                self.next = max(self.next, time.monotonic() + minimum + random.random())
                self.blocked = self.blocked or minimum > 120
            # Allow another session to resume if the provider requests a long cooldown.
            if minimum > 120:
                break
        return {"status": None, "answers": None, "errors": errors, "rate_headers": rate}


def load_outputs(systems):
    return {s: {row["request"]["example_id"]: (row.get("output") or {}).get("markdown") or ""
                for row in lines(DATA / "results" / s / "table.jsonl")}
            for s in systems}


def replace_tables(text, condition):
    from markdown_it import MarkdownIt

    # HTML table markup stays raw; convert pipe tables only for the normalised condition.
    source = MarkdownIt("commonmark", {"html": True}).enable("table").render(text) if condition == "html" else text
    tab = tables(source)
    if condition == "html":
        return "\n\n".join(render(*expand(t)) for t in tab)
    if not tab:
        return None
    output = []
    affected = False
    for t in tab:
        grid, hdr = expand(t, repeat=condition != "span_loss")
        if not grid or not grid[0]:
            continue
        has_span = bool(t.xpath(".//td[@rowspan or @colspan]|.//th[@rowspan or @colspan]"))
        if condition == "header_join" and len(hdr) > 1:
            first = ["/".join(dict.fromkeys(grid[r][c] for r in hdr if grid[r][c]))
                     for c in range(len(grid[0]))]
            grid, hdr = [first] + grid[max(hdr) + 1:], [0]
            affected = True
        elif condition in ("span_loss", "span_repeat") and has_span:
            affected = True
        elif condition == "pipe":
            affected = True
            # Leave hierarchical header rows visible as subsequent pipe rows.
            def conv(row):
                return "| " + " | ".join(x.replace("|", r"\|").replace("\n", " ") for x in row) + " |"

            output.append("\n".join([conv(grid[0]), conv(["---"] * len(grid[0])), *map(conv, grid[1:])]))
            continue
        output.append(render(grid, hdr))
    return "\n\n".join(output) if affected else None


def tasks(rows, systems, control, supplemental):
    by_system = load_outputs(systems)
    for pageidx, row in enumerate(rows):
        page, qs = row["page"], row["questions"]
        if supplemental:
            for condition in ("header_join", "span_loss", "span_repeat", "pipe"):
                source = replace_tables(row["gold"], condition)
                if source is not None:
                    yield pageidx, page, condition, qs, source
            for s in systems[:10]:
                yield pageidx, page, f"html:{s}", qs, replace_tables(
                    by_system[s].get(page, ""), "html")
        else:
            for s in systems:
                yield pageidx, page, s, qs, by_system[s].get(page, "")
            if control:
                yield pageidx, page, "gold", qs, row["gold"]
                yield pageidx, page, "none", qs, ""


def run(args, client):
    rows = list(lines(RUN / "questions.jsonl"))[:args.pages]
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    path = RUN / f"reader-{client.label}{'-supplemental' if args.supplemental else ''}.jsonl"
    done = {row["id"] for row in lines(path)
            if (row.get("status") == 200 and (row.get("answers") is not None or not args.retry_format))
            or row.get("skipped")} if path.exists() else set()

    def work(task):
        idx, page, s, qs, text, ident, user = task
        baseline = {"id": ident, "reader": client.label, "deployment": client.model, "page_index": idx,
                    "page": page, "condition": s, "question_count": len(qs), "context_chars": len(text),
                    "interval_s": client.interval, "read_timeout_s": client.read_timeout,
                    "max_attempts": client.attempts, "start": timestamp()}
        if s not in ("none", "gold") and not text.strip():
            return dict(baseline, skipped="empty_context", answers={})
        if len(user) > 180_000:
            return dict(baseline, skipped="context_cap", answers={})
        result = client.post(SYSTEM, user, 1024 if client.label in ("terra", "astra", "sol", "sol56") else 1800)
        return dict(baseline, **result, end=timestamp())

    pending = []
    for idx, page, s, qs, text in tasks(rows, manifest["qa"], not args.no_controls, args.supplemental):
        if idx < args.start:
            continue
        user = prompt(qs, text)
        ident = hashlib.sha256(json.dumps([client.model, page, s, SYSTEM, user], ensure_ascii=False)
                               .encode()).hexdigest()
        if ident not in done:
            pending.append((idx, page, s, qs, text, ident, user))
    print(f"{client.label}: {len(pending)} jobs pending, {len(done)} already recorded", flush=True)
    counts = Counter()
    bad = 0
    recent_quota = deque(maxlen=20)
    with path.open("a", encoding="utf-8") as stream, ThreadPoolExecutor(args.workers) as pool:
        # Limit queued work; a broken route should not send the entire corpus.
        for offset in range(0, len(pending), args.workers * 2):
            for item in pool.map(work, pending[offset:offset + args.workers * 2]):
                stream.write(json.dumps(item, ensure_ascii=False) + "\n")
                stream.flush()
                counts[str(item.get("status") or item.get("skipped") or item.get("errors"))] += 1
                bad = bad + 1 if item.get("status") != 200 and not item.get("skipped") else 0
                if not item.get("skipped"):
                    recent_quota.append(sum(e.startswith("429:") for e in item.get("errors", [])))
            if args.stop_on_quota and sum(recent_quota) >= args.stop_on_quota:
                print(f"{client.label}: stopping on shared quota ({sum(recent_quota)} rate limits "
                      f"in last {len(recent_quota)} requests): {dict(counts)}", flush=True)
                break
            if bad >= max(4, args.workers * 2) or client.blocked:
                print(f"{client.label}: stopping on repeated transport failure: {dict(counts)}", flush=True)
                break
            if sum(counts.values()) % (args.workers * 20) == 0:
                print(f"{client.label}: {dict(counts)}", flush=True)
    print(f"{client.label} finished: {dict(counts)}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--env", type=Path, default=ROOT / ".env")
    p.add_argument("--reader", required=True, choices=MODEL_KEYS)
    p.add_argument("--pages", type=int, default=50)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--workers", type=int, choices=range(1, 7), default=3)
    p.add_argument("--interval", type=float, default=0.9)
    p.add_argument("--no-controls", action="store_true")
    p.add_argument("--supplemental", action="store_true")
    p.add_argument("--retry-format", action="store_true", help="Reissue requests with unparseable responses")
    p.add_argument("--probe", action="store_true")
    p.add_argument("--attempts", type=int, choices=range(1, 5), default=4)
    p.add_argument("--read-timeout", type=int, choices=range(10, 121), default=55, metavar="SECONDS")
    p.add_argument("--stop-on-quota", type=int, choices=range(1, 10), default=None, metavar="COUNT",
                   help="Stop when the last 20 requests contain COUNT rate-limit responses")
    args = p.parse_args()
    if args.interval < 0.3:
        p.error("interval must be at least 0.3 seconds")
    client = Foundry(dotenv_values(args.env), args.reader, args.interval,
                     attempts=args.attempts, read_timeout=args.read_timeout)
    if args.probe:
        response = client.post(SYSTEM, 'TABLE DATA: seven.\nQUESTIONS:\n1: What is seven as a digit?', 512)
        print(json.dumps(dict(deployment=client.model, **response)))
    else:
        run(args, client)


if __name__ == "__main__":
    main()
