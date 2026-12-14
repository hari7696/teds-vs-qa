"""Paired offline replay using ParseBench and PubTabNet scoring kernels."""
import argparse
import importlib
import json
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout
from functools import lru_cache

from lxml import html
from rapidfuzz.distance import Levenshtein

from .download import DATA, fetch, lines, sha256, sources
from .questions import RUN, clean, expand, render, tables

PUBTABNET = "8ffde9024bd331f5a61c3c549fdf30dd3c3e43a5"


def vendor():
    paths = [fetch(x) for x in sources()["files"] if x["path"].startswith("data/pubtabnet/")]
    return {p.name: sha256(p) for p in paths}


@lru_cache(maxsize=1)
def teds_cls():
    sys.path.insert(0, str(DATA / "pubtabnet"))
    mod = importlib.import_module("metric")
    # Same sequence edit distance as the reference `distance` implementation.
    mod.distance.levenshtein = Levenshtein.distance
    from parse_bench.evaluation.metrics.parse.fast_tree_edit import tree_edit_distance
    reference = mod.APTED

    class FastExact:
        def __init__(self, pred, true, config):
            self.arguments = pred, true, config

        def compute_edit_distance(self):
            if os.environ.get("REPLAY_REFERENCE_APTED") == "1":
                return reference(*self.arguments).compute_edit_distance()
            return tree_edit_distance(*self.arguments)

    mod.APTED = FastExact
    return mod.TEDS


@lru_cache(maxsize=2048)
def as_pubtabnet(raw):
    ts = tables(raw)
    if not ts:
        return ""
    table = ts[0]
    for cell in table.xpath(".//th|.//td"):
        cell.tag = "td"
        for attr in ("colspan", "rowspan"):
            if cell.get(attr):
                try:
                    int(cell.get(attr))
                except ValueError:
                    cell.attrib.pop(attr)
    return "<html><body>" + html.tostring(table, encoding="unicode") + "</body></html>"


def teds(a, b, structural=False):
    left, right = (as_pubtabnet(x) for x in (a, b))
    if not left or not right:
        return 0.0
    if left == right:
        return 1.0
    return max(0., teds_cls()(structure_only=structural).evaluate(right, left))


def canon(raw):
    ts = tables(raw)
    if not ts:
        return ""
    grid, hdr = expand(ts[0])
    if not grid or not grid[0]:
        return ""
    width = len(grid[0])
    keep = [i for i in range(width) if any(row[i] not in ("", "$", "£", "€", "¥") for row in grid)]
    if not keep:
        return ""
    header = [" / ".join(dict.fromkeys(grid[r][i] for r in hdr if grid[r][i])) for i in keep]
    return render([header, *[[row[i] for i in keep] for row in grid[max(hdr) + 1:]]], [0])


def offline_baselines(a, b):
    table_a, table_b = tables(a), tables(b)
    if not table_a or not table_b:
        return 0., 0.
    ga, ha = expand(table_a[0])
    gb, hb = expand(table_b[0])

    def bind(grid, hdr):
        triples = Counter()
        vals = Counter()
        if not grid:
            return triples, vals
        for row in grid[max(hdr) + 1:]:
            for i, text in enumerate(row[1:], 1):
                col = " / ".join(dict.fromkeys(grid[r][i] for r in hdr if grid[r][i]))
                if text:
                    vals[clean(text).casefold()] += 1
                    triples[(clean(row[0]).casefold(), clean(col).casefold(), clean(text).casefold())] += 1
        return triples, vals

    ka, va = bind(ga, ha)
    kb, vb = bind(gb, hb)
    return (sum((ka & kb).values()) / max(1, sum(ka.values())),
            sum((va & vb).values()) / max(1, sum(va.values())))


def score(job):
    from parse_bench.evaluation.metrics.parse.grits_metric import (
        GriTSMetric,
        html_to_cells,
    )
    from parse_bench.evaluation.metrics.parse.table_extraction import (
        extract_table_pairs,
    )
    from parse_bench.evaluation.metrics.parse.table_next import table_next_metrics
    from parse_bench.evaluation.metrics.parse.table_record_match_metric import (
        TableRecordMatchMetric,
    )

    page, system, expected, actual, rule, mode = job
    with open(os.devnull, "w") as null, redirect_stdout(null):
        gt, pred, _ = extract_table_pairs(expected, actual)
        grits = GriTSMetric(pair_workers=1).compute(gt, pred)
        gm = grits[0].metadata or {}
        pairing = dict(gm.get("pairing", []))
        if len(gt) == len(pred) == 1 and not pairing:
            pairing = {0: 0}
        if mode == "fast":
            trm_disabled = bool(rule.get("trm_unsupported", False))
            pairs = [(i, pairing.get(i)) for i in range(len(gt))]
            trm = TableRecordMatchMetric().compute_extracted(gt, pred, pairing=pairs)
            gd = {x["gt_table_index"]: x["grits_con"] for x in gm.get("per_table_details", [])
                  if "grits_con" in x}
            td = {x["gt_table_index"]: x["score"]
                  for x in (trm[0].metadata or {}).get("per_table_details", [])} if trm else {}
            next_score = table_next_metrics(expected, actual, trm_unsupported=trm_disabled)
            next_score = next((x.value for x in next_score if x.metric_name == "table_next"), 0.)
            ned = 1 - Levenshtein.normalized_distance(clean(expected), clean(actual))
    out = []
    for i, a in enumerate(gt):
        j = pairing.get(i)
        b = pred[j].raw_html if j is not None and j < len(pred) else ""
        a = a.raw_html
        if mode == "fast":
            gc, tr = gd.get(i, 0.), td.get(i, 0.)
            bind, survive = offline_baselines(a, b)
            out.append({"table": i, "pred_table": j, "grits": gc, "trm": tr, "gtrm": gc if trm_disabled else (gc+tr)/2,
                            "next_page": next_score, "page_ned": ned, "bind": bind, "survival": survive,
                            "canonical_available": bool(canon(b))})
        else:
            if b:
                import numpy as np
                from parse_bench.evaluation.metrics.parse._vendor_grits_reference import (
                    cells_to_relspan_grid,
                    grits_top,
                )
                ga, gb = (np.array(cells_to_relspan_grid(html_to_cells(as_pubtabnet(s)) or []),
                                   dtype=object) for s in (a, b))
                # Equal topology has exactly unit similarity.
                gt_top = 1. if np.array_equal(ga, gb) else float(grits_top(ga, gb)[0])
            else:
                gt_top = 0.
            out.append({"table": i, "teds": teds(a, b), "teds_s": teds(a, b, True),
                            "teds_canon": teds(canon(a), canon(b)), "grits_top": gt_top,
                            "cells": len(tables(a)[0].xpath(".//td|.//th")) if tables(a) else 0})
    return {"page": page, "system": system, "tables": out}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pages", type=int, default=120)
    p.add_argument("--all", action="store_true")
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--mode", choices=("fast", "teds"), required=True)
    args = p.parse_args()
    RUN.mkdir(exist_ok=True)
    if args.mode == "teds":
        mods = vendor()
        (RUN / "pubtabnet.json").write_text(json.dumps({"commit": PUBTABNET, "files": mods}), encoding="utf-8")
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    gold = {f"table/{row['pdf'].replace(chr(92), '/').rsplit('/', 1)[-1].removesuffix('.pdf')}": row
            for row in lines(DATA / "gold.jsonl")}
    ordered = [r["page"] for r in lines(RUN / "questions.jsonl")]
    pages = (ordered + sorted(set(gold) - set(ordered))) if args.all else ordered[:args.pages]
    systems = [x["pipeline"] for x in manifest["offline"]] if args.all else manifest["qa"]
    from .reader import load_outputs
    by_system = load_outputs(systems)
    path = RUN / f"metrics-{args.mode}.jsonl"
    done = {(r["page"], r["system"]) for r in lines(path) if "tables" in r} if path.exists() else set()
    def options(row):
        rule = row.get("rule")
        if isinstance(rule, str):
            try:
                rule = json.loads(rule)
            except ValueError:
                rule = {}
        return rule if isinstance(rule, dict) else {}

    priority = [s for s in systems if s in manifest["qa"]]
    secondary = [s for s in systems if s not in manifest["qa"]]
    order = [(page, s) for ps, ss in ((pages[:args.pages], priority), (pages[:args.pages], secondary),
                                     (pages[args.pages:], systems)) for page in ps for s in ss]
    pending = [(page, s, gold[page]["expected_markdown"], by_system[s].get(page, ""),
                options(gold[page]), args.mode) for page, s in order if (page, s) not in done]
    print(f"{args.mode}: {len(pending)} pending; {len(done)} cached", flush=True)
    with ProcessPoolExecutor(args.workers) as pool, path.open("a", encoding="utf-8") as stream:
        # Schedule all main pages first and keep a small, bounded queue.
        for start in range(0, len(pending), args.workers * 12):
            work = {pool.submit(score, job): job[:2] for job in pending[start:start + args.workers * 12]}
            for f in as_completed(work):
                try:
                    row = f.result()
                except Exception as exc:  # noqa: BLE001 - preserve other rows and make the failed job resumable
                    page, system = work[f]
                    row = {"page": page, "system": system, "error": type(exc).__name__, "message": str(exc)[:500]}
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                stream.flush()
            if start % (args.workers * 120) == 0:
                print(f"{args.mode}: finished {start+len(work)}/{len(pending)}", flush=True)


if __name__ == "__main__":
    main()
