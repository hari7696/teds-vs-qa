"""Flag high-consensus alternate gold operands without invoking a reader."""
import argparse
import json
from collections import Counter

from parse_bench.evaluation.metrics.parse.table_extraction import extract_normalized_tables

from .download import DATA, lines
from .questions import RUN, expand, number, tables
from .reader import load_outputs


def bindings(markup):
    found = tables(markup)
    if not found:
        return {}
    grid, hdr = expand(found[0])
    if not grid:
        return {}
    colnames = [" / ".join(dict.fromkeys(grid[r][i] for r in hdr if grid[r][i]))
                for i in range(len(grid[0]))]
    rows = grid[max(hdr)+1:]
    stubs = Counter(r[0].casefold() for r in rows)
    mapping = {}
    duplicates = set()
    for row in rows:
        for i, c in enumerate(colnames[1:], 1):
            if not row[0] or not c:
                continue
            label = row[0]
            if len(row) > 2 and i > 1 and stubs[row[0].casefold()] > 1 and row[1] and not number(row[1]):
                label += f" / {row[1]}"
            k = (label.casefold(), c.casefold())
            if k in mapping:
                duplicates.add(k)
            mapping[k] = number(row[i])
    return {k: v for k, v in mapping.items() if v is not None and k not in duplicates}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pages", type=int, default=120)
    p.add_argument("--minimum", type=int, default=6)
    args = p.parse_args()
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    systems = manifest["qa"][:10]
    source = load_outputs(systems)
    matches = {(x["page"], x["system"]): {t["table"]: t.get("pred_table") for t in x["tables"]}
               for x in lines(RUN / "metrics-fast.jsonl") if "tables" in x and x["system"] in systems}
    observations = []
    checked, resolvable = 0, 0
    sampled = list(lines(RUN / "questions.jsonl"))[:args.pages]
    for row in sampled:
        page = row["page"]
        system_records = {}
        for s in systems:
            if (page, s) not in matches:
                continue
            tables_s, _ = extract_normalized_tables(source[s].get(page, ""), side="actual")
            system_records[s] = {i: bindings(tables_s[j].raw_html) for i, j in matches[page, s].items()
                                 if j is not None and j < len(tables_s)}
        for q in row["questions"]:
            if q["op"] == "lookup":
                continue
            for _, header, _, stub, gold in q["inputs"]:
                checked += 1
                k = (stub.casefold(), header.casefold())
                votes = Counter(b[q["table"]][k] for b in system_records.values()
                                if q["table"] in b and k in b[q["table"]])
                resolvable += sum(votes.values()) >= args.minimum
                if votes:
                    winner, n = votes.most_common(1)[0]
                    if n >= args.minimum and winner != number(gold) and winner[0] != number(gold)[0]:
                        observations.append({"page": page, "question_id": q["id"], "table": q["table"],
                                             "row": stub, "column": header, "gold": gold,
                                             "alternate": str(winner[0]), "votes": n})
    output = {"pages": len(sampled), "checked_operands": checked, "operands_with_minimum_bindings": resolvable,
              "minimum": args.minimum, "observations": observations}
    (RUN / "gold-consensus.json").write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"{len(observations)} alternate-consensus operand instances of {checked}; {resolvable} had at least {args.minimum} bindings")


if __name__ == "__main__":
    main()
