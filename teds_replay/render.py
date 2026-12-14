"""Render the paper's numeric macros and gap figure without manuscript sources."""
import json
from pathlib import Path

LABELS = {"teds": "TEDS", "teds_s": "TEDS-S", "grits": "GriTS-Con", "grits_top": "GriTS-Top",
              "trm": "TRM", "gtrm": "GTRM", "next_page": "Tables v2", "bind": "Binding",
              "survival": "Value survival", "page_ned": "Page NED", "teds_canon": "Canonical TEDS"}
READERS = {"terra": "Terra", "claude": "Claude", "flash": "Flash", "grok": "Grok"}


def latex(text):
    return "".join({"\\": r"\textbackslash{}", "_": r"\_", "%": r"\%", "&": r"\&",
                    "#": r"\#", "$": r"\$", "{": r"\{", "}": r"\}"}.get(c, c) for c in str(text))


def pct(x):
    return f"{100*x:.1f}" if x is not None else "--"


def gap_figure(path, panel_names):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    selected = {name: [] for name in panel_names}
    for r in rows:
        lo, hi = r["metric_ci"]
        if r["metric"] != "teds" or (lo <= 0 <= hi) or r["reader"] not in selected:
            continue
        q_lo, q_hi = r["qa_ci"]
        if r["metric_gap"] < 0:
            q_lo, q_hi = -q_hi, -q_lo
        selected[r["reader"]].append((abs(r["metric_gap"]), q_lo, q_hi,
                                       r["qa_gap"] if r["metric_gap"] >= 0 else -r["qa_gap"]))
    ymax = max(.10, max((abs(v) for xs in selected.values() for x in xs for v in x[1:3]), default=.10))
    step = .05 if ymax < .35 else .10
    ymax = step * int(ymax / step + 1)
    panel = 113
    width = panel * len(panel_names)
    tex = [rf"\begin{{picture}}({width},108)"]

    def y(value):
        return 55 + 34 * value / ymax

    def put(x, yy, content):
        tex.append(rf"\put({x:.2f},{yy:.2f}){{{content}}}")

    for n, name in enumerate(panel_names):
        base = n * panel + 24
        cases = sorted(selected[name])
        put(base, 98, rf"\makebox(80,0){{\scriptsize {READERS[name]}}}")
        put(base, y(-.02), rf"\color[gray]{{.87}}\rule{{83pt}}{{{y(.02)-y(-.02):.2f}pt}}")
        put(base, y(-ymax), r"\line(0,1){68}")
        put(base, y(-ymax), r"\line(1,0){83}")
        put(base, y(0), r"\color[gray]{.55}\line(1,0){83}")
        for value in (-ymax, 0, ymax):
            put(base-2, y(value), rf"\makebox(0,0)[r]{{\tiny {value*100:+.0f}}}")
        for i, (_, lo, hi, mid) in enumerate(cases):
            x = base + 2 + (i + .5) * 79 / len(cases)
            put(x, y(lo), rf"\line(0,1){{{y(hi)-y(lo):.2f}}}")
            put(x, y(mid), r"\circle*{1.7}")
        put(base, 9, r"\makebox(83,0){\tiny TEDS gap order}")
    tex.append(r"\end{picture}")
    return "\n".join(tex) + "\n"


LABEL = {"terra": "Terra", "claude": "Claude", "flash": "DeepSeek Flash",
         "sol": "Sol 6.2", "sol56": "Sol 5.6"}
CONDITION = {"header_join": "Join header rows", "span_loss": "Blank span positions",
             "span_repeat": "Repeat span values", "pipe": "Pipe Markdown"}


def tabular(spec, header, rows):
    return "\n".join([rf"\begin{{tabular}}{{{spec}}}", r"\toprule", header + r" \\", r"\midrule",
                      *(" & ".join(map(str, x)) + r" \\" for x in rows), r"\bottomrule", r"\end{tabular}"])


def emit(path, tables):
    Path(path).write_text("\n".join(
        rf"\newcommand{{\{name}}}{{%" + "\n" + value + "\n}" for name, value in tables.items()) + "\n",
        encoding="utf-8", newline="\r\n")


def interval_pp(x):
    if x is None:
        return "--"
    return f"[{100*x[0]:+.1f}, {100*x[1]:+.1f}]"
