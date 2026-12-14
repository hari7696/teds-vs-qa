"""Check the frozen release or rebuild its numerical results in an isolated scratch copy."""
import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from .download import ROOT, sha256

SUMS = ROOT / "SHA256SUMS"
SNAPSHOTS = (
    ("terra-claude-120", "120", ("terra", "claude"), ()),
    ("flash-main-matched", "26", ("terra", "claude", "flash"), ()),
    ("sol-50-matched", "50", ("terra", "claude", "sol"), ("--outer", "0")),
)


def verify_manifest():
    filenames = []
    for row in SUMS.read_text(encoding="utf-8").splitlines():
        digest, name = row.split("  ", 1)
        path = ROOT / name
        if not path.resolve().is_relative_to(ROOT) or path == SUMS:
            raise ValueError("Invalid release manifest path")
        if sha256(path) != digest:
            raise ValueError(f"Checksum mismatch: {name}")
        filenames.append(name)
    return filenames


def match(a, b, location):
    """Allow only tiny platform FP differences, never changed counts or decisions."""
    if type(a) is not type(b):
        if type(a) in (float, int) and type(b) in (float, int) and a == b:
            return
        raise ValueError(f"Different type at {location}")
    if isinstance(a, dict) and a.keys() == b.keys():
        for k in a:
            match(a[k], b[k], f"{location}.{k}")
    elif isinstance(a, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            match(x, y, f"{location}[{i}]")
    elif isinstance(a, float) and math.isclose(a, b, rel_tol=0, abs_tol=1e-12):
        return
    elif a != b:
        raise ValueError(f"Rebuilt value differs at {location}: {str(a)[:80]} != {str(b)[:80]}")


def compare(name, copy):
    def load(path):
        text = path.read_text(encoding="utf-8")
        if name.endswith(".jsonl"):
            return [json.loads(line) for line in text.split("\n") if line]
        return json.loads(text) if name.endswith(".json") else text

    match(load(ROOT / name), load(copy / name), name)


def rebuild(filenames, *, full):
    scratch = ROOT / ".work"
    scratch.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        copy = Path(tmp)
        for name in [*filenames, SUMS.name]:
            dst = copy / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, dst)
        env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "NUMBA_NUM_THREADS": "1"}
        env.pop("PYTHONPATH", None)

        def run(*args):
            subprocess.run([sys.executable, *args], cwd=copy, env=env, check=True)

        def run_module(name, *args):
            run("-m", f"teds_replay.{name}", *args)

        def check_result(path):
            compare(path, copy)
            # Restore the frozen bytes for publication hashes after numeric parity.
            shutil.copyfile(ROOT / path, copy / path)

        run_module("download", "--check")
        run("-m", "unittest", "discover", "-s", "tests", "-v")
        run_module("questions")
        check_result("results/questions.jsonl")
        run_module("verify", "results/terra-claude-120.json", "--output", "verification.json")
        run_module("offline_rollup")
        check_result("results/offline-coverage.json")
        run_module("decision_replay")
        check_result("results/decision-replay.json")
        run_module("extension_analysis", "--perturb-readers", "sol56", "terra")
        check_result("results/extension-summary.json")
        if full:
            for name, pages, readers, extra in SNAPSHOTS:
                run_module("analyse", "--readers", *readers, "--pages", pages, "--family-sensitivity",
                           "--require-resolved", "--name", name, *extra)
                for suffix in (".json", "-pairs.jsonl"):
                    check_result(f"results/{name}{suffix}")
        run_module("make_tables")
        for name in ("generated/main-data.tex", "generated/main-gap.tex", "results/paper-numbers.json"):
            compare(name, copy)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    action = p.add_mutually_exclusive_group()
    action.add_argument("--smoke", action="store_true", help="Verify sources, tests, fast replays and table rendering")
    action.add_argument("--full", action="store_true", help="Also replay the three matched parser-pair analyses")
    flags = p.parse_args()
    files = verify_manifest()
    print(f"Verified the hashes of {len(files)} release files.", flush=True)
    if flags.smoke or flags.full:
        rebuild(files, full=flags.full)
        print("Full cached replay passed." if flags.full else "Offline smoke replay passed.")


if __name__ == "__main__":
    main()
