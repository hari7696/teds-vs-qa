# Which Table-Parsing Leaderboard Gaps Predict Question Answering?

Standalone review artifact for the paired calibration on released ParseBench parser outputs. Run from this directory with [uv](https://docs.astral.sh/uv/), Python 3.12.16, and Git (for the pinned public scorer dependency):

```text
uv sync --locked
uv run --locked --offline python reproduce.py --full
```

The install can fetch public dependencies. The replay uses only the submitted inputs and cached scores: no Azure credentials, network access, or manuscript checkout is needed.

- [`teds_replay/`](teds_replay/) — analysis, scoring, download and experiment modules.
- [`tests/`](tests/) — regression tests.
- [`data/`](data/) and [`results/`](results/) — pinned input manifests, measured ledgers and results.
- [`generated/`](generated/) — the paper's numerical macros and gap figure.
- [`audit/`](audit/) and [`licenses/`](licenses/) — public audit aggregate and upstream terms.

`reproduce.py` is the single root entry point; `SHA256SUMS` fingerprints the release files.

## What was measured

- **120-page native replay:** 221 tables (27 with more than 300 cells), 907 executable multi-cell questions, 11 parser outputs, two completed readers (Terra and Claude), and 19,954 native answer opportunities. Of 45 shortlist pairs, TEDS separated 18; zero met the strict ±2 percentage-point QA equivalence criterion. Terra left 13 unresolved and Claude 16. TEDS missed 4/9 Terra and 3/5 Claude QA separations; GTRM missed 3/9 and 0/5. An unresolved CI is not evidence of either equivalence or a practically important difference.
- **Matched sensitivities:** Independent DeepSeek Flash finished 26 pages (38 tables, 153 questions; 1,683 native opportunities per reader), with 0/10 equivalent TEDS separations and 10/10 unresolved for Flash. The Sol 6.2 deployment sensitivity covers 50 pages (98 tables, 399 questions), with 1/20 equivalent for Sol; excluding its explicit same-family parser removes that one equivalence. These are overlapping prefixes; Sol is not an independent model family, and Flash is not a third reader at 120 pages.
- **Structural coverage:** 10,060 fast page–parser scores on 503 pages and 20 pipelines; 1,320 TEDS/GriTS-Top page–parser scores on 120 pages and 11 pipelines. These are offline metric scores, not paid QA observations.
- **Controls:** Normalizing to HTML increased Terra accuracy from 1,115/1,210 to 1,163/1,210 (+4.0 pp, paired CI [+0.1, +10.1]); this also removes non-table prose. On 48 OHR-Bench pages, Terra answered 53/94 from MinerU, 41/94 from Qwen2.5-VL, and 62/94 from gold (+12.8 pp MinerU vs. Qwen, paired CI [+2.1, +25.0]). This is a two-parser control, not another leaderboard.
- **Semantic judge and rewrites:** 404 parser-blind Astra ratings plus 36 unmatched zeros (30 pages); the judge did not establish better directional agreement than TEDS on common non-ties. Terra and Sol 5.6 each completed 1,119 table–rewrite contrasts (4,647 paired questions); all eight pointwise intervals were inside ±2 pp. The gold-only interventions do not isolate native parser or model-family effects.
- **Author audit:** 94 valid, 1 error, 4 ambiguous and 1 unverifiable/withdrawn out of 100. Confirmed/worst-case rates are 1%/6%; the strict >10% gate was not exceeded. The separate exclusions remove 1 and 3 overlapping questions, respectively, without changing the headline TEDS counts. Only the aggregate and the frozen sensitivity outputs are released; independent revalidation of labels and exact-ID exclusions requires the private export.
- **Held-out selection:** 36 released filename groups; the largest supplies 73 of 221 tables. TEDS selected Opus in all folds (88.8% Terra, 88.7% Claude); GTRM reached 89.2% and 90.0%, versus 89.8% and 86.9% for calibration-QA selection. Paired 4,000-draw group-bootstrap intervals establish neither superiority nor equivalence. This is within-release transfer, not an independent corpus. No operation established a paired GTRM advantage on common non-ties. The paper's selected real case has public operand evidence; its private audit label and notes are not independently verifiable here.

## Cached reproduction: no Azure credentials or inference

The quickstart above was tested with uv 0.13.10. If you only want to verify file hashes or run the shorter replay, use:

```text
uv run --locked --offline python reproduce.py
uv run --locked --offline python reproduce.py --smoke
```

Every mode verifies `SHA256SUMS`. `--smoke` also runs in an isolated copy of the release, runs unit tests, regenerates all 4,686 question programs, verifies operand binding and primary pair-row coverage, and replays offline coverage, the external score control, held-out selection, judge, rewrites, and table rendering. `--full` additionally replays the 120-page, Flash-26 and Sol-50 analyses and their pair intervals. Checkouts on Windows should preserve exact bytes; `.gitattributes` disables line-ending conversion for the SHA-256 manifest. Rebuilt floating-point results use an absolute tolerance of `1e-12`; classifications and counts must agree exactly.

Individual commands (these write results back into the current copy; use a throwaway copy for experimentation):

```text
uv run --locked --offline python -m unittest discover -s tests -v
uvx ruff@0.17.6 check reproduce.py teds_replay tests
uv run --locked --offline python -m teds_replay.offline_rollup
uv run --locked --offline python -m teds_replay.analyse --readers terra claude --pages 120 --family-sensitivity --require-resolved --name terra-claude-120
uv run --locked --offline python -m teds_replay.analyse --readers terra claude flash --pages 26 --family-sensitivity --require-resolved --name flash-main-matched
uv run --locked --offline python -m teds_replay.analyse --readers terra claude sol --pages 50 --family-sensitivity --require-resolved --outer 0 --name sol-50-matched
uv run --locked --offline python -m teds_replay.extension_analysis --perturb-readers sol56 terra
uv run --locked --offline python -m teds_replay.decision_replay --check
uv run --locked --offline python -m teds_replay.make_tables
```

For the individual numerical commands, set `OPENBLAS_NUM_THREADS=1` and `NUMBA_NUM_THREADS=1` before running (`$env:OPENBLAS_NUM_THREADS='1'` and `$env:NUMBA_NUM_THREADS='1'` in PowerShell; `export OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1` in POSIX shells). The replay driver sets both in its own subprocesses. `teds_replay.make_tables` emits `generated/main-data.tex`, `generated/main-gap.tex`, and `results/paper-numbers.json`. No TeX installation is needed for the code artifact.

## Optional upstream input recovery and fresh CPU scoring

`data/sources.json` gives an exact revision URL and SHA-256 for each source file. `data/manifest.json` freezes the shortlist and provider order. `python -m teds_replay.download --check` is local only. The bundled gold, small release manifests, leaderboard and PubTabNet source are sufficient for the cached replay. Parser-page files are downloaded only when needed and are ignored by Git. No PDFs are needed.

```text
uv run --locked python -m teds_replay.download --scope case
uv run --locked python -m teds_replay.decision_replay --check --verify-case-source
uv run --locked python -m teds_replay.download --scope all
uv run --locked python -m teds_replay.download --scope all --check
uv run --locked python -m teds_replay.verify results/terra-claude-120.json --all-inputs --output input-verification.json
```

`--scope case` fetches only the two parser files used for the paper's public trace (about 20 MB); `--scope qa` fetches the 11 QA parser files; `--scope all` fetches all 20 (about 450 MB). Retries reuse hash-verified files; a mismatched file is never silently accepted or replaced. To recompute structural scores, move `results/metrics-fast.jsonl` and `results/metrics-teds.jsonl` aside **in a throwaway copy**, then run the following. Jobs resume from cached successful rows. Parallel order and transient failure history are not required to match the original log byte-for-byte.

```text
uv run --locked python -m teds_replay.questions
uv run --locked python -m teds_replay.metrics --mode fast --all --workers 5
uv run --locked python -m teds_replay.metrics --mode teds --pages 120 --workers 6
uv run --locked python -m teds_replay.offline_rollup
uv run --locked python -m teds_replay.gold_sensitivity --pages 50
```

OHR-Bench is isolated: the pinned Hugging Face card declares CC BY 4.0, but the pinned GitHub README says the dataset is for research only and not for commercial use. The experiment used inputs from both releases. This artifact does not redistribute OHR annotations, parser text, archive members, or model-answer strings. It includes only anonymous per-page counts and the original paired statistic; this regenerates the CI without OHR inputs. See [third-party terms](licenses/README.md) for both lists of terms. For permitted local research, use `uv run --locked python -m teds_replay.download --scope ohr` to recover the exact hashed GitHub annotation and Hugging Face retrieval archive, then `uv run --locked python -m teds_replay.external_qa --pages 48` to verify the join without inference. The annotation uses authenticated `gh api` with the raw-media header, the route that returned the measured bytes; a raw web URL did not match the measured hash. If you separately have a permitted historical OHR ledger, `uv run --locked python -m teds_replay.external_qa --score-cache PATH --output ohr-page-counts.local.json` regenerates the public projection. Upstream downloads cannot recover the historical API responses.

## Optional new inference (not used for verification)

The clients are included to document prompts, batching, skip/failure handling, and selected deployments. New inference needs your own permitted Azure Foundry access, exact deployment names where available, and incurs cost. Replays of the shipped scores do not use `.env`. For a new run use a throwaway copy, copy `.env.example` to `.env`, and point it at your own endpoint. Existing matching request IDs are resumed rather than reissued; move each ledger aside if you intend to make a fresh run. Use a single writer per ledger.

```text
uv run --locked python -m teds_replay.reader --reader terra --pages 120 --workers 4
uv run --locked python -m teds_replay.reader --reader claude --pages 120 --workers 5 --interval 0.8
uv run --locked python -m teds_replay.reader --reader flash --pages 26 --workers 1 --interval 8 --attempts 2 --read-timeout 45 --stop-on-quota 3
uv run --locked python -m teds_replay.reader --reader sol --pages 50 --workers 6 --interval 0.65 --attempts 3 --read-timeout 45
uv run --locked python -m teds_replay.reader --reader terra --pages 20 --workers 2 --interval 1.6 --supplemental
uv run --locked python -m teds_replay.extension_runs judge --reader astra --pages 30 --batch 8 --workers 5 --interval 0.85
uv run --locked python -m teds_replay.extension_runs perturb --reader terra --limit 300 --batch 9 --workers 5 --interval 1.2 --max-output 3072
uv run --locked python -m teds_replay.extension_runs perturb --reader sol56 --limit 300 --batch 9 --workers 6 --interval 0.9
uv run --locked python -m teds_replay.extension_runs perturb --reader sol56 --limit 300 --batch 9 --workers 4 --interval 1.1 --repair-output
uv run --locked python -m teds_replay.external_qa --pages 48 --reader terra
```

New outputs may differ. The Flash run hit a quota circuit; its measured coverage is 26 complete matched pages, not the planned 120. Route probes and their raw diagnostics are not part of this artifact. New API ledgers should be kept local until reviewed. `teds_replay.sanitize_cache` projects the documented schemas; `results/cache-provenance.json` records source and released digests and which fields were omitted. No answers, execution classifications, error codes, pairing keys, repair links, or metric scores were changed. Absolute timestamps, quota headers, and runtime-only scheduling/diagnostic details were omitted.

## What each artifact supports

- `results/{reader-*,extension-*,metrics-*}.jsonl`: decoded evidence for rerunning answer, judge and metric analyses. `results/questions.jsonl` contains deterministic question programs and gold evidence; `results/*-pairs.jsonl` contains the measured bootstrap intervals and classifications.
- `results/{terra-claude-120,flash-main-matched,sol-50-matched,offline-coverage,extension-summary,decision-replay}.json`: released analysis snapshots. `results/summary*` is the frozen 50-page checkpoint cited in the paper, not a second independent replication. Its published results are retained; historical manuscript and unrelated run digests are provenance only.
- `results/case-evidence.json`: the public case's selected coordinates, operands and cached answers. Optional source recovery checks aligned tables; release-only checks do not attest to the audit disposition. `audit/aggregate.json` and `results/author-*-120*` contain the only released author-label evidence. No author identity, label export, or author notes are included.
- `licenses/`: upstream notices and licensing boundaries; `SHA256SUMS` fingerprints this release. The public `decision-replay.json` records the hashes of the sanitized files it actually uses, so its provenance hashes differ from the local artifact even though decisions and metrics match.

## Author handoff checklist

1. Copy **only the contents of this `code/` folder** into a fresh repository directory (include dotfiles). Never initialize Git in the adjacent paper/project folder. Do not copy any experimental downloads, `.env`, `.venv`, scratch files, historical materials, or review correspondence.
2. Verify the copied release with `uv run --locked --offline python reproduce.py`, review `licenses/README.md`, and decide the license for the newly authored artifact. Initialize Git **only inside the copied code folder**, then inspect the staged file list and verify the last commit has no author-identifying metadata before making it available.
3. Create and check the anonymized review link yourself, then replace the paper's artifact URL placeholder when ready.
