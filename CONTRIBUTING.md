# Contributing

## Rules every change keeps

- Every reported number carries an interval: a 2000-resample bootstrap with seed 42, paired over items for
  differences, and Wilson for proportions. Raw counts carry none.
- Every number in a doc traces to a committed file made by a committed command. CI regenerates the reports
  and fails on any byte difference.
- Scorers never read labels. Labels are read only through `itemtriage/labels.py`, whose allowlist names
  every caller.
- Ties in a ranking resolve by a declared secondary scorer or in expectation, never by row order.
- No thresholds in config. Cutoffs exist only as calibration outputs.
- A new design choice gets an ADR in `docs/DECISIONS.md`.
- The fast CI job runs on every push. The full job (`ci-full.yml`) recomputes every result. It runs on every pull
  request into `main` and must pass before the merge (ADR-041).

## Before opening a pull request

```bash
pip install --extra-index-url https://download.pytorch.org/whl/cpu ".[test,score]"
ruff check .
python3 -m pytest tests
```

GPU work runs in a separate environment with `.[gpu]`, one CUDA process at a time, under
`itemtriage.gpu.GpuLock`.

## Reproduce every number

CPU only, no API keys, from committed results. The fast CI job runs on every push and takes minutes:

```bash
pip install ".[test]" && ruff check . && python3 -m pytest tests -m "not slow"
python3 scripts/make_system_design_diagram.py && python3 scripts/make_itemtriage_diagram.py && python3 scripts/make_routing_diagram.py
python3 -m routing.cli calibrate && python3 -m routing.cli agreement --split test && python3 -m routing.cli evaluate
python3 scripts/make_routing_block.py && python3 scripts/system_design_numbers.py && python3 -m itemtriage.cli report
```

The full job runs nightly and on demand, and must pass before a merge to `main` (ADR-041). It adds the slow
tests and the steps that recompute results:

```bash
pip install --extra-index-url https://download.pytorch.org/whl/cpu ".[test,score]" && python3 -m pytest tests
python3 -m routing.cli judge-change && python3 -m routing.cli calibration-change
python3 -m itemtriage.cli explore && python3 -m itemtriage.cli api-point && python3 -m itemtriage.cli study2
```

Both jobs fail on any byte difference in the reports, the results JSON and Markdown, the diagrams,
`README.md`, `docs/SYSTEM_DESIGN.md` or `docs/RESULTS.md`. Figures under `figures/` are regenerated but not compared,
because PNG bytes vary with the installed fonts. The Study 2 step takes about half an hour on CPU. Rebuilding the panel responses needs the GPU: `.venv/bin/python -m itemtriage.cli panel-local --full`
under the single-GPU lock in `itemtriage/gpu.py`. Rebuilding the Study 2 matrix needs the network
(`python3 -m itemtriage.cli matrix --download`), and refitting its IRT panels takes hours
(`python3 -m itemtriage.cli study2 --refit-irt`). The seven-model API-panel fit is cached the same way
(`python3 -m itemtriage.cli api-point --refit-irt`), and so are the two Study 3 panels
(`python3 -m itemtriage.cli stronger --refit-irt`), because L-BFGS-B lands on slightly different optima
under different BLAS builds.

## Repository layout

```
itemtriage/        ingest, splits, panel passes, scorers, IRT, ranking, evaluation, report, run
routing/           risk routing of model answers
data/  results/    committed inputs and outputs
reports/ figures/  generated only
docs/              SYSTEM_DESIGN.md, ARCHITECTURE.md, DECISIONS.md, RESULTS.md, PREREG.md, PREREG_2.md,
                   PREREG_3.md, LABELS_CODE.md, related_work.md, ROADMAP.md, history/, and the three
                   diagrams as SVG and Excalidraw
examples/          20 items and two panel files for itemtriage run
scripts/           diagram generators, back-of-envelope numbers, routing README block generator
tests/             unit tests, a synthetic end-to-end test, label-isolation tests
```
