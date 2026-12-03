# itemtriage

itemtriage ranks benchmark items so experts find more errors per hour of review.

[![ci](https://github.com/shiv2077/HalluScope/actions/workflows/ci.yml/badge.svg)](../../actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)

A panel of models answers every multiple-choice item. Label-free scorers turn the answers into a risk score,
and experts read the riskiest 10% first. The study tested this against expert labels on MMLU-Redux 2.0, with
the hypotheses preregistered before any model ran (ADR-027).

<!-- headline:start -->

| review order | status | precision at 10% budget | expert-minutes per error found | model cost per 10,000 items |
|---|---|---|---|---|
| random review | baseline | 3.5% [2.9, 4.1] | 57.8 [48.4, 69.1] | none |
| local panel, confidential | confirmatory | 13.0% [9.5, 16.9] | 15.4 [11.9, 21.1] | $0 API, local 6 GB GPU |
| two API models | exploratory, post-unblinding | 17.8% [13.6, 22.2] | 11.3 [9.0, 14.7] | $3.23 |

Expert minutes assume 2 minutes per reviewed item, an assumption (sensitivity in [docs/SYSTEM_DESIGN.md](docs/SYSTEM_DESIGN.md)). The confidential panel tested here, five small local models, needs 4.1 [1.7, 8.4] more expert-minutes per error found than the API panel. A stronger self-hosted panel is untested.

MMLU-Redux 2.0 test fold, 3,380 items, 117 expert-labelled errors. Most of the global gain comes from one subject: virology holds 41 of the 117 errors. Within subjects the ranking still works: average precision 0.372 [0.271, 0.464] for the three strongest leaderboard models' confidence (leaderboard panel, Study 2), against 0.079 [0.073, 0.114] for item length.

<!-- headline:end -->

![itemtriage as a QA stage: batch scoring, human review, learning](docs/system_design.svg)

## Quick start

```bash
pip install ".[gpu]"
python3 -m itemtriage.cli run --items examples/items.jsonl --panel examples/panel.local.yaml --out run1
```

Items are JSONL, one per line. `key` is the 0-based index into `options`, so `"key": 1` below means "Nitrogen".

```json
{"schema_version": 1, "id": "chem-02", "question": "Which gas makes up most of Earth's atmosphere?", "options": ["Oxygen", "Nitrogen", "Carbon dioxide", "Argon"], "key": 1, "stratum": "chemistry"}
```

The run writes a ranked list, a review queue, a QA summary and a manifest. A rerun makes no model calls, and
API models need `confidential: false` in the panel file. [`examples/README.md`](examples/README.md) explains
the two planted wrong keys in the example set.

## Findings

- Strong panels beat weak ones at every panel size. [Study 2](docs/RESULTS.md#study-2-how-small-can-the-panel-be)
- With few models, confidence beats a vote count, because a vote leaves most of the ranking to ties.
  [Findings](docs/RESULTS.md#findings)
- The signal is real within subjects, but a global budget fills up with one bad subject.
  [Findings](docs/RESULTS.md#findings)
- Stronger models agree with flagged keys only where the key can be defended, and stay below chance on wrong
  keys. [Findings](docs/RESULTS.md#findings)
- No preregistered decision rule came out in favour: H1a and H2 failed, H4 was inconclusive on both
  benchmarks, H5 and H6 found nothing in range, and H1b could not be computed. [Results](docs/RESULTS.md)

## Limitations

- One benchmark family with few errors: MMLU-Redux, plus 300 platinum GSM8K items.
- Every human label comes from one annotator, the author.
- API-panel results are exploratory: those models ran after the test fold was unblinded.
- Coding tasks are design only.

The full list is in [docs/RESULTS.md](docs/RESULTS.md#limitations).

## More

- [docs/RESULTS.md](docs/RESULTS.md): every study number, with intervals.
  [reports/itemtriage_report.md](reports/itemtriage_report.md): the full report.
- [docs/SYSTEM_DESIGN.md](docs/SYSTEM_DESIGN.md): itemtriage as a production QA stage.
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): the study design.
  [docs/DECISIONS.md](docs/DECISIONS.md): every choice and its alternatives.
- [docs/PREREG.md](docs/PREREG.md) and [docs/PREREG_2.md](docs/PREREG_2.md): the preregistrations.
  [docs/related_work.md](docs/related_work.md): related work.
- [routing/README.md](routing/README.md): the same ranking applied to model answers.
- [CONTRIBUTING.md](CONTRIBUTING.md): reproduce every number, CI, repository layout.
- [docs/history/](docs/history/README.md): v1, a withdrawn hallucination detector.

## License

[MIT](LICENSE) © 2026 V Dinessh and Shivnarayan S.

## Authors

- itemtriage, Study 2 and routing: Shivnarayan S.
- v1, withdrawn: V Dinessh and Shivnarayan S, guided by Dr. R.I. Minu, Department of Computing Technologies,
  SRM Institute of Science and Technology.
