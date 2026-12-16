"""The generated blocks of README.md. Each block sits between <!-- name:start --> and <!-- name:end --> markers and is
rebuilt from committed results by `python3 -m itemtriage.cli report`. The routing block belongs to
scripts/make_routing_block.py. Point values everywhere except the few intervals that carry the headline.
"""

from __future__ import annotations

import json
import re
import subprocess
from datetime import datetime

from . import paths
from .report import SYSTEM_NUMBERS, _cell, _load, num, pct

README = paths.ROOT / "README.md"
EXAMPLES_DOC = paths.ROOT / "examples" / "README.md"
EXAMPLE_RUN = paths.ROOT / "examples" / "output"
PLANTED = ("chem-04", "math-05")       # the planted wrong keys documented in examples/README.md
HUMAN_ROUTING = paths.ROOT / "results" / "human_agreement.md"
PREREG_2 = paths.ROOT / "docs" / "PREREG_2.md"
LETTERS = "ABCDEFGHIJ"
WORDS = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven"}


def pt(d: dict, k: int = 1) -> str:
    """A proportion as a point percentage, no interval."""
    return f"{100 * d['est']:.{k}f}%"


def to(d: dict, k: int = 1, f: float = 100, sign: bool = False) -> str:
    """The interval of d as "1.2 to 3.4"."""
    s = "+" if sign else ""
    return f"{f * d['lo']:{s}.{k}f} to {f * d['hi']:{s}.{k}f}"


def fill(text: str, name: str, body: str) -> str:
    """Replace the body between a block's markers. Raises if the markers are missing."""
    a, b = f"<!-- {name}:start -->", f"<!-- {name}:end -->"
    if a not in text or b not in text:
        raise SystemExit(f"README.md needs the {a} and {b} markers")
    i, j = text.index(a) + len(a), text.index(b)
    return text[:i] + "\n" + body.strip("\n") + "\n" + text[j:]


def _git_time(rev: str) -> datetime:
    from .evaluate import resolve_commit

    out = subprocess.run(["git", "show", "-s", "--format=%cI", resolve_commit(rev)], capture_output=True, text=True,
                         cwd=paths.ROOT)
    return datetime.fromisoformat(out.stdout.strip())


def _hours(a: datetime, b: datetime) -> float:
    return (b - a).total_seconds() / 3600


def _sources() -> dict:
    from . import calibrate, evaluate, explore, study2

    return {"n": _load(SYSTEM_NUMBERS), "E": _load(evaluate.EVAL_OUT), "X": _load(explore.OUT), "S2": _load(study2.OUT),
            "C": _load(calibrate.CAL_OUT), "H2": _load(evaluate.H2_OUT), "U": _load(paths.RESULTS / "unblinding.json"),
            "R": _load(explore.EXAMPLE_OUT), "F": _load(paths.RESULTS / "api_snapshots.json"),
            "ST": _load(paths.RESULTS / "stronger.json"), "S3": _load(paths.RESULTS / "study3.json"),
            "S4": _load(paths.RESULTS / "study4.json")}


def lede(s: dict) -> str:
    n, E, X = s["n"], s["E"], s["X"]
    m = str(n["assumptions"]["reviewer_minutes_per_item"]["value"])
    loc, rnd = n["panels"]["local panel, conf_w (confidential)"], n["panels"]["random review"]
    vir = next(r for r in X["per_subject"] if r["subject"] == "virology")
    P = E["classes"]["primary"]
    return (f"On MMLU-Redux 2.0, a confidential panel of {WORDS.get(len(E['panel']), len(E['panel']))} small local models finds an expert-labelled "
            f"error every {num(loc['expert_minutes_per_error'][m], 1)} expert-minutes, at an assumed {float(m):g} minutes per "
            f"item, against {num(rnd['expert_minutes_per_error'][m], 1)} for random review. Those intervals resample "
            f"items. With whole subjects resampled (exploratory), the panel's is {to(loc['subject_cluster']['expert_minutes_per_error'][m], 1, 1)}. "
            f"Most of that gain comes from one subject, virology, which holds {vir['positives']} of the "
            f"{P['positives']} errors.")


def requirements(s: dict) -> str:
    n = s["n"]
    a, t = n["assumptions"], n["throughput"]
    return "\n".join([
        "| Requirement | Assumed value | What it drives |", "|---|---|---|",
        f"| Batch size | {a['batch_items']['value']:,} items | calls per batch and the overnight call rate |",
        f"| Review budget | {100 * a['budget']['value']:g}% of the batch | items reviewed, and the cutoff as a batch quantile |",
        f"| Reviewer time | {a['reviewer_minutes_per_item']['value']:g} minutes per item | expert-hours per batch, the cost that "
        "matters |",
        "| Confidentiality | no retention, no training on items | local or zero-retention providers only |",
        "| Cost known before a run | a projection and a cap | the cost gate, which refuses to run over the cap |",
        "| Reproducible | every ranking from stored responses | the cache key: item hash, model snapshot, prompt |",
        f"| Turnaround | overnight, {t['overnight_hours']['value']} hours | {t['calls_per_second']:.2f} calls per second "
        f"for the API panel's {t['api_letter_calls']:,} calls. The rate limit is a configuration input |"])


def efficiency(s: dict) -> str:
    n, E, X, S2 = s["n"], s["E"], s["X"], s["S2"]
    m = str(n["assumptions"]["reviewer_minutes_per_item"]["value"])
    sens = [str(v) for v in n["assumptions"]["reviewer_minutes_per_item"]["sensitivity"]]
    rows = n["panels"]
    order = (("random review", "Random review", "baseline", "none"),
             ("local panel, conf_w (confidential)", "Local panel, confidential", "preregistered metric", "$0 API, local 6 GB GPU"),
             ("API panel, conf", "Two API models", "exploratory, post-unblinding",
              f"${n['model_cost_usd']['API panel, conf']:.2f}"))
    L = ["| Review order | Status | Precision at 10% | Expert-minutes per error found | Model cost per "
         f"{n['assumptions']['batch_items']['value']:,} items |", "|---|---|---|---|---|"]
    for key, name, status, cost in order:
        r = rows[key]
        L.append(f"| {name} | {status} | {pct(r['precision_at_10'])} | {num(r['expert_minutes_per_error'][m], 1)} | {cost} |")
    local = rows["local panel, conf_w (confidential)"]
    loc, cl = local["expert_minutes_per_error"], local["subject_cluster"]
    vir = next(r for r in X["per_subject"] if r["subject"] == "virology")
    V = X["virology_excluded"]["scorers"]
    P = E["classes"]["primary"]
    L += ["", "![Expert-minutes per error found, by review order](docs/headline_chart.svg)", "",
          f"- **Whole subjects resampled (exploratory).** The table resamples items, as preregistered. By subject, the local "
          f"panel's precision is {to(cl['precision_at_10'])}%, its expert-minutes {to(cl['expert_minutes_per_error'][m], 1, 1)}, "
          f"and its lead over length {to(E['subject_cluster']['paired_precision_diff']['conf_w-length'], sign=True)} points "
          f"(by item, {to(E['subject_cluster']['item_level_conf_w-length'], sign=True)}).",
          f"- **Cost of confidentiality, for this panel (exploratory).** The local panel needs "
          f"{num(n['cost_of_confidentiality_minutes_per_error'][m], 1)} more expert-minutes per error found than the API "
          "panel. " + _stronger(s.get("ST")),
          f"- **Most of the gain is one subject (exploratory).** Virology has {vir['items']} items. Without it, the local panel's "
          "precision falls to "
          f"{pt(V['conf_w']['precision_0.1'])}, level with the item-length control ({pt(V['length']['precision_0.1'])}).",
          f"- **Within a subject the ranking still works (exploratory).** Average precision within subjects is "
          f"{num(_cell(S2['curves']['conf']['within_subject_ap'], 'top', 3))} for the three strongest leaderboard models' "
          f"confidence, against {S2['length_control']['within_subject_ap']['est']:.3f} for item length (leaderboard panel, "
          "Study 2).",
          f"- **`run` uses plain confidence.** It reaches {pt(P['scorers']['conf']['precision_0.1'])} on the same panel. "
          "The table uses the preregistered IRT-weighted version.",
          f"- **Reviewer minutes are assumed.** At {float(sens[0]):g} or {float(sens[1]):g} minutes per item, the local "
          f"panel needs {loc[sens[0]]['est']:.1f} or {loc[sens[1]]['est']:.1f} "
          "([sensitivity table](docs/SYSTEM_DESIGN.md#6-back-of-envelope))."]
    return "\n".join(L)


def _stronger(st: dict | None) -> str:
    """One sentence on the open-weight panel (itemtriage.stronger), exploratory."""
    if st is None:
        return "A stronger self-hosted panel is untested."
    d = st["paired_precision_diff"]["openrouter:conf-local5:conf"]
    return ("Open-weight models (Llama 3.3 70B, Qwen3 235B, via OpenRouter) reach "
            f"{pt(st['scorers']['openrouter:conf']['precision_0.1'])}, {100 * d['est']:+.1f} "
            f"[{100 * d['lo']:+.1f}, {100 * d['hi']:+.1f}] points over local confidence (exploratory).")


def _code_limit(r: dict | None) -> str:
    """Limitation 5 from Study 3's test result (itemtriage.code_eval)."""
    if r is None:
        return "5. **Coding tasks are new.** Study 3 runs code in a sandbox ([PREREG_3](docs/PREREG_3.md))."
    real = r["results"]["local"]["real"]
    d = real["paired_precision_diff"]["consensus-solve_rate"]
    from .report import hypothesis

    return (f"5. **Code (Study 3).** MBPP: consensus reaches {pt(real['scorers']['consensus']['precision_0.1'])} "
            f"(base {pt(real['base_rate'])}), {100 * d['est']:+.1f} points "
            f"over solve rate: H7 {hypothesis(d)} ([PREREG_3](docs/PREREG_3.md), [RESULTS](docs/RESULTS.md)).")


def panel(s: dict) -> str:
    S2 = s["S2"]
    c = {(r["stratum"], r["k"]): r for r in S2["curves"]["disagree"]["precision_0.1"]}
    ks = (1, 3, 10)
    L = [f"Exploratory, post-unblinding. Panels of k models drawn from {S2['models']} Open LLM Leaderboard models, scored by the share of the panel "
         "that misses the key. Precision at a 10% budget on the MMLU-Redux test fold:", "",
         "| Panel | " + " | ".join(f"k = {k}" for k in ks) + " |", "|---|" + "---|" * len(ks)]
    for st, name in (("top", "strongest k"), ("random", "random k"), ("bottom", "weakest k")):
        L.append(f"| {name} | " + " | ".join(pt(c[(st, k)]) for k in ks) + " |")
    L += ["", f"All {S2['models']} models together reach {pt(c[('all', S2['models'])])}. Intervals are in "
          "[docs/RESULTS.md](docs/RESULTS.md#study-2-how-small-can-the-panel-be).", "",
          f"- **Strength matters at every size.** The weakest ten land near the length control "
          f"({pt(S2['length_control']['precision_0.1'])}).",
          f"- **Strength against size was {S2['gsm8k']['h4']['verdict']}.** The three strongest models against ten random "
          "ones could not be told apart, on the blind platinum GSM8K test or on MMLU-Redux."]
    return "\n".join(L)


def scale(s: dict) -> str:
    from . import human

    F, C, X = s["F"], s["C"], s["X"]
    b = X["budget_policy"]["all:study1_conf_w"]
    HU = human.agreement()
    kappa = next(iter(HU.values()))["kappa"]["est"] if HU else None
    L = ["From [docs/SYSTEM_DESIGN.md](docs/SYSTEM_DESIGN.md#8-failure-modes-ranked-by-what-breaks-first), section 8:", "",
         f"- **A silent model change.** In the API pass, `gpt-4o`'s backend fingerprint took "
         f"{F['gpt-4o_mc']['distinct_fingerprints']} values over {F['gpt-4o_mc']['calls']:,} calls and `gpt-4o-mini`'s "
         f"took {F['gpt-4o-mini_mc']['distinct_fingerprints']}. The manifest records the fingerprints per model.",
         f"- **Base-rate shift between batches.** A cutoff fixed on calibration data flagged "
         f"{pt(C['fixed_cutoffs']['conf_w']['0.1']['test_flag_rate'])} of test items, not 10%. The budget policy flags "
         "exactly its budget.",
         f"- **Flaws clustered by topic.** A global budget spends much of its review on virology. Per-subject budgets fix "
         f"coverage, at a cost (exploratory): precision falls from {pt(b['global_precision'])} to {pt(b['stratum_precision'])}."]
    if kappa is not None:
        L.append(f"- **Reviewer error.** A blind check agreed with the expert labels at kappa {kappa:.3f}. The fix is a "
                 "double-reviewed share, with kappa tracked per reviewer.")
    return "\n".join(L)


def method(s: dict) -> str:
    """The preregistration timing bullets, from git commit times and the recorded unblinding."""
    U, S2 = s["U"], s["S2"]
    first = subprocess.run(["git", "log", "--diff-filter=A", "--format=%H", "--", "docs/PREREG.md"], capture_output=True,
                           text=True, cwd=paths.ROOT).stdout.split()[-1]
    unblind = datetime.fromisoformat(U["first_test_evaluation_utc"])
    h1, h2 = _hours(_git_time(first), unblind), _hours(_git_time(U["prereg_commit"]), unblind)
    results = subprocess.run(["git", "log", "--diff-filter=A", "--format=%H", "--", "results/itemtriage/study2.json"],
                             capture_output=True, text=True, cwd=paths.ROOT).stdout.split()[-1]
    from .evaluate import resolve_commit

    p2 = resolve_commit(S2["prereg_commit"])  # resolved first, so p2^ and p2^:path name the current parent
    h3 = _hours(_git_time(p2), _git_time(results))
    same = _git_time(p2) == _git_time(p2 + "^") and subprocess.run(
        ["git", "cat-file", "-e", f"{p2}^:data/itemtriage/matrix/gsm8k_labels.parquet"], cwd=paths.ROOT).returncode == 0
    seen = re.search(r"\((\d+) `rejected`, (\d+) `revised`, (\d+) items\)", PREREG_2.read_text())
    L = [f"- **Preregistered, with self-recorded times.** `docs/PREREG.md` was committed {h1:.0f} hours before the first "
         f"test evaluation, and its amendment {h2:.0f} hours before (`results/itemtriage/unblinding.json`, ADR-027). "
         f"`docs/PREREG_2.md` was committed {h3:.1f} hours before the Study 2 results"
         + (", in the same second as the data commit that already held the platinum labels" if same else "") + "."
         + (f" Only the platinum `cleaning_status` counts ({seen[1]} rejected, {seen[2]} revised, "
            f"{seen[3]} items) and the text join rate had been seen by then, and no scorer had been evaluated "
            "([docs/PREREG_2.md](docs/PREREG_2.md))." if seen else "")
         + " These are the author's own commit times. The first outside timestamp is a CI run after unblinding.",
         f"- **An unblinding record.** The test fold was first evaluated on {unblind:%-d %B %Y}. Everything added after "
         "that is labelled exploratory.",
         f"- **A blind second benchmark.** Study 2's confirmatory test ran on {S2['gsm8k']['items']} platinum GSM8K items, "
         "with no choice tuned on them."]
    return "\n".join(L)


def prereg(s: dict) -> str:
    E, H2, C, S2 = s["E"], s["H2"], s["C"], s["S2"]
    P = E["classes"]["primary"]["scorers"]["conf_w"]
    c = E["h1a"]["contrasts"]
    h4g, h4m, h5 = S2["gsm8k"]["h4"], S2["h4_mmlu"], S2["h5"]
    held = {True: "held", False: "did not hold"}
    h1b = re.findall(r"\d+", E["h1b"]["reason"])
    h1b = (h1b[0], h1b[-1])
    lift_c = E["subject_cluster"]["scorers"]["conf_w"]["lift_0.1"]
    d2 = H2["result"]["paired_precision_diff"]["lr_probe-lr"]["est"]
    h6 = ". ".join(f"`{k}`: " + (f"from k = {v['crossing_k']}" if v["crossing_k"] else "no crossing in range")
                   for k, v in S2["h6"].items() if v["rows"])
    L = ["| Hypothesis, in plain words | Result | Note |", "|---|---|---|",
         f"| Precision of the local panel's ranking at a 10% budget (primary metric) | preregistered metric, no decision rule "
         f"| precision {pt(P['precision_0.1'])}, lift {num(P['lift_0.1'], 2)} (by subject, exploratory: {to(lift_c, 2, 1)}) |",
         f"| Panel confidence beats a vote count and an IRT score (H1a) | {held[E['h1a']['holds']]} | ahead of the vote by "
         f"{100 * c['conf_w-disagree']['est']:+.1f} points, interval reaching zero, and of IRT by "
         f"{100 * c['conf_w-irt_small']['est']:+.1f} |",
         f"| The ranking works against an external label set (H1b) | not computable | too few external weak labels: "
         f"{h1b[0]}, with {h1b[1]} needed |",
         f"| A hidden-state probe adds to the ranking (H2) | {held[H2['h2']['holds']]} | it changed precision by "
         f"{100 * d2:+.1f} points |",
         f"| A fixed cutoff keeps its share on new data (H3) | reported a quantity | flagged "
         f"{pt(C['fixed_cutoffs']['conf_w']['0.1']['test_flag_rate'])} of test items, not 10% |",
         f"| Three strong models beat ten random ones (H4) | {h4g['verdict']} | platinum GSM8K, confirmatory. MMLU-Redux, "
         f"exploratory: {h4m['verdict']} |",
         "| The smallest panel that keeps 80% of the full panel's precision (H5) | exploratory, reported a quantity | "
         + (f"k = {h5['smallest_k']}" if h5["smallest_k"] else "none in range") + " |",
         f"| A small-panel IRT score overtakes the vote as panels grow (H6) | exploratory, reported a quantity | {h6} |",
         *_study3_rows(s["S3"]),
         *_study4_rows(s["S4"]),
         "", "`PREREG.md` set no test against random review, so the first row is a measurement, not a verdict. No added "
         "complexity clearly won."]
    return "\n".join(L)


def _study3_rows(r: dict | None) -> list[str]:
    """H7 to H10, read by PREREG_3's rules, with paired 95% intervals."""
    if r is None:
        return []
    from .report import hypothesis

    def d(p, ls):
        return r["results"][p][ls]["paired_precision_diff"]["consensus-solve_rate"]

    def cost(ls):
        return r["confidentiality_cost"][ls]["paired_precision_diff"]["consensus_local_api-consensus_local"]

    def show(x):
        return f"{100 * x['est']:+.1f} points ({to(x, sign=True)})"

    a, b = d("local", "planted"), d("local_api", "planted")
    same = hypothesis(a) if hypothesis(a) == hypothesis(b) else f"{hypothesis(a)} (local), {hypothesis(b)} (with API)"
    return [f"| On code, consensus beats solve rate on real errors (H7) | {hypothesis(d('local', 'real'))} | "
            f"confirmatory, {show(d('local', 'real'))} |",
            f"| The same, with API models (H8) | {hypothesis(d('local_api', 'real'))} | {show(d('local_api', 'real'))} |",
            f"| The same, on planted errors (H9) | {same} | local {show(a)}, with API {show(b)}: solve rate "
            "beat consensus |" if "reversed" in same else
            f"| The same, on planted errors (H9) | {same} | local {show(a)}, with API {show(b)} |",
            f"| Cost of confidentiality on code (H10) | no decision rule | API models add {show(cost('real'))} on real errors, "
            f"{show(cost('planted'))} on planted |"]


def _study4_rows(r: dict | None) -> list[str]:
    """H11 to H13, read by PREREG_4's rules, with paired 95% intervals."""
    if r is None:
        return []
    p, h = r["results"]["primary"]["paired"], r["hypotheses"]

    def show(k):
        x = p[k]["precision_0.1"]
        return f"{100 * x['est']:+.1f} points ({to(x, sign=True)})"

    return [f"| On HLE-Verified, agreeing on one other answer beats plain disagreement (H11) | {h['H11']} | "
            f"confirmatory, {show('consensus_against_key-disagree')} |",
            f"| The same, minus the key's share (H12) | {h['H12']} | {show('hard_vs_broken-disagree')} |",
            f"| A panel beats one equal-cost verifier call (H13) | {h['H13']} | {show('matched_panel-single_verifier')} |"]


def labels_block(s: dict) -> str:
    from . import human

    HU = human.agreement()
    L = []
    if HU:
        a = next(iter(HU.values()))
        L.append(f"- **Two blind spot checks.** On {a['top']['labelled'] + a['random']['labelled']} itemtriage test items, "
                 f"a blind check agreed with the expert labels at kappa {a['kappa']['est']:.3f}.")
        m = re.search(r"\| human vs consensus \| (\d+) \| [^|]+ \| ([\d.]+) \[", HUMAN_ROUTING.read_text()) \
            if HUMAN_ROUTING.exists() else None
        if m:
            L[-1] += f" On {m[1]} routing rows, it agreed with the two-judge consensus at kappa {m[2]}."
    return "\n".join(L)


def reviewer(s: dict) -> str:
    R = s["R"]
    if R is None:
        return "Pending: run `python3 -m itemtriage.cli example`."
    opts = "  ".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(R["options"]))
    L = [f"One real flagged test item, rank {R['rank']} of {R['n_test']:,} by the local panel:", "",
         f"> **{R['subject'].replace('_', ' ')}.** {R['question']}", ">",
         f"> {opts}", ">", f"> Key: **{LETTERS[R['key_index']]}**", "",
         "| Model | Answer | Probability on the key |", "|---|---|---|"]
    for m in R["models"]:
        p = "under 0.001" if m["p_key"] < 0.001 else f"{m['p_key']:.3f}"
        L.append(f"| {m['model']} | {LETTERS[m['answer_index']]} | {p} |")
    f = R["redux_correct_answer_field"]
    ans = f" Its suggested answer field reads `{f}`, which is {LETTERS[int(f)]} as a 0-based index." if f.isdigit() else ""
    L += ["", f"MMLU-Redux's expert label: `{R['error_type']}`.{ans}"]
    return "\n".join(L)


def run_output(s: dict) -> str:
    q = EXAMPLE_RUN / "qa_summary.md"
    if not q.exists():
        return ""
    man = json.loads((EXAMPLE_RUN / "manifest.json").read_text())
    queue = [json.loads(x) for x in (EXAMPLE_RUN / "review_queue.jsonl").read_text().splitlines() if x.strip()]
    ranks = {r["id"]: r["rank"] for r in queue}
    lines = q.read_text().splitlines()
    body = lines[: next(i for i, x in enumerate(lines) if x.startswith("Reviewer verdicts"))]
    hit = [p for p in PLANTED if p in ranks]
    verdict = (f"Both planted wrong keys, `{PLANTED[0]}` and `{PLANTED[1]}`, were flagged, at ranks "
               f"{ranks[PLANTED[0]]} and {ranks[PLANTED[1]]}." if len(hit) == len(PLANTED) else
               f"Of the planted wrong keys {', '.join(f'`{p}`' for p in PLANTED)}, the run flagged "
               f"{', '.join(f'`{p}`' for p in hit) or 'none'}.")
    return "\n".join([
        "From a real run (`examples/output/qa_summary.md`, closing note left out):", "", "```text", *body, "```", "",
        f"{verdict} The run took {man['wall_seconds']:,.0f} seconds, mostly model loading and download."])


def example_outcome() -> str:
    """The measured outcome of the committed example run, for examples/README.md."""
    q = EXAMPLE_RUN / "review_queue.jsonl"
    if not q.exists():
        return "Not measured. No committed run of `panel.local.yaml` exists."
    queue = {r["id"]: r for r in (json.loads(x) for x in q.read_text().splitlines() if x.strip())}
    man = json.loads((EXAMPLE_RUN / "manifest.json").read_text())
    L = [f"Measured on one real run of `panel.local.yaml`, committed in `examples/output/`. With {man['items']} items and "
         f"a {100 * man['budget']:g}% budget, the run flags {man['flagged']} items.", ""]
    for p in PLANTED:
        r = queue.get(p)
        if r is None:
            L.append(f"- `{p}` was not flagged.")
            continue
        picks = ", ".join(f"{m['model']} picked \"{r['options'][m['answer_index']]}\"" for m in r["models"])
        L.append(f"- `{p}` was flagged at rank {r['rank']}. {picks}.")
    L += ["", "Flagging means the panel rejects the key. It does not mean the panel found the right answer, so the "
          "reviewer still decides."]
    return "\n".join(L)


def limitations(s: dict) -> str:
    X = s["X"]
    zero = [r for r in X["per_subject"] if r["positives"] == 0]
    return "\n".join([
        "1. **Most of the global gain is virology (exploratory).** Without it, the local panel is level with item length.",
        "2. **API results are exploratory.** The API models ran after the test fold was unblinded.",
        "3. **The scorer comparisons did not favour complexity** (H1a, H2 and H4 above).",
        "4. **One annotator.** Every human label, for itemtriage and routing, comes from the author.",
        _code_limit(_load(paths.RESULTS / "study3.json")),
        "6. **Two regimes.** Study 2's leaderboard models answer 5-shot by log-likelihood, unlike our local panel, so the "
        "two are never pooled.",
        "7. **Correlated models.** Leaderboard models share backbones, so k models are fewer than k independent votes.",
        f"8. **Subject splits.** {len(zero)} of {len(X['per_subject'])} test subjects contain no error, and the split was "
        "stratified by error rate.",
        "9. **MMLU is in pretraining data.** A model that memorised a wrong key agrees with it confidently."])


BLOCKS = {"lede": lede, "requirements": requirements, "efficiency": efficiency, "panel": panel,
          "scale": scale, "method": method, "prereg": prereg, "labels": labels_block, "reviewer": reviewer,
          "run": run_output, "limitations": limitations}


def render(text: str) -> str:
    s = _sources()
    if any(s[k] is None for k in ("n", "E", "X", "S2", "C", "H2", "U", "F")):
        raise SystemExit("README blocks need every results file; run the pipeline first")
    for name, fn in BLOCKS.items():
        text = fill(text, name, fn(s))
    return text


def update() -> None:
    README.write_text(render(README.read_text()))
    EXAMPLES_DOC.write_text(fill(EXAMPLES_DOC.read_text(), "outcome", example_outcome()))
