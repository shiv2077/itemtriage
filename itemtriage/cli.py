"""itemtriage command line.

  python3 -m itemtriage.cli ingest          download MMLU-Redux 2.0, write items and labels
  python3 -m itemtriage.cli split           freeze the subject split (refuses to change it)
  python3 -m itemtriage.cli audit-prompts   render every prompt and run the full leak guard
  python3 -m itemtriage.cli findings        write reports/phase1_findings.md
  python3 -m itemtriage.cli panel-api --pilot | --full   API panel pass (cost gate first)
  .venv/bin/python -m itemtriage.cli panel-local --pilot | --full [--models a,b]   local GPU pass
  python3 -m itemtriage.cli collect         raw responses -> panel_responses.parquet, ptrue_responses.parquet
  python3 -m itemtriage.cli pilot           apply the preregistered panel selection rule
  python3 -m itemtriage.cli score           scorers and IRT -> results/itemtriage/scores.parquet
  python3 -m itemtriage.cli evaluate        H1 on test (refuses unless PREREG is committed and clean)
  python3 -m itemtriage.cli calibrate       H3: cutoff transfer and the risk lane
  .venv/bin/python -m itemtriage.cli hidden-capture   H2 capture on the GPU
  python3 -m itemtriage.cli h2              H2 probe and contrast
  python3 -m itemtriage.cli label --annotator NAME    blind 150-item spot check
  python3 -m itemtriage.cli matrix [--download]   Study 2 response matrix (network only with --download)
  python3 -m itemtriage.cli study2 [--refit-irt]  Study 2 panels, metrics, figure (IRT refit takes hours)
  python3 -m itemtriage.cli run --items X.jsonl --panel P.yaml --out DIR [--blind] [--cache-only]   rank your own items
  python3 -m itemtriage.cli api-point [--refit-irt]  Study 1 with the API models, run after unblinding (exploratory)
  python3 -m itemtriage.cli explore         exploratory subject versus item analysis (post-unblinding)
  python3 -m itemtriage.cli report          reports/itemtriage_report.md from results JSON
"""

from __future__ import annotations

import argparse
import json
import sys


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="itemtriage.cli")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("ingest", "split", "audit-prompts", "findings", "collect", "pilot", "score", "evaluate", "calibrate",
                 "hidden-capture", "h2", "explore", "example", "report", "subjects", "stage2",
                 "code-docs", "spend"):
        sub.add_parser(name)
    st = sub.add_parser("stronger")
    st.add_argument("--refit-irt", action="store_true", help="refit the IRT of the two new panels instead of reading its cache")
    mx = sub.add_parser("matrix")
    mx.add_argument("--download", action="store_true", help="fetch lb.pickle, detail files, platinum and parameter counts")
    s2 = sub.add_parser("study2")
    s2.add_argument("--refit-irt", action="store_true", help="fit IRT for every panel that needs it (hours, 8 workers)")
    ap = sub.add_parser("api-point")
    ap.add_argument("--refit-irt", action="store_true", help="refit the seven-model stage-1 IRT instead of reading its cache")
    rn = sub.add_parser("run", help="rank any multiple-choice item set for review (docs/SYSTEM_DESIGN.md)")
    rn.add_argument("--items", required=True, help="JSONL, one item per line, schema_version 1")
    rn.add_argument("--panel", required=True, help="YAML panel file: models with provider, snapshot, prompt_version")
    rn.add_argument("--out", required=True, help="output folder; its cache makes a rerun free")
    rn.add_argument("--budget", type=float, default=0.1)
    rn.add_argument("--per-stratum", action="store_true", help="flag the top budget share of each stratum")
    rn.add_argument("--seed", type=int, default=42, help="orders items still tied at the cutoff")
    rn.add_argument("--yes", action="store_true", help="accept an API cost over the panel's ceiling")
    rn.add_argument("--blind", action="store_true", help="also write review_queue_blind.jsonl, without model answers, "
                    "probabilities, scores or ranks")
    rn.add_argument("--cache-only", action="store_true", help="make no calls; stop if a response is not cached")
    rn.add_argument("--workers", type=int, default=4, help="API calls in flight at once")
    sub.add_parser("hle-data", help="Study 4 items, labels, split and docs/LABELS_HLE.md")
    sub.add_parser("hle-pilot", help="Study 4 settings pilot on 20 dev items (API)")
    hs = sub.add_parser("hle-sample", help="Study 4 API calls; the test split needs the committed PREREG_4")
    hs.add_argument("--split", choices=("dev", "test"), required=True)
    hs.add_argument("--model", help="one panel slug; default all")
    hs.add_argument("--verify", action="store_true", help="single-verifier calls instead of panel samples")
    hm = sub.add_parser("hle-match", help="Study 4 answer clusters; uses the GPU for uncached pairs (run in .venv)")
    hm.add_argument("--split", choices=("dev", "test"), required=True)
    hm.add_argument("--cache-only", action="store_true", help="never load the verifier; stop if a pair is not cached")
    he = sub.add_parser("hle-eval", help="Study 4 evaluation; the test split needs the committed PREREG_4")
    he.add_argument("--split", choices=("dev", "test"), required=True)
    hx = sub.add_parser("hle-extras", help="Study 4 extras, exploratory: routing re-judge and an MMLU-Redux verifier")
    hx.add_argument("--sample", choices=["routing", "mmlu"], help="make one part's API calls")
    hx.add_argument("--collect", action="store_true", help="rebuild the tracked verdicts from the raw cache")
    sub.add_parser("hle-freeze", help="write prereg4_freeze.json from PREREG_4.md and the dev choices")
    sub.add_parser("filter-enrichment", help="exploratory: does keeping items that models fail concentrate broken items")
    sv = sub.add_parser("strong-verifier", help="exploratory: self-hosted gpt-oss-120b as the Study 4 single verifier")
    sv.add_argument("--sample", choices=["pilot", "hle", "mmlu"], help="make calls to the running Modal endpoint")
    sv.add_argument("--collect", action="store_true", help="rebuild the tracked verdicts from the raw cache")
    vf = sub.add_parser("verify", help="stage-2 check of a run's review queue by one API model (not confidential)")
    vf.add_argument("--out", required=True, help="a `run` output folder")
    vf.add_argument("--model", default="openai/gpt-oss-120b", help="OpenRouter model id")
    vf.add_argument("--no-reasoning", action="store_true", help="plain model, 300 output tokens")
    vf.add_argument("--yes", action="store_true", help="accept a cost over the panel's ceiling")
    cg = sub.add_parser("codegen", help="Study 3 code samples for one model (GPU for local models, API otherwise)")
    cg.add_argument("--model", required=True, help="a slug from codegen.LOCAL or codegen.API")
    ce = sub.add_parser("code-exec", help="Study 3 sandbox runs: grader checks, mutation, samples")
    ce.add_argument("what", choices=["checks", "mutation", "samples"])
    cv = sub.add_parser("code-eval", help="Study 3 evaluation; the test split needs the frozen PREREG_3")
    cv.add_argument("--split", choices=["dev", "test"], default="dev")
    al = sub.add_parser("allocate", help="exploratory cross-subject allocation (ADR-043)")
    al.add_argument("--test", action="store_true", help="evaluate the recorded validation choice on the test fold")
    lb = sub.add_parser("label")
    lb.add_argument("--annotator", required=True)
    lb.add_argument("--session", action="store_true", help="label the blinded timing session, seconds per item")
    ls = sub.add_parser("label-session", help="build a blinded timing session of 50 flagged and 50 random items")
    ls.add_argument("--annotator", required=True)
    pa = sub.add_parser("panel-api")
    g = pa.add_mutually_exclusive_group(required=True)
    g.add_argument("--pilot", action="store_true")
    g.add_argument("--full", action="store_true")
    pl = sub.add_parser("panel-local")
    g2 = pl.add_mutually_exclusive_group(required=True)
    g2.add_argument("--pilot", action="store_true")
    g2.add_argument("--full", action="store_true")
    pl.add_argument("--models", default=None, help="comma-separated slugs; default is the five local panel models")
    a = p.parse_args(argv)
    if a.cmd == "ingest":
        from . import ingest
        print(json.dumps(ingest.run(), indent=1))
    elif a.cmd == "split":
        from . import splits
        s = splits.freeze()
        print(f"split {s['sha256'][:16]}: " + ", ".join(f"{k} {len(v)} items" for k, v in s["item_ids"].items()))
    elif a.cmd == "audit-prompts":
        from . import audit
        print(json.dumps(audit.run()))
    elif a.cmd == "findings":
        from . import findings
        o = findings.run()
        print(f"wrote reports/phase1_findings.md (test primary positives {o['folds']['test']['primary']})")
    elif a.cmd == "panel-api":
        from dotenv import load_dotenv

        from . import panel_api
        load_dotenv()
        if a.pilot:
            out = panel_api.run(panel_api.pilot_ids(), "pilot")
        else:
            import pandas as pd

            from . import paths
            out = panel_api.run(sorted(pd.read_parquet(paths.ITEMS)["item_id"]), "full")
        print(json.dumps(out, indent=1, default=float))
    elif a.cmd == "collect":
        from . import collect
        print(json.dumps(collect.run()))
    elif a.cmd == "pilot":
        from . import pilot
        b = pilot.select()
        print(json.dumps({"panel": b["panel"], "replaced": b["replaced"], "stop": b["stop"]}))
    elif a.cmd == "score":
        from . import scorers
        print(json.dumps(scorers.run()))
    elif a.cmd == "evaluate":
        from . import evaluate
        o = evaluate.run()
        print(json.dumps({"h1a_holds": o["h1a"]["holds"], "deviation": o["prereg"]["deviation"]}))
    elif a.cmd == "calibrate":
        from . import calibrate
        calibrate.run()
        print("wrote results/itemtriage/calibration.json")
    elif a.cmd == "hidden-capture":
        from . import hidden
        print(json.dumps(hidden.capture()))
        hidden.features()
    elif a.cmd == "h2":
        from . import evaluate
        o = evaluate.run_h2()
        print(json.dumps({"h2_holds": o["h2"]["holds"]}))
    elif a.cmd == "label":
        from . import human
        human.run(a.annotator, session=a.session)
    elif a.cmd == "label-session":
        from . import human
        s = human.build_session(a.annotator)
        print(f"wrote {len(s['item_ids'])} items to data/itemtriage/timing_session/sample.json. Label them with "
              f"`python3 -m itemtriage.cli label --annotator {a.annotator} --session`")
    elif a.cmd == "matrix":
        from . import matrix
        if a.download:
            print(json.dumps(matrix.download()))
            print(json.dumps(matrix.fetch_params()))
        m = matrix.build()
        print(json.dumps({k: m[k] for k in ("models", "representatives", "lineages_among_representatives", "gsm8k")}))
    elif a.cmd == "study2":
        import os
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        from . import panels, study2
        if a.refit_irt:
            panels.refit_irt(panels.draw_panels(panels.representatives()), study2.test_ids())
        o = study2.run()
        print(json.dumps({"h4_gsm8k": o["gsm8k"]["h4"]["verdict"], "h4_mmlu": o["h4_mmlu"]["verdict"], "h5_k": o["h5"]["smallest_k"],
                          "h6": {k: v["crossing_k"] for k, v in o["h6"].items()}}))
    elif a.cmd == "run":
        from . import run as run_mod
        m = run_mod.run(a.items, a.panel, a.out, a.budget, a.per_stratum, a.yes, a.seed, a.blind, a.cache_only,
                        a.workers)
        print(f"{m['flagged']} of {m['items']} items flagged ({m['scorer']}, {m['policy']}), {m['calls_made']} calls, "
              f"${m['cost_usd']:.4f}. Outputs in {a.out}")
        if m["failed_items"]:
            print(f"{len(m['failed_items'])} items have no score because a call failed. Run the same command again to retry them.",
                  file=sys.stderr)
            return 1
    elif a.cmd == "api-point":
        from . import api_point
        o = api_point.run(refit=a.refit_irt)
        print(f"wrote results/itemtriage/api_point.json ({o['items']} test items)")
    elif a.cmd == "explore":
        from . import explore
        o = explore.run()
        print(f"wrote {explore.OUT.relative_to(explore.paths.ROOT)} ({o['all']['n']} test items, {o['all']['positives']} primary positives)")
        explore.reviewer_example()
    elif a.cmd == "subjects":
        from . import subjects
        o = subjects.run()
        print(f"wrote {subjects.OUT.relative_to(subjects.paths.ROOT)} ({o['items']} test items, exploratory)")
    elif a.cmd == "spend":
        from . import costs
        o = costs.api_spend()
        print(f"OpenRouter ${o['openrouter']['total']:.4f}, OpenAI Study 3 ${o['openai']['total']:.4f}; wrote results/api_spend.json")
    elif a.cmd == "stage2":
        from . import stage2
        o = stage2.run("gpt-oss-120b", "openai/gpt-oss-120b", True)
        print(f"wrote {stage2.OUT.relative_to(stage2.paths.ROOT)} ({o['queue_items']} queued items, exploratory)")
    elif a.cmd == "stronger":
        from . import stronger
        if stronger.panel_local.raw_path(stronger.SEVEN_B).exists() or stronger.panel_openrouter.raw_path("qwen3-235b", "mc").exists():
            stronger.responses()
        o = stronger.run(refit=a.refit_irt)
        print(f"wrote {stronger.OUT.relative_to(stronger.paths.ROOT)} ({o['items']} test items, exploratory)")
    elif a.cmd == "code-docs":
        from . import code_labels
        code_labels.doc()
        print("wrote docs/LABELS_CODE.md")
    elif a.cmd == "verify":
        from . import verify
        r = verify.run_queue(a.out, a.model, reasoning=not a.no_reasoning, yes=a.yes)
        print(f"{r['items']} queued items checked, {r['calls']} calls, ${r['cost_usd']:.4f}, {r['no_verdict']} without a verdict")
        if r["errors"]:
            print(f"{r['errors']} calls failed and are not cached. Run the same command again to retry them.", file=sys.stderr)
            return 1
    elif a.cmd == "codegen":
        from . import codegen
        r = codegen.run_local(a.model) if a.model in codegen.LOCAL else codegen.run_api(a.model)
        print(r)
    elif a.cmd == "code-exec":
        from . import code_data, code_exec, codegen
        items = code_data.items3()
        if a.what == "checks":
            code_exec.run_checks(items)
        elif a.what == "mutation":
            code_exec.run_mutation(items)
        else:
            code_exec.run_samples(items, codegen.collect([*codegen.LOCAL, *codegen.API]))
        print(f"{a.what}: done for {len(items)} items")
    elif a.cmd == "code-eval":
        from . import code_eval
        code_eval.run(a.split)
        print(f"wrote {(code_eval.OUT if a.split == 'test' else code_eval.DEV_OUT).relative_to(code_eval.paths.ROOT)}")
    elif a.cmd == "hle-data":
        from . import hle_labels
        print(hle_labels.run())
    elif a.cmd == "hle-pilot":
        from . import hle_panel
        print(json.dumps(hle_panel.pilot(), indent=1))
    elif a.cmd == "hle-sample":
        from . import hle_data, hle_panel
        ids = hle_data.split_ids(a.split)
        if a.verify:
            print(hle_panel.run(hle_panel.JUDGE, ids, "verify", hle_panel.JUDGE_SETTING, 1, f"{a.split}:verify"))
        else:
            for slug in [a.model] if a.model else hle_panel.PANEL:
                print(hle_panel.run(slug, ids, purpose=f"{a.split}:sample"))
    elif a.cmd == "hle-match":
        from . import gpu, hle_match
        if a.cache_only:
            print(hle_match.write(a.split))
        else:
            with gpu.GpuLock():
                print(hle_match.write(a.split, hle_match.Verifier()))
    elif a.cmd == "hle-eval":
        from . import hle_eval
        hle_eval.run(a.split)
        print(f"wrote {(hle_eval.OUT if a.split == 'test' else hle_eval.DEV_OUT).relative_to(hle_eval.paths.ROOT)}")
    elif a.cmd == "hle-extras":
        from . import study4_extras
        if a.sample:
            print(study4_extras.sample(a.sample))
        else:
            if a.collect:
                study4_extras.collect()
            study4_extras.run()
            print(f"wrote {study4_extras.OUT.relative_to(study4_extras.paths.ROOT)}")
    elif a.cmd == "filter-enrichment":
        from . import filter_enrichment
        filter_enrichment.run()
        print(f"wrote {filter_enrichment.OUT.relative_to(filter_enrichment.paths.ROOT)}")
    elif a.cmd == "strong-verifier":
        from . import hle_panel, strong_verifier
        if a.sample:
            ids = hle_panel.pilot_ids() if a.sample == "pilot" else None
            print(strong_verifier.sample("hle" if a.sample == "pilot" else a.sample, ids))
        else:
            if a.collect:
                strong_verifier.collect()
            strong_verifier.run()
            print(f"wrote {strong_verifier.OUT.relative_to(strong_verifier.paths.ROOT)}")
    elif a.cmd == "hle-freeze":
        from . import hle_eval
        print(json.dumps(hle_eval.freeze(), indent=1))
    elif a.cmd == "allocate":
        from . import allocate
        o = allocate.run(test=a.test)
        print(f"wrote {allocate.OUT.relative_to(allocate.paths.ROOT)} (chosen on validation: {o['chosen']})")
    elif a.cmd == "example":
        from . import explore
        o = explore.reviewer_example()
        print(f"wrote {explore.EXAMPLE_OUT.relative_to(explore.paths.ROOT)} ({o['item_id']}, rank {o['rank']} of {o['n_test']})")
    elif a.cmd == "report":
        from . import report
        report.write_final()
        report.update_readme()
        print("wrote reports/itemtriage_report.md, the README blocks and docs/RESULTS.md")
    elif a.cmd == "panel-local":
        from . import panel_api, panel_local
        slugs = a.models.split(",") if a.models else list(panel_local.PANEL_LOCAL)
        if a.pilot:
            ids, tag = panel_api.pilot_ids(), "pilot"
        else:
            import pandas as pd

            from . import paths
            ids, tag = sorted(pd.read_parquet(paths.ITEMS)["item_id"]), "full"
        if len(slugs) > 1:  # one process per model, so GPU memory is fully released between models
            import subprocess
            flag = "--pilot" if a.pilot else "--full"
            for slug in slugs:
                rc = subprocess.run([sys.executable, "-m", "itemtriage.cli", "panel-local", flag, "--models", slug]).returncode
                if rc:
                    return rc
        else:
            print(json.dumps(panel_local.run(slugs[0], ids, tag)), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
