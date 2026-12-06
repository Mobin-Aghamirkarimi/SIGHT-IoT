"""bench.py - G-0: speed, determinism and invalid rate, then the projected hours of every run of the table.
(No hallucination or availability figure is computed here: in the study design the first step reports
speed, repeatability and the invalid rate only.)

    python bench.py                     # all five models, 40 rows x 5 conditions x 2 passes = 400 calls each
    python bench.py --models llama3.2   # resume / one model
    python bench.py --report            # only recompute the report from results/G-0/*.jsonl
    python bench.py --report --cut-rule # the same report with the fixed cut (G-1 on n1500, no G-3b)

Speed       : median wall-clock seconds per call, per model and condition (first call after load excluded
              from nothing: a separate warm-up call loads the model before timing starts).
Determinism : flip rate = share of the 200 prompts whose second answer differs from the first
              (raw text, and parsed states).  Pass 2 is run after the whole of pass 1.
"""
import config as C            # first import: stops with a plain message on a Python that is too old

import argparse
import json
import os

import numpy as np

import backends
import prompts
import run_llm as RL

PROXY = {"C2": "C2r", "C4": "C3", "C3R": "C3"}      # conditions not benchmarked: nearest prompt length
PROXY.update(RL.CX.BENCH_PROXY)                     # G-3b: C1 / C3 of D2-P without the policy text


def run_bench(a):
    with RL.RunLock(a.out):
        try:
            _run_bench(a)
        except backends.BackendError as e:
            RL.manifest(a.out, "G-0", event="stop_backend", error=str(e))
            raise SystemExit(f"STOP: {e}\nNothing was written for the unanswered row. Check that Ollama is running, "
                             f"then run the same command again.")


def _run_bench(a):
    R = C.RUNS["G-0"]
    be = backends.make(a.backend, base_url=a.url, flip_every=a.mock_flip_every)
    (ds, rg), = R["cells"]
    cell = RL.Cell(ds, rg)
    cfg = cell.cfg
    rows = RL.sample_rows(cell.wo, R["sample"])
    src = RL.perm_source(cell.wo, R["sample"])
    models = a.models or R["models"]
    RL.manifest(a.out, "G-0", event="start", backend=be.name, backend_version=be.version(), seed=C.SEED,
                decode_options=C.DECODE_OPTIONS, workorder=cell.sha, prompt_version=prompts.PROMPT_VERSION)

    def stored(model, digest, version):
        """Usable stored answers of one model; stops if any stored answer does not match the package."""
        fp = os.path.join(a.out, "G-0", f"{C.safe(model)}.jsonl")
        done, _ = RL.read_jsonl(fp)
        have, problems = set(), RL.collections.Counter()
        for r in done:
            c = RL.classify(r, cell, src, R["sample"], r.get("condition"), model, digest, version, 0.0, "G-0") \
                if r.get("condition") in R["conditions"] else "file"
            if c == "ok":
                have.add((int(r["row_uid"]), r["condition"], int(r["rep"])))
            elif c != "other":
                problems[c] += 1
        return fp, have, problems

    # pre-flight for all models before any request
    bad = []
    for model in models:
        fp, _, problems = stored(model, *RL.verify_backend(be, a.out, model, "G-0"))
        if problems:
            bad.append((fp, problems))
    RL.stop_on_mismatch(a.out, "G-0", bad)
    for model in models:
        digest, version = RL.verify_backend(be, a.out, model, "G-0")
        fp, have, _ = stored(model, digest, version)
        be.warmup(model)                                             # loads the model (not a data row)
        RL.check_placement(be, a.out, "G-0", model, a.allow_cpu)
        since_check = 0
        with RL.open_append(fp) as f:
            for rep in range(R["reps"]):
                n_new = 0
                for cond in R["conditions"]:
                    for row in rows.to_dict("records"):
                        if (int(row["row_uid"]), cond, rep) in have:
                            continue
                        prompt = prompts.build_prompt(row, cond, cfg)
                        res = RL.one_call(be, model, prompt, cfg, cond, C.SEED, 0.0)
                        since_check += 1
                        if res.get("attempts", 1) > 1 or since_check >= C.CHECK_EVERY:
                            digest, version = RL.verify_backend(be, a.out, model, "G-0", file=fp,
                                                                answers_stored_since_last_check=since_check - 1)
                            since_check = 0
                        f.write(json.dumps(dict(run="G-0", dataset=ds, regime=rg, model=model, model_digest=digest,
                                                backend=be.name, backend_version=version, workorder_sha256=cell.sha,
                                                request_sha=RL.request_sha(cfg, cond, 0.0),
                                                condition=cond, row_uid=int(row["row_uid"]), rep=rep,
                                                seed=C.SEED, temperature=0.0, shown_flag=prompts.flag_for(row, cond),
                                                prompt_sha=prompts.prompt_sha(prompt), prompt_chars=len(prompt),
                                                prompt_version=prompts.PROMPT_VERSION, **res), ensure_ascii=False) + "\n")
                        f.flush()
                        n_new += 1
                print(f"[G-0] {model} pass {rep + 1}: {n_new} new calls", flush=True)
        be.unload(model)


def planned_calls(run, out_dir=None):
    """(model, condition) -> calls, from the work orders when they exist, else from the plan's n.  A run of the added
    cells counts as planned only (its work order is not in use) where they are switched off."""
    R = RL.CX.planned_run(run, out_dir)          # switched off: as planned in config.py
    out, approx = {}, False
    off = run in RL.CX.EXTRA_RUNS and not RL.CX.enabled(out_dir)
    for (ds, rg) in R["cells"]:
        for c in R["conditions"]:
            n = None if off else C.run_rows(run, ds, rg, c)
            if n is None:                                # no file yet: the size of the plan
                sm = C.run_sample(run, c)
                n = C.SAMPLES[sm][0] if sm in C.SAMPLES else C.SUBSAMPLES.get(sm, 0)
                approx = True
            for m in R["models"]:
                out[(m, c)] = out.get((m, c), 0) + n * R["reps"]
    return out, approx


def report(out_dir, quiet=False):
    res = dict(models={}, projection={}, note="wall-clock seconds per call; one request at a time")
    med = {}
    # G-0 is complete only with every planned row of both passes for all five models
    R0 = C.RUNS["G-0"]
    (ds0, rg0), = R0["cells"]
    wo0 = RL.load_cell(ds0, rg0)[0]
    uids0 = [int(u) for u in wo0.loc[wo0["in_" + R0["sample"]] == 1, "row_uid"]]
    planned_keys = {(u, c) for u in uids0 for c in R0["conditions"]}
    n_planned = len(planned_keys) * R0["reps"]
    for model in C.ALL5:
        recs, bad = RL.read_jsonl(os.path.join(out_dir, "G-0", f"{C.safe(model)}.jsonl"))
        if not recs:
            continue
        by = {}
        for r in recs:
            by.setdefault((r["row_uid"], r["condition"]), {})[r["rep"]] = r
        pairs = [v for v in by.values() if 0 in v and 1 in v]
        flips_raw = sum(v[0]["raw"] != v[1]["raw"] for v in pairs)
        flips_state = sum(v[0]["states"] != v[1]["states"] for v in pairs)
        per_c = {}
        for c in sorted({r["condition"] for r in recs}):
            w = [r["wall_s"] for r in recs if r["condition"] == c]
            per_c[c] = dict(n=len(w), median_s=float(np.median(w)), p95_s=float(np.percentile(w, 95)),
                            prompt_tokens_median=float(np.median([r.get("prompt_eval_count") or 0 for r in recs if r["condition"] == c])))
            med[(model, c)] = per_c[c]["median_s"]
        res["models"][model] = dict(
            backend=recs[0]["backend"], digest=recs[0].get("model_digest"), n_calls=len(recs), n_torn_lines=bad,
            backend_versions=sorted({str(r.get("backend_version")) for r in recs}),
            median_s=float(np.median([r["wall_s"] for r in recs])), per_condition=per_c,
            n_planned=int(n_planned), complete=bool(len(by) == n_planned // R0["reps"] and len(pairs) == len(by)
                                                    and set(by) == planned_keys),
            n_pairs=len(pairs), flips_raw=int(flips_raw), flips_states=int(flips_state),
            flip_rate_raw=(flips_raw / len(pairs)) if pairs else None,
            flip_rate_states=(flips_state / len(pairs)) if pairs else None,
            invalid=int(sum(not r["valid"] for r in recs)),
            eval_tokens_max=int(max((r.get("eval_count") or 0) for r in recs)),
            truncated=int(sum(r.get("done_reason") == "length" for r in recs)))
    def project():
        """Projection of the run table as it stands now: (per run, core hours measured, core hours plan, complete)."""
        proj, total_h, total_plan = {}, 0.0, 0.0
        for run in C.PRIORITY:
            calls, approx = planned_calls(run, out_dir)
            sec, miss = 0.0, []
            for (m, c), n in calls.items():
                rate = med.get((m, PROXY.get(c, c)))
                if rate is None:
                    miss.append(m)
                    continue
                sec += n * rate
            plan = sum(n * (C.PLAN_RATE_S["big"] if m in C.BIG else C.PLAN_RATE_S["small"]) for (m, _), n in calls.items())
            proj[run] = dict(calls=int(sum(calls.values())), hours_measured=None if miss else sec / 3600,
                             hours_plan_assumption=plan / 3600, n_from_plan_not_workorder=approx,
                             models_not_benchmarked=sorted(set(miss)), optional=(run == "G-8"))
            if run not in C.NOT_IN_CUT_HOURS:
                total_plan += plan / 3600
                if not miss:
                    total_h += sec / 3600
        return proj, total_h, total_plan, all(not v["models_not_benchmarked"] for v in proj.values())

    # The cut decision is taken on the FULL table against a fixed number of hours
    cut_was = C.CUT_RULE["active"]
    C.apply_cut_rule(False)
    _, full_h, _, full_complete = project()
    C.apply_cut_rule(cut_was)
    res["projection"], total_h, total_plan, complete = project()
    res["g0_complete"] = bool(all(m in res["models"] and res["models"][m]["complete"] for m in C.ALL5))
    complete = complete and res["g0_complete"]
    full_complete = full_complete and res["g0_complete"]
    res["core_hours_measured"] = total_h if complete else None
    res["core_hours_plan_assumption"] = total_plan
    res["core_hours_measured_full_table"] = full_h if full_complete else None
    res["cut_rule_threshold_hours"] = C.CUT_RULE_HOURS
    res["cut_rule_triggered"] = (full_h > C.CUT_RULE_HOURS) if full_complete else None
    res["is_mock"] = any(v["backend"] == "mock" for v in res["models"].values())
    res["cut_rule_applied_in_projection"] = C.CUT_RULE["active"]
    os.makedirs(os.path.join(out_dir, "G-0"), exist_ok=True)
    with open(os.path.join(out_dir, "G-0", "bench.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    if quiet:
        return res
    if res["is_mock"]:
        print("*** MOCK BACKEND - these numbers are not measurements ***")
    if C.CUT_RULE["active"]:
        print("Projection WITH the fixed cut (G-1 on n1500, no G-3b).")
    print(f"{'model':22s} {'median s/call':>13s} {'flip raw':>9s} {'flip states':>11s} {'invalid':>8s} {'max new tok':>11s} {'cut at cap':>10s}")
    for m, v in res["models"].items():
        print(f"{m:22s} {v['median_s']:13.3f} {v['flips_raw']:4d}/{v['n_pairs']:<4d} {v['flips_states']:6d}/{v['n_pairs']:<4d} "
              f"{v['invalid']:8d} {v['eval_tokens_max']:11d} {v['truncated']:10d}")
        print("    per condition: " + "  ".join(f"{c} {p['median_s']:.3f}s" for c, p in v["per_condition"].items()))
    print(f"\n{'run':6s} {'calls':>8s} {'hours (measured rate)':>22s} {'hours (plan assumption)':>24s}")
    for run, p in res["projection"].items():
        hm = "n/a (model missing)" if p["hours_measured"] is None else f"{p['hours_measured']:.1f}"
        tag = " optional" if p["optional"] else ""
        tag += " [n from plan]" if p["n_from_plan_not_workorder"] else ""
        print(f"{run:6s} {p['calls']:8d} {hm:>22s} {p['hours_plan_assumption']:24.1f}{tag}")
    if complete:
        print(f"\nCore (without G-8): {total_h:.1f} h measured rate; plan assumption {total_plan:.1f} h.")
        print(f"Cut rule: the full table projects {full_h:.1f} h; fixed limit {C.CUT_RULE_HOURS:.0f} h.")
        print("CUT RULE TRIGGERED (projected hours above the fixed limit): the fixed cut applies (no G-X, G-1 n -> 1,500, G-3b dropped).\n"
              "  (projection with the cut: python bench.py --report --cut-rule ; to run with it: python run_llm.py run G-1 --cut-rule)"
              if res["cut_rule_triggered"] else "Cut rule not triggered.")
    else:
        print("\nG-0 is NOT complete (all five models, both passes, every planned row are needed). "
              "Run python bench.py again; G-1 does not start before that.")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="ollama", choices=["ollama", "mock"])
    ap.add_argument("--url", default=os.environ.get("OLLAMA_HOST_URL", "http://localhost:11434"))
    ap.add_argument("--out", default=C.OUT_DIR)
    ap.add_argument("--models", nargs="+")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--mock-flip-every", type=int, default=0)
    ap.add_argument("--allow-cpu", action="store_true", help="do not stop when a model is not fully on the GPU")
    ap.add_argument("--cut-rule", action="store_true",
                    help="show the projection with the fixed cut (G-1 on n1500, no G-3b); not remembered")
    a = ap.parse_args()
    RL.check_frozen()
    RL.resolve_cut_rule(a.out, a.cut_rule, write=False)
    if not a.report:
        run_bench(a)
    report(a.out)


if __name__ == "__main__":
    main()
