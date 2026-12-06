"""run_netstudy.py - channel sweep, transmitter-side baselines and real-link channel statistics (CPU only).

    python run_netstudy.py all [--workers 4] [--archive <zip>]
                                                 # every step below except links-shift, in this order
    python run_netstudy.py archive               # download (if needed) and check the LoED archive
    python run_netstudy.py pilot                 # timing of fixed builds and the cut rule -> out/pilot.json
    python run_netstudy.py links                 # real links: channel statistics, fits, other-gateway counts
    python run_netstudy.py sweep                 # channel sweep and anchors
    python run_netstudy.py baselines             # transmitter-side baselines and the Class A sensitivity
    python run_netstudy.py summarize             # summaries, criteria and fixed readings -> out/readings.md
    python run_netstudy.py figures               # maps and table sources -> out/figures/
    python run_netstudy.py manifest              # SHA-256 of every output -> out/manifest.json
    python run_netstudy.py links-shift --links-tables <json> --trace-score <json>

Every command first checks the imported packages and the input files against frozen.sha256 and inputs.sha256.
Results are cached per realization in work/cache/<fingerprint>/, so an interrupted run resumes where it stopped; a
cached result of other code, inputs or library versions is never used.  Results do not depend on the number of worker
processes.  The LoED archive is taken from --archive, else $NETSTUDY_ARCHIVE, else work/archive/ (downloaded there if
missing); its SHA-256 is checked before use.
"""
import paths

paths.single_thread_env()                        # before numpy is imported anywhere

import argparse                                  # noqa: E402
import json                                      # noqa: E402
import os                                        # noqa: E402
import platform                                  # noqa: E402
import sys                                       # noqa: E402
import time                                      # noqa: E402
import warnings                                  # noqa: E402

OUTPUTS = ["pilot.json", "sweep_realizations.csv", "anchors.csv", "sweep_cells.csv", "sweep_stats.csv",
           "baselines_realizations.csv", "baselines_summary.csv", "classA.csv", "airtime.csv", "links_channel.csv",
           "links_gefit.csv", "links_union_counts.csv", "readings.md"]


def cut():
    import pilot
    doc = pilot.load()
    if doc is None:
        why = "is missing" if pilot.load_any() is None else "was written by another code, input or library version"
        raise SystemExit(f"out/pilot.json {why}: run the pilot first (python run_netstudy.py pilot).")
    return pilot.cut_of(doc)


def archive(a):
    import links_channel
    return links_channel.ensure_archive(links_channel.archive_path(a.archive))


def step_archive(a):
    archive(a)
    print("LoED archive present, SHA-256 checked")


def step_pilot(a):
    import pilot
    doc = pilot.run()
    print(f"pilot: projection {doc['projection_core_hours']:.2f} core-hours (cap {doc['cap_core_hours']:.0f}); "
          f"cut: {', '.join(doc['cut']) or 'none'}")


def step_links(a):
    import links_channel
    import links_union_counts
    import sweep
    zp = archive(a)
    items = links_channel.run(sweep.cells_after_cut(cut()), a.workers, zp)
    links_union_counts.run(zp, items)
    print(f"links: {len(items)} links regenerated and checked; links_channel.csv, links_gefit.csv, "
          "links_union_counts.csv written")


def _sweep_rows():
    import summarize
    return summarize.read_rows(os.path.join(paths.OUT, "sweep_realizations.csv"))


def step_sweep(a):
    import sweep
    rows = sweep.run(cut(), a.workers)
    print(f"sweep: {len(rows)} realizations")


def step_baselines(a):
    import baselines
    rows, sod, ca = baselines.run(cut(), _sweep_rows(), a.workers)
    print(f"baselines: {len(rows)} rebuilt-mask rows, {len(sod)} send-on-delta rows, {len(ca)} Class A rows")


def step_summarize(a):
    import summarize
    summarize.run()
    print("summaries and readings written (out/readings.md)")


def step_figures(a):
    import figures
    figures.run()
    print("figures written (out/figures/)")


def versions():
    import matplotlib
    import numpy
    import pandas
    import scipy
    import sklearn
    return dict(python=platform.python_version(), numpy=numpy.__version__, pandas=pandas.__version__,
                scipy=scipy.__version__, sklearn=sklearn.__version__, matplotlib=matplotlib.__version__)


def manifest(folder, names):
    files = {}
    for n in names:
        fp = os.path.join(folder, n)
        if os.path.exists(fp):
            files[n] = paths.sha256_raw(fp)
    fig = os.path.join(folder, "figures")
    if os.path.isdir(fig):
        for n in sorted(os.listdir(fig)):
            files[f"figures/{n}"] = paths.sha256_raw(os.path.join(fig, n))
    doc = dict(files=files, utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), versions=versions(),
               fingerprint=paths.fingerprint(), study_package=paths.runner_note())
    if paths.runner_note() != "pinned":
        doc["WARNING"] = f"study package imported from $SIGHT_RUNNER: {paths.runner_note()}"
    pj = os.path.join(paths.OUT, "pilot.json")
    if os.path.exists(pj):
        with open(pj, encoding="utf-8") as f:
            p = json.load(f)
        doc["pilot"] = dict(projection_core_hours=p["projection_core_hours"], cut=p["cut"] or "none",
                            fingerprint=p.get("fingerprint", "none"),
                            fingerprint_matches=int(p.get("fingerprint") == paths.fingerprint()))
    sha = paths.write_text(os.path.join(folder, "manifest.json"), paths.dumps(doc))
    return sha


def step_manifest(a):
    sha = manifest(paths.OUT, OUTPUTS)
    print(f"{sha}  out/manifest.json")


def step_links_shift(a):
    import links_channel
    import links_shift
    items = links_channel.regenerate(archive(a))
    links_shift.run(items, cut(), a.links_tables, a.trace_score, workers=a.workers)
    sha = manifest(paths.OUT_LINKS, ["links_shift.csv", "links_shift_summary.csv", "links_shift_across.csv",
                                     "readings_links.md"])
    print(f"{sha}  out_links/manifest.json")


STEPS = {"archive": step_archive, "pilot": step_pilot, "links": step_links, "sweep": step_sweep, "baselines": step_baselines,
         "summarize": step_summarize, "figures": step_figures, "manifest": step_manifest}
ORDER = ["pilot", "links", "sweep", "baselines", "summarize", "figures", "manifest"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=["all", "archive"] + ORDER + ["links-shift"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--archive", help="the LoED archive (zip); default $NETSTUDY_ARCHIVE, else work/archive/ "
                                      "(downloaded there if missing)")
    ap.add_argument("--links-tables", help="links-shift only: the per-link detector tables (JSON)")
    ap.add_argument("--trace-score", help="links-shift only: the score file with the D1 table under the trace")
    a = ap.parse_args(argv)
    paths.check_frozen()
    warnings.simplefilter("ignore")
    import numpy as np
    np.seterr(all="ignore")
    if a.command == "links-shift":
        import links_shift
        links_shift.check_tables(a.links_tables, a.trace_score)
        step_links_shift(a)
        return 0
    for step in (ORDER if a.command == "all" else [a.command]):
        STEPS[step](a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
