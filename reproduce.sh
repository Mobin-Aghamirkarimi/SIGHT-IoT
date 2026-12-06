#!/usr/bin/env bash
# One-command entry points of the artifact (run from any folder; outputs stay inside this folder).
#
#   bash reproduce.sh setup        # Python environment .venv from requirements.txt
#   bash reproduce.sh data         # D1 series from the downloaded source file, then the frozen inputs (SHA-256 checked)
#   bash reproduce.sh test         # test suites of every package (no GPU, no network; needs the D1 inputs of "data")
#   bash reproduce.sh quick        # CPU results that take minutes: detector tables of the simulated regimes, of the
#                                  # recorded trace and of D2-P, realisation tables (10 draws), Figs. 2-4
#   bash reproduce.sh figures      # Figs. 2-4 only (needs the recorded-trace detector table written by "quick")
#   bash reproduce.sh cpu-full     # every CPU result in full (hours; see README): 100 loss sequences, additional
#                                  # analyses, further real links, channel study (downloads the LoED archive, 398 MB)
#   bash reproduce.sh all-cpu      # setup + data + test + quick
#
# Environment: PYTHON (interpreter used to create .venv, default python3), JOBS (processes, default 2).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="$ROOT/.venv"
PY="$VENV/bin/python"
JOBS="${JOBS:-2}"
OUT="$ROOT/results/cpu"
REF="$ROOT/results/cpu_reference"
D1="$ROOT/data/d1_series"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1

need_venv() { [ -x "$PY" ] || { echo "Run 'bash reproduce.sh setup' first."; exit 1; }; }
need_data() {
  for r in burst chronic; do
    [ -s "$D1/$r/IoT_Cleaned_ForLLM.csv" ] || { echo "D1 series missing: run 'bash reproduce.sh data' (see data/README.md)."; exit 1; }
  done
}

setup() {
  "${PYTHON:-python3}" -m venv "$VENV"
  "$PY" -m pip install --quiet --upgrade pip
  "$PY" -m pip install --quiet -r "$ROOT/requirements.txt"
  "$PY" -c "import numpy, pandas, scipy, sklearn, matplotlib, pytest; print('environment ready:', numpy.__version__, pandas.__version__)"
}

data() {
  need_venv
  bash "$ROOT/data/fetch_d1.sh"
  "$PY" "$ROOT/data/derive_d1.py"
  "$PY" "$ROOT/data/prepare_inputs.py"
}

tests() {
  need_venv; need_data
  if [ ! -s "$ROOT/runner/work/workorder_greenhouse_burst.csv" ]; then
    echo "The test suites use the frozen inputs built from D1, which is not redistributed."
    echo "Run first: bash data/fetch_d1.sh && bash reproduce.sh data   (see data/README.md)"
    exit 1
  fi
  echo "== runner";        (cd "$ROOT/runner"        && "$PY" -m pytest tests -q -p no:cacheprovider)
  echo "== followup";      (cd "$ROOT/followup"      && "$PY" -m pytest tests -q -p no:cacheprovider)
  echo "== real_links";    (cd "$ROOT/real_links"    && "$PY" -m pytest tests -q -p no:cacheprovider)
  echo "== channel_study"; (cd "$ROOT/channel_study" && "$PY" -m pytest tests -q -p no:cacheprovider)
}

figures() {
  need_venv
  local trace="$OUT/detector_trace/score/score.json"
  [ -s "$trace" ] || { echo "Recorded-trace detector table missing: run 'bash reproduce.sh quick' first."; exit 1; }
  mkdir -p "$OUT/figures"
  cd "$ROOT/figures"
  "$PY" make_fig_detectors.py "$REF/realisations.json" "$trace" --out "$OUT/figures/fig_detectors" | tail -n 4
  "$PY" make_fig_sweep.py --out "$OUT/figures/fig_sweep"
  "$PY" make_fig_remedies.py --out "$OUT/figures/fig_remedies" > /dev/null
  echo "figures: $OUT/figures (Fig. 2 fig_detectors, Fig. 3 fig_sweep, Fig. 4 fig_remedies)"
}

quick() {
  need_venv; need_data
  mkdir -p "$OUT"
  echo "== detector tables of the two simulated regimes (score.py --detector)"
  (cd "$ROOT/runner" && "$PY" score.py --detector --out "$OUT/detector") | tail -n 5
  "$PY" "$ROOT/data/compare_json.py" "$OUT/detector/score/score.json" "$REF/detector_score.json"
  echo "== detector tables of D1 under the recorded trace and of D2-P (score.py --detector --with-trace)"
  (cd "$ROOT/runner" && "$PY" -c "import sys, cells_extra as CX; CX.enable(sys.argv[1])" "$OUT/detector_trace" \
     && "$PY" score.py --detector --with-trace --out "$OUT/detector_trace") | tail -n 3
  echo "== realisation tables, 10 new loss sequences per regime (quick look; the paper uses 100: cpu-full)"
  (cd "$ROOT/runner" && "$PY" realisations.py --n 10 --out "$OUT/realisations_n10") | tail -n 3
  echo "== Figs. 2-4 from the stored tables"
  (figures)
  echo "outputs: $OUT"
}

cpu_full() {
  need_venv; need_data
  mkdir -p "$OUT"
  (cd "$ROOT/runner" && "$PY" realisations.py --out "$OUT/realisations")
  (cd "$ROOT/analyses" && "$PY" reproduce.py --out "$OUT/analyses" --processes "$JOBS")
  (cd "$ROOT/real_links" && PYTHON="$PY" bash run.sh \
     && PYTHON="$PY" REALLINKS_OUT="$OUT/real_links" REALLINKS_JOBS="$JOBS" bash run.sh tables)
  (cd "$ROOT/channel_study" && PYTHON="$PY" NETSTUDY_WORKERS="$JOBS" bash run.sh)
}

case "${1:-}" in
  setup)    setup ;;
  data)     data ;;
  test)     tests ;;
  quick)    quick ;;
  figures)  figures ;;
  cpu-full) cpu_full ;;
  all-cpu)  setup; data; tests; quick ;;
  *)        sed -n '2,14p' "$0"; exit 1 ;;
esac
