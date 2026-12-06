#!/usr/bin/env bash
# Detector study on further real links (CPU only).
#   bash run.sh            # = prepare + test + validate (no table of the links is computed)
#   bash run.sh prepare    # download the LoED archive (SHA-256 checked), build links.json and the delivery files
#   bash run.sh test       # tests (synthetic delivery vectors; published simulated cells)
#   bash run.sh validate   # per-link code on the two simulated D1 cells vs their published tables (10,000 resamples)
#   bash run.sh verify     # every input against inputs_manifest.json
#   bash run.sh tables     # computes the tables of all links into $REALLINKS_OUT and prints their SHA-256
# Environment: REALLINKS_WORK (archive and delivery files; default $HOME/reallinks_work, outside the repository),
#              REALLINKS_OUT (default $REALLINKS_WORK/tables), REALLINKS_JOBS (default 4), PYTHON.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/.." && pwd)"
PY="${PYTHON:-python3}"
WORK="${REALLINKS_WORK:-$HOME/reallinks_work}"
OUT="${REALLINKS_OUT:-$WORK/tables}"
JOBS="${REALLINKS_JOBS:-4}"
case "$WORK" in /*) ;; *) WORK="$PWD/$WORK" ;; esac
case "$OUT" in /*) ;; *) OUT="$PWD/$OUT" ;; esac
ZIP="$WORK/archive/LoED_LoRaWAN_at_edge_dataset.zip"
URL="https://zenodo.org/api/records/4121430/files/LoED_LoRaWAN_at_edge_dataset.zip/content"
SHA="8960cc3ad25b8bd3c99a5d9f371b191bae25e2bd5ca8b9f0cedd5fa4452cf3f3"

"$PY" -c "import numpy, pandas, scipy, sklearn" 2>/dev/null || {
  echo "Python packages missing: pip install -r $REPO/requirements.txt"; exit 1; }
[ -s "$REPO/data/d1_series/chronic/IoT_Cleaned_ForLLM.csv" ] || {
  echo "D1 series missing: data/d1_series/chronic/IoT_Cleaned_ForLLM.csv (see data/README.md)"; exit 1; }

archive() {
  mkdir -p "$WORK/archive"
  [ -s "$ZIP" ] || curl -sS -L --fail -m 3600 -o "$ZIP" "$URL"
  echo "$SHA  $ZIP" | sha256sum -c -
}
prepare() { archive; cd "$HERE" && "$PY" run_reallinks.py links --archive "$ZIP" --work "$WORK"; }
inputs_ok() { cd "$HERE" && "$PY" run_reallinks.py verify --work "$WORK"; }

case "${1:-all}" in
  prepare)  prepare ;;
  test)     cd "$HERE" && "$PY" -m pytest tests -q -p no:cacheprovider ;;
  validate) cd "$HERE" && "$PY" run_reallinks.py validate ;;
  verify)   inputs_ok ;;
  tables)
    if ! inputs_ok >/dev/null 2>&1; then
      # rebuild the delivery files in the work folder only; the recorded links.json and manifest must not change
      archive
      tmp="$(mktemp -d)"; cp "$HERE/links.json" "$HERE/inputs_manifest.json" "$tmp/"
      (cd "$HERE" && "$PY" run_reallinks.py links --archive "$ZIP" --work "$WORK" >/dev/null)
      if ! cmp -s "$tmp/links.json" "$HERE/links.json" || ! cmp -s "$tmp/inputs_manifest.json" "$HERE/inputs_manifest.json"; then
        cp "$tmp/links.json" "$tmp/inputs_manifest.json" "$HERE/"
        echo "STOP. The rebuilt inputs differ from the recorded ones; the recorded files were put back."; exit 1
      fi
    fi
    inputs_ok
    cd "$HERE" && "$PY" run_reallinks.py tables --work "$WORK" --out "$OUT" --jobs "$JOBS" ;;
  all)      prepare; "$0" test; "$0" validate ;;
  *)        sed -n '2,10p' "$0"; exit 1 ;;
esac
