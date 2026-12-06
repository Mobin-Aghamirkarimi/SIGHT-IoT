#!/usr/bin/env bash
# Channel sweep, transmitter-side baselines and real-link channel statistics (CPU only).
#   bash run.sh                # environment and file checks, tests, then every step in order (python run_netstudy.py all)
#   bash run.sh test           # tests only
#   bash run.sh links-shift --links-tables <json> --trace-score <json>
#                              # detectors and controllers under shifted real-link patterns (after the tables are opened)
# Environment: PYTHON (default python3), NETSTUDY_WORKERS (default 4), NETSTUDY_WORK (cache folder, default ./work),
# NETSTUDY_ARCHIVE (an existing copy of the LoED zip; default: downloaded once to $NETSTUDY_WORK/archive/, SHA-256 checked).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PYTHON:-python3}"
WORKERS="${NETSTUDY_WORKERS:-4}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export NETSTUDY_WORK="${NETSTUDY_WORK:-$HERE/work}"
if [ -n "${NETSTUDY_ARCHIVE:-}" ]; then
  export NETSTUDY_ARCHIVE="$(cd "$(dirname "$NETSTUDY_ARCHIVE")" && pwd)/$(basename "$NETSTUDY_ARCHIVE")"
fi

"$PY" -c "import numpy, pandas, scipy, sklearn, matplotlib, pytest" 2>/dev/null || {
  echo "Python packages missing: pip install -r $HERE/requirements.txt"; exit 1; }

archive() { cd "$HERE" && "$PY" run_netstudy.py archive; }
tests() { cd "$HERE" && "$PY" -m pytest tests -q -p no:cacheprovider; }

case "${1:-all}" in
  test)        archive; tests ;;
  links-shift) shift; archive; cd "$HERE" && "$PY" run_netstudy.py links-shift --workers "$WORKERS" "$@" ;;
  all)         archive; tests; cd "$HERE" && "$PY" run_netstudy.py all --workers "$WORKERS" ;;
  *)           sed -n '2,8p' "$0"; exit 1 ;;
esac
