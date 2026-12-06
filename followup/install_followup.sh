#!/usr/bin/env bash
# Installs the follow-up runs next to the copy of the study package in ~/sight_run, without changing any of its
# files, then pulls the follow-up models and writes their lock.
#
#   bash followup/install_followup.sh          (from the repository clone on the server)
#   cd ~/sight_run/followup && ./followup.sh run
#
# What it does, in this order (nothing is copied or pulled unless every check before it has passed):
#   1. takes the follow-up folder at RELEASE_TAG and checks it against its MANIFEST.sha256;
#   2. checks that every file of the frozen package (version RUNNER_TAG, runner) is byte-identical in
#      ~/sight_run, so that the stored answers of the main study and the frozen code stay as they are;
#   3. refuses unless the main study has ended and is complete and packed (no Python program of the study or of the
#      follow-up runs; every planned run complete or closed; results/score/score.json; a results zip newer than it;
#      everything missing is listed) and while the follow-up runs in tmux; then closes the finished tmux instance of
#      the main study;
#   4. copies the new files into ~/sight_run/followup/ only (a changed file is replaced only while the follow-up has
#      no answer; the replaced one is kept in .before_update_<time>/); results/ and results_followup/ are not touched;
#   5. decides the disk tier once (the first tier whose new tags + 15 GB fit in the free space; below the last tier the
#      follow-up does not start) and pulls the tags of that tier (run_followup.py pull: never one of the five locked
#      tags; their digests are read before and after each pull; 3 attempts per tag);
#   6. writes results_followup/models.lock.json (run_followup.py lock);
#   7. runs the start check and prints the status table.
# It can be run again: unchanged files are skipped, pulled tags are not pulled again.
set -euo pipefail

RELEASE_TAG="${RELEASE_TAG:-HEAD}"                # git ref of the follow-up folder
RUNNER_TAG="${RUNNER_TAG:-HEAD}"                  # git ref of the study package installed in ~/sight_run
RUN_DIR="${RUN_DIR:-$HOME/sight_run}"
REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
# Dry run on a test machine: take the follow-up folder from this working tree instead of RELEASE_TAG.
SOURCE_TREE="${SOURCE_TREE:-}"
# Test machine without Ollama: SKIP_PULL=1 skips steps 5 and 6.
SKIP_PULL="${SKIP_PULL:-0}"

say() { printf '\n== %s\n' "$*"; }
die() { printf '\nSTOP: %s\nNothing more was changed in %s.\n' "$1" "$RUN_DIR" >&2; exit 1; }

[ -f "$RUN_DIR/run_llm.py" ] || die "$RUN_DIR does not hold the study package."

say "1. Follow-up folder"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
if [ -n "$SOURCE_TREE" ]; then
  SRC="$(cd "$SOURCE_TREE" && pwd)/followup"
  echo "dry run: taken from the folder $SRC"
else
  git -C "$REPO_DIR" rev-parse --verify "$RELEASE_TAG" >/dev/null 2>&1 \
    || die "ref $RELEASE_TAG is not in $REPO_DIR."
  git -C "$REPO_DIR" archive "$RELEASE_TAG" followup | tar -x -C "$TMP"
  SRC="$TMP/followup"
  echo "ref $RELEASE_TAG"
fi
[ -f "$SRC/MANIFEST.sha256" ] || die "the follow-up folder has no MANIFEST.sha256."
(cd "$SRC" && sha256sum --quiet -c MANIFEST.sha256) || die "files of the follow-up folder differ from its MANIFEST.sha256."
echo "$(wc -l < "$SRC/MANIFEST.sha256") files: SHA-256 as listed in MANIFEST.sha256"

say "2. Frozen study package in $RUN_DIR (ref $RUNNER_TAG)"
git -C "$REPO_DIR" rev-parse --verify "$RUNNER_TAG" >/dev/null 2>&1 || die "ref $RUNNER_TAG is not in $REPO_DIR."
bad=0; n=0
while IFS= read -r f; do
  rel="${f#runner/}"
  n=$((n + 1))
  if [ ! -f "$RUN_DIR/$rel" ]; then echo "  missing in $RUN_DIR: $rel"; bad=1; continue; fi
  git -C "$REPO_DIR" show "$RUNNER_TAG:$f" | cmp -s - "$RUN_DIR/$rel" || { echo "  differs: $rel"; bad=1; }
done < <(git -C "$REPO_DIR" ls-tree -r --name-only "$RUNNER_TAG" -- runner)
[ "$bad" = 0 ] || die "files of the frozen package differ (listed above)."
echo "$n files of the frozen package: byte-identical to ref $RUNNER_TAG"

say "3. Main study ended, complete and packed; no active run"
PY="$RUN_DIR/.venv/bin/python"
[ -x "$PY" ] || die "$PY not found (the Python environment of the study package)."
if command -v tmux >/dev/null 2>&1 && tmux has-session -t =sight_followup 2>/dev/null; then
  if ! SIGHT_RUNNER="$RUN_DIR" PYTHONDONTWRITEBYTECODE=1 "$PY" "$SRC/run_followup.py" main-state --processes; then
    die "the follow-up is running in tmux (session sight_followup)."
  fi
fi
# only Python processes whose script is a program of the study count as running (not the tmux server or the
# shell of a finished shell, whose command lines also name run_all.py)
SIGHT_RUNNER="$RUN_DIR" PYTHONDONTWRITEBYTECODE=1 "$PY" "$SRC/run_followup.py" main-state --main-out "$RUN_DIR/results" \
  || die "the follow-up is installed only after the main study has ended and is complete and packed (listed above)."
if command -v tmux >/dev/null 2>&1; then
  for s in sight sight_followup; do
    if tmux has-session -t "=$s" 2>/dev/null; then
      echo "the tmux session $s has finished (no program of the study runs); closing it"
      tmux kill-session -t "=$s"
    fi
  done
fi
echo "no run active"

say "4. New files into $RUN_DIR/followup/"
DEST="$RUN_DIR/followup"
ANSWERS=0
[ -d "$RUN_DIR/results_followup" ] && ANSWERS="$(find "$RUN_DIR/results_followup" -name '*.jsonl' ! -name manifest.jsonl | wc -l)"
COPY=()
while IFS= read -r f; do
  if [ ! -f "$DEST/$f" ]; then COPY+=("$f"); echo "  new      $f"
  elif ! cmp -s "$SRC/$f" "$DEST/$f"; then
    [ "$ANSWERS" = 0 ] || die "$f would change, but the follow-up already has answers. No file is changed after the first call."
    COPY+=("$f"); echo "  changed  $f"
  fi
done < <(sed 's/^[0-9a-f]*  //' "$SRC/MANIFEST.sha256"; echo MANIFEST.sha256)
BACKUP="$DEST/.before_update_$(date +%Y%m%d_%H%M%S)"
for f in ${COPY[@]+"${COPY[@]}"}; do
  if [ -f "$DEST/$f" ]; then mkdir -p "$BACKUP/$(dirname "$f")"; cp -p "$DEST/$f" "$BACKUP/$f"; fi
  mkdir -p "$DEST/$(dirname "$f")"
  cp "$SRC/$f" "$DEST/$f"
done
chmod +x "$DEST/followup.sh" "$DEST/install_followup.sh" 2>/dev/null || true
(cd "$DEST" && sha256sum --quiet -c MANIFEST.sha256) || die "the copied files differ from MANIFEST.sha256."
echo "${#COPY[@]} files copied"

cd "$DEST"
if [ "$SKIP_PULL" = 1 ]; then
  echo; echo "SKIP_PULL=1: no disk tier, no pull, no lock (test machine)"
else
  say "5. Disk tier and pull of the follow-up tags"
  # run_followup.py pull decides the disk tier once (free space in whole GiB, smallest of the Ollama model directory and
  # this folder, against the new tags of each tier + 15 GB; below the last tier it refuses), records it, then pulls.
  # A tag that cannot be pulled or has another 12-hex id is recorded once (results_followup/pull_accepted.json) and is a
  # cause of that model in the selection; a change of a locked tag of the main study stops here.
  "$PY" run_followup.py pull || die "the pull step stopped (reason above)."
  "$PY" run_followup.py lock || die "the lock of the follow-up models could not be written (see above)."
fi

say "7. Start check and status"
"$PY" run_followup.py check $([ "$SKIP_PULL" = 1 ] && echo "--backend mock")
"$PY" run_followup.py hours
[ "$SKIP_PULL" = 1 ] || "$PY" run_followup.py status

cat <<MSG

Installation finished.  Next:
  cd $DEST
  ./followup.sh run        smoke test and selection, then every block in the fixed order (in the background)
  ./followup.sh watch      follow the output (leave with Ctrl-b then d; the run goes on)
  ./followup.sh status     what is done, hours left, end time, hard stop
MSG
