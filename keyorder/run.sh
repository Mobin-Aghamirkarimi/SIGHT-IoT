#!/usr/bin/env bash
# Field-order test: asks the reversed-key requests (and the re-ask control) one at a time, in the fixed block order.
#
#   bash run.sh [--url http://localhost:11434] [--runner DIR] [--archive PATH] [--out DIR]
#               [--followup DIR] [--followup-python PY]
#
# What it does, in this order:
#   1. refuses while another run of the study is active on this machine (run_followup.py, run_llm.py, run_all.py),
#      and unless the status table of the follow-up runs shows unit F-RPs complete;
#   2. builds and checks the request files if they are not there yet (build_requests.py: the rebuilt frozen
#      prompts must equal the recorded ones of the main study);
#   3. checks the Ollama version and the five locked model digests;
#   4. runs the blocks in their fixed order; a block starts only if all of it fits before the hard stop
#      (2026-11-21T08:00Z) at 1.5 x the seconds per call measured so far; no call is sent after the hard stop;
#   5. writes one JSON line per answer to out/answers/<block>.jsonl (append only; a re-run asks only the rows
#      that have no answer yet), then prints the status and packs the answers.
# The absence of other runs is checked again before every call; the version and the digest at the start of every
# block, every 200 calls and after any retried call, before the answer is stored.  The follow-up runs may be
# restarted only after this script has exited.  Needs bash, curl and python3; jq is used
# when present.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
URL="http://localhost:11434"
RUNNER=""
ARCHIVE=""
OUT="$HERE/out"
FOLLOWUP=""
FOLLOWUP_PY=""
while [ $# -gt 0 ]; do
  case "$1" in
    --url) URL="$2"; shift 2 ;;
    --runner) RUNNER="$2"; shift 2 ;;
    --archive) ARCHIVE="$2"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    --followup) FOLLOWUP="$2"; shift 2 ;;
    --followup-python) FOLLOWUP_PY="$2"; shift 2 ;;
    *) echo "unknown argument: $1"; exit 64 ;;
  esac
done
PY="${PYTHON:-python3}"
export PYTHONDONTWRITEBYTECODE=1
CHECK_EVERY=200
ATTEMPTS=8                     # waits 3, 6, 12, 24, 48, 60, 60 s between attempts (about 3.5 min in all)
mkdir -p "$OUT/answers"
OUT="$(cd "$OUT" && pwd)"
LOG="$OUT/run.log"
say() { printf '%s %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*" | tee -a "$LOG"; }
kit() { "$PY" "$HERE/kit.py" "$@" --out "$OUT" ${RUNNER:+--runner "$RUNNER"}; }

command -v curl >/dev/null || { echo "curl is required"; exit 1; }
if command -v jq >/dev/null; then HAVE_JQ=1; else HAVE_JQ=0; fi

# one writing process per output folder
if command -v flock >/dev/null; then
  exec 9>"$OUT/.run.lock"
  flock -n 9 || { echo "Another run.sh is writing into $OUT."; exit 1; }
fi

# 1. other runs of the study
kit busy || exit 1
if ! kit followup-ready ${FOLLOWUP:+--followup "$FOLLOWUP"} ${FOLLOWUP_PY:+--followup-python "$FOLLOWUP_PY"} | tee -a "$LOG"; then
  exit 7
fi
kit busy || exit 1

# 2. request files
if [ ! -f "$OUT/requests/manifest.json" ]; then
  say "building and checking the request files"
  if ! "$PY" "$HERE/build_requests.py" --out "$OUT" ${RUNNER:+--runner "$RUNNER"} ${ARCHIVE:+--archive "$ARCHIVE"} \
       | tee -a "$LOG"; then
    say "stop: the request files could not be built"; exit 1
  fi
fi

# 3. server identity
if ! kit identity --url "$URL" | tee -a "$LOG"; then exit 2; fi
# the identity check passed, so the server runs exactly the locked version
VERSION="$(cd "$HERE" && "$PY" -c 'import study; print(study.OLLAMA_VERSION)')"
HS_EPOCH="$("$PY" "$HERE/kit.py" hardstop)"
now_s() { date +%s; }

# one server answer -> one line on stdout (finished answer with text, without the token context), else exit 1
clean() {
  if [ "$HAVE_JQ" = 1 ]; then
    jq -ce 'if type == "object" and (has("error") | not) and .done == true and (.response | type) == "string"
              and (.response | length) > 0 then del(.context) else error("not a finished answer") end' "$1" 2>/dev/null
  else
    "$PY" "$HERE/kit.py" clean "$1"
  fi
}

CODE=0
BLOCKS="$(kit blocks)"
while IFS=$'\t' read -r BID MODEL REGIME COND ORDER; do
  rc=0; kit fit --block "$BID" || rc=$?
  if [ "$rc" != 0 ]; then say "stop before block $BID (code $rc)"; CODE=$rc; break; fi
  if ! kit busy >/dev/null; then say "stop: another run of the study is active"; CODE=1; break; fi
  if ! DIGEST="$(kit identity --url "$URL" --model "$MODEL")"; then say "stop: identity check failed"; CODE=2; break; fi
  PENDING="$(kit pending --block "$BID")"
  if [ -z "$PENDING" ]; then say "$BID: complete"; continue; fi
  NTODO=$(printf '%s\n' "$PENDING" | wc -l)
  say "$BID: $NTODO calls"
  ANS="$OUT/answers/$BID.jsonl"
  TMP="$OUT/.answer.tmp"
  n=0; since=0; t_blk=$(now_s)
  while IFS=$'\t' read -r ROW PSHA RSHA; do
    REQ="$OUT/requests/$BID/$ROW.json"
    LINE=""; WALL=""; att=0; HS_HIT=0; BUSY=0
    T0="$(date +%s.%N)"
    while [ "$att" -lt "$ATTEMPTS" ]; do
      # before every call (first attempt or retry): not after the hard stop, not while another run is active
      if [ "$(now_s)" -ge "$HS_EPOCH" ]; then HS_HIT=1; break; fi
      if ! kit busy >/dev/null; then BUSY=1; break; fi
      att=$((att + 1))
      rm -f "$TMP"
      if WALL="$(curl -s --fail --max-time 300 -H 'Content-Type: application/json' --data-binary @"$REQ" \
                   -o "$TMP" -w '%{time_total}' "$URL/api/generate")" && LINE="$(clean "$TMP")" && [ -n "$LINE" ]; then
        break
      fi
      LINE=""
      if [ "$att" -lt "$ATTEMPTS" ]; then w=$((3 * 2 ** (att - 1))); [ "$w" -le 60 ] || w=60; sleep "$w"; fi
    done
    if [ "$HS_HIT" = 1 ]; then say "hard stop reached in $BID after $n calls"; CODE=5; break; fi
    if [ "$BUSY" = 1 ]; then say "stop: another run of the study became active"; CODE=1; break; fi
    if [ -z "$LINE" ]; then say "stop: no usable answer for row $ROW of $BID after $att attempts"; CODE=3; break; fi
    since=$((since + 1))
    if [ "$att" -gt 1 ] || [ "$since" -ge "$CHECK_EVERY" ]; then
      # checked before this answer is stored: after a change nothing more is written
      if ! kit busy >/dev/null; then say "stop: another run of the study became active"; CODE=1; break; fi
      if ! DIGEST="$(kit identity --url "$URL" --model "$MODEL")"; then say "stop: identity changed"; CODE=2; break; fi
      since=0
    fi
    printf '{"block":"%s","model":"%s","regime":"%s","condition":"%s","order":"%s","row_uid":%s,"prompt_sha":"%s","request_sha":"%s","model_digest":"%s","backend_version":"%s","t_start":%s,"wall_s":%s,"attempts":%s,"body":%s}\n' \
      "$BID" "$MODEL" "$REGIME" "$COND" "$ORDER" "$ROW" "$PSHA" "$RSHA" "$DIGEST" "$VERSION" "$T0" "$WALL" "$att" \
      "$LINE" >> "$ANS"
    n=$((n + 1))
    if [ "$n" = 1 ] && ! kit placement --url "$URL" --model "$MODEL"; then
      say "stop: $MODEL is not fully in GPU memory"; CODE=6; break
    fi
    if [ $((n % 500)) = 0 ]; then say "  $BID: $n / $NTODO, $(( $(now_s) - t_blk )) s"; fi
  done <<<"$PENDING"
  say "$BID: $n new answers in $(( $(now_s) - t_blk )) s"
  # release the model from GPU memory at the end of its block, as the frozen package does (not after the hard stop)
  [ "$(now_s)" -ge "$HS_EPOCH" ] || curl -s -o /dev/null --max-time 60 -H 'Content-Type: application/json' \
       --data-binary "{\"model\": \"$MODEL\", \"keep_alive\": 0}" "$URL/api/generate" || true
  [ "$CODE" = 0 ] || break
done <<<"$BLOCKS"

kit status | tee -a "$LOG"
kit pack | tee -a "$LOG"
if [ "$CODE" = 4 ] || [ "$CODE" = 5 ]; then
  say "finished at the stopping rule (code $CODE)"; exit 0
fi
exit "$CODE"
