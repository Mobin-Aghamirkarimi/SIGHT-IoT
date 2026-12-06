#!/usr/bin/env bash
# Start, follow and check the follow-up runs.  The runs are started inside tmux, so they survive a closed terminal or
# a lost SSH connection.  Starting again after any stop resumes where it stopped.
#
#   ./followup.sh run      smoke test and selection, then every block in the fixed order, then scoring and one zip
#   ./followup.sh watch    attach to the running output   (detach: Ctrl-b then d)
#   ./followup.sh status   what is done, hours left, end time, hard stop
#   ./followup.sh stop     stop the run (it can be started again later)
#   ./followup.sh pack     put the follow-up results so far into one zip file
#   ./followup.sh close    close the follow-up as it stands (recorded once; no block is run afterwards)
#   ./followup.sh score    score (only when every block is complete or the follow-up is closed)
#   ./followup.sh hours    planned calls and hours of every block
set -euo pipefail
cd "$(dirname "$0")"
PY="../.venv/bin/python"
[ -x "$PY" ] || PY="python3"
SESSION="sight_followup"
MAIN_SESSION="sight"

start() {
  # Only Python processes whose script is a program of the study count as running, not the tmux server or the shell
  # of a finished shell (their command lines also name the script).
  if tmux has-session -t "=$SESSION" 2>/dev/null; then
    if ! "$PY" run_followup.py main-state --processes >/dev/null; then
      echo "The follow-up is already running. Use:  ./followup.sh watch"; exit 1
    fi
    echo "The tmux session $SESSION has finished (no program of the study runs); closing it."
    tmux kill-session -t "=$SESSION"
  fi
  # The follow-up starts only after the main study has ended and is complete and packed (what is missing is listed).
  "$PY" run_followup.py main-state || { echo "The follow-up starts only after the main study has ended and is complete and packed."; exit 1; }
  if tmux has-session -t "=$MAIN_SESSION" 2>/dev/null; then
    echo "The tmux session $MAIN_SESSION of the main study has finished (no program of it runs); closing it."
    tmux kill-session -t "=$MAIN_SESSION"
  fi
  tmux new-session -d -s "$SESSION" "$PY run_followup.py run 2>&1 | tee -a followup.log; echo; echo '[finished: press Enter to close]'; read -r _"
  echo "Started in the background. Follow it with:  ./followup.sh watch"
}

cmd="${1:-}"
case "$cmd" in
  run)     start ;;
  watch)   tmux attach -t "=$SESSION:" ;;
  status)  "$PY" run_followup.py status ;;
  stop)    tmux send-keys -t "=$SESSION:" C-c 2>/dev/null || echo "no active run" ;;
  pack)    "$PY" run_followup.py pack ;;
  close)   "$PY" run_followup.py close ;;
  score)   "$PY" run_followup.py score ;;
  hours)   "$PY" run_followup.py hours ;;
  *)       sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//' ;;
esac
