#!/bin/sh
# The executable of TycheStat.app: starts the server in the background and opens the browser.
# If TycheStat is already running, only the browser opens. The server stops by itself 5 minutes
# after the last TycheStat page in the browser was closed. Messages go to ~/Library/Logs/TycheStat.log.
RES="$(cd "$(dirname "$0")/../Resources" && pwd)"
LOG="$HOME/Library/Logs/TycheStat.log"
mkdir -p "$HOME/Library/Logs"
export PYTHONNOUSERSITE=1
export PYTHONPATH="$RES/app"
export TYCHESTAT_IDLE_EXIT=300
cd "$RES/app" || exit 1
{ echo; echo "=== $(date) TycheStat starting"; } >> "$LOG"
nohup "$RES/python/bin/python3" -m statbench >> "$LOG" 2>&1 &
PID=$!
sleep 8
if ! kill -0 "$PID" 2>/dev/null && ! grep -q "already running" "$LOG"; then
  osascript -e 'display alert "TycheStat could not start." message "See ~/Library/Logs/TycheStat.log / TycheStat を起動できませんでした。ログを確認してください。" as critical' >/dev/null 2>&1
fi
exit 0
