#!/usr/bin/env bash
# Cleanly stop one HF aria2 download (runner + aria2c) so you can restart it
# with a different endpoint, e.g. hf-mirror.com.
#
#   ./hf-aria2-stop.sh <repo_id>
#
# Order matters: the runner loop restarts aria2c after 15s, so the runner must
# die first. Progress is kept in the .aria2 control file -> resume is safe.
set -uo pipefail

REPO=${1:?"repo id required, e.g. davetha/qwen3.8-flash-next-uncensored-iqr-v4"}
BASE="${HF_ARIA2_HOME:-$HOME/hf-aria2}"
TAG=$(echo "$REPO" | tr '/.' '__')
WORK="$BASE/$TAG"
INPUT="$WORK/input.txt"
[ -f "$INPUT" ] || { echo "no work dir for $REPO ($WORK)" >&2; exit 1; }

RUNNER=$(pgrep -f -- "aria2-hf-download\.sh .*${REPO//./\\.}" | head -1)
CANDS=$(pgrep -f -- "--input-file=$INPUT")
if [ -z "$RUNNER${CANDS:+x}" ]; then
  echo "[$TAG] nothing to stop"; exit 0
fi

# 1) runner first, otherwise it relaunches aria2c
if [ -n "$RUNNER" ]; then
  echo "[$TAG] stopping runner pid $RUNNER"
  kill "$RUNNER" 2>/dev/null
fi

# 2) then aria2c: ask it over RPC so the session/control file is saved cleanly
PORT=$(cat "$WORK/rpc.port" 2>/dev/null)
SEC=$(cat "$WORK/rpc.secret" 2>/dev/null)
if [ -n "$PORT" ] && [ -n "$SEC" ]; then
  curl -s -m 5 -X POST "http://127.0.0.1:$PORT/jsonrpc" -H 'Content-Type: application/json' \
    -d "{\"jsonrpc\":\"2.0\",\"id\":\"1\",\"method\":\"aria2.shutdown\",\"params\":[\"token:$SEC\"]}" >/dev/null 2>&1
fi
sleep 3
for p in $CANDS; do
  kill -0 "$p" 2>/dev/null || continue
  echo "[$TAG] aria2c pid $p still alive, sending TERM"
  kill "$p" 2>/dev/null
done
sleep 3
for p in $CANDS; do
  kill -0 "$p" 2>/dev/null && { echo "[$TAG] forcing KILL on $p"; kill -9 "$p" 2>/dev/null; }
done

if pgrep -f -- "--input-file=$INPUT" >/dev/null; then
  echo "[$TAG] STILL RUNNING - check: pgrep -af -- '--input-file=$INPUT'" >&2
  exit 1
fi
echo "[$TAG] stopped. partial file kept, resume with:"
rm -f "$WORK/runner.pid"   # only the holder may clean this; we just killed it
echo "    $BASE/aria2-hf-download.sh $REPO <dest_dir> <endpoint>"
