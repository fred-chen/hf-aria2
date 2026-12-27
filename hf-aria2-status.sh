#!/usr/bin/env bash
# Progress of aria2-based HF downloads.
#   usage: hf-aria2-status.sh [-r|--running] [-h|--help]
# Run with sudo to get exact RPC numbers for work dirs owned by root.
set -uo pipefail

ONLY_RUNNING=0
while [ $# -gt 0 ]; do
  case $1 in
    -r|--running) ONLY_RUNNING=1; shift ;;
    -h|--help) cat <<'USAGE'
usage: hf-aria2-status.sh [-r|--running]

  (default)  show every download tracked in ~/hf-aria2 (and /root/hf-aria2)
  -r, --running  show only currently running downloads (exit 1 if none)

progress comes from aria2 RPC when available, otherwise from disk usage.
USAGE
      exit 0 ;;
    *) echo "status: unknown option $1 (try -h)" >&2; exit 2 ;;
  esac
done

BASES=("${HF_ARIA2_HOME:-$HOME/hf-aria2}" "$HOME/hf-aria2" /root/hf-aria2)
for B in "${BASES[@]}"; do
  [ -r "$B/.hf_token" ] && export HF_TOKEN="${HF_TOKEN:-$(cat "$B/.hf_token")}" && break
done

show() { # $1 = work dir
  local W=$1 IN URL REPO DIR PID PORT SEC TOT NOW
  IN=$(realpath "$W/input.txt" 2>/dev/null) || return 0
  URL=$(grep -m1 'resolve/main/' "$IN" 2>/dev/null) || return 0
  REPO=$(sed -E 's#https?://[^/]+/##; s#/resolve/main/.*##' <<<"$URL")
  DIR=$(grep -m1 -oP '(?<=^  dir=).*' "$IN")
  PID=$(pgrep -f -- "--input-file=$IN" | head -1)

  echo "repo  : $REPO"
  echo "dir   : $DIR"
  if [ -r "$IN.selection" ]; then
    python3 - "$IN.selection" <<'PY'
import json,sys
d=json.load(open(sys.argv[1]))
sel=[]
if d.get("include"): sel.append("include="+",".join(d["include"]))
if d.get("exclude"): sel.append("exclude="+",".join(d["exclude"]))
if d.get("revision") not in (None,"main"): sel.append("revision="+d["revision"])
if d.get("repo_type") not in (None,"model"): sel.append("type="+d["repo_type"])
print("select  : %s  (%s files, %.2f GiB, %s skipped)" % (" ".join(sel) or "whole repo",
      d.get("files"), (d.get("bytes") or 0)/2**30, d.get("skipped")))
PY
  fi
  echo "state : $([ -n "$PID" ] && echo "RUNNING (pid $PID)" || echo "not running")"

  # --- preferred: aria2 RPC (exact numbers) ---
  PORT=$(cat "$W/rpc.port" 2>/dev/null)
  [ -z "$PORT" ] && [ -n "$PID" ] && PORT=$(ss -tlnp 2>/dev/null | grep -m1 "pid=$PID," | grep -oP '(?<=:)\d+(?=\s)' | head -1)
  SEC=$(cat "$W/rpc.secret" 2>/dev/null)
  if [ -n "$PORT" ] && [ -n "$SEC" ] && [ -n "$PID" ]; then
    curl -s -m 5 -X POST "http://127.0.0.1:$PORT/jsonrpc" -H 'Content-Type: application/json' \
      -d "{\"jsonrpc\":\"2.0\",\"id\":\"1\",\"method\":\"aria2.tellActive\",\"params\":[\"token:$SEC\",[\"completedLength\",\"totalLength\",\"downloadSpeed\"]]}" \
    | REPO="$REPO" python3 -c '
import json,sys
d=json.load(sys.stdin)
tot=now=spd=0
for r in d.get("result",[]):
    now+=int(r["completedLength"]); tot+=int(r["totalLength"]); spd+=int(r["downloadSpeed"])
if tot:
    eta = (tot-now)/spd/3600 if spd else -1
    print("done    : %.2f GiB / %.1f GiB (%.2f%%)" % (now/2**30, tot/2**30, now/tot*100))
    print("speed   : %.1f MiB/s" % (spd/2**20))
    print("ETA     : %s" % ("stalled?" if eta < 0 else "%.1f h" % eta))
else:
    print("queue   : nothing active (all files complete or aria2 idle)")
' 2>/dev/null && { echo; return 0; }
  fi

  # --- fallback: on-disk usage ---
  TOT=$(python3 - "$REPO" <<'PY'
import json,os,sys,urllib.request
req=urllib.request.Request(f"https://huggingface.co/api/models/{sys.argv[1]}?blobs=true",
                           headers={"Authorization":f"Bearer {os.environ.get('HF_TOKEN','')}"})
try:
    print(sum(s.get("size") or 0 for s in json.load(urllib.request.urlopen(req,timeout=60))["siblings"]))
except Exception:
    print(0)
PY
)
  NOW=$(du -B1 -s --exclude='*.aria2' "$DIR" 2>/dev/null | cut -f1); NOW=${NOW:-0}
  if [ "${TOT:-0}" -gt 0 ] 2>/dev/null; then
    python3 -c "n=$NOW; t=$TOT; print(f'done    : {n/2**30:.2f} GiB / {t/2**30:.1f} GiB ({n/t*100:.2f}%)  [disk usage, RPC unavailable]'); print('ETA     : see aria2 log at $W/aria2.log')"
  else
    echo "done    : $((NOW/2**30)) GiB on disk (repo size unknown - api unreachable)"
  fi
  echo
}

# Collect candidates, dedupe by repo+dest, prefer a work dir with a live aria2.
declare -A BEST=()
for B in "${BASES[@]}"; do
  for W in "$B"/*/; do
    IN=$(realpath "$W/input.txt" 2>/dev/null) || continue
    URL=$(grep -m1 'resolve/main/' "$IN" 2>/dev/null) || continue
    REPO=$(sed -E 's#https?://[^/]+/##; s#/resolve/main/.*##' <<<"$URL")
    DIR=$(grep -m1 -oP '(?<=^  dir=).*' "$IN")
    LIVE=0
    pgrep -f -- "--input-file=$IN" >/dev/null && LIVE=1
    [ "$ONLY_RUNNING" = 1 ] && [ "$LIVE" = 0 ] && continue
    key="$REPO|$DIR|$(basename "$W")"   # per selection: two filters = two downloads
    if [ "$LIVE" = 1 ]; then
      BEST["$key"]=$W                    # live download always wins
    else
      [ -z "${BEST[$key]:-}" ] && BEST["$key"]=$W
    fi
  done
done

if [ ${#BEST[@]} -eq 0 ]; then
  if [ "$ONLY_RUNNING" = 1 ]; then
    echo "No running downloads."
    exit 1
  fi
  exit 0
fi

while IFS= read -r key; do
  [ -n "$key" ] || continue
  echo "=== ${key%%|*}"
  show "${BEST[$key]}"
done < <(printf '%s\n' "${!BEST[@]}" | sort -u)
