#!/usr/bin/env bash
# Robust aria2c downloader for a Hugging Face repo (real HTTP Range resume),
# with optional glob selection of files and sub-directories.
#
#   ./aria2-hf-download.sh [options] <repo_id> <dest_dir> [endpoint]
#
#   -i, --include GLOB   only fetch files matching GLOB (repeatable)
#   -e, --exclude GLOB   skip files matching GLOB (repeatable, beats --include)
#                        (-x is an accepted alias)
#   -L, --list           print the repo's files + sizes + what matches, then exit
#       --check          compare the repo against what is on disk: report
#                        CHANGED / NEW / MISSING / STALE / REMOVED, download nothing
#       --prune          also delete local copies of files removed upstream
#       --no-update-check  disable the manifest comparison (plain resume mode)
#       --revision R     branch / tag / commit id (default: main)
#       --repo-type T    model | dataset | space (default: model)
#       --no-metadata    skip the final "hf download" metadata pass
#   -h, --help           this text
#
# Globs are fnmatch, so `*` crosses `/`:
#   -i '*.gguf'              every shard at any depth
#   -i 'Q4_K_M/*'            whole sub-directory (or just: -i Q4_K_M)
#   -i 'q4_k_m,q5_k_m'       several patterns in one arg (comma separated)
#   -i 'q4_k_m' -i 'q5_k_m'  ... or repeat the flag
#   -i '*.safetensors' -e '*-*-0000[13]*'   all but shards 1 and 3
# A pattern that names a directory selects every file under it, recursively, and the
# repo's folder layout is recreated under <dest_dir> (aria2 gets dir=<dest>/<subpath>).
#
# Auto-update on every run: the current file list is fetched and compared with
# <dest_dir>/.hf-aria2-manifest.json (size + sha256/git-blob per file, written by
# gen_input.py). Files whose remote hash changed are removed locally (with their
# .aria2 control file and hf .metadata) and fetched fresh; files new upstream are
# added; unchanged files are kept. Files removed upstream are only reported unless
# --prune is given. `--check` shows the same report without touching anything.
#
# Re-runnable: interrupt it any way you like (Ctrl-C, kill -9, reboot) and start
# it again - aria2c continues from where it stopped. Each include/exclude set gets
# its own work dir, so two different selections never share one aria2.session.
set -uo pipefail

usage() {
  cat <<'USAGE'
usage: aria2-hf-download.sh [options] <repo_id> <dest_dir> [endpoint]

  -i, --include GLOB   only fetch files matching GLOB (repeatable)
  -e, --exclude GLOB   skip files matching GLOB (repeatable, beats --include;
                       -x is accepted too)
  -L, --list           print the repo's files + sizes + what matches, then exit
      --check          compare remote repo with local disk, report changes, exit
  -V, --verify-hashes[=SIZE]  hash local files to prove they match the remote
                       (default limit 1G per file; -V = every size,
                       --verify-hashes=off = compare sizes only)
      --prune          also delete local copies of files removed upstream
      --no-update-check  disable the automatic update check (plain resume mode)
      --revision R     branch / tag / commit id (default: main)
      --repo-type T    model | dataset | space (default: model)
      --no-metadata    skip the final "hf download" metadata pass
  [endpoint]           optional 3rd positional; default https://hf-mirror.com
  -c, --connections N  total connections per file (default: 16 x sources = 48;
                       set explicitly or via HF_ARIA2_CONNECTIONS to override)
      --mirror URL     extra source URL for the same file (repeatable; each source
                       adds 16 connections by default)
      --no-auto-mirror do not automatically use the default HF mirror set
  -h, --help           this text

glob rules (fnmatch; `*` also matches `/`):
  -i '*.gguf'          every shard, at any depth
  -i 'Q4_K_M/*'        a whole sub-directory   (bare '-i Q4_K_M' works too,
                       at any depth, and grabs everything below it)
  -i 'q4_k_m,q5_k_m'   several globs in one arg (comma separated)
  -i q4_k_m -i q5_k_m  ... or repeat -i / -e as often as you like
  -i 'model*' -e '*.bin'
  the repo's directory structure is recreated under <dest_dir>

automatic update check (always on):
  each run remembers every fetched file's size + content hash in
  <dest_dir>/.hf-aria2-manifest.json.  On the next run:
    CHANGED  remote hash/size differs, or the local content hash disagrees ->
             local copy (+ .aria2 + hf .metadata) is removed and refetched
    NEW      new file in the repo -> downloaded
    MISSING  local copy gone -> downloaded again
    STALE    local copy has the wrong size and no .aria2 -> refetched
    ADOPT    a file already in the dir that this tool never downloaded (copied by
             hand, `hf download`, git clone) -> checked against the remote and
             kept if unchanged; never deleted, moved aside as *.mismatch-* if it
             clearly differs
    REMOVED  file deleted upstream -> reported; local copy kept unless --prune
  HAVE     local copy complete and matching -> left alone and NOT handed to
           aria2, so re-running over a finished download is a fast no-op.
  --check prints this report without downloading; --no-update-check disables it.
  Files are matched by content hash up to 1 GiB by default (then trusted from the
  manifest while size+mtime are unchanged): -V forces hashing of every size,
  --verify-hashes=off is size-only (fastest, cannot detect a same-size change).

examples:
  aria2-hf-download.sh -L ggml-org/models                    # what is in there?
  aria2-hf-download.sh -L -i '*.gguf' ggml-org/models        # ... and what matches?
  aria2-hf-download.sh -i '*.gguf' repo/dir /nfs/models/repo/dir
  aria2-hf-download.sh -i '*.safetensors' -e '*-0000[13]*' repo /nfs/models/repo
  aria2-hf-download.sh -i 'q4_k_m,q5_k_m' -e '*imatrix*' repo /nfs/models/repo
  aria2-hf-download.sh -i 'model/int5/type3' /nfs/models/x   # one deep sub-tree
  aria2-hf-download.sh --repo-type dataset -i 'config*' my/data /nfs/data/my/data
  aria2-hf-download.sh --check repo /nfs/models/repo         # repo updated?
  aria2-hf-download.sh -V repo /nfs/models/repo             # ... by content hash
  aria2-hf-download.sh --verify-hashes=off repo /nfs/models/repo   # size-only
  aria2-hf-download.sh repo /nfs/models/repo                 # fetch/continue/update
  (endpoint is optional: the default HF source set is already used)

speed:   aria2 caps --max-connection-per-server at 16 per source host, so by
         default each of the 3 HF sources gets 16 connections = 48 total, with
         no flags needed. -c N (or HF_ARIA2_CONNECTIONS=N) overrides the total;
         --mirror URL adds another source (+16 connections).
         If a download stalls or drops connections on a high-latency link, aria2's
         --lowest-speed-limit aborts them; disabled by default
         (HF_ARIA2_LOWEST_SPEED=16K restores the old behaviour).
         A running download can be retuned without restarting:
         aria2.changeOption lowest-speed-limit=0  (via the work dir's RPC port).
resume:  re-run the identical command; aria2c continues from the .aria2 control file
         and changed files are refreshed automatically.
stop:    Ctrl-C once (or kill -TERM <runner>) - progress is kept either way.
progress:  hf-aria2-status.sh        stop from another shell: hf-aria2-stop.sh <repo_id>
USAGE
}

INCL=(); EXCL=(); POS=(); LIST=0; DO_META=1; REVISION=main; REPO_TYPE=model
CHECK=0; NO_UPDATE=0; PRUNE=0; VERIFY=""
CONNECTIONS=${HF_ARIA2_CONNECTIONS:-}; MIRRORS=(); AUTO_MIRROR=1
while [ $# -gt 0 ]; do
  case $1 in
    -i|--include)   [ $# -ge 2 ] || { echo "error: $1 needs an argument" >&2; exit 2; }; INCL+=("$2"); shift 2 ;;
    --include=*)    INCL+=("${1#*=}"); shift ;;
    -e|-x|--exclude) [ $# -ge 2 ] || { echo "error: $1 needs an argument" >&2; exit 2; }; EXCL+=("$2"); shift 2 ;;
    --exclude=*)    EXCL+=("${1#*=}"); shift ;;
    -L|--list)      LIST=1; shift ;;
    --check)        CHECK=1; shift ;;
    -V|--verify-hashes) VERIFY=all; shift ;;
    --verify-hashes=*)  VERIFY="${1#*=}"; shift ;;
    --verify-hashes)    [ $# -ge 2 ] || { echo "error: $1 needs an argument" >&2; exit 2; }; VERIFY=$2; shift 2 ;;
    --prune)        PRUNE=1; shift ;;
    --no-update-check) NO_UPDATE=1; shift ;;
    --revision)     [ $# -ge 2 ] || { echo "error: $1 needs an argument" >&2; exit 2; }; REVISION=$2; shift 2 ;;
    --revision=*)   REVISION=${1#*=}; shift ;;
    --repo-type)    [ $# -ge 2 ] || { echo "error: $1 needs an argument" >&2; exit 2; }; REPO_TYPE=$2; shift 2 ;;
    --repo-type=*)  REPO_TYPE=${1#*=}; shift ;;
    --no-metadata)  DO_META=0; shift ;;
    -c|--connections) [ $# -ge 2 ] || { echo "error: $1 needs an argument" >&2; exit 2; }; CONNECTIONS=$2; shift 2 ;;
    --connections=*) CONNECTIONS=${1#*=}; shift ;;
    --mirror|--mirrors) [ $# -ge 2 ] || { echo "error: $1 needs an argument" >&2; exit 2; }; MIRRORS+=("$2"); shift 2 ;;
    --mirror=*|--mirrors=*) MIRRORS+=("${1#*=}"); shift ;;
    --no-auto-mirror) AUTO_MIRROR=0; shift ;;
    -h|--help)      usage; exit 0 ;;
    --)             shift; while [ $# -gt 0 ]; do POS+=("$1"); shift; done ;;
    -*)             echo "error: unknown option $1" >&2; usage >&2; exit 2 ;;
    *)              POS+=("$1"); shift ;;
  esac
done

REPO=${POS[0]:-}
DEST=${POS[1]:-}
ENDPOINT=${POS[2]:-${HF_ENDPOINT:-https://hf-mirror.com}}
# aria2 aborts a connection when its speed stays below --lowest-speed-limit
# (errorCode=5 "Too slow"). On high-latency links (HF CDN is ~300 ms away from here)
# connections routinely dip below 16 KiB/s, so the default used to cut them off and
# drop the connection count from 16 to a handful -> slow downloads. 0 disables it.
LOWEST_SPEED=${HF_ARIA2_LOWEST_SPEED:-0}
ENDPOINT=${ENDPOINT%/}
[ -n "$REPO" ] || { echo "error: repo id required" >&2; usage >&2; exit 2; }
# classic slip: '<dest> <repo>' instead of '<repo> <dest>' -> the API 404 is cryptic
case $REPO in /*|./|../*|./*|*://*)
  echo "error: 1st positional must be the repo id, not a path (got '$REPO')" >&2
  echo "       correct order: $0 <repo_id> <dest_dir> [endpoint]" >&2; exit 2 ;;
esac
if [ "$LIST" != 1 ] && [ -z "$DEST" ]; then
  echo "error: destination dir required (or use -L to just list the repo)" >&2; usage >&2; exit 2
fi
case $REPO_TYPE in model|dataset|space) ;; *) echo "error: --repo-type must be model|dataset|space" >&2; exit 2 ;; esac

# --- sources and per-file connection budget ----------------------------------------
# aria2 refuses --max-connection-per-server above 16. To go higher, give it the same
# file from more than one source host (TAB separated in the input file): the limit
# applies per host. For HF we use the known mirror set (hf-mirror, huggingface, sufy).
MIRROR_LIST=()
for m in ${MIRRORS[@]+"${MIRRORS[@]}"}; do
  IFS=',' read -r -a _parts <<< "$m"
  for part in "${_parts[@]}"; do
    part=${part%/}
    [ -n "$part" ] && [ "$part" != "$ENDPOINT" ] && MIRROR_LIST+=("$part")
  done
done
if [ "$AUTO_MIRROR" = 1 ]; then
  case "$(printf '%s' "$ENDPOINT" | sed -E 's#^[a-zA-Z]+://([^/]+).*#\1#')" in
    hf-mirror.com|www.hf-mirror.com|huggingface.co|www.huggingface.co|hf-cdn.sufy.com)
      _auto_all=("https://hf-mirror.com" "https://huggingface.co" "https://hf-cdn.sufy.com")
      ;;
    *) _auto_all=("https://hf-mirror.com" "https://huggingface.co" "https://hf-cdn.sufy.com") ;;
  esac
  for _auto in ${_auto_all[@]+"${_auto_all[@]}"}; do
    [ "$_auto" = "$ENDPOINT" ] && continue
    _dup=0; for m in ${MIRROR_LIST[@]+"${MIRROR_LIST[@]}"}; do [ "$m" = "$_auto" ] && _dup=1; done
    [ "$_dup" = 0 ] && MIRROR_LIST+=("$_auto")
  done
fi
NSRC=$(( 1 + ${#MIRROR_LIST[@]} ))
MAXCONN=$(( 16 * NSRC ))
if [ -z "$CONNECTIONS" ]; then
  CONNECTIONS=$MAXCONN            # default: 16 connections per source
else
  case "$CONNECTIONS" in ''|*[!0-9]*) echo "error: -c/--connections must be a positive integer (got '$CONNECTIONS')" >&2; exit 2 ;; esac
  [ "$CONNECTIONS" -ge 1 ] || { echo "error: -c/--connections must be >= 1" >&2; exit 2; }
  if [ "$CONNECTIONS" -gt "$MAXCONN" ]; then
    echo "error: aria2 allows at most 16 connections per source host; with $NSRC source(s) the max is $MAXCONN." >&2
    echo "       add --mirror URL for another source, or use -c $MAXCONN" >&2
    exit 2
  fi
fi
PER_SRV=$(( (CONNECTIONS + NSRC - 1) / NSRC )); [ "$PER_SRV" -lt 1 ] && PER_SRV=1

# NOTE: never write "~" inside quotes - bash does not expand it there.
BASE="${HF_ARIA2_HOME:-$HOME/hf-aria2}"
TAG=$(echo "$REPO" | tr '/.' '__')
SEL_KEY="I$(IFS=,; echo "${INCL[*]:-}")X$(IFS=,; echo "${EXCL[*]:-}")@$REVISION"
if [ ${#INCL[@]} -gt 0 ] || [ ${#EXCL[@]} -gt 0 ] || [ "$REVISION" != main ] || [ "$REPO_TYPE" != model ]; then
  # keep it readable but collision-free: slug of the patterns + short hash
  SLUG=$(printf '%s' "$SEL_KEY" | tr -c 'A-Za-z0-9._-' '_' | tr -s '_' | cut -c1-28)
  HASH=$(printf '%s' "$SEL_KEY" | cksum | awk '{print $1}')
  TAG="${TAG}__${SLUG}_${HASH}"
fi
WORK="$BASE/$TAG"
INPUT="$WORK/input.txt"
SESSION="$WORK/aria2.session"
LOG="$WORK/aria2.log"

GEN=(--revision "$REVISION" --repo-type "$REPO_TYPE")
for p in ${INCL[@]+"${INCL[@]}"}; do GEN+=(--include "$p"); done
for p in ${EXCL[@]+"${EXCL[@]}"}; do GEN+=(--exclude "$p"); done
for m in ${MIRROR_LIST[@]+"${MIRROR_LIST[@]}"}; do GEN+=(--mirror "$m"); done
[ -n "$VERIFY" ] && GEN+=(--verify-hashes "$VERIFY")
[ "$NO_UPDATE" = 1 ] && GEN+=(--no-update-check)
[ "$PRUNE" = 1 ] && GEN+=(--prune)

# -L: browse and exit, nothing is created
if [ "$LIST" = 1 ]; then
  exec python3 "$BASE/gen_input.py" "$REPO" . "$ENDPOINT" - --list "${GEN[@]}"
fi
# --check: compare the repo with what is on disk, print the report, touch nothing
if [ "$CHECK" = 1 ]; then
  exec python3 "$BASE/gen_input.py" "$REPO" "$DEST" "$ENDPOINT" - --check "${GEN[@]}"
fi

mkdir -p "$DEST" "$WORK" || exit 1
[ ${#INCL[@]} -gt 0 ] && echo "include: ${INCL[*]}"
[ ${#EXCL[@]} -gt 0 ] && echo "exclude: ${EXCL[*]}"

# --- single instance per selection -------------------------------------------------
# pgrep alone is not enough: a runner sits in `sleep 15` between attempts with no
# aria2c alive, and a second invocation would happily start a competing writer (they
# then fight over the derived RPC port forever). An flock on the work dir covers that
# window; the kernel drops it when the holder dies, so crashes need no cleanup.
LOCK="$WORK/.lock"
if command -v flock >/dev/null 2>&1; then
  exec 9>"$LOCK" || { echo "[$TAG] cannot open $LOCK" >&2; exit 1; }
  if ! flock -n 9; then
    OTHER=$(cat "$WORK/runner.pid" 2>/dev/null)
    echo "[$TAG] this selection is already being downloaded (runner pid ${OTHER:-?}) - not starting a second one."
    echo "[$TAG] progress: $BASE/hf-aria2-status.sh    stop: $BASE/hf-aria2-stop.sh $REPO"
    exit 0
  fi
  echo "$$" > "$WORK/runner.pid"
fi
if PID=$(pgrep -f -- "--input-file=$INPUT" | head -1); [ -n "$PID" ]; then
  echo "[$TAG] aria2c already running (pid $PID) for $REPO - not starting a second one."
  echo "[$TAG] progress: $BASE/hf-aria2-status.sh    stop: $BASE/hf-aria2-stop.sh $REPO"
  exit 0
fi

# token: env wins, then .hf_token file; a public repo needs none
if [ -z "${HF_TOKEN:-}" ]; then
  for f in "$BASE/.hf_token" "$HOME/.hf_token"; do
    if [ -r "$f" ]; then HF_TOKEN=$(tr -d ' \t\n\r' < "$f"); break; fi
  done
fi
export HF_TOKEN="${HF_TOKEN:-}"

python3 "$BASE/gen_input.py" "$REPO" "$DEST" "$ENDPOINT" "$INPUT" "${GEN[@]}" 2>&1 | tee -a "$LOG"
[ "${PIPESTATUS[0]}" -eq 0 ] || exit 1

# fresh session file (aria2 refuses to start with a missing/empty one)
[ -f "$SESSION" ] || : > "$SESSION"

# Each download gets its own RPC port so they can all be monitored. The port is
# re-picked before every attempt: a neighbour may grab it while we sleep, and
# aria2c exits 1 ("Failed to setup RPC server") forever if we insist on it.
# `cksum` prints "<crc> <bytes>", so keep only the first field before doing math.
[ -s "$WORK/rpc.secret" ] || (umask 077; head -c 32 /dev/urandom | base64 | tr -d '=+/' | head -c 32 > "$WORK/rpc.secret")
RPC_SECRET=$(cat "$WORK/rpc.secret")
port_busy() { ss -tlnH 2>/dev/null | awk '{print $4}' | grep -Eq "[:.]${PORT}\$"; }

build_args() { # $1 = attempt number -> sets PORT and ARIAL
  local seed="$TAG" n=0
  [ "${1:-1}" -gt 1 ] && seed="$TAG.$RANDOM"   # attempt 1 stays predictable for the status script
  PORT=$(( 6800 + ( $(printf '%s' "$seed" | cksum | awk '{print $1}') % 100 ) ))
  while port_busy; do
    PORT=$(( PORT + 1 )); [ "$PORT" -gt 6999 ] && PORT=6800
    n=$(( n + 1 )); [ $n -gt 200 ] && return 1
  done
  echo "$PORT" > "$WORK/rpc.port"
  ARIAL=(
    --input-file="$INPUT"
    --continue=true
    --auto-file-renaming=false
    --allow-overwrite=false
    --split="$CONNECTIONS" --max-connection-per-server="$PER_SRV" --min-split-size=16M
    --file-allocation=none
    --max-tries=0 --retry-wait=10
    --timeout=60 --connect-timeout=30 --lowest-speed-limit="$LOWEST_SPEED"
    --disk-cache=32M
    --summary-interval=60 --console-log-level=warn
    --log="$LOG" --log-level=notice
    --save-session="$SESSION" --save-session-interval=30
    --enable-rpc --rpc-listen-all=false --rpc-listen-port="$PORT" --rpc-secret="$RPC_SECRET"
  )
  # an empty "Bearer " header can make the CDN reject the request - only send a real one
  [ -n "$HF_TOKEN" ] && ARIAL+=( --header="Authorization: Bearer $HF_TOKEN" )
  echo "[$(date '+%F %T')] connections: $CONNECTIONS total ($PER_SRV/host x $NSRC source(s): $ENDPOINT${MIRROR_LIST[*]:+ $(printf '%s ' "${MIRROR_LIST[@]}")})" | tee -a "$LOG"
  echo "[$(date '+%F %T')] rpc: 127.0.0.1:$PORT  log: $LOG"
  return 0
}

# Ctrl-C has to mean "stop for real". aria2c catches SIGINT itself (graceful
# shutdown, then a NORMAL exit code), so bash never sees a signal death and the
# retry loop below would simply launch a new aria2c 15s later -> "Ctrl-C does
# nothing". Fix: run aria2c as a background child inside a `wait` so a handler
# can stop the child AND break the loop. Progress is safe either way.
STOP=0; APID=""; MON=""
on_stop() {
  STOP=1
  echo "[$(date '+%F %T')] interrupt requested: stopping aria2c (pid ${APID:-none}), no more retries" | tee -a "$LOG"
  [ -n "$MON" ] && kill "$MON" 2>/dev/null
  [ -n "$APID" ] && kill -TERM "$APID" 2>/dev/null
  return 0
}
trap on_stop INT TERM

# aria2c with --enable-rpc does NOT exit when the downloads finish: it stays up as an
# RPC server forever (this build has no --rpc-shutdown), which is why the old runs
# looked "stuck" for hours after the last byte landed and never reached the metadata
# pass. Watch the daemon and shut it down properly once nothing is active/waiting.
watch_and_shutdown() { # $1 = rpc port, $2 = aria2c pid
  local port=$1 pid=$2 st act wai
  sleep 10                                  # let aria2 load the input file first
  while kill -0 "$pid" 2>/dev/null; do
    sleep 10
    kill -0 "$pid" 2>/dev/null || break
    st=$(curl -s -m 5 -X POST "http://127.0.0.1:$port/jsonrpc" -H 'Content-Type: application/json' \
          -d "{\"jsonrpc\":\"2.0\",\"method\":\"aria2.getGlobalStat\",\"id\":\"w\",\"params\":[\"token:$RPC_SECRET\"]}" 2>/dev/null) || continue
    act=$(sed -n 's/.*"numActive":"\([0-9]*\)".*/\1/p' <<<"$st")
    wai=$(sed -n 's/.*"numWaiting":"\([0-9]*\)".*/\1/p' <<<"$st")
    [ -z "$act" ] && continue                 # RPC not answering yet / garbled
    if [ "$act" = 0 ] && [ "$wai" = 0 ]; then
      echo "[$(date '+%F %T')] nothing left to download - shutting the RPC daemon down" | tee -a "$LOG"
      curl -s -m 5 -X POST "http://127.0.0.1:$port/jsonrpc" -H 'Content-Type: application/json' \
        -d "{\"jsonrpc\":\"2.0\",\"method\":\"aria2.shutdown\",\"id\":\"s\",\"params\":[\"token:$RPC_SECRET\"]}" >/dev/null 2>&1
      break
    fi
  done
}

# Only run aria2c when there is actually something to fetch. Files that are already
# complete must never be handed to aria2: with --allow-overwrite=false and no .aria2
# control file it aborts them with errorCode=13, and the retry loop would then spin
# forever (the "re-run over a finished download" error). gen_input.py leaves the input
# file empty in that case, so skip aria2c and go straight to the metadata pass.
NDL=$(grep -cE '^[a-zA-Z][a-zA-Z0-9+.-]*://' "$INPUT" 2>/dev/null || true); NDL=${NDL:-0}
if [ "$NDL" -eq 0 ]; then
  echo "[$(date '+%F %T')] nothing to download - every selected file is already present" | tee -a "$LOG"
  rc=0
else
rc=1
for attempt in $(seq 1 200); do
  build_args "$attempt" || { echo "[$TAG] no free RPC port in 6800-6999" >&2; rc=1; break; }
  echo "[$(date '+%F %T')] attempt #$attempt"
  aria2c "${ARIAL[@]}" & APID=$!
  watch_and_shutdown "$PORT" "$APID" 9<&- & MON=$!     # 9<&- : never let the watcher hold the lock
  while :; do
    wait "$APID" && rc=0 || rc=$?
    # wait returns >128 as soon as our handler ran; aria2c may still be alive
    if [ "$STOP" = 1 ] && kill -0 "$APID" 2>/dev/null; then continue; fi
    break
  done
  APID=""
  kill "$MON" 2>/dev/null; wait "$MON" 2>/dev/null; MON=""
  if [ "$STOP" = 1 ]; then rc=130; break; fi
  if [ $rc -eq 0 ]; then
    echo "[$(date '+%F %T')] aria2c finished OK" | tee -a "$LOG"
    break
  fi
  echo "[$(date '+%F %T')] aria2c exit=$rc, will resume in 15s (Ctrl-C to abort)" | tee -a "$LOG"
  sleep 15 & APID=$!; wait "$APID" 2>/dev/null || true; APID=""
  if [ "$STOP" = 1 ]; then rc=130; break; fi
done
fi
trap - INT TERM
rm -f "$WORK/runner.pid"

# Let `hf download` know the files are already there: it hashes them locally,
# matches the sha256 etag and only writes .cache metadata (no re-download).
# Same filters, otherwise it would "discover" the files you did not select.
if [ $rc -eq 0 ] && [ "$DO_META" = 1 ] && [ "${WRITE_HF_METADATA:-1}" = "1" ]; then
  echo "[$(date '+%F %T')] writing huggingface_hub metadata (reads files once to verify sha256)..." | tee -a "$LOG"
  HF=(env HF_HUB_DISABLE_XET=1 hf download "$REPO" --local-dir "$DEST" --revision "$REVISION")
  [ "$REPO_TYPE" != model ] && HF+=(--repo-type "$REPO_TYPE")
  # hf's own --include is plain fnmatch on the repo-relative path and does not know
  # our comma/bare-dir conveniences, so hand it exactly the files aria2 fetched.
  HFI=(); MA=(--meta-args "$INPUT.selection")
  for p in ${INCL[@]+"${INCL[@]}"}; do MA+=(-i "$p"); done
  for p in ${EXCL[@]+"${EXCL[@]}"}; do MA+=(-x "$p"); done
  while IFS= read -r -d '' a; do HFI+=("$a"); done < <(python3 "$BASE/gen_input.py" "${MA[@]}" 2>/dev/null)
  [ ${#HFI[@]} -gt 0 ] && HF+=("${HFI[@]}")
  "${HF[@]}" >> "$LOG" 2>&1 \
    && echo "[$(date '+%F %T')] metadata written" | tee -a "$LOG" \
    || echo "[$(date '+%F %T')] metadata step failed (files are still usable)" | tee -a "$LOG"
fi
