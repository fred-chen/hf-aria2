# hf-aria2

Resume-safe Hugging Face repo downloads with `aria2c` (real HTTP Range resume),
glob selection of files/sub-directories, and a manifest-based update check that
also recognises files placed in the target directory by other tools.

    ./aria2-hf-download.sh [options] <repo_id> <dest_dir> [endpoint]
    ./hf-aria2-status.sh                 # progress of every tracked download
    ./hf-aria2-status.sh -r               # only currently running downloads (exit 1 if none)
    ./hf-aria2-stop.sh <repo_id>         # stop one download cleanly

State lives in `~/hf-aria2/<repo_id>/` (one work dir per repo *and* per
selection): `input.txt`, `aria2.session`, `aria2.log`, `rpc.port`, `rpc.secret`.
Nothing there needs to be backed up; delete it and the next run rebuilds it.

## Files vs sub-directories (globs)

`-i/--include` and `-e/--exclude` take fnmatch globs, repeatable and
comma-separable. `*` crosses `/`, and a bare directory name selects that whole
sub-tree at any depth. The repo layout is recreated under `<dest_dir>`.

    ./aria2-hf-download.sh -L repo                          # list with sizes
    ./aria2-hf-download.sh -L -i '*.gguf' repo              # what the glob matches
    ./aria2-hf-download.sh -i '*.gguf' repo /nfs/models/repo
    ./aria2-hf-download.sh -i 'q4_k_m,q5_k_m' -e '*imatrix*' repo /nfs/models/repo
    ./aria2-hf-download.sh -i 'model/int5/type3' repo /nfs/models/repo   # one deep sub-tree
    ./aria2-hf-download.sh -e 'experimental' repo /nfs/models/repo       # drop a sub-tree

## Update check

Each run fetches the current file list and compares it with
`<dest_dir>/.hf-aria2-manifest.json` (per file: size + content hash, i.e. LFS
sha256 or git blob id, plus the repo commit):

| state | meaning | action |
|---|---|---|
| `CHANGED` | remote hash/size differs, or the local content hash disagrees | local copy removed, refetched |
| `NEW` | never seen before | downloaded |
| `MISSING` | recorded before, local copy gone | downloaded |
| `STALE` | local size wrong and no `.aria2` | refetched |
| `PARTIAL` | `.aria2` control file present | aria2 resumes it |
| `HAVE` | local copy matches the remote | kept, **not** handed to aria2 |
| `REMOVED` | gone upstream | reported, kept unless `--prune` |
| `ADOPT` | file already in the dir, not downloaded by this tool | verified and kept; moved aside as `*.mismatch-*`, never deleted |

Local files are hashed by default up to 1 GiB each (then trusted from the
manifest while size+mtime are unchanged): `-V` / `--verify-hashes` hashes every
size, `--verify-hashes=off` compares sizes only. `--check` prints the report and
touches nothing. `--no-update-check` turns the logic off.

## Slow downloads

**No flags needed for full speed.** Just run:

```sh
./aria2-hf-download.sh <repo_id> <dest_dir>
```

The default endpoint is `https://hf-mirror.com`, and the script automatically
fetches each file from all three HF sources — `hf-mirror.com`,
`huggingface.co`, `hf-cdn.sufy.com` — resolving to the same revision/commit.
`aria2c` caps `--max-connection-per-server` at **16 per source host**, so the
default is 16 × 3 = **48 connections per file** (with `--split=48`).

`-c N` / `--connections N` (or `HF_ARIA2_CONNECTIONS=N`) overrides the total;
`--mirror URL` adds another source (and another 16 connections by default);
`--no-auto-mirror` disables the automatic source set; an optional 3rd positional
can override the primary endpoint.

`hf.co`, `www.huggingface.co` and `aifasthub.com` just redirect to
`huggingface.co` and do not add independent connections. Note that every
source receives the `Authorization` header, so only add mirrors you trust
(especially for gated/private repos).

`--lowest-speed-limit` used to abort any connection that dipped below 16 KiB/s,
which on a high-latency link (HF's CDN is ~300 ms away here) repeatedly cut the
connection count down to a handful while "Too slow" aborts piled up in the log.
It is now `0` (disabled) by default; export `HF_ARIA2_LOWEST_SPEED=16K` to
restore the old behaviour. A live download can be retuned through its RPC port
(`aria2.changeOption` with `{"lowest-speed-limit":"0"}`).

Note that `https://hf-mirror.com` is only a metadata mirror: `/resolve/…`
requests are 302-redirected to Hugging Face's own CDN (`us.aws.cdn.hf.co`), so
large-file throughput comes from that CDN, not from the mirror.

## Interrupting

`Ctrl-C` once, or `kill -TERM <runner>`: the loop stops and progress is kept.
Starting a second run for the same selection is refused (`flock` on the work
dir), so re-running the identical command is always safe.

Note that `aria2c --enable-rpc` does not exit when downloads finish; the runner
watches `aria2.getGlobalStat` and issues `aria2.shutdown` itself, so a completed
download does not leave a daemon behind.

## Requirements

`aria2c`, `python3`, `flock`, `curl`, and the `hf` CLI (optional, only for the
final `.cache/huggingface` metadata pass; disable with `--no-metadata` or
`WRITE_HF_METADATA=0`). Token resolution: `$HF_TOKEN`, then `~/hf-aria2/.hf_token`, then `~/.hf_token`
(one file per line or a single line; never committed - see `.gitignore`).
