#!/usr/bin/env python3
"""Generate an aria2c input-file for the files of a HF repo you actually want.

usual (called by aria2-hf-download.sh):
    gen_input.py <repo_id> <dest_dir> <endpoint> <out_input_file> \
                 [-i GLOB]... [-e GLOB]... [--revision R] [--repo-type T]

browse / inspect (no download):
    gen_input.py <repo_id> --list ...        file list + what the globs match
    gen_input.py <repo_id> --check ...       compare remote with local disk

Glob rules (fnmatch, so `*` also crosses `/`):
    *.gguf            every shard, at any depth
    Q4_K_M/*          everything inside that subdir
    Q4_K_M            same, and it works at any depth (grabs the whole subtree)
    q4_k_m,q5_k_m     comma separated = several globs in one argument
    repeat --include/--exclude (-i / -e) as often as you like
Exclusion wins over inclusion. Selected files keep the repo's directory layout
under <dest_dir>, and a directory match means every file below it, recursively.

Update check
------------
A manifest at <dest_dir>/.hf-aria2-manifest.json remembers, per repo, the size
and content hash (lfs sha256, else git blob id) of every file, plus the repo
commit. Each run compares the fresh API listing against the local directory:

    changed  remote hash/size differs, or the local content hash disagrees
             -> the old local copy is removed and the file downloaded afresh
    new      never seen before -> downloaded
    missing  known before but the local copy is gone -> downloaded again
    stale    local copy exists with the wrong size and no .aria2 -> refetched
    partial  local copy + .aria2 present -> aria2 resumes it
    have     local copy is complete and matches the remote -> kept, and NOT
             handed to aria2 (which would abort it with errorCode=13)
    removed  known before but no longer in the repo -> reported; the local copy
             is kept unless --prune is passed

Files sitting in the destination that this tool never downloaded (copied by hand,
`hf download`, `git clone`, an old script) are recognised from disk alone and
skipped when they match the remote: ADOPTED in the report.

How "matches the remote" is decided (--verify-hashes):
    cached   manifest already records a verified hash and the file's size and
             mtime are unchanged -> trusted, no reading
    hash     the local file is hashed (sha256 for LFS objects, git blob sha1 for
             normal files) and compared with the remote fingerprint - the only
             way to really know a file is up to date
    size     size equality only - fast, but a same-size/different-content file
             would be mistaken for up to date
Default verification limit is 1 GiB per file (cheap, covers configs and small
binaries); `--verify-hashes=all` checks everything, `--verify-hashes=off` only
compares sizes. Files we did not create are never deleted: they are moved aside
as <name>.mismatch-<timestamp> when they clearly differ from the remote.

--check only reports and touches nothing.  --no-update-check disables the whole
manifest logic (plain resume mode).
"""
import argparse
import fnmatch
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter

API_TYPES = {"model": "models", "dataset": "datasets", "space": "spaces"}
MANIFEST_NAME = ".hf-aria2-manifest.json"
DEFAULT_VERIFY_LIMIT = os.environ.get("HF_ARIA2_VERIFY_LIMIT", "1G")


def human(n):
    if n is None:
        return "?"
    x = float(n)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if x < 1024 or unit == "TiB":
            return f"{x:.0f}{unit}" if unit == "B" else f"{x:.2f}{unit}"
        x /= 1024
    return f"{x:.2f}TiB"


def die(msg):
    sys.exit(f"gen_input.py: {msg}")


def list_files(repo_id, endpoint, token, repo_type, revision):
    api = f"{endpoint.rstrip('/')}/api/{API_TYPES[repo_type]}/{repo_id}?blobs=true&revision={urllib.parse.quote(revision)}"
    req = urllib.request.Request(api, headers={"Authorization": f"Bearer {token}"} if token else {})
    try:
        return json.load(urllib.request.urlopen(req, timeout=60))
    except urllib.error.HTTPError as err:
        hint = {401: "repo is gated/private -> check HF_TOKEN or accept its license",
                403: "forbidden -> check HF_TOKEN or accept its license",
                404: "no such repo/revision -> typo in repo id, or it was renamed/deleted"}.get(err.code, "")
        if endpoint.rstrip("/") != "https://huggingface.co":
            # mirrors sometimes have no /api - the listing can still come from upstream
            try:
                data = list_files(repo_id, "https://huggingface.co", token, repo_type, revision)
                print(f"note: {endpoint} returned HTTP {err.code}, used huggingface.co for the file list")
                return data
            except Exception:
                die(f"{api} -> HTTP {err.code} {err.reason}. {hint}")
        die(f"{api} -> HTTP {err.code} {err.reason}. {hint}")
    except Exception as err:
        die(f"{api} -> {err}. check proxy/VPN/DNS (curl -I {endpoint})")


def expands(pats):
    out = []
    for pat in pats:
        for piece in pat.split(","):
            piece = piece.strip()
            while piece.startswith("./"):        # './q4/*' -> 'q4/*'
                piece = piece[2:]
            if piece:
                out.append(piece)
    return out


def selected(path, pats):
    """True if `path` matches any glob.

    Patterns are tried against the path *and* against every suffix that starts at
    a directory boundary, so a bare folder name means "that folder, at any depth":
      Q4_K_M      ->  quant/Q4_K_M/model.safetensors
      Q4_K_M/*    ->  quant/Q4_K_M/model.safetensors
      *.gguf      ->  a/b/c/shard.gguf        (fnmatch `*` crosses `/`)
    """
    base = os.path.basename(path)
    starts = [path] + [path[i + 1:] for i, c in enumerate(path) if c == "/"]
    for p in pats:
        q = p.rstrip("/")
        for cand in starts:
            if fnmatch.fnmatch(cand, p):
                return True
            if q and (cand == q or cand.startswith(q + "/")):
                return True      # "Q4_K_M" behaves like "Q4_K_M/*"
        if fnmatch.fnmatch(base, p):
            return True
    return False


def fingerprint(sib):
    """Content identity of a repo file: lfs sha256 when LFS, else git blob id."""
    lfs = sib.get("lfs") or {}
    return str(lfs.get("sha256") or sib.get("blobId") or "")


def fingerprint_kind(sib):
    """Which hash the fingerprint is, so local files can be hashed the same way."""
    return "sha256" if (sib.get("lfs") or {}).get("sha256") else "gitblob"


def hash_file(path, kind):
    """Hash a local file the way Hugging Face identifies it (None on error).

    LFS objects are plain sha256 of the bytes; ordinary git files are sha1 over
    the git blob header plus content - exactly what the API reports as blobId.
    """
    try:
        size = os.path.getsize(path)
        h = hashlib.sha1(f"blob {size}\0".encode()) if kind == "gitblob" else hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(4 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


def parse_size(text):
    """'64M'/'1G'/'500000' -> bytes; 'all'/'' -> None (no limit); 'off'/'0' -> -1."""
    t = str(text).strip().lower()
    if t in ("", "all", "yes", "true", "on"):
        return None
    if t in ("0", "off", "no", "none"):
        return -1
    mult, num = 1, t
    for suf, m in (("kib", 1024), ("mib", 1024**2), ("gib", 1024**3), ("tib", 1024**4),
                   ("kb", 1000), ("mb", 1000**2), ("gb", 1000**3), ("tb", 1000**4),
                   ("k", 1024), ("m", 1024**2), ("g", 1024**3), ("t", 1024**4)):
        if t.endswith(suf):
            mult, num = m, t[: -len(suf)]
            break
    try:
        return max(0, int(float(num.strip()) * mult))
    except ValueError:
        die(f"bad --verify-hashes value {text!r} (use 64M / 1G / all / off)")


def drop_local(dest, path):
    """Remove a local copy plus everything that claims it is complete/resumable."""
    local = os.path.join(dest, path)
    meta_dir = os.path.join(dest, ".cache", "huggingface", "download")
    targets = [local, local + ".aria2",
               os.path.join(meta_dir, path + ".metadata"),
               os.path.join(meta_dir, path + ".lock")]
    removed = False
    for t in targets:
        try:
            os.remove(t)
            removed = True
        except (FileNotFoundError, IsADirectoryError, PermissionError):
            pass
    return removed


def set_aside(dest, path):
    """Move a file we did not create aside instead of deleting it. Returns new path."""
    src = os.path.join(dest, path)
    dst = f"{src}.mismatch-{time.strftime('%Y%m%d-%H%M%S')}"
    try:
        os.replace(src, dst)
    except OSError:
        return None
    for extra in (path + ".aria2",):          # drop stale resume metadata too
        try:
            os.remove(os.path.join(dest, extra))
        except OSError:
            pass
    return dst


def save_json(path, obj):
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=1, sort_keys=True)
    os.replace(tmp, path)


def load_manifest(path):
    try:
        with open(path) as fh:
            man = json.load(fh)
    except Exception:
        man = None
    if not isinstance(man, dict) or not isinstance(man.get("repos"), dict):
        man = {"version": 1, "repos": {}}
    return man


def classify(a, s, old, verify_mode, verify_limit):
    """Decide what must happen to one repo file. Returns a dict (see report_plan)."""
    path = s["rfilename"]
    size = s.get("size") or 0
    sha = fingerprint(s)
    kind = fingerprint_kind(s)
    local = os.path.join(a.dest_dir, path)
    ctl = local + ".aria2"
    rec = {"st": "?", "s": s, "old": old, "size": size, "sha": sha,
           "how": None, "adopted": old is None and os.path.exists(local), "why": ""}
    exists = os.path.exists(local)

    if old and (str(old.get("sha") or "") != sha or int(old.get("size") or -1) != size):
        rec.update(st="changed", why="remote differs from the recorded copy")
        return rec
    if not exists:
        rec.update(st="new" if not old else "missing")
        return rec
    if os.path.exists(ctl):
        rec.update(st="partial")
        return rec
    if os.path.getsize(local) != size:
        rec.update(st="stale",
                   why=f"local size {os.path.getsize(local)} != remote {size}")
        return rec

    # size matches: is the content actually the remote content?
    mtime = None
    try:
        mtime = os.stat(local).st_mtime_ns
    except OSError:
        pass
    # A file we already proved identical earlier stays trusted while its size and
    # mtime are unchanged - no matter what the current size limit is, so a single
    # `-V` pass over huge shards keeps paying off on later default runs.
    if (verify_mode != "off" and old and old.get("verified")
            and str(old.get("sha") or "") == sha and int(old.get("size") or -1) == size
            and old.get("mtime_ns") == mtime):
        rec.update(st="have", how="cached", mtime_ns=mtime)
        return rec
    if verify_mode != "off" and (verify_limit is None or size <= verify_limit):
        got = hash_file(local, kind)
        if got is not None and got.lower() == sha.lower():
            rec.update(st="have", how="hash", verified=True, mtime_ns=mtime)
        elif got is not None:
            rec.update(st="changed", how="hash",
                       why=f"local content differs (local {kind} {got[:12]} != remote {sha[:12]})")
        else:
            rec.update(st="have", how="size", why="local file unreadable, trusted by size")
    else:
        rec.update(st="have", how="size")
    return rec


def report_plan(a, actions, removed, commit_changed, old_commit, commit_now):
    counts = Counter(x["st"] for x in actions)
    n_hash = sum(1 for x in actions if x.get("how") == "hash")
    n_size = sum(1 for x in actions if x.get("how") == "size")
    n_cache = sum(1 for x in actions if x.get("how") == "cached")
    n_adopt = sum(1 for x in actions if x.get("adopted"))

    if commit_changed:
        print(f"update: remote repo changed: commit {old_commit[:12]} -> {commit_now[:12]}")
    elif old_commit:
        print(f"update: remote commit unchanged ({commit_now[:12]})")
    elif a.check:
        print("update: no previous manifest - comparing against the files on disk now")
    else:
        print("update: no previous manifest - first run, hashes recorded now")

    summary = ", ".join(f"{counts.get(k, 0)} {k}"
                        for k in ("changed", "new", "missing", "stale", "partial", "have"))
    if removed:
        summary += f", {len(removed)} removed"
    print(f"update: {summary}")
    print(f"update: matched by: {n_hash} content hash, {n_cache} cached check, {n_size} size only"
          f" | {n_adopt} file(s) were already in the directory, not downloaded by this tool")
    if n_size:
        print("update:   note: 'size only' cannot spot a same-size content change; "
              "--verify-hashes=all hashes every file, --verify-hashes=off is size-only")
    for x in actions:
        st, s, old, size, sha = x["st"], x["s"], x["old"], x["size"], x["sha"]
        path = s["rfilename"]
        if st == "have":
            if x.get("adopted"):
                how = "content hash" if x.get("how") in ("hash", "cached") else "size only"
                print(f"update:   ADOPT   {human(size):>10}  {path}  (pre-existing, kept via {how})")
            continue
        if st == "changed":
            oldsha = (old or {}).get("sha") or "?"
            why = x.get("why") or f"sha {oldsha[:12]} -> {sha[:12]}"
            print(f"update:   CHANGED {human(size):>10}  {path}  ({why}) - will be re-downloaded")
        elif st == "stale":
            print(f"update:   STALE   {human(size):>10}  {path}  ({x.get('why')}) - will be re-downloaded")
        elif st == "partial":
            print(f"update:   PARTIAL {human(size):>10}  {path}  - aria2 will resume it")
        elif st == "missing":
            print(f"update:   MISSING {human(size):>10}  {path}  - local copy gone, downloading")
        elif st == "new":
            print(f"update:   NEW     {human(size):>10}  {path}")
    for p in removed:
        print(f"update:   REMOVED {p}  (no longer in the repo; "
              + ("local copy deleted" if a.prune else "local copy kept, use --prune to delete it") + ")")


def meta_args_mode(argv):
    """`--meta-args SEL.json [-i GLOB]... [-e GLOB]...` -> NUL-separated hf download args.

    Parsed by hand on purpose: `hf download --include` is plain fnmatch on the
    repo-relative path - it does not split commas and does not know that a bare dir
    name means "that whole subtree". So translate our convenient selection (ideally
    the exact list aria2 fetched) into flags hf really understands, keeping the call
    inside ARG_MAX. argparse would mix these trailing options with the optional
    positionals, hence the manual scan.
    """
    i = argv.index("--meta-args")
    sel = argv[i + 1] if i + 1 < len(argv) else ""
    inc, exc, kind = [], [], None
    for tok in argv[:i] + argv[i + 2:]:
        if tok in ("-i", "--include"):
            kind = inc; continue
        if tok in ("-e", "-x", "--exclude"):
            kind = exc; continue
        if tok.startswith("-"):
            kind = None; continue
        if kind is not None:
            kind.append(tok)
    try:
        paths = json.load(open(sel)).get("paths") or []
    except Exception:
        paths = []
    if 0 < len(paths) <= 300:
        out = [x for pth in paths for x in ("--include", pth)]
    else:
        # too many files for argv: fall back to the user's globs, both ways, so an
        # exclude-only run never re-downloads what it was told to skip
        out = []
        for flag, pats in (("--include", inc), ("--exclude", exc)):
            for pat in pats:
                for g in expands([pat]):
                    out += [flag, g]
    sys.stdout.buffer.write(("\0".join(out) + "\0").encode() if out else b"")
    return 0


def main():
    if "--meta-args" in sys.argv:
        return meta_args_mode(sys.argv)

    ap = argparse.ArgumentParser(description="build an aria2c input file for selected HF repo files")
    ap.add_argument("repo_id", nargs="?", default=None)
    ap.add_argument("dest_dir", nargs="?", default=".")
    ap.add_argument("endpoint", nargs="?", default=os.environ.get("HF_ENDPOINT", "https://huggingface.co"))
    ap.add_argument("out_file", nargs="?", default="-")
    ap.add_argument("-i", "--include", action="append", default=[], metavar="GLOB")
    ap.add_argument("-e", "-x", "--exclude", action="append", default=[], metavar="GLOB")
    ap.add_argument("--revision", default="main")
    ap.add_argument("--repo-type", default="model", choices=sorted(API_TYPES))
    ap.add_argument("--mirror", action="append", default=[], metavar="URL",
                    help="extra source base URL for the same file (TAB-separated mirror in "
                         "the aria2 input file; each source gets its own connection limit)")
    ap.add_argument("-L", "--list", action="store_true", help="print the file list and exit")
    ap.add_argument("--check", action="store_true",
                    help="compare remote repo with local disk, report changes, exit")
    ap.add_argument("--no-update-check", action="store_true",
                    help="disable the remote-vs-local manifest comparison")
    ap.add_argument("--prune", action="store_true",
                    help="delete local copies of files that disappeared upstream")
    ap.add_argument("-V", "--verify-hashes", nargs="?", const="all", default=DEFAULT_VERIFY_LIMIT,
                    metavar="SIZE",
                    help=f"hash local files to prove they match the remote (default limit "
                         f"{DEFAULT_VERIFY_LIMIT}; 'all' = every size, 'off' = size only)")
    ap.add_argument("--manifest", default=None,
                    help=f"manifest file (default: <dest_dir>/{MANIFEST_NAME})")
    a = ap.parse_args()
    if not a.repo_id:
        die("repo_id is required (try: gen_input.py <repo_id> --list)")
    vraw = parse_size(a.verify_hashes)          # None = all sizes, -1 = off, N = limit
    if vraw == -1:
        verify_mode, verify_limit, verify_desc = "off", None, "size only"
    elif vraw is None:
        verify_mode, verify_limit, verify_desc = "hash", None, "content hash, all sizes"
    else:
        verify_mode, verify_limit, verify_desc = "hash", vraw, f"content hash up to {human(vraw)}"

    token = os.environ.get("HF_TOKEN", "")
    data = list_files(a.repo_id, a.endpoint, token, a.repo_type, a.revision)
    sibs = [s for s in data.get("siblings", []) if s.get("rfilename")]
    inc, exc = expands(a.include), expands(a.exclude)

    if a.list:
        print(f"# {a.repo_id}  revision={data.get('sha', a.revision)[:12]}  "
              f"endpoint={a.endpoint}  files={len(sibs)}")
        keep = 0
        for s in sorted(sibs, key=lambda s: -(s.get("size") or 0)):
            path, size = s["rfilename"], s.get("size")
            on = (not inc or selected(path, inc)) and not (exc and selected(path, exc))
            keep += bool(on)
            if not on:
                print(f"~ skip  {human(size):>10}  {path}")   # ~ = filtered out
            else:
                print(f"        {human(size):>10}  {path}")
        print(f"# selected {keep}/{len(sibs)} files" if (inc or exc) else f"# {keep} files total")
        return

    chosen_sibs = [s for s in sibs
                   if not ((inc and not selected(s["rfilename"], inc))
                           or (exc and selected(s["rfilename"], exc)))]
    skipped = len(sibs) - len(chosen_sibs)
    if not chosen_sibs:
        die(f"nothing selected in {a.repo_id}: 0 of {len(sibs)} files match "
            f"include={a.include or '*'} exclude={a.exclude or '-'} "
            f"(run with --list to see the real paths)")

    # ---- remote-vs-local comparison ------------------------------------------------
    all_remote = {s["rfilename"]: s for s in sibs}
    commit_now = data.get("sha") or a.revision
    manifest_path = a.manifest or os.path.join(a.dest_dir, MANIFEST_NAME)

    man = None
    old_files, old_commit = {}, None
    if not a.no_update_check:
        man = load_manifest(manifest_path)
        state = man["repos"].get(a.repo_id) or {}
        if state.get("revision") in (None, a.revision):
            old_commit = state.get("commit")
            old_files = state.get("files") if isinstance(state.get("files"), dict) else {}
        elif state.get("revision"):
            print(f"note: manifest holds revision '{state.get('revision')}', "
                  f"this run is '{a.revision}' - starting a fresh baseline")

    actions = [classify(a, s, old_files.get(s["rfilename"]), verify_mode, verify_limit)
               for s in chosen_sibs]
    removed = sorted(p for p in old_files if p not in all_remote)
    commit_changed = bool(old_commit and commit_now and old_commit != commit_now)

    if a.no_update_check:
        print("update: check disabled (--no-update-check) - resuming whatever is on disk")
    else:
        print(f"update: local comparison mode: {verify_desc}")
        report_plan(a, actions, removed, commit_changed, old_commit, commit_now)

    if a.check:
        return 0

    # ---- apply the plan -----------------------------------------------------------
    if not a.no_update_check:
        for x in actions:
            if x["st"] not in ("changed", "stale"):
                continue
            p = x["s"]["rfilename"]
            if x["adopted"]:                       # not ours -> never delete
                dst = set_aside(a.dest_dir, p)
                if dst:
                    print(f"update: moved pre-existing file aside: {os.path.basename(dst)}")
            elif drop_local(a.dest_dir, p):
                print(f"update: deleted local copy of {p}")
        if a.prune:
            for p in removed:
                if drop_local(a.dest_dir, p):
                    print(f"update: deleted {p} (gone upstream)")
        new_files = dict(old_files)
        if a.prune:
            for p in removed:
                new_files.pop(p, None)
        for x in actions:
            entry = {"size": x["size"], "sha": x["sha"]}
            if x["st"] == "have":
                entry["verified"] = bool(x.get("verified")) or x["how"] == "cached"
                if x.get("mtime_ns") is not None:
                    entry["mtime_ns"] = x["mtime_ns"]
                elif x["how"] == "cached" and x["old"]:
                    entry["mtime_ns"] = x["old"].get("mtime_ns")
            new_files[x["s"]["rfilename"]] = entry
        man["repos"][a.repo_id] = {
            "repo_type": a.repo_type,
            "revision": a.revision,
            "endpoint": a.endpoint,
            "commit": commit_now,
            "checked_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "files": new_files,
        }
        os.makedirs(os.path.dirname(os.path.abspath(manifest_path)) or ".", exist_ok=True)
        save_json(manifest_path, man)

    # ---- aria2 input file ---------------------------------------------------------
    # Build the list of source base URLs. Multiple sources for one file are put on the
    # same aria2 input-file line, TAB separated, so aria2 treats them as mirrors and
    # applies --max-connection-per-server per source (2 sources -> up to 32 conns).
    sources = []
    for src in [a.endpoint] + list(a.mirror):
        src = (src or "").strip().rstrip("/")
        if src and src not in sources:
            sources.append(src)

    # Only files that still need bytes go to aria2c. Files already complete ("have")
    # must NOT be handed to aria2: with --allow-overwrite=false and no .aria2 control
    # file it aborts them with errorCode=13, and the caller's retry loop would spin
    # forever (the "re-run over a finished download" error). "have" files stay in the
    # manifest and are verified by the final hf-metadata pass.
    to_download = [x for x in actions if x["st"] != "have"]
    have_n = len(actions) - len(to_download)
    all_total = sum(x["size"] for x in actions)
    dl_total = sum(x["size"] for x in to_download)
    lines = []
    for x in to_download:
        path = x["s"]["rfilename"]
        sub = os.path.dirname(path)
        quoted = urllib.parse.quote(path)
        urls = [f"{src}/{a.repo_id}/resolve/{a.revision}/{quoted}" for src in sources]
        lines.append("\t".join(urls))
        lines.append(f"  out={os.path.basename(path)}")
        lines.append(f"  dir={os.path.join(a.dest_dir, sub) if sub else a.dest_dir}")
        os.makedirs(os.path.join(a.dest_dir, sub) if sub else a.dest_dir, exist_ok=True)

    out = a.out_file
    body = ("\n".join(lines) + "\n") if lines else ""
    if out == "-":
        sys.stdout.write(body)
        real_out = None
    else:
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        with open(out, "w") as fh:
            fh.write(body)
        real_out = out

    sel_file = (real_out + ".selection") if real_out else None
    if sel_file:
        with open(sel_file, "w") as fh:
            json.dump({"repo": a.repo_id, "endpoint": a.endpoint, "revision": a.revision,
                       "repo_type": a.repo_type, "include": a.include, "exclude": a.exclude,
                       "files": len(chosen_sibs), "to_download": len(to_download),
                       "skipped": skipped, "bytes": all_total, "download_bytes": dl_total,
                       "commit": commit_now, "sources": sources,
                       "paths": [x["s"]["rfilename"] for x in actions]}, fh, indent=1)

    filt = f" include={a.include}" if a.include else ""
    filt += f" exclude={a.exclude}" if a.exclude else ""
    if to_download:
        print(f"files={len(to_download)} to-download, {have_n} already present, "
              f"{skipped} skipped, {human(dl_total)} to fetch{filt} -> {real_out or 'stdout'}")
    else:
        print(f"0 to download: all {have_n} selected files already present, "
              f"{skipped} skipped{filt} -> input file left empty")
    return 0


if __name__ == "__main__":
    sys.exit(main())
