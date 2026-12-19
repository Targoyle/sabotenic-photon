import argparse
import datetime
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tarfile
from pathlib import Path

URL_RE = re.compile(r"^https://github\.com/(ggml-org|unslothai)/llama\.cpp/pull/([0-9]+)/commits/([0-9a-f]{40})/?$")
REMOTES = {
    "ggml-org/llama.cpp": "https://github.com/ggml-org/llama.cpp.git",
    "unslothai/llama.cpp": "https://github.com/unslothai/llama.cpp.git",
}
IDENT = ["-c", "core.autocrlf=false", "-c", "user.name=local", "-c", "user.email=local@invalid"]


def run(cmd, cwd=None, env=None, check=True, text=True):
    r = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=text, encoding="utf-8" if text else None, errors="replace" if text else None)
    if check and r.returncode != 0:
        out = r.stdout if text else r.stdout.decode("utf-8", "replace")
        err = r.stderr if text else r.stderr.decode("utf-8", "replace")
        raise SystemExit(f"failed: {' '.join(map(str, cmd))}\n{out}\n{err}".rstrip())
    return r


def git(repo, *args, env=None, check=True, text=True):
    return run(["git", "-C", str(repo), *IDENT, *args], env=env, check=check, text=text)


def rev(repo, *args):
    r = git(repo, "rev-parse", *args, check=False)
    return r.stdout.strip() if r.returncode == 0 else None


def has_commit(repo, sha):
    return git(repo, "cat-file", "-e", f"{sha}^{{commit}}", check=False).returncode == 0


def fetch(repo, url, refspec):
    print(f"fetch {url} {refspec}", flush=True)
    return git(repo, "fetch", "-q", "--no-tags", url, refspec, check=False).returncode == 0


def parse_pins(text):
    rows = []
    for e in json.loads(text)["prs"]:
        url = e if isinstance(e, str) else e["url"]
        req = True if isinstance(e, str) else e.get("required", True)
        m = URL_RE.match(url)
        if not m:
            raise SystemExit(f"malformed pin {url}")
        rows.append({"repo": f"{m.group(1)}/llama.cpp", "number": int(m.group(2)), "sha": m.group(3), "url": url, "required": req})
    return rows


def set_hash(rows):
    s = "\n".join(f"{r['repo']}#{r['number']}:{r['sha']}" for r in rows) + "\n"
    return hashlib.sha256(s.encode()).hexdigest()[:7]


def same_path(a, b):
    return os.path.normcase(os.path.abspath(str(a))) == os.path.normcase(os.path.abspath(str(b)))


def quote(s):
    s = str(s)
    return f'"{s}"' if any(c.isspace() for c in s) else s


def extract_scripts(repo, ref, dest):
    dest.mkdir()
    data = git(repo, "archive", "--format=tar", ref, "scripts/unsloth", text=False).stdout
    with tarfile.open(fileobj=io.BytesIO(data)) as t:
        for m in t.getmembers():
            if not m.isfile():
                continue
            with open(dest / Path(m.name).name, "xb") as f:
                f.write(t.extractfile(m).read())
    return dest


def worktree_paths(repo):
    r = git(repo, "worktree", "list", "--porcelain", "-z", check=False)
    items = r.stdout.split("\0") if r.returncode == 0 else git(repo, "worktree", "list", "--porcelain").stdout.splitlines()
    return [i[len("worktree "):] for i in items if i.startswith("worktree ")]


def preflight(args, repo, wt_paths, work, record_path):
    if not repo.is_dir() or git(repo, "rev-parse", "--git-dir", check=False).returncode != 0:
        raise SystemExit(f"--repo {repo} is not a git repository")
    if rev(repo, "--is-inside-work-tree") == "true" and rev(repo, "--show-prefix") != "":
        raise SystemExit(f"--repo {repo} is a subfolder of a git repository; pass the top folder of the repository")
    for p in wt_paths:
        if os.path.lexists(p):
            raise SystemExit(f"--worktree {p} already exists; pass a path that does not exist yet (an existing folder is never reused)")
    for listed in worktree_paths(repo):
        if any(same_path(listed, p) for p in wt_paths):
            raise SystemExit(f"--worktree {wt_paths[0]} is still registered as a worktree of {repo}; see git -C {quote(repo)} worktree list --porcelain")
    fmt = git(repo, "check-ref-format", "--branch", args.branch, check=False)
    if fmt.returncode != 0 or fmt.stdout.strip() != args.branch:
        raise SystemExit(f"--branch {args.branch} is not a valid branch name")
    ref = f"refs/heads/{args.branch}"
    for h in git(repo, "for-each-ref", "--format=%(refname)", "refs/heads/").stdout.split():
        if h == ref:
            raise SystemExit(f"branch {args.branch} already exists in {repo}; pass another --branch")
        if h.startswith(ref + "/") or ref.startswith(h + "/"):
            raise SystemExit(f"branch {args.branch} would clash with the existing {h} in {repo}; pass another --branch")
    if os.path.lexists(work) and not work.is_dir():
        raise SystemExit(f"--work {work} exists and is not a folder")
    if any(same_path(work, p) or Path(p) in work.parents for p in wt_paths):
        raise SystemExit("--work must not be inside --worktree")
    if record_path is not None:
        if os.path.lexists(record_path):
            raise SystemExit(f"--record {record_path} already exists; an existing record is never overwritten")
        if not record_path.parent.is_dir():
            raise SystemExit(f"the folder of --record {record_path} does not exist")


def load_expect(path):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise SystemExit(f"cannot read the reference record {path}: {e}")
    prs = data.get("prs") if isinstance(data, dict) else None
    if not isinstance(prs, list) or not all(isinstance(p, dict) for p in prs):
        raise SystemExit(f"the reference record {path} has no list of pins")
    return data


def differ(key, want, got):
    return f"{key}: expected {json.dumps(want)}, got {json.dumps(got)}"


def compare_start(expect, tag_commit, base, got_hash, rows):
    diffs = []
    for key, got in (("tag_commit", tag_commit), ("base", base), ("set_hash", got_hash)):
        if expect.get(key) != got:
            diffs.append(differ(key, expect.get(key), got))
    want = [[p.get("repo"), p.get("number"), p.get("sha")] for p in expect["prs"]]
    have = [[r["repo"], r["number"], r["sha"]] for r in rows]
    if len(want) != len(have):
        diffs.append(differ("pin count", len(want), len(have)))
    for i, (w, h) in enumerate(zip(want, have), 1):
        if w != h:
            diffs.append(differ(f"pin {i}", w, h))
    return diffs


def compare_end(expect, merged, final):
    diffs = []
    want = expect["prs"]
    for i, m in enumerate(merged):
        w = want[i].get("head") if i < len(want) else None
        if w != m["head"]:
            diffs.append(differ(f"merge {m['order']} {m['repo']}#{m['number']} head", w, m["head"]))
    if final is not None:
        for key in ("head_commit", "head_tree", "ggml_tree", "reconciled_op_counts"):
            if expect.get(key) != final[key]:
                diffs.append(differ(key, expect.get(key), final[key]))
    return diffs


def build(repo, wt, run_dir, us, py, rows, base, env, state):
    for i, r in enumerate(rows, 1):
        msg = f"Merge {r['repo']}#{r['number']} @ {r['sha']}"
        subject = git(repo, "log", "-1", "--format=%s", r["sha"]).stdout.strip()
        res = git(wt, "-c", "merge.conflictStyle=diff3", "merge", "--no-ff", "--no-edit", "-m", msg, r["sha"], env=env, check=False)
        how = "clean"
        if res.returncode != 0:
            add = run([*py, str(us / "additive_merge.py"), "--repo", str(wt), "--report", str(run_dir / f"additive-{r['number']}.json")], check=False)
            left = git(wt, "diff", "--name-only", "--diff-filter=U").stdout.strip()
            if add.returncode == 0 and not left:
                git(wt, "commit", "-q", "--no-edit", env=env)
                how = "additive"
            else:
                git(wt, "merge", "--abort", check=False)
                sys.stderr.write(res.stdout + res.stderr + add.stdout + add.stderr)
                raise SystemExit(f"{r['repo']}#{r['number']} does not merge onto {base} + earlier pins")
        head = git(wt, "rev-parse", "HEAD").stdout.strip()
        print(f"[{i:3}/{len(rows)}] {how:8} {r['repo']}#{r['number']} {r['sha'][:9]} {subject}", flush=True)
        state["merged"].append({"order": i, "repo": r["repo"], "number": r["number"], "sha": r["sha"], "subject": subject, "merge": how, "head": head})

    rec = run([*py, str(us / "reconcile_op_count.py"), "--root", str(wt), "--base-ref", f"refs/tags/{base}"], check=False)
    print(rec.stdout.strip(), flush=True)
    if rec.returncode != 0:
        sys.stderr.write(rec.stderr)
        raise SystemExit("reconcile_op_count.py failed")
    reconciled = git(wt, "diff", "--quiet", check=False).returncode != 0
    if reconciled:
        git(wt, "commit", "-qam", "Reconcile ggml op counts", env=env)
    state["reconciled"] = reconciled
    state["built"] = True

    checks = {}
    state["checks"] = checks
    mc = run([*py, str(us / "merge_checks.py"), "--root", str(wt), "--report", str(run_dir / "merge_checks.json")], check=False)
    checks["merge_checks"] = {"rc": mc.returncode, "out": (mc.stdout + mc.stderr).strip()[-2000:]}
    prs_json = json.dumps([{"repo": r["repo"], "number": r["number"], "sha": r["sha"], "url": r["url"]} for r in rows])
    pc = run([*py, str(us / "pin_contract.py"), "--root", str(wt), "--base", base, "--prs-json", prs_json, "--report", str(run_dir / "pin_contract.json")], check=False)
    checks["pin_contract"] = {"rc": pc.returncode, "tail": (pc.stdout + pc.stderr).strip()[-3000:]}
    print(f"merge_checks rc={mc.returncode}  pin_contract rc={pc.returncode}", flush=True)


def write_record(record, paths):
    text = json.dumps(record, ensure_ascii=False, indent=1)
    for p in paths:
        try:
            with open(p, "x", encoding="utf-8", newline="\n") as f:
                f.write(text)
            return p
        except OSError as e:
            sys.stderr.write(f"cannot write the record to {p}: {e}\n")
    return None


def main():
    if sys.version_info < (3, 10):
        raise SystemExit("Python 3.10 or later is required")
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--tag", default="b13171-mix-fb9792b")
    ap.add_argument("--worktree", required=True)
    ap.add_argument("--branch", default="local/b13171-mix-fb9792b")
    ap.add_argument("--work", required=True)
    ap.add_argument("--record")
    ap.add_argument("--expect")
    ap.add_argument("--no-fetch", action="store_true")
    args = ap.parse_args()

    m = re.match(r"^(b[0-9]+)-mix-([0-9a-f]{7})$", args.tag)
    if not m:
        raise SystemExit(f"not a mix tag: {args.tag}")
    base, want_hash = m.group(1), m.group(2)

    repo = Path(args.repo).resolve()
    wt_given = Path(os.path.abspath(args.worktree))
    wt = wt_given.resolve()
    wt_paths = [wt, wt_given]
    work = Path(args.work).resolve()
    record_path = Path(args.record).resolve() if args.record else None
    if args.expect:
        expect_path = Path(args.expect).resolve()
        if not expect_path.is_file():
            raise SystemExit(f"--expect {expect_path} does not exist")
    else:
        expect_path = Path(__file__).resolve().with_name(f"mixtree-{args.tag}.json")
        if not expect_path.is_file():
            expect_path = None

    preflight(args, repo, wt_paths, work, record_path)
    expect = load_expect(expect_path) if expect_path is not None else None

    tag_commit = rev(repo, "--verify", "-q", f"refs/tags/{args.tag}^{{commit}}")
    if tag_commit is None:
        raise SystemExit(f"tag {args.tag} not found in {repo}")
    rows = parse_pins(git(repo, "show", f"{tag_commit}:scripts/unsloth/pr-set.json").stdout)
    skipped = [r for r in rows if not r["required"]]
    if skipped:
        raise SystemExit(f"optional pins need the PR state from the GitHub API: {skipped}")
    got_hash = set_hash(rows)
    print(f"{len(rows)} pins, set hash {got_hash} (tag says {want_hash})", flush=True)
    if got_hash != want_hash:
        raise SystemExit("pin set hash does not match the tag")
    if expect is None:
        print(f"no reference record mixtree-{args.tag}.json; the result is not compared", flush=True)
    else:
        diffs = compare_start(expect, tag_commit, base, got_hash, rows)
        if diffs:
            sys.stderr.write("".join(f"  {d}\n" for d in diffs))
            raise SystemExit(f"the tag does not match the reference record {expect_path.name}; nothing was changed")
        print(f"reference {expect_path.name}: tag commit, base, set hash and {len(rows)} pins agree", flush=True)

    if not has_commit(repo, f"refs/tags/{base}"):
        if args.no_fetch or not fetch(repo, REMOTES["ggml-org/llama.cpp"], f"refs/tags/{base}:refs/tags/{base}"):
            raise SystemExit(f"base tag {base} missing")
    base_commit = git(repo, "rev-parse", f"refs/tags/{base}^{{commit}}").stdout.strip()
    if expect is not None and expect.get("base_commit") != base_commit:
        sys.stderr.write(f"  {differ('base_commit', expect.get('base_commit'), base_commit)}\n")
        raise SystemExit(f"base tag {base} does not match the reference record {expect_path.name}")

    for r in rows:
        if has_commit(repo, r["sha"]):
            continue
        if args.no_fetch:
            raise SystemExit(f"missing {r['repo']}#{r['number']} {r['sha']}")
        fetched = fetch(repo, REMOTES[r["repo"]], r["sha"]) or fetch(repo, REMOTES["unslothai/llama.cpp"], f"refs/pins/{r['sha']}")
        if not fetched or not has_commit(repo, r["sha"]):
            raise SystemExit(f"could not fetch {r['repo']}#{r['number']} {r['sha']}")

    date = git(repo, "log", "-1", "--format=%cI", tag_commit).stdout.strip()
    env = dict(os.environ)
    env["GIT_AUTHOR_DATE"] = date
    env["GIT_COMMITTER_DATE"] = date

    work.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = work / f"run-{stamp}-{os.getpid()}"
    try:
        run_dir.mkdir()
    except FileExistsError:
        raise SystemExit(f"{run_dir} already exists")
    print(f"run folder {run_dir}", flush=True)
    default_record = run_dir / "mixtree.json"
    if record_path is None:
        record_path = default_record
    us = extract_scripts(repo, tag_commit, run_dir / "us")
    py = [sys.executable, "-I", "-X", "utf8", str(Path(__file__).resolve().with_name("lfrun.py"))]

    if any(os.path.lexists(p) for p in wt_paths):
        raise SystemExit(f"--worktree {wt} appeared during the run; nothing was built")
    add = git(repo, "worktree", "add", "-q", "-b", args.branch, str(wt), base_commit, env=env, check=False)
    if add.returncode != 0:
        sys.stderr.write(add.stdout + add.stderr)
        raise SystemExit(f"git worktree add failed for {wt}; check whether {wt} or branch {args.branch} were left behind")

    state = {"merged": [], "reconciled": None, "checks": None, "built": False}
    error = None
    try:
        build(repo, wt, run_dir, us, py, rows, base, env, state)
    except SystemExit as e:
        error = e.code if isinstance(e.code, str) else f"exit status {e.code}"
    except KeyboardInterrupt:
        error = "interrupted"
    except Exception as e:
        error = f"{type(e).__name__}: {e}"

    final = {
        "head_commit": rev(wt, "HEAD"),
        "head_tree": rev(wt, "HEAD^{tree}"),
        "ggml_tree": rev(wt, "HEAD:ggml"),
        "reconciled_op_counts": state["reconciled"],
    }
    diffs = compare_end(expect, state["merged"], final if state["built"] else None) if expect is not None else []
    reasons = [error] if error else []
    for key in ("merge_checks", "pin_contract"):
        rc = (state["checks"] or {}).get(key, {}).get("rc", 0)
        if rc != 0:
            reasons.append(f"{key}.py exited with status {rc}")
    if diffs:
        reasons.append(f"{len(diffs)} difference(s) from the reference record {expect_path.name}")
    ok = not reasons

    record = {
        "tag": args.tag,
        "tag_commit": tag_commit,
        "base": base,
        "base_commit": base_commit,
        "set_hash": got_hash,
        "worktree": wt.name,
        "branch": args.branch,
        "git": run(["git", "--version"], check=False).stdout.strip(),
        "commit_date": date,
        "identity": "local <local@invalid>",
        "head_commit": final["head_commit"],
        "head_short": rev(wt, "--short=9", "HEAD"),
        "head_tree": final["head_tree"],
        "ggml_tree": final["ggml_tree"],
        "reconciled_op_counts": state["reconciled"],
        "checks": state["checks"],
        "ok": ok,
        "expected": None if expect is None else {"name": expect_path.name, "differences": diffs},
        "error": None if ok else "; ".join(reasons),
        "made_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "prs": state["merged"],
    }
    paths = [record_path] if record_path == default_record else [record_path, default_record]
    written = write_record(record, paths)
    if written is not None:
        print(f"record {written}", flush=True)
    if written != record_path:
        reasons.append(f"the record could not be written to {record_path}")
    if reasons:
        sys.stderr.write("".join(f"error: {r}\n" for r in reasons))
        sys.stderr.write("".join(f"  {d}\n" for d in diffs))
        sys.stderr.write(
            "the worktree and its branch were left in place; to remove them:\n"
            f"  git -C {quote(repo)} worktree remove --force {quote(wt)}\n"
            f"  git -C {quote(repo)} branch -D {args.branch}\n"
        )
        raise SystemExit(1)
    print(f"head {record['head_commit']} tree {record['head_tree']} ggml {record['ggml_tree']}", flush=True)


if __name__ == "__main__":
    main()
