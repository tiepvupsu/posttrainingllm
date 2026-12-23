#!/usr/bin/env python3
"""Build the live site (branch `main`) from the draft (branch `staging`).

    python3 publish.py --preview           # write the live version to _live/, to look at it locally
    python3 publish.py "Publish chapter 2" # commit the live version to the local branch `main`
    git push origin main                   # ...and only this changes the live site

A chapter is live when it has "published": true in _data/toc/en.yml. `main` gets the theme, the Preface, the pages,
figures and notebooks of those chapters, and nothing else:
  - links to pages that are not published become plain text, and a sentence that starts with such a link is left
    out (the script prints each one);
  - "Try it yourself" lines of notebooks that are not published are dropped;
  - old addresses of pages that are not published show 404.html, which lists the contents.
Never edit `main` by hand: the next run replaces it. Uncommitted edits are ignored: commit them first.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
DRAFT_ONLY = {"WRITING.md", "README.md", "publish.py"}      # README.live.md becomes the live README.md
TOC = "_data/toc/en.yml"
SHARED_NOTEBOOK_FILES = ("common.py", "utils.py", "tests.py", "requirements.txt", "README.md")


def git(*args, env=None, data=None):
    r = subprocess.run(["git", "-C", HERE, *args], input=data, capture_output=True, env=env)
    if r.returncode:
        sys.exit("git %s failed:\n%s" % (" ".join(args), r.stderr.decode()))
    return r.stdout


def read_commit(ref):
    """All files of a commit: {path: bytes}."""
    files = {}
    for line in git("ls-tree", "-r", "-z", ref).decode().split("\0"):
        if line:
            meta, path = line.split("\t", 1)
            files[path] = git("cat-file", "blob", meta.split()[2])
    return files


def live_tree(files):
    toc = json.loads(files[TOC])
    chapters = [c for c in toc if c.get("published")]
    all_slugs = {s["slug"] for c in toc for s in c["sections"]}
    slugs = {s["slug"] for c in chapters for s in c["sections"]} | {"preface"}
    notebooks = [n for c in chapters for n in c.get("notebooks", [])]
    hidden = all_slugs - slugs
    dropped = []
    for s in slugs:
        if s + ".md" not in files:
            sys.exit("Published page %s.md does not exist." % s)

    def clean(text):
        """Remove everything that points to a page or notebook that is not published."""
        # "[Forward versus reverse KL](forward-reverse-kl) explains why." says nothing without its page: drop it.
        def pointer(m):
            if m.group(2) not in hidden:
                return m.group(0)
            dropped.append(m.group(0).strip())
            return ""
        text = re.sub(r"(?m)(?:^|(?<=[.?!] ))\[([^\[\]]*)\]\(([a-z0-9-]+)(?:#[^)\s]*)?\).*?[.?!](?: (?=[A-Z\[*])|$)", pointer, text)
        def link(m):
            return m.group(1) if m.group(2) in hidden else m.group(0)
        text = re.sub(r"\[((?:\$\$(?:(?!\$\$).)*\$\$|[^\[\]$]|\$(?!\$))*)\]\(([a-z0-9-]+)(?:#[^)\s]*)?\)", link, text)
        def practice(m):
            return m.group(0) if m.group(1) in notebooks else ""
        return re.sub(r'\{% include practice\.html notebook="(\w+)"[^%]*%\}\n?\n?', practice, text)

    out = {}
    for path, blob in files.items():
        name = os.path.basename(path)
        if path in DRAFT_ONLY or path.startswith("notebooks/") or path.startswith("assets/figures/"):
            continue
        if path == "README.live.md":
            out["README.md"] = blob
        elif path == TOC:
            live = [{k: v for k, v in c.items() if k not in ("published", "notebooks")} for c in chapters]
            out[path] = (json.dumps(live, indent=1, ensure_ascii=False) + "\n").encode()
        elif path.endswith("-redirect.html"):
            target = re.search(r"'/([a-z0-9-]*)[#']", blob.decode()).group(1)
            if target in slugs or target == "":
                out[path] = blob
        elif "/" not in path and name.endswith(".md"):
            if name[:-3] in slugs:
                text = clean(blob.decode())
                # A table cell that held only a link to an unpublished page is left empty.
                text = "\n".join(blank_cells(new, old) for new, old in pair_lines(text, blob.decode()))
                out[path] = text.encode()
            elif name[:-3] not in all_slugs:
                sys.exit("%s is not in %s: add it there, or to DRAFT_ONLY." % (path, TOC))
        else:
            out[path] = blob
    if hidden:
        out["_config.yml"] = files["_config.yml"].replace(b"more_coming: false", b"more_coming: true")

    for path in list(files):
        if path.startswith("assets/figures/"):
            name = os.path.basename(path)
            if any(name.encode() in b for p, b in out.items() if p.endswith(".md")):
                out[path] = files[path]
    if notebooks:
        for f in SHARED_NOTEBOOK_FILES:
            out["notebooks/" + f] = files["notebooks/" + f]
        for n in notebooks:
            for d in ("notebooks/", "notebooks/solutions/"):
                out[d + n + ".ipynb"] = files[d + n + ".ipynb"]
        rows = files["notebooks/README.md"].decode().split("\n")
        rows = [r for r in rows if not r.startswith("| [`") or re.match(r"\| \[`(\w+)`", r).group(1) in notebooks]
        out["notebooks/README.md"] = "\n".join(rows).encode()

    check(out, hidden, notebooks)
    for d in dropped:
        print("Left out (points to an unpublished page): " + d)
    return out, chapters


def pair_lines(new, old):
    """Lines of the cleaned text with the draft's line for table rows (which are never added or removed)."""
    rows = iter([l for l in old.split("\n") if l.startswith("|")])
    return [(l, next(rows) if l.startswith("|") else l) for l in new.split("\n")]


def blank_cells(new, old):
    if new == old or not new.startswith("|"):
        return new
    a, b = new.split("|"), old.split("|")
    if len(a) != len(b):
        return new
    return "|".join("  " if x != y and re.fullmatch(r"\s*\[[^\]]*\]\([^)]*\)\s*", y) else x for x, y in zip(a, b))


def check(out, hidden, notebooks):
    """Stop if the live files still point to something that is not published."""
    bad = []
    for path, blob in out.items():
        if not path.endswith((".md", ".html", ".yml")) or path.startswith(("notebooks/", "worker/")):
            continue
        text = blob.decode()
        for m in re.finditer(r"\]\(([a-z0-9-]+)(?:#[^)]*)?\)|'/([a-z0-9-]+)(?:#[^']*)?' \||href=\"([a-z0-9-]+)[#\"]", text):
            if (m.group(1) or m.group(2) or m.group(3)) in hidden:
                bad.append("%s: %s" % (path, m.group(0)))
        for m in re.finditer(r'practice\.html notebook="(\w+)"', text):
            if m.group(1) not in notebooks:
                bad.append("%s: %s" % (path, m.group(0)))
    if bad:
        sys.exit("Links to unpublished pages are left:\n  " + "\n  ".join(bad))


def commit(out, message):
    """Commit the files to the local branch `main` without touching the working folder."""
    has_origin = subprocess.run(["git", "-C", HERE, "rev-parse", "-q", "--verify", "refs/remotes/origin/main"],
                                capture_output=True).returncode == 0
    parent = git("rev-parse", "origin/main" if has_origin else "main").decode().strip()
    with tempfile.TemporaryDirectory() as tmp:
        env = dict(os.environ, GIT_INDEX_FILE=os.path.join(tmp, "index"))
        lines = []
        for path, blob in sorted(out.items()):
            sha = git("hash-object", "-w", "--stdin", data=blob).decode().strip()
            lines.append("100644 %s\t%s\n" % (sha, path))
        git("update-index", "--add", "--index-info", env=env, data="".join(lines).encode())
        tree = git("write-tree", env=env).decode().strip()
    if tree == git("rev-parse", parent + "^{tree}").decode().strip():
        print("The live site is already up to date.")
        return
    new = git("commit-tree", tree, "-p", parent, "-m", message).decode().strip()
    git("update-ref", "refs/heads/main", new)
    print(git("diff", "--stat=100", parent, new).decode())
    print("Committed to the local branch main. To update the live site: git push origin main")


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    if git("rev-parse", "--abbrev-ref", "HEAD").decode().strip() != "staging":
        sys.exit("Switch to the staging branch first: git switch staging")
    if git("status", "--porcelain", "--untracked-files=no").strip():
        sys.exit("Commit your edits on staging first.")
    out, chapters = live_tree(read_commit("HEAD"))
    print("Published: Preface, " + ", ".join(c["title"] for c in chapters))
    if sys.argv[1] == "--preview":
        shutil.rmtree(os.path.join(HERE, "_live"), ignore_errors=True)
        for path, blob in out.items():
            full = os.path.join(HERE, "_live", path)
            os.makedirs(os.path.dirname(full), exist_ok=True)
            open(full, "wb").write(blob)
        print("Written to _live/. Look at it with: jekyll serve --source _live --destination _live/_site --port 4006")
    else:
        git("fetch", "origin", "main")
        commit(out, sys.argv[1])


if __name__ == "__main__":
    main()
