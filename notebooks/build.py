"""Build the practice notebooks and their solutions from one source per notebook.

    python build.py            # writes *.ipynb and solutions/*.ipynb
    python build.py --keep     # same, but keeps the outputs already in solutions/*.ipynb

Source format (src/*.py): cells start with a line '#%% md' (markdown) or '#%%' (code). Inside a code cell, an
exercise is the lines between '### START CODE HERE ###' and '### END CODE HERE ###'. In the practice version each
of those lines is dropped, unless it carries a '#>>' marker: then the text after the marker replaces the line
(keeping its indentation), for example

    logp = logits.log_softmax(-1)   #>> logp = None

The solution version keeps the line and drops the marker.
"""
import glob
import os
import re
import sys

import nbformat

HERE = os.path.dirname(os.path.abspath(__file__))
START, END, MARK = "### START CODE HERE ###", "### END CODE HERE ###", "#>>"


def parse(path):
    cells, kind, lines = [], None, []
    for line in open(path).read().splitlines():
        if line.startswith("#%%"):
            if kind is not None:
                cells.append((kind, lines))
            kind, lines = ("md" if line.strip() == "#%% md" else "code"), []
        else:
            lines.append(line)
    cells.append((kind, lines))
    out = []
    for kind, lines in cells:
        while lines and not lines[0].strip():
            lines = lines[1:]
        while lines and not lines[-1].strip():
            lines = lines[:-1]
        out.append((kind, lines))
    return out


def render(lines, practice):
    res, inside = [], False
    for line in lines:
        s = line.strip()
        if s.startswith(START):
            inside = True; res.append(line); continue
        if s.startswith(END):
            inside = False; res.append(line); continue
        if MARK in line:
            code, repl = line.split(MARK, 1)
            if practice:
                indent = re.match(r"\s*", line).group(0)
                res.append(indent + repl.strip())
            else:
                res.append(code.rstrip())
            continue
        if inside and practice:
            continue
        res.append(line)
    assert not inside, "unclosed START CODE HERE"
    return "\n".join(res)


def build(src, keep_outputs):
    name = os.path.splitext(os.path.basename(src))[0]
    cells = parse(src)
    for practice, out_dir in [(True, HERE), (False, os.path.join(HERE, "solutions"))]:
        nb = nbformat.v4.new_notebook()
        nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
        nb.metadata["language_info"] = {"name": "python"}
        for i, (kind, lines) in enumerate(cells):
            text = "\n".join(lines) if kind == "md" else render(lines, practice)
            nb.cells.append(nbformat.v4.new_markdown_cell(text) if kind == "md" else nbformat.v4.new_code_cell(text))
            nb.cells[-1]["id"] = f"cell-{i}"          # fixed ids: a rebuild changes only what changed
        path = os.path.join(out_dir, name + ".ipynb")
        if keep_outputs and not practice and os.path.exists(path):
            old = nbformat.read(path, as_version=4)
            olds = {c.source: c for c in old.cells if c.cell_type == "code"}
            for c in nb.cells:
                if c.cell_type == "code" and c.source in olds:
                    c.outputs = olds[c.source].outputs
                    c.execution_count = olds[c.source].execution_count
        os.makedirs(out_dir, exist_ok=True)
        nbformat.write(nb, path)
        print("wrote", os.path.relpath(path, HERE))


if __name__ == "__main__":
    keep = "--keep" in sys.argv
    names = [a for a in sys.argv[1:] if not a.startswith("--")]
    for src in sorted(glob.glob(os.path.join(HERE, "src", "*.py"))):
        if not names or any(n in src for n in names):
            build(src, keep)
