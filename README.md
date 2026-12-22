# Post-Training LLMs from First Principles: draft

This branch, `staging`, is the full draft of the website served at machinelearningcoban.com/posttrainingllm. The live site is the
`main` branch, which holds only the chapters that have been proofread and is written by [`publish.py`](publish.py).

Each page is a Markdown file in this folder: edit it directly, commit and push to `staging`. [WRITING.md](WRITING.md) lists the
conventions for math, boxes, equations and figures, and how a chapter goes live.

```bash
jekyll serve --port 4005     # then open http://localhost:4005/posttrainingllm/
```

[`notebooks/`](notebooks/) holds the practice notebooks and their solutions, linked from the pages. They are built from
`notebooks/src/` ([WRITING.md](WRITING.md#practice-notebooks) says how).

The text, figures and pages are licensed under [CC BY-NC-SA 4.0](LICENSE-TEXT); code is licensed under [MIT](LICENSE-CODE).
