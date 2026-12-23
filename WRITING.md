# Writing pages in Markdown

Each page is one `.md` file in this folder, named after its address: `sft.md` is `/posttrainingllm/sft`.
Write content only; the layout, sidebar, Previous/Next, comments, search and styling come from the theme.

## The top of every page

```
---
layout: "section"
lang: "en"
title: "Supervised fine-tuning (SFT)"
slug: "sft"
permalink: "/sft"
---
```

The file name, `slug` and `permalink` always match. Once a page is published they are its address and its comment
thread, so avoid changing them; if you must, leave a redirect at the old address (copy `samples-redirect.html`).
A new page also needs a line in `_data/toc/en.yml`, which sets the sidebar and the reading order.

## Text

| You want | Write |
|---|---|
| a heading inside the page | `## Heading` (subheadings `###`) |
| italic, bold | `*word*`, `**word**` |
| a link to another page | `[Supervised fine-tuning](sft)` |
| a link to a heading on another page | `[the loss](sft#the-loss)` (the heading in lowercase, spaces to dashes) |
| a citation | `[Zhou and others 2023](#ref-zhou2023lima)` and the entry under `## References` |
| code | three backticks on the lines before and after |

## Math

Math goes between double dollar signs, inline or on its own lines:

```
The policy $$\pit(a_t\given s_t)$$ is a softmax.

$$
\log\pit(\bm a\given s_0)=\sum_t\log\pit(a_t\given s_t) \label{eq:seq-prob}
$$
```

- `\label{eq:name}` numbers the equation, per page: (1), (2), ... An equation without it has no number.
- `[](#eq:seq-prob)` writes the number as a link: "(2)". Use it only on the same page; for another page, link it by
  name: `[the sequence probability](next-token#eq:seq-prob)`.
- The site's shortcuts work: `\pit` (π_θ), `\given` (|), `\E`, `\KL`, `\grad`, `\bm{a}`, `\Var`, `\Cov`, `\1`, `\argmax`.
- Inside math, write `\vert` instead of a bare `|` (a bare `|` turns the line into a table). `\|` (‖) is fine.
- A plain `$25` in text is just a dollar sign.

## Boxes

A box is a `<div>` whose first line, in bold, is its title:

```
<div class="example" markdown="1">

**Example: the probability of answer A**

Text, math and lists as usual.

</div>
```

Classes: `keyidea` (Key idea), `example`, `derivation` (Step by step), `pitfall`, `llmlink`, `analogy`.
Theorems: `<div class="theorem theorem-proposition" id="prop:name" markdown="1">` with
`**Proposition (Its name)**` as the first line; `<div class="proof" markdown="1">` for a proof.
Keep the blank lines after `<div ...>` and before `</div>`.

## Figures

```
<figure id="fig:name" markdown="1">

![Figure]({{ '/assets/figures/fig-1-1.png' | relative_url }})

<figcaption markdown="span">The caption, with $$math$$ if needed.</figcaption>
</figure>
```

Put the image in `assets/figures/`. Link to it with `[the figure below](#fig:name)`.

## Practice notebooks

The notebooks in `notebooks/` and `notebooks/solutions/` are built from `notebooks/src/*.py`: edit the source, then run
`python build.py --keep` in `notebooks/` (needs `nbformat`; it keeps the saved outputs of unchanged cells, so rerun the
solution notebook if you changed its code). `src/` and `build.py` stay on `staging`.

Link an exercise from its section with

```
{% include practice.html notebook="grpo" exercise="2" functions="group_advantages" %}
```

If a code block on the page gives the answer away, put the link above it and fold the block:

```
<details markdown="1">
<summary>Show code</summary>

(the code block and its output)

</details>
```

If you renumber exercises in a notebook, update the numbers on the pages (`grep -n practice.html *.md`).

## Draft and live site

- `staging` holds everything and is where every edit goes. `main` is the live site; `publish.py` writes it.
- Pushing `staging` does not change the live site: run the commands below to update it.
- A chapter is on the live site when its entry in `_data/toc/en.yml` says `"published": true` (since December 2026, all of them do). Its `"notebooks"` go with it.
- Chapters marked `false` are not on the live site at all: not in the sidebar, the contents, search or Previous/Next.

```
python3 publish.py --preview             # builds the live version in _live/, prints how to serve it
python3 publish.py "Update the site" # commits it to the local main branch
git push origin main                     # updates the live site
```

The repository is public, so `staging` can be read on GitHub too.

## Previewing

`jekyll serve` in this folder, then open http://localhost:4000/posttrainingllm/. Comments appear only on the
published site.

## Reader highlights

Readers can select text and press "Highlight"; it is saved in their browser and found again by its
words and their context, so editing a page is safe: a highlight whose words were removed is simply
not drawn. Shared highlights (passages several readers chose, underlined) are set up in
[worker/highlights/README.md](worker/highlights/README.md).
