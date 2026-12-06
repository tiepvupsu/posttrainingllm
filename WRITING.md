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

Keep `slug` and `permalink` unchanged once a page is published: they are its address and its comment thread.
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
<div class="workedexample" markdown="1">

**Worked example: the probability of answer A**

Text, math and lists as usual.

</div>
```

Classes: `keyidea` (Key idea), `workedexample`, `derivation` (Step by step), `pitfall`, `llmlink`, `analogy`,
`interview`. Theorems: `<div class="theorem theorem-proposition" id="prop:name" markdown="1">` with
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

## Previewing

`jekyll serve` in this folder, then open http://localhost:4000/posttrainingllm/. Comments appear only on the
published site.
