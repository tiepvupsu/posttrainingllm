# Working on this site

This repository holds the pages and practice notebooks of *Post-Training LLMs from First Principles*.
[WRITING.md](WRITING.md) covers the format: front matter, math, boxes, figures, notebooks, publishing commands. Read it
before editing a page. This file covers how the author wants the content written and the work done.

## Writing

- **Readers** know general machine learning but not reinforcement learning or LLM post-training.
- **Concise, coherent, cohesive.** Say each thing once, use short plain sentences, and make each paragraph follow from the
  one before. Cut repetition, but keep every derivation step and worked example.
- **First principles, small steps.** Break an idea into the smallest understandable pieces, and explain why before how.
  Follow each key equation with a worked example whose numbers can be checked by hand. Leave out a proof that only
  repeats an argument already on the page.
- **Each page stands alone.** Define every concept and symbol before using it, or link to the earlier page that does. A
  link to a later page is fine as a pointer, but the text must make sense without it.
- **Later chapters:** leave out a mention of something from a later chapter if the reader does not need it. Otherwise say
  explicitly that it is discussed later ("GRPO, discussed in a later chapter"). Never mention it as if the reader already knew it.
- **Running example:** the shirt-discount prompt with answers A, B and C ([next-token.md](next-token.md)). Use it before
  inventing another example, and keep its numbers consistent across pages.
- **Notation:** prompt $s_0$, state $s_t$, action (token) $a_t$, response $\bm a$, policy $\pi_\theta$. Follow
  [notation.md](notation.md), and update it when a page adds a symbol.
- **Correct claims.** Recompute the numbers and check the citations. Say when a claim holds only under a condition (a worst
  case, a model size, sampling at temperature 1). Never invent a result: experimental numbers come from a real run.

## Structure

- **Chapter introduction:** a few paragraphs that connect from the previous chapter. Not a list of what each page covers.
- **Page opening:** a one-line bridge from the page before.
- **Page order:** intuition, then the main goal, then the derivation, then the algorithm.
  - *Intuition:* the idea in plain words, with a small example and no new notation.
  - *Main goal:* what we want, as a formula, on the running example.
  - *Derivation:* from the goal to the update, in small steps. Introduce a tool (a lemma, a trick) where it is needed.
  - *Algorithm:* the steps to run, then a worked example, code and extensions.

  Skip a step the page does not need, but keep the order. Never open with a technique before saying what it is for.
  These are steps in the content, not heading names: title each section by its idea (see Titles below).
- **Page ending:** the basic method that works, its limits, and a pointer to where they are fixed. Not every variant.
  If the page already gave the method's steps, do not restate them: end with the limits.
- **Subsections** are fine-grained, one idea each.
- **Titles** are short noun phrases that name the main idea ("The expected reward", "Gradient ascent"), not sentences.
  Avoid generic headings repeated across pages, such as "The intuition" or "The goal". Avoid abbreviations such as RL
  or KL in chapter titles.
- **No chapter or section numbers** in the text. The sidebar gives the order; refer to other pages by link.
- **A figure makes one point.** Show only what the page has introduced, and say the point in the text.
- **Code:** keep short core functions on the page. Fold code that gives away a notebook exercise behind "Show code", with
  the "Try it yourself" link above it.

## Names and links

- File name = `slug` = address, and it matches the content. After a rename, redirect the old address and never reuse it.
- Before renaming a heading, search the pages and `notebooks/src/` for links to it. Keep the old anchor
  (`## New title {#old-anchor}`) or update every link.

## How to work

- **Read the file from disk first.** The author edits these files too: keep uncommitted edits, and never discard or
  overwrite them.
- **Stay in scope.** Work only on the pages and notebooks in this repository.
- **Small edits:** make them, check the page in a local preview, and leave them uncommitted for the author to review.
- **Whole-site flow checks** (story, repetition, order, notation, undefined terms), for example after a chapter is added or
  rewritten: report the findings first, and edit only after the author agrees.
- **Commit, push, open a pull request and merge are separate steps.** Do only the one the author asked for.

## Branches and publishing

- `main` is the live site: merging a pull request into it publishes. Never commit to it directly, never rewrite it, and
  merge only when the author clearly asks to publish.
- **A chapter is edited on its own branch,** started from `main`, together with any edits to chapters that are already live.
  Check `git branch --show-current` before editing.
- `staging` is the full draft. Edit only chapters that have no branch yet there, and never merge `staging` into `main` or
  into a chapter branch: that would publish the drafts.
- To start the next chapter, or to bring `staging` up to date after a merge, follow
  [WRITING.md](WRITING.md#branches-and-the-live-site). Ask before changing the `"published"` marks.
- On a chapter branch, do not link to a page that is not there: write plain text. A new top-level `.md` file that is not a
  page must be added to `exclude` in `_config.yml`, and on `staging` to `GUIDES` or `DRAFT_ONLY` in `publish.py`.

## This repository is public

- That includes every branch, code comments, commit messages and history. Add no personal information about the
  author beyond what the Preface already says.
- Commit with the author's GitHub noreply address, and put no links to chat sessions in commit messages.
