# Adding or correcting a paper

`papers.bib` is the only file to edit. `README.md` in this folder is generated from it.

**Add by identifier** (arXiv id or DOI):

```bash
python papers/add.py 2405.07987 --topic alignment --note "One line on why it matters."
```

**Or paste a BibTeX entry** into `papers.bib`, add `keywords = {topic},` (and optionally `annote = {...},`), then run `python papers/build.py`.

Topics: `surveys`, `foundations`, `geometry`, `regularization`, `probabilistic`, `identifiability`, `alignment`, `semantics`, `stability`, `evaluation`, `study`, `unsorted`.

Before committing, check the authors, year and venue against the paper itself, and run `python papers/build.py --check`. Write notes in your own words and say when a result depends on specific assumptions. Please do not commit PDFs of papers.
