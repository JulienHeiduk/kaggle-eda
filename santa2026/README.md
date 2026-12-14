# santa2026: building a submission for Santa 2026 - The Elf Calculator

A small pure-Python pipeline (standard library only) that produces a valid
`submission.csv` for the [Santa 2026](https://www.kaggle.com/competitions/santa-2026) competition:

1. **fetch:** download `submission.csv` from the best-scoring public notebooks.
2. **merge:** replay every program with an exact referee and keep the shortest valid
   program for each puzzle (the "per-puzzle merge" used by the top public notebooks).
3. **improve:** run a cut-and-regrow local search on each program (see below).
4. **verify:** replay the final file. Nothing invalid is ever written.
5. **submit:** send it to Kaggle, only when asked explicitly with `--yes`.

## Usage

Run from the repository root, with the competition data in `data/puzzles.csv`
(`kaggle competitions download -c santa-2026 -p data/`, then unzip):

```bash
python -m santa2026 build --top 15 --seconds 20   # fetch + merge + improve + verify
python -m santa2026 improve --seconds 60 --limit 200 --rounds 3   # more search on the longest programs
python -m santa2026 verify                          # replay submissions/submission.csv
python -m santa2026 submit -m "merge + search" --yes
```

Outputs go to `submissions/` (`submission.csv` and `origin.csv`, which names the source of
every program). Downloads are cached in `data/santa2026/sources/`. Both are ignored by git.
`improve` saves after every gain, so it can be stopped at any time.

## Modules

| Module | Role |
|---|---|
| `rules.py` | Puzzle loading, CSV I/O, and the referee `check()`: values in `[1, value_limit]`, exact division, no empty-register reads, at most 4,096 instructions, every target produced. |
| `sources.py` | Kaggle CLI wrapper: list public notebooks by score, download their outputs. |
| `merge.py` | Shortest valid program per puzzle across all sources. |
| `valueset.py` | A program as a *value set* (each value with one recipe), and a scheduler that turns a value set back into a program within 48 registers. |
| `search.py` | Cut-and-regrow walk: cut a value and its private helpers, regrow it with 1-2 new values, accept shorter or equal moves (plus rare longer ones), and keep the best valid program. |

## How good is it?

The merge reproduces the public frontier. The pure-Python search is a light version of the
methods used by the top notebooks: it shortens programs from weaker solvers within seconds,
but programs already on the public frontier have been polished for hundreds of CPU and GPU
hours, so gains there are rare. Going further needs heavier compiled searches (deep
rebuilds, CP-SAT recombination), as described in section 14 of the
[competition EDA](../notebooks/santa-2026/eda.ipynb).
