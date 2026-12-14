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

## GPU deep rebuild

`gpu/deep_rebuild.cu` is a CUDA/C++ engine. For every value X, it cuts X and its private
cone, then looks for a rebuild with fewer new values: up to 3 new values on the CPU, and 4 on
the GPU (`X = w1 o (w2 o c)` and the chain `X = (((w o b) o a) o e)`). Python applies each
proposed move, schedules registers and replays the program with the referee before keeping it.

```bash
python -m santa2026 build-gpu   # needs the CUDA toolkit (>= 11.6 with VS 2022) and MSVC
python -m santa2026 deep        # all puzzles, repeats on the ones that improved
python -m santa2026 deep --no-gpu
```

A full pass over the 1,000 puzzles takes about 2 minutes on an RTX 2070 Super. On 50
weaker solver programs it saves 35 instructions; on the public frontier (124,468) it finds
nothing, so every single-cone rebuild with at most 4 new values is already exhausted there.

### Plateau walk (long runs)

`python -m santa2026 walk` runs the engine's walk mode. Each step cuts a random value and
rebuilds it: shorter rebuilds are always taken, otherwise a random equal-length one is (a
plateau move), and 1% of steps take a one-longer rebuild, with a restart from the best program
if the walk drifts more than 2 above it. Registers are re-allocated in C++ at every step; every
program reported is replayed by the referee in Python and saved at once, so Ctrl-C is safe.

```bash
python -m santa2026 walk --seconds 120 --workers 14 --rounds 3   # ~7 h over all puzzles
```

On 48 weaker solver programs, 10 s each, the walk saves 137 instructions (a single deep pass
saves 35). On the public frontier, gains are rare: expect a few per hour at best.

## Modules

| Module | Role |
|---|---|
| `rules.py` | Puzzle loading, CSV I/O, and the referee `check()`: values in `[1, value_limit]`, exact division, no empty-register reads, at most 4,096 instructions, every target produced. |
| `sources.py` | Kaggle CLI wrapper: list public notebooks by score, download their outputs. |
| `merge.py` | Shortest valid program per puzzle across all sources. |
| `valueset.py` | A program as a *value set* (each value with one recipe), and a scheduler that turns a value set back into a program within 48 registers. |
| `deep.py` | Builds and drives the CUDA engine, applies and verifies its moves. |
| `search.py` | Cut-and-regrow walk: cut a value and its private helpers, regrow it with 1-2 new values, accept shorter or equal moves (plus rare longer ones), and keep the best valid program. |

## How good is it?

The merge reproduces the public frontier. The pure-Python search is a light version of the
methods used by the top notebooks: it shortens programs from weaker solvers within seconds,
but programs already on the public frontier have been polished for hundreds of CPU and GPU
hours, so gains there are rare. Going further needs heavier compiled searches (deep
rebuilds, CP-SAT recombination), as described in section 14 of the
[competition EDA](../notebooks/santa-2026/eda.ipynb).
