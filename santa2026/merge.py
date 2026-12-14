"""Per-puzzle merge: keep the shortest valid program for each puzzle across all sources."""

from __future__ import annotations

from pathlib import Path

from .rules import Program, Puzzle, check, load_programs


def merge(puzzles: dict[str, Puzzle], sources: list[Path], log=print) -> tuple[dict[str, Program], dict[str, str]]:
    """Return (best program per puzzle, name of the source it came from).

    Every candidate is replayed by the referee; invalid ones are counted and skipped.
    Ties keep the program seen first, so list preferred sources first.
    """
    best: dict[str, Program] = {}
    origin: dict[str, str] = {}
    for path in sources:
        name = path.parent.name if path.name == 'submission.csv' else path.stem
        progs = load_programs(path)
        valid = invalid = won = 0
        for pid, prog in progs.items():
            puzzle = puzzles.get(pid)
            if puzzle is None or check(puzzle, prog) is not None:
                invalid += 1
                continue
            valid += 1
            if pid not in best or len(prog) < len(best[pid]):
                best[pid] = prog
                origin[pid] = name
                won += 1
        total = sum(len(p) for p in progs.values() if p is not None)
        log(f'  {name:<70} valid {valid:>4}  invalid {invalid:>3}  improved {won:>4}  ({total:,} instr. as published)')
    missing = [pid for pid in puzzles if pid not in best]
    if missing:
        log(f'  WARNING: no valid program for {len(missing)} puzzles: {missing[:5]}...')
    return best, origin
