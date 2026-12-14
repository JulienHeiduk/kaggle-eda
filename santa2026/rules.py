"""Puzzle loading and the exact referee for Santa 2026 - The Elf Calculator.

Rules (as stated in public competitor notebooks and confirmed by replaying every
public program set): starting values sit in registers 0..k-1, an instruction
``[op, i, j, d]`` writes ``R[i] op R[j]`` into ``R[d]``, every result must be a
positive integer no larger than ``value_limit``, division must be exact, a
program may not read an empty register, and every target must appear in some
register at least once. Programs are limited to 4,096 instructions.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

MAX_INSTRUCTIONS = 4096
OPS = ('+', '-', '*', '/')

Instruction = list  # [op, i, j, d]
Program = list[Instruction]


@dataclass(frozen=True)
class Puzzle:
    id: str
    starts: tuple[int, ...]
    targets: tuple[int, ...]
    limit: int
    registers: int

    @property
    def missing_targets(self) -> int:
        """Lower bound: one instruction per target that is not a starting value."""
        return len(set(self.targets) - set(self.starts))


def load_puzzles(path: str | Path) -> dict[str, Puzzle]:
    """Read ``puzzles.csv`` into a dict keyed by puzzle id."""
    puzzles = {}
    with open(path, newline='', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            puzzles[row['id']] = Puzzle(
                id=row['id'],
                starts=tuple(json.loads(row['starting_values'])),
                targets=tuple(json.loads(row['targets'])),
                limit=int(row['value_limit']),
                registers=int(row['registers']),
            )
    return puzzles


def apply_op(op: str, a: int, b: int) -> int | None:
    """Return ``a op b``, or None if the operation is not exact."""
    if op == '+':
        return a + b
    if op == '-':
        return a - b
    if op == '*':
        return a * b
    if op == '/':
        if b == 0 or a % b:
            return None
        return a // b
    return None


def check(puzzle: Puzzle, program: Program) -> str | None:
    """Replay ``program`` on ``puzzle``. Return None if valid, else the reason it fails."""
    if not isinstance(program, list):
        return 'program is not a list'
    if len(program) > MAX_INSTRUCTIONS:
        return f'{len(program)} instructions > {MAX_INSTRUCTIONS}'
    n_reg = puzzle.registers
    reg: list[int | None] = [None] * n_reg
    for k, v in enumerate(puzzle.starts):
        reg[k] = v
    need = set(puzzle.targets) - set(puzzle.starts)
    for step, ins in enumerate(program):
        if not (isinstance(ins, list) and len(ins) == 4 and ins[0] in OPS):
            return f'step {step}: malformed instruction {ins!r}'
        op, i, j, d = ins
        if not all(isinstance(x, int) and not isinstance(x, bool) and 0 <= x < n_reg for x in (i, j, d)):
            return f'step {step}: register out of range in {ins!r}'
        a, b = reg[i], reg[j]
        if a is None or b is None:
            return f'step {step}: reads an empty register'
        v = apply_op(op, a, b)
        if v is None:
            return f'step {step}: inexact division {a} / {b}'
        if v < 1 or v > puzzle.limit:
            return f'step {step}: value {v} outside [1, {puzzle.limit}]'
        reg[d] = v
        need.discard(v)
    if need:
        return f'{len(need)} target(s) never produced'
    return None


def load_programs(path: str | Path) -> dict[str, Program]:
    """Read a submission-style CSV (``id``, ``program``) into a dict. Bad rows are skipped."""
    out = {}
    with open(path, newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or 'id' not in reader.fieldnames or 'program' not in reader.fieldnames:
            return out
        for row in reader:
            try:
                out[row['id']] = json.loads(row['program'])
            except (json.JSONDecodeError, TypeError):
                continue
    return out


def write_programs(path: str | Path, programs: dict[str, Program], order: list[str]) -> None:
    """Write programs as a submission CSV, in the given id order."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with open(tmp, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['id', 'program'])
        for pid in order:
            w.writerow([pid, json.dumps(programs[pid], separators=(',', ':'))])
    tmp.replace(path)
