"""Cut-and-regrow local search on value sets (pure Python).

One move: pick a value ``v``, cut it together with its *private cone* (helpers used only
by the cut values), then regrow ``v`` from the remaining values with one new value
(``v = x op y``) or two (``v = x op w`` with ``w = y op z``). If the regrow needs fewer
values than were cut, the program got shorter. Equal-length moves are accepted to walk
across plateaus, and rare one-step-longer moves let the search restructure (annealing).
Every candidate must fit in the register limit, and every improvement is replayed by
the referee before it is kept.
"""

from __future__ import annotations

import random
import time

from .rules import Program, Puzzle, check
from .valueset import ValueSet, schedule

_OPS = ('+', '-', '*', '/')


def _combine(op: str, a: int, b: int, limit: int) -> int | None:
    if op == '+':
        v = a + b
    elif op == '-':
        v = a - b
    elif op == '*':
        v = a * b
    else:
        if a % b:
            return None
        v = a // b
    return v if 1 <= v <= limit else None


def _pair_table(values: list[int], limit: int) -> dict[int, list[tuple[str, int, int]]]:
    """Every value one operation away from ``values``, with the recipes that make it."""
    table: dict[int, list[tuple[str, int, int]]] = {}
    n = len(values)
    for i in range(n):
        a = values[i]
        for j in range(n):
            b = values[j]
            if j >= i:
                s = a + b
                if s <= limit:
                    table.setdefault(s, []).append(('+', a, b))
                p = a * b
                if p <= limit:
                    table.setdefault(p, []).append(('*', a, b))
            if a > b:
                table.setdefault(a - b, []).append(('-', a, b))
                if a % b == 0:
                    table.setdefault(a // b, []).append(('/', a, b))
    return table


def _partners(t: int, x: int, limit: int):
    """Yield (w, op, a, b) such that t = a op b, one operand being x and the other w."""
    if t > x:
        yield t - x, '+', x, t - x          # t = x + w
    yield t + x, '-', t + x, x              # t = w - x
    if x > t:
        yield x - t, '-', x, x - t          # t = x - w
    if t % x == 0:
        yield t // x, '*', x, t // x        # t = x * w
    if x % t == 0:
        yield x // t, '/', x, x // t        # t = x / w
    if t * x <= limit:
        yield t * x, '/', t * x, x          # t = w / x


class Walker:
    """Run the cut-and-regrow walk on one puzzle, starting from a valid program."""

    def __init__(self, puzzle: Puzzle, program: Program, seed: int = 0, plateau: float = 0.9, uphill: float = 0.003):
        self.puzzle = puzzle
        self.rng = random.Random(seed)
        self.plateau = plateau
        self.uphill = uphill
        self.best = program
        vs = ValueSet.from_program(puzzle, program).prune()
        prog = schedule(vs)
        if prog is not None and len(prog) < len(program) and check(puzzle, prog) is None:
            self.best = prog
        self.vs = vs
        self._table = None
        self.moves = self.accepted = 0

    def _try_move(self) -> bool:
        vs, rng, limit = self.vs, self.rng, self.puzzle.limit
        produced = list(vs.recipes)
        if not produced:
            return False
        v = rng.choice(produced)
        users = vs.users()

        cone = {v}
        stack = [v]
        while stack:
            c = stack.pop()
            _, a, b = vs.recipes[c]
            for u in (a, b):
                if u in vs.recipes and u not in vs.targets and u not in cone and users[u] <= cone:
                    cone.add(u)
                    stack.append(u)
        outside_users = users[v] - cone
        if v not in vs.targets and not outside_users:
            new = {}  # v is dead code: removing the cone is a pure saving
        else:
            desc: set[int] = set()
            stack = list(outside_users)
            while stack:
                u = stack.pop()
                if u not in desc:
                    desc.add(u)
                    stack.extend(users[u])
            banned = cone | desc
            avail = [x for x in vs.starts] + [x for x in vs.order if x not in banned]
            avail_set = set(avail)
            options = []
            for x in avail:
                for w, op, a, b in _partners(v, x, limit):
                    if w in avail_set:
                        options.append({v: (op, a, b)})
            if len(cone) >= 2 or rng.random() < self.uphill:
                if self._table is None:
                    self._table = _pair_table(list(vs.starts) + vs.order, limit)
                table = self._table
                for x in avail:
                    for w, op, a, b in _partners(v, x, limit):
                        if w == v or w in avail_set or w in vs.starts:
                            continue
                        for rop, ra, rb in table.get(w, ()):
                            if ra in avail_set and rb in avail_set:
                                options.append({w: (rop, ra, rb), v: (op, a, b)})
                                break
            if not options:
                return False
            best_size = min(len(o) for o in options)
            pool = [o for o in options if len(o) == best_size]
            new = rng.choice(pool)
            if set(new) == cone and all(vs.recipes[k] == r for k, r in new.items()):
                return False

        delta = len(new) - len(cone)
        if delta > 0 and not (delta == 1 and rng.random() < self.uphill):
            return False
        if delta == 0 and rng.random() > self.plateau:
            return False

        recipes = {k: r for k, r in vs.recipes.items() if k not in cone}
        if any(k in recipes or k in vs.starts for k in new):
            return False
        recipes.update(new)
        key = {k: i for i, k in enumerate(vs.order)}
        base = key.get(v, len(vs.order))
        for n, k in enumerate(new):
            key[k] = base - 0.5 + n * 0.01
        order = [k for k in vs.order if k in recipes] + [k for k in new if k not in vs.order]
        cand = ValueSet(self.puzzle, recipes, order)
        prog = schedule(cand, key)
        if prog is None:
            return False
        # rebuild the production order from the scheduled program
        cand.order = []
        rv: list[int | None] = [None] * self.puzzle.registers
        for k, s in enumerate(self.puzzle.starts):
            rv[k] = s
        for op, i, j, d in prog:
            a, b = rv[i], rv[j]
            val = _combine(op, a, b, self.puzzle.limit)
            rv[d] = val
            cand.order.append(val)
        self.vs = cand
        self._table = None
        self.accepted += 1
        if len(prog) < len(self.best) and check(self.puzzle, prog) is None:
            self.best = prog
        return True

    def run(self, seconds: float) -> Program:
        """Walk for ``seconds`` and return the shortest valid program seen."""
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self.moves += 1
            self._try_move()
            if len(self.vs) > len(self.best) + 3:
                self.vs = ValueSet.from_program(self.puzzle, self.best).prune()
                self._table = None
        return self.best


def improve_one(args: tuple) -> tuple[str, Program, int, int]:
    """Worker entry point: (puzzle, program, seconds, seed) -> (id, best program, moves, accepted)."""
    puzzle, program, seconds, seed = args
    walker = Walker(puzzle, program, seed=seed)
    best = walker.run(seconds)
    return puzzle.id, best, walker.moves, walker.accepted
