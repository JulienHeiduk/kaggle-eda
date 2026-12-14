"""Value-set view of a program, and a scheduler that turns a value set back into a program.

A good program never needs the same value twice, so it can be described as a set of
values, each made by one operation on two earlier values (its *recipe*). Order and
registers are decided afterwards by :func:`schedule`, which fails when the values
cannot be kept within the register limit.
"""

from __future__ import annotations

import heapq

from .rules import Program, Puzzle, apply_op

Recipe = tuple[str, int, int]  # (op, operand value a, operand value b)


class ValueSet:
    """Starting values plus produced values with their recipes, in a valid production order."""

    def __init__(self, puzzle: Puzzle, recipes: dict[int, Recipe], order: list[int]):
        self.puzzle = puzzle
        self.starts = set(puzzle.starts)
        self.targets = set(puzzle.targets) - self.starts
        self.recipes = recipes
        self.order = order

    @classmethod
    def from_program(cls, puzzle: Puzzle, program: Program) -> 'ValueSet':
        """Replay ``program`` and keep the first recipe of every new value (recomputations collapse)."""
        reg: list[int | None] = [None] * puzzle.registers
        for k, v in enumerate(puzzle.starts):
            reg[k] = v
        recipes: dict[int, Recipe] = {}
        order: list[int] = []
        starts = set(puzzle.starts)
        for op, i, j, d in program:
            a, b = reg[i], reg[j]
            v = apply_op(op, a, b)
            reg[d] = v
            if v not in starts and v not in recipes:
                recipes[v] = (op, a, b)
                order.append(v)
        return cls(puzzle, recipes, order)

    def __len__(self) -> int:
        return len(self.recipes)

    def users(self) -> dict[int, set[int]]:
        """Map each value to the produced values that use it as an operand."""
        users: dict[int, set[int]] = {v: set() for v in self.recipes}
        for v in self.starts:
            users[v] = set()
        for v, (_, a, b) in self.recipes.items():
            users[a].add(v)
            users[b].add(v)
        return users

    def prune(self) -> 'ValueSet':
        """Drop values that no target depends on (dead code)."""
        needed: set[int] = set()
        stack = [t for t in self.targets if t in self.recipes]
        while stack:
            v = stack.pop()
            if v in needed or v not in self.recipes:
                continue
            needed.add(v)
            _, a, b = self.recipes[v]
            stack.extend((a, b))
        if len(needed) == len(self.recipes):
            return self
        return ValueSet(self.puzzle, {v: r for v, r in self.recipes.items() if v in needed},
                        [v for v in self.order if v in needed])


def _topo_by_key(vs: ValueSet, key: dict[int, float]) -> list[int]:
    """Topological order of produced values, choosing the ready value with the smallest key."""
    pending = {v: sum(1 for x in (a, b) if x in vs.recipes) - (1 if a == b and a in vs.recipes else 0)
               for v, (_, a, b) in vs.recipes.items()}
    users = vs.users()
    heap = [(key[v], v) for v, n in pending.items() if n == 0]
    heapq.heapify(heap)
    out = []
    while heap:
        _, v = heapq.heappop(heap)
        out.append(v)
        for u in users[v]:
            pending[u] -= 1
            if pending[u] == 0:
                heapq.heappush(heap, (key[u], u))
    return out if len(out) == len(vs.recipes) else []


def _demand_order(vs: ValueSet, key: dict[int, float]) -> list[int]:
    """Emit targets in key order, each preceded by its not-yet-emitted ancestors (keeps live ranges short)."""
    done: set[int] = set()
    out: list[int] = []
    roots = sorted((v for v in vs.recipes if v in vs.targets), key=lambda v: key[v])
    roots += sorted((v for v in vs.recipes if v not in vs.targets), key=lambda v: key[v])
    active: set[int] = set()
    for root in roots:
        stack = [(root, False)]
        while stack:
            v, expanded = stack.pop()
            if v in done or v not in vs.recipes:
                continue
            if expanded:
                active.discard(v)
                done.add(v)
                out.append(v)
                continue
            if v in active:
                return []  # cycle: not a valid program
            active.add(v)
            stack.append((v, True))
            _, a, b = vs.recipes[v]
            for x in sorted({a, b}, key=lambda x: -key.get(x, -1)):
                if x not in done and x in vs.recipes:
                    stack.append((x, False))
    return out


def allocate(vs: ValueSet, order: list[int]) -> Program | None:
    """Assign registers for production ``order``. Return the program, or None if it needs too many registers."""
    puzzle = vs.puzzle
    last_use: dict[int, int] = {}
    for i, v in enumerate(order):
        _, a, b = vs.recipes[v]
        last_use[a] = i
        last_use[b] = i
    dying: dict[int, list[int]] = {}
    for x, i in last_use.items():
        dying.setdefault(i, []).append(x)

    reg_of: dict[int, int] = {}
    free: list[int] = []
    for k, v in enumerate(puzzle.starts):
        if v in last_use and v not in reg_of:
            reg_of[v] = k
        else:
            free.append(k)
    free.extend(range(len(puzzle.starts), puzzle.registers))
    free.sort(reverse=True)

    program: Program = []
    for i, v in enumerate(order):
        op, a, b = vs.recipes[v]
        ra, rb = reg_of[a], reg_of[b]
        for x in dying.get(i, ()):
            free.append(reg_of.pop(x))
        if not free:
            return None
        d = free.pop()
        program.append([op, ra, rb, d])
        if v in last_use and last_use[v] > i:
            reg_of[v] = d
        else:
            free.append(d)
    return program


def schedule(vs: ValueSet, key: dict[int, float] | None = None) -> Program | None:
    """Turn a value set into a program within the register limit, trying two orders."""
    if key is None:
        key = {v: i for i, v in enumerate(vs.order)}
    for order in (_topo_by_key(vs, key), _demand_order(vs, key)):
        if order:
            prog = allocate(vs, order)
            if prog is not None:
                return prog
    return None
