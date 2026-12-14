"""Deep rebuild: drive the compiled CUDA/C++ engine (``gpu/deep_rebuild.cu``) from Python.

The engine proposes moves (cut a value and its private cone, rebuild it with fewer new
values). This module applies each move to the value set, schedules registers, replays the
program with the referee, and keeps it only if it is valid and shorter.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

from .rules import Program, Puzzle, check
from .valueset import ValueSet, schedule

GPU_DIR = Path(__file__).parent / 'gpu'
SOURCE = GPU_DIR / 'deep_rebuild.cu'
EXE = GPU_DIR / 'bin' / ('deep_rebuild.exe' if os.name == 'nt' else 'deep_rebuild')


def _find_vcvars() -> str | None:
    vswhere = Path(os.environ.get('ProgramFiles(x86)', r'C:\Program Files (x86)')) / \
        'Microsoft Visual Studio' / 'Installer' / 'vswhere.exe'
    if vswhere.exists():
        res = subprocess.run([str(vswhere), '-latest', '-products', '*', '-property', 'installationPath'],
                             capture_output=True, text=True)
        path = Path(res.stdout.strip()) / 'VC' / 'Auxiliary' / 'Build' / 'vcvars64.bat'
        if path.exists():
            return str(path)
    return None


def _find_nvcc() -> str | None:
    """The newest CUDA toolkit's nvcc (CUDA_PATH may point at an older one)."""
    root = Path(os.environ.get('ProgramFiles', r'C:\Program Files')) / 'NVIDIA GPU Computing Toolkit' / 'CUDA'
    if root.exists():
        versions = sorted((p for p in root.iterdir() if (p / 'bin' / 'nvcc.exe').exists()),
                          key=lambda p: tuple(int(x) for x in p.name.lstrip('v').split('.') if x.isdigit()))
        if versions:
            return str(versions[-1] / 'bin' / 'nvcc.exe')
    return shutil.which('nvcc')


def build(arch: str = 'native') -> Path:
    """Compile the engine with nvcc. On Windows, MSVC is set up through vcvars64.bat."""
    nvcc = _find_nvcc()
    if not nvcc:
        raise SystemExit('nvcc not found: install the CUDA toolkit.')
    EXE.parent.mkdir(parents=True, exist_ok=True)
    cmd = f'"{nvcc}" -O3 -std=c++17 -arch={arch} -o "{EXE}" "{SOURCE}"'
    if os.name == 'nt':
        vcvars = _find_vcvars()
        if not vcvars:
            raise SystemExit('Visual Studio C++ tools not found (vcvars64.bat).')
        bat = EXE.parent / 'build.bat'
        bat.write_text(f'@echo off\r\ncall "{vcvars}" >nul 2>nul\r\n{cmd}\r\n', encoding='utf-8')
        res = subprocess.run(['cmd', '/c', str(bat)], capture_output=True, text=True, errors='replace')
    else:
        res = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if res.returncode != 0 or not EXE.exists():
        raise SystemExit(f'build failed:\n{res.stdout}\n{res.stderr}')
    return EXE


def _engine_input(items: list[tuple[Puzzle, ValueSet]]) -> str:
    lines = [str(len(items))]
    for puzzle, vs in items:
        lines.append(f'{puzzle.id} {puzzle.limit} {puzzle.registers} {len(puzzle.starts)} {len(puzzle.targets)} '
                     f'{len(vs.order)}')
        lines.append(' '.join(map(str, puzzle.starts)))
        lines.append(' '.join(map(str, puzzle.targets)))
        lines.extend(f'{v} {vs.recipes[v][0]} {vs.recipes[v][1]} {vs.recipes[v][2]}' for v in vs.order)
    return '\n'.join(lines) + '\n'


def apply_move(vs: ValueSet, cone: list[int], new: dict[int, tuple]) -> Program | None:
    """Replace ``cone`` by the ``new`` recipes and schedule. Return the program, or None."""
    if any(c not in vs.recipes for c in cone):
        return None
    recipes = {k: r for k, r in vs.recipes.items() if k not in set(cone)}
    if any(v in recipes or v in vs.starts for v in new):
        return None
    recipes.update(new)
    for _, a, b in recipes.values():
        if not ((a in recipes or a in vs.starts) and (b in recipes or b in vs.starts)):
            return None
    key = {k: i for i, k in enumerate(vs.order)}
    base = key[max(cone, key=lambda c: key[c])] if cone else len(vs.order)
    for n, v in enumerate(new):
        key[v] = base - 0.5 + n * 1e-3
    cand = ValueSet(vs.puzzle, recipes, sorted(recipes, key=lambda v: key[v])).prune()
    return schedule(cand, key)


def deep_pass(puzzles: dict[str, Puzzle], best: dict[str, Program], ids: list[str],
              max_new: int = 4, gpu: bool = True, gpu_min_cone: int = 5, max_hits: int = 4,
              log=print) -> dict[str, Program]:
    """One engine run over ``ids``. Return the puzzles it improved, with their new programs."""
    if not EXE.exists():
        build()
    items = [(puzzles[p], ValueSet.from_program(puzzles[p], best[p]).prune()) for p in ids]
    args = [str(EXE), '--max-new', str(max_new), '--gpu-min-cone', str(gpu_min_cone), '--max-hits', str(max_hits)]
    if not gpu:
        args.append('--no-gpu')
    proc = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True)
    out, err = proc.communicate(_engine_input(items))
    if proc.returncode != 0:
        raise RuntimeError(f'engine failed ({proc.returncode}):\n{err[-2000:]}')
    moves: dict[str, list[dict]] = {}
    for line in out.splitlines():
        if line.startswith('{'):
            m = json.loads(line)
            moves.setdefault(m['id'], []).append(m)
    vs_of = {puzzle.id: vs for puzzle, vs in items}
    improved = {}
    for pid, cands in moves.items():
        vs = vs_of[pid]
        cands.sort(key=lambda m: len(m['new']) - len(m['cone']))
        for m in cands:
            new = {v: (op, a, b) for v, op, a, b in m['new']}
            prog = apply_move(vs, m['cone'], new)
            if prog is None or len(prog) >= len(best[pid]) or check(puzzles[pid], prog) is not None:
                continue
            improved[pid] = prog
            log(f'  {pid}: {len(best[pid])} -> {len(prog)}  (cut {len(m["cone"])}, rebuilt with {len(new)})')
            break
    n_moves = sum(len(v) for v in moves.values())
    log(f'  engine: {n_moves} candidate moves on {len(moves)} puzzles; {len(improved)} applied')
    return improved


def walk(puzzles: dict[str, Puzzle], best: dict[str, Program], ids: list[str], seconds: float,
         workers: int, seed: int, on_improve, max_new: int = 4, gpu: bool = True, gpu_min_cone: int = 5,
         max_hits: int = 8, uphill: float = 0.0, log=print) -> dict[str, int]:
    """Run the engine's plateau walk on ``ids`` (``seconds`` each), split across ``workers`` processes.

    Every program the engine reports is replayed with the referee; valid shorter ones are passed
    to ``on_improve(pid, program)`` straight away (called under a lock). Returns walk statistics.
    """
    import tempfile
    import threading
    from concurrent.futures import ThreadPoolExecutor

    if not EXE.exists():
        build()
    lock = threading.Lock()
    stats = {'puzzles': 0, 'steps': 0, 'accepted': 0, 'improved': 0}
    chunks = [ids[i::workers] for i in range(workers) if ids[i::workers]]
    tmpdir = Path(tempfile.mkdtemp(prefix='santa2026-walk-'))

    def run_chunk(n: int, chunk: list[str]) -> None:
        items = [(puzzles[p], ValueSet.from_program(puzzles[p], best[p]).prune()) for p in chunk]
        inp = tmpdir / f'in{n}.txt'
        inp.write_text(_engine_input(items), encoding='utf-8')
        args = [str(EXE), '--walk', str(seconds), '--seed', str(seed * 1000 + n), '--max-new', str(max_new),
                '--gpu-min-cone', str(gpu_min_cone), '--max-hits', str(max_hits), '--uphill', str(uphill)]
        if not gpu:
            args.append('--no-gpu')
        with open(inp, encoding='utf-8') as fin:
            proc = subprocess.Popen(args, stdin=fin, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
            for line in proc.stdout:
                if not line.startswith('{'):
                    continue
                r = json.loads(line)
                with lock:
                    stats['puzzles'] += 1
                    stats['steps'] += r['steps']
                    stats['accepted'] += r['accepted']
                    prog = r.get('program')
                    pid = r['id']
                    if prog and len(prog) < len(best[pid]) and check(puzzles[pid], prog) is None:
                        stats['improved'] += 1
                        log(f'  {pid}: {len(best[pid])} -> {len(prog)}  ({r["steps"]} steps, '
                            f'{r["accepted"]} moves accepted)')
                        on_improve(pid, prog)
            proc.wait()
            if proc.returncode != 0:
                log(f'  worker {n} exited with code {proc.returncode}')

    with ThreadPoolExecutor(len(chunks)) as ex:
        list(ex.map(run_chunk, range(len(chunks)), chunks))
    shutil.rmtree(tmpdir, ignore_errors=True)
    return stats
