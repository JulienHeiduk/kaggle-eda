"""Command line for building a Santa 2026 submission.

    python -m santa2026 fetch   [--top 10] [--kernel owner/slug ...]
    python -m santa2026 merge
    python -m santa2026 improve [--seconds 20] [--workers N] [--rounds 1] [--ids ...]
    python -m santa2026 verify  [path]
    python -m santa2026 build-gpu                           # compile the CUDA deep-rebuild engine
    python -m santa2026 deep    [--rounds 10] [--max-new 4] [--no-gpu]
    python -m santa2026 walk    [--seconds 60] [--workers 12] [--rounds 1]   # plateau walk, runs for long
    python -m santa2026 build   [--top 10] [--seconds 20]   # fetch + merge + improve + verify
    python -m santa2026 submit  --message "..." --yes

Run from the repository root. Outputs go to ``submissions/`` (not tracked by git).
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
import zlib
from multiprocessing import Pool
from pathlib import Path

from . import sources
from .merge import merge
from .rules import check, load_programs, load_puzzles, write_programs
from .search import improve_one

ROOT = Path.cwd()
PUZZLES = ROOT / 'data' / 'puzzles.csv'
CACHE = ROOT / 'data' / 'santa2026' / 'sources'
OUT = ROOT / 'submissions'
BEST = OUT / 'submission.csv'
ORIGIN = OUT / 'origin.csv'
LOCAL_SOURCES = [
    ROOT / 'data' / 'programs_127364.csv',
    ROOT / 'data' / 'own_programs.csv',
    ROOT / 'data' / 'sample_submission.csv',
]


def _puzzles():
    if not PUZZLES.exists():
        sys.exit(f'{PUZZLES} not found. Download the competition data first:\n'
                 f'  kaggle competitions download -c santa-2026 -p data/  (then unzip)')
    return load_puzzles(PUZZLES)


def _total(programs) -> int:
    return sum(len(p) for p in programs.values())


def _save(puzzles, best, origin):
    write_programs(BEST, best, list(puzzles))
    with open(ORIGIN, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['id', 'instructions', 'source'])
        for pid in puzzles:
            w.writerow([pid, len(best[pid]), origin.get(pid, '')])


def _load_origin() -> dict[str, str]:
    if not ORIGIN.exists():
        return {}
    with open(ORIGIN, newline='', encoding='utf-8') as f:
        return {r['id']: r['source'] for r in csv.DictReader(f)}


def cmd_fetch(args):
    print(f'Fetching the top {args.top} public notebooks by score (+ {len(args.kernel)} extra)...')
    paths = sources.fetch(args.top, args.kernel, CACHE)
    print(f'{len(paths)} submission files in {CACHE}')


def cmd_merge(args):
    puzzles = _puzzles()
    candidates = []
    if BEST.exists():
        candidates.append(BEST)  # our current best first, so ties keep it
    candidates += sources.cached_sources(CACHE) + [p for p in LOCAL_SOURCES if p.exists()]
    print(f'Merging {len(candidates)} sources (every program replayed by the referee):')
    previous = _load_origin()
    best, origin = merge(puzzles, candidates)
    for pid, src in origin.items():
        if src == 'submission' and pid in previous:
            origin[pid] = previous[pid]  # keep provenance of programs carried over from our last best
    if len(best) < len(puzzles):
        sys.exit('Some puzzles have no valid program; not writing a submission.')
    _save(puzzles, best, origin)
    print(f'Merged: {_total(best):,} instructions -> {BEST}')


def cmd_improve(args):
    puzzles = _puzzles()
    if not BEST.exists():
        sys.exit(f'{BEST} not found: run `python -m santa2026 merge` first.')
    best = load_programs(BEST)
    origin = _load_origin()
    ids = args.ids or sorted(puzzles, key=lambda p: -len(best[p]))
    if args.limit:
        ids = ids[:args.limit]
    start_total = _total(best)
    print(f'Improving {len(ids)} puzzles for {args.seconds}s each, {args.rounds} round(s), {args.workers} workers. '
          f'Start: {start_total:,}')
    t0 = time.time()
    for rnd in range(args.rounds):
        jobs = [(puzzles[p], best[p], args.seconds, zlib.crc32(f'{p}:{rnd}:{args.seed}'.encode())) for p in ids]
        gained = 0
        with Pool(args.workers) as pool:
            for n, (pid, prog, moves, acc) in enumerate(pool.imap_unordered(improve_one, jobs), 1):
                if len(prog) < len(best[pid]) and check(puzzles[pid], prog) is None:
                    gained += len(best[pid]) - len(prog)
                    print(f'  {pid}: {len(best[pid])} -> {len(prog)}  ({moves} moves, {acc} accepted)')
                    best[pid] = prog
                    origin[pid] = 'santa2026-search'
                    _save(puzzles, best, origin)
                if n % 100 == 0:
                    print(f'  round {rnd + 1}: {n}/{len(jobs)} done, {gained} saved this round, '
                          f'{time.time() - t0:.0f}s elapsed')
        print(f'Round {rnd + 1}: saved {gained}. Total now {_total(best):,}')
    print(f'Done: {start_total:,} -> {_total(best):,} ({start_total - _total(best)} saved) -> {BEST}')


def cmd_build_gpu(args):
    from .deep import build
    print(f'Built {build(args.arch)}')


def cmd_deep(args):
    from .deep import deep_pass
    puzzles = _puzzles()
    if not BEST.exists():
        sys.exit(f'{BEST} not found: run `python -m santa2026 merge` first.')
    best = load_programs(BEST)
    origin = _load_origin()
    ids = args.ids or list(puzzles)
    start_total = _total(best)
    print(f'Deep rebuild on {len(ids)} puzzles (max {args.max_new} new values, '
          f'{"GPU" if not args.no_gpu else "CPU only"}). Start: {start_total:,}')
    for rnd in range(args.rounds):
        improved = deep_pass(puzzles, best, ids, max_new=args.max_new, gpu=not args.no_gpu,
                             gpu_min_cone=args.gpu_min_cone)
        for pid, prog in improved.items():
            best[pid] = prog
            origin[pid] = 'santa2026-deep'
        if improved:
            _save(puzzles, best, origin)
        print(f'Round {rnd + 1}: {len(improved)} puzzles improved. Total now {_total(best):,}')
        if not improved:
            break
        ids = list(improved)  # only programs that changed can offer new moves
    print(f'Done: {start_total:,} -> {_total(best):,} ({start_total - _total(best)} saved) -> {BEST}')


def cmd_walk(args):
    import random
    from .deep import walk
    puzzles = _puzzles()
    if not BEST.exists():
        sys.exit(f'{BEST} not found: run `python -m santa2026 merge` first.')
    best = load_programs(BEST)
    origin = _load_origin()
    start_total = _total(best)
    ids = args.ids or list(puzzles)
    est = len(ids) * args.seconds * args.rounds / args.workers
    print(f'Plateau walk: {len(ids)} puzzles x {args.seconds}s, {args.rounds} round(s), {args.workers} workers '
          f'(about {est / 3600:.1f} h). Start: {start_total:,}. Gains are saved as they come; Ctrl-C is safe.')

    def on_improve(pid, prog):
        best[pid] = prog
        origin[pid] = 'santa2026-walk'
        _save(puzzles, best, origin)

    t0 = time.time()
    for rnd in range(args.rounds):
        order = list(ids)
        random.Random(args.seed * 7919 + rnd).shuffle(order)
        stats = walk(puzzles, best, order, args.seconds, args.workers, args.seed * 100 + rnd, on_improve,
                     max_new=args.max_new, gpu=not args.no_gpu, gpu_min_cone=args.gpu_min_cone,
                     uphill=args.uphill)
        print(f'Round {rnd + 1}: {stats["improved"]} puzzles improved, {stats["steps"]:,} steps, '
              f'{stats["accepted"]:,} moves accepted. Total now {_total(best):,} ({time.time() - t0:.0f}s)')
    print(f'Done: {start_total:,} -> {_total(best):,} ({start_total - _total(best)} saved) -> {BEST}')


def cmd_verify(args):
    puzzles = _puzzles()
    path = Path(args.path) if args.path else BEST
    programs = load_programs(path)
    bad = {pid: check(puzzles[pid], programs[pid]) for pid in puzzles if pid in programs}
    bad = {k: v for k, v in bad.items() if v}
    missing = [pid for pid in puzzles if pid not in programs]
    print(f'{path}: {len(programs)} programs, {_total(programs):,} instructions, '
          f'{len(bad)} invalid, {len(missing)} missing')
    for pid, why in list(bad.items())[:10]:
        print(f'  {pid}: {why}')
    if bad or missing:
        sys.exit(1)
    if path.stat().st_size > 50 * 1024 * 1024:
        print('WARNING: file is larger than 50 MB')
    print('OK: every program is valid.')


def cmd_build(args):
    cmd_fetch(args)
    cmd_merge(args)
    if args.seconds > 0:
        cmd_improve(args)
    args.path = None
    cmd_verify(args)


def cmd_submit(args):
    args.path = None
    cmd_verify(args)
    if not args.yes:
        sys.exit('Not submitted: add --yes to send submissions/submission.csv to Kaggle.')
    print(sources.kaggle('competitions', 'submit', '-c', sources.COMPETITION, '-f', str(BEST), '-m', args.message))


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(errors='replace')  # Kaggle output can hold characters the console can't encode
    p = argparse.ArgumentParser(prog='python -m santa2026', description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)

    def improve_opts(sp):
        sp.add_argument('--seconds', type=float, default=20, help='search time per puzzle (0 to skip)')
        sp.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 1))
        sp.add_argument('--rounds', type=int, default=1)
        sp.add_argument('--limit', type=int, default=0, help='only the N longest programs')
        sp.add_argument('--ids', nargs='*', default=None)
        sp.add_argument('--seed', type=int, default=0)

    def fetch_opts(sp):
        sp.add_argument('--top', type=int, default=10, help='number of public notebooks to fetch, best score first')
        sp.add_argument('--kernel', nargs='*', default=[], help='extra notebook refs (owner/slug)')

    fetch_opts(sub.add_parser('fetch', help='download submissions of the best public notebooks'))
    sub.add_parser('merge', help='per-puzzle shortest valid program across all sources')
    improve_opts(sub.add_parser('improve', help='cut-and-regrow local search on the current best'))
    sp = sub.add_parser('build-gpu', help='compile the CUDA deep-rebuild engine (needs nvcc + MSVC)')
    sp.add_argument('--arch', default='native')
    sp = sub.add_parser('deep', help='deep rebuild search with the compiled engine')
    sp.add_argument('--rounds', type=int, default=10)
    sp.add_argument('--max-new', type=int, default=4)
    sp.add_argument('--gpu-min-cone', type=int, default=5)
    sp.add_argument('--no-gpu', action='store_true')
    sp.add_argument('--ids', nargs='*', default=None)
    sp = sub.add_parser('walk', help='plateau walk with the compiled engine (long runs)')
    sp.add_argument('--seconds', type=float, default=60, help='walk time per puzzle per round')
    sp.add_argument('--workers', type=int, default=12)
    sp.add_argument('--rounds', type=int, default=1)
    sp.add_argument('--max-new', type=int, default=4)
    sp.add_argument('--gpu-min-cone', type=int, default=5)
    sp.add_argument('--no-gpu', action='store_true')
    sp.add_argument('--seed', type=int, default=1)
    sp.add_argument('--uphill', type=float, default=0.01, help='chance per step of a one-longer move')
    sp.add_argument('--ids', nargs='*', default=None)
    sp = sub.add_parser('verify', help='replay every program of a submission file')
    sp.add_argument('path', nargs='?')
    sp = sub.add_parser('build', help='fetch + merge + improve + verify')
    fetch_opts(sp)
    improve_opts(sp)
    sp = sub.add_parser('submit', help='verify and submit submissions/submission.csv')
    sp.add_argument('--message', '-m', required=True)
    sp.add_argument('--yes', action='store_true', help='actually submit')

    args = p.parse_args(argv)
    {'fetch': cmd_fetch, 'merge': cmd_merge, 'improve': cmd_improve, 'verify': cmd_verify,
     'build-gpu': cmd_build_gpu, 'deep': cmd_deep, 'walk': cmd_walk,
     'build': cmd_build, 'submit': cmd_submit}[args.cmd](args)


if __name__ == '__main__':
    main()
