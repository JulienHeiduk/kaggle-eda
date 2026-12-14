"""Collect candidate programs: public Kaggle notebook outputs and local CSV files.

Downloaded files are treated as untrusted data: they are only parsed as CSV/JSON and
every program is replayed by the referee before it can be used.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

COMPETITION = 'santa-2026'


def kaggle(*args: str, timeout: int = 600) -> str:
    """Run the Kaggle CLI through Python (the ``kaggle`` executable may not be on PATH)."""
    cmd = [sys.executable, '-c',
           'import sys; from kaggle.cli import main; sys.argv = ["kaggle"] + sys.argv[1:]; main()', *args]
    env = dict(os.environ, PYTHONIOENCODING='utf-8', PYTHONUTF8='1')  # titles contain emoji
    res = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8', errors='replace',
                         timeout=timeout, env=env)
    lines = [l for l in (res.stdout + res.stderr).splitlines() if 'outdated `kaggle` version' not in l]
    return '\n'.join(lines)


def top_kernels(n: int) -> list[str]:
    """Return the refs of the ``n`` public competition notebooks with the best public score."""
    out = kaggle('kernels', 'list', '--competition', COMPETITION, '--sort-by', 'scoreAscending',
                 '--page-size', str(max(n, 1)), '--csv')
    refs = []
    for line in out.splitlines()[1:]:
        ref = line.split(',', 1)[0].strip()
        if re.fullmatch(r'[\w.-]+/[\w.-]+', ref):
            refs.append(ref)
    return refs[:n]


def fetch_kernel_output(ref: str, cache: Path) -> Path | None:
    """Download ``submission.csv`` from a notebook's latest output into ``cache``. Return its path."""
    dest = cache / ref.replace('/', '__')
    dest.mkdir(parents=True, exist_ok=True)
    kaggle('kernels', 'output', ref, '-p', str(dest), '--file-pattern', r'submission\.csv')
    path = dest / 'submission.csv'
    return path if path.exists() else None


def fetch(n_top: int, extra: list[str], cache: Path, log=print) -> list[Path]:
    """Fetch the top ``n_top`` public notebooks by score plus ``extra`` refs. Return downloaded CSVs."""
    refs = list(dict.fromkeys(top_kernels(n_top) + list(extra)))
    paths = []
    for ref in refs:
        path = fetch_kernel_output(ref, cache)
        log(f'  {ref}: {"ok" if path else "no submission.csv"}')
        if path:
            paths.append(path)
    return paths


def cached_sources(cache: Path) -> list[Path]:
    """All CSVs already downloaded into the cache."""
    return sorted(cache.glob('*/submission.csv'))
