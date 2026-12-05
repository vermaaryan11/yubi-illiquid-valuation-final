"""Mutation sanity check: deliberately break the time split / point-in-time logic in a
temporary COPY of the repo and confirm ``test_no_time_leakage`` fails for every mutant
(and passes on the unmodified copy). The working tree is never modified.

Usage: python scripts/mutation_check.py
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEST = "tests/invariants/test_invariants.py::test_no_time_leakage"

# (name, file, original, mutant). Runtime guards are disabled too, so the *test* must catch it.
MUTANTS = [
    (
        "split boundary overlaps (train uses <=, guard disabled)",
        "src/data/split.py",
        "train, calib, test = pos[d < b1], pos[(d >= b1) & (d < b2)], pos[d >= b2]",
        "train, calib, test = pos[d <= b1], pos[(d >= b1) & (d < b2)], pos[d >= b2]",
    ),
    (
        "random (non-temporal) split, guard disabled",
        "src/data/split.py",
        "train, calib, test = pos[d < b1], pos[(d >= b1) & (d < b2)], pos[d >= b2]",
        "rnd = np.random.default_rng(0).permutation(len(d)); d_sh = d[rnd]\n"
        "    train, calib, test = pos[d_sh < b1], pos[(d_sh >= b1) & (d_sh < b2)], pos[d_sh >= b2]",
    ),
    (
        "comparables keep the row's own label (leave-one-out removed)",
        "src/features/comparables.py",
        "    off = np.where(has_self, q_self - (idx - w), -1)",
        "    off = np.full(len(idx), -1)",
    ),
    (
        "comparables look ahead by 30 days",
        "src/features/comparables.py",
        'np.searchsorted(h_days, q_days, side="right" if same_day else "left")',
        'np.searchsorted(h_days, q_days + 30, side="right" if same_day else "left")',
    ),
    (
        "market level uses same-day yields incl. the row's own (second-order leak path)",
        "src/features/builders.py",
        "same_day=False).median  # market level: strictly earlier days only",
        "same_day=True).median",
    ),
    (
        "own-last-trade route may use the bond's own same-day trade (its own label)",
        "src/model/last_trade.py",
        "allow_exact_matches=False",
        "allow_exact_matches=True",
    ),
]
GUARD = "    assert_time_ordered(d, train, calib, test)\n    return TimeSplit"
NO_GUARD = "    return TimeSplit"


def _copy() -> Path:
    tmp = Path(tempfile.mkdtemp(prefix="mutant_"))
    for item in ("src", "tests", "config", "data", "pyproject.toml"):
        src = ROOT / item
        (shutil.copytree if src.is_dir() else shutil.copy2)(src, tmp / item)
    return tmp


def _run(repo: Path) -> int:
    return subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", TEST], cwd=repo,
                          capture_output=True, text=True, check=False).returncode


def main() -> int:
    """Return 0 iff the original passes and every mutant is killed."""
    ok = True
    repo = _copy()
    code = _run(repo)
    print(f"[{'PASS' if code == 0 else 'FAIL'}] original code: test exit={code}")
    ok &= code == 0
    shutil.rmtree(repo, ignore_errors=True)
    for name, rel, old, new in MUTANTS:
        repo = _copy()
        f = repo / rel
        text = f.read_text(encoding="utf-8")
        assert old in text, f"mutation anchor not found: {old}"
        text = text.replace(old, new)
        if rel.endswith("split.py"):
            assert GUARD in text
            text = text.replace(GUARD, NO_GUARD)
        f.write_text(text, encoding="utf-8")
        code = _run(repo)
        killed = code != 0
        ok &= killed
        print(f"[{'KILLED' if killed else 'SURVIVED'}] {name}: test exit={code}")
        shutil.rmtree(repo, ignore_errors=True)
    print("mutation check:", "OK" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
