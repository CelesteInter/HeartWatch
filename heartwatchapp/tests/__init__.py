"""HeartWatch tests -- and a guard on the real data for the whole suite.

Plain-language overview: tests must only ever write to scratch copies.
Before and after every test, this file takes a quick look (names, sizes,
modification times -- no contents) at the real data:

- the real database, heartwatchapp/data/heartwatch.db, and its -wal, -shm
  and -journal side files;
- everything under the real captures folder, HeartWatch/test/captures/
  (and the HEARTWATCH_CAPTURES_DIR folder, if that's set when tests start);
- the tracked manifest, heartwatchapp/ml/captures.csv.

If anything was created, changed or deleted, that test FAILS, naming the
test and the paths. Changes made outside a test -- in a setUpClass,
setUpModule, tearDownClass or tearDownModule -- fail too, named after the
test that ran next (or "after the last test").

It can't undo a change, only report it; nor can it see a read. It runs
for any way of starting the tests (discover, one module, one test), since
unittest always imports this package first.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.suite import _ErrorHolder

from .. import config

_PKG = Path(__file__).resolve().parents[1]                 # heartwatchapp/


def _watched() -> tuple[list[Path], list[Path]]:
    """(files, folders) to watch, fixed when the tests start."""
    db = _PKG / "data" / "heartwatch.db"                    # data/db.py's DEFAULT_DB_PATH
    files = [db] + [db.with_name(db.name + s) for s in ("-wal", "-shm", "-journal")]
    files.append(Path(config.DEFAULT_MANIFEST_PATH))
    folders = [config.REPO_ROOT / config.DEFAULT_CAPTURES_DIR]
    try:
        folders.append(config.captures_dir())               # HEARTWATCH_CAPTURES_DIR, if set
    except ValueError:
        pass
    return files, sorted({f.resolve() for f in folders})


WATCHED_FILES, WATCHED_FOLDERS = _watched()


def _stat(p: Path):
    try:
        st = p.lstat()
    except FileNotFoundError:
        return None
    return (p.is_dir(), st.st_size, st.st_mtime_ns)


def snapshot() -> dict[str, tuple]:
    """Path -> (is folder, size, modified time) for everything watched."""
    out = {}
    for f in WATCHED_FILES:
        s = _stat(f)
        if s is not None:
            out[str(f)] = s
    for folder in WATCHED_FOLDERS:
        s = _stat(folder)
        if s is None:
            continue
        out[str(folder)] = s
        for p in folder.rglob("*"):
            s = _stat(p)
            if s is not None:
                out[str(p)] = s
    return out


def describe(before: dict, after: dict, limit: int = 12) -> str:
    lines = [f"  created: {p}" for p in sorted(after.keys() - before.keys())]
    lines += [f"  deleted: {p}" for p in sorted(before.keys() - after.keys())]
    lines += [f"  changed: {p}" for p in sorted(before.keys() & after.keys())
              if before[p] != after[p]]
    more = len(lines) - limit
    return "\n".join(lines[:limit] + ([f"  ... and {more} more"] if more > 0 else []))


class RealDataTouched(AssertionError):
    pass


def _fail(result, test, what: str, before: dict, after: dict, error: bool = False) -> None:
    try:
        raise RealDataTouched(f"{what} touched the REAL data (tests must use scratch copies):\n"
                              + describe(before, after))
    except RealDataTouched:
        exc_info = sys.exc_info()
    (result.addError if error else result.addFailure)(test, exc_info)


_last: dict = snapshot()
_orig_run = unittest.TestCase.run
_orig_stop = unittest.TestResult.stopTestRun


def _guarded_run(self, result=None):
    global _last
    if result is None:                                      # a bare test.run(): no result to fail
        return _orig_run(self, result)
    before = snapshot()
    if before != _last:
        _fail(result, self, f"something between tests, just before {self.id()} (a setUpClass/"
              "setUpModule, or the previous class's tearDownClass)", _last, before)
    try:
        return _orig_run(self, result)
    finally:
        after = snapshot()
        if after != before:
            _fail(result, self, self.id(), before, after)
        _last = after


def _guarded_stop(self):
    global _last
    now = snapshot()
    if now != _last:
        _fail(self, _ErrorHolder("real-data guard: after the last test"),
              "a tearDownClass/tearDownModule after the last test", _last, now, error=True)
        _last = now
    return _orig_stop(self)


unittest.TestCase.run = _guarded_run
unittest.TestResult.stopTestRun = _guarded_stop
