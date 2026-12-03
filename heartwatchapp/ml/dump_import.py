"""Keeps a watch dump: saves the raw text, then imports chosen logs.

Plain-language overview: a dump clears the watch's memory, so the text
captured over USB is the only copy. save_raw_dump() writes it to
<captures>/dumps/<YYYYMMDD-HHMMSS>_dump_<sha8>.txt straight away (temp
file, then a link that never overwrites).

import_dump() imports the logs the person chose, each as its own session:

  1. each chosen log is written to its own file in a temp folder (its
     reading lines plus its end row, exactly as in the dump, so the same
     log always gives the same bytes and SHA-256);
  2. EVERY chosen log is checked first -- form values, reading,
     classifying, the duplicate check -- with nothing written. If any
     would be refused, the whole Import is refused and nothing is kept;
  3. then each log goes through capture_import.import_capture(...,
     format="esp-dump-v0"), which copies it into the captures folder,
     adds its imports.csv row and writes its session. Each log stands on
     its own: a failure here (disk, database) is reported for that log and
     the others carry on. There is no un-import: retrying is safe, because
     a log that already went in is refused as a duplicate.

The raw dump is always kept, imported or not.
"""

from __future__ import annotations

import csv
import datetime
import hashlib
import os
import tempfile
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from .. import config
from .capture_analysis import CaptureError, read_capture
from .capture_import import (IMPORTS_MANIFEST, CaptureImportError, ImportRequest, ImportResult,
                             _resolve_captures_dir, check_capture, import_capture)
from .log_dump import DUMP_FORMAT, DumpResult, read_dump

DUMPS_SUBDIR = "dumps"
_TMP_SUFFIX = ".tmp-dump"


class DumpImportError(CaptureImportError):
    """A dump import refused before anything was written (one line).
    `problems`: log number -> why that log would be refused (empty when
    the refusal isn't about one log, e.g. no logs chosen)."""

    def __init__(self, message: str, problems: dict[int, str] | None = None):
        super().__init__(message)
        self.problems = dict(problems or {})


@dataclass
class LogOutcome:
    number: int                       # the log's number in the dump (1, 2, ...)
    result: ImportResult | None       # None when this log failed
    error: str | None = None


def dumps_dir(captures_dir: str | Path | None = None,
              repo_root: str | Path = config.REPO_ROOT) -> Path:
    """Where raw dumps go: <captures folder>/dumps."""
    return _resolve_captures_dir(captures_dir, Path(repo_root).resolve()) / DUMPS_SUBDIR


def _epoch_ms(when) -> int:
    if isinstance(when, datetime.datetime):
        return int(when.timestamp() * 1000)
    return int(when)


def save_raw_dump(lines: Iterable[str], finished_at, *, captures_dir: str | Path | None = None,
                  repo_root: str | Path = config.REPO_ROOT) -> Path:
    """Write the captured lines to <captures>/dumps/<stamp>_dump_<sha8>.txt
    and return its path. finished_at: when the capture ended (epoch ms or a
    datetime); it names the file and becomes its modified time. Never
    overwrites: if the name is taken by identical bytes, that file is
    returned; by different bytes, it's an error (OSError)."""
    lines = list(lines)
    if not lines:
        raise ValueError("no lines to save")
    data = ("\n".join(lines) + "\n").encode("utf-8")
    sha = hashlib.sha256(data).hexdigest()
    ms = _epoch_ms(finished_at)
    stamp = datetime.datetime.fromtimestamp(ms / 1000).strftime("%Y%m%d-%H%M%S")
    folder = dumps_dir(captures_dir, repo_root)
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / f"{stamp}_dump_{sha[:8]}.txt"
    tmp = dest.with_name(dest.name + _TMP_SUFFIX)
    try:
        _write_synced(tmp, data, "wb")
        os.utime(tmp, (ms / 1000, ms / 1000))
        try:
            os.link(tmp, dest)          # fails if dest exists: never overwrites
        except FileExistsError:
            _same_or_raise(dest, data)
        except OSError:
            # No hard links here (some USB/network drives): create dest
            # exclusively instead, which also never overwrites.
            _create_exclusive(dest, data, ms)
    finally:
        tmp.unlink(missing_ok=True)     # always, success or error
    return dest


def _write_synced(path: Path, data: bytes, mode: str) -> None:
    with open(path, mode) as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())


def _same_or_raise(dest: Path, data: bytes) -> None:
    if dest.read_bytes() != data:
        raise FileExistsError(f"{dest.name} already exists with different contents")


def _create_exclusive(dest: Path, data: bytes, ms: int) -> None:
    try:
        _write_synced(dest, data, "xb")
    except FileExistsError:
        _same_or_raise(dest, data)
        return
    except BaseException:
        dest.unlink(missing_ok=True)    # a partial file of ours, never someone else's
        raise
    os.utime(dest, (ms / 1000, ms / 1000))


def imported_logs(dump: DumpResult, *, captures_dir: str | Path | None = None,
                  repo_root: str | Path = config.REPO_ROOT) -> dict[int, str]:
    """The logs of `dump` already in the captures folder's imports.csv, as
    {log number: sha256}. Matched by the hash of the log's own file, so it
    finds them whichever dump file (or capture) they came from. Reads only;
    no imports.csv yet means none. OSError/csv.Error if it can't be read."""
    path = _resolve_captures_dir(captures_dir, Path(repo_root).resolve()) / IMPORTS_MANIFEST
    if not path.is_file():
        return {}
    with path.open(newline="", encoding="utf-8") as f:
        shas = {(row.get("sha256") or "").strip().lower() for row in csv.DictReader(f)}
    return {log.number: log.sha256 for log in dump.logs if log.sha256 in shas}


def _log_files(dump: DumpResult, numbers: list[int], folder: Path, stem: str) -> dict[int, Path]:
    by_number = {log.number: log for log in dump.logs}
    files = {}
    for n in numbers:
        path = folder / f"{stem}_log{n:02d}.txt"
        path.write_bytes(by_number[n].data())         # exactly the bytes DumpLog.sha256 hashes
        files[n] = path
    return files


def import_dump(dump_path: str | Path, requests: dict[int, ImportRequest], *, classifier, writer,
                repo_root: str | Path = config.REPO_ROOT, captures_dir: str | Path | None = None,
                tracked_manifest: str | Path | None = None) -> list[LogOutcome]:
    """Import the chosen logs of a saved dump (see the module docstring).
    requests: log number -> its ImportRequest (ranges, wearer, label,
    started_at_ms, ...). DumpImportError, with nothing written, if any
    chosen log would be refused; otherwise one LogOutcome per log, in
    order, each with its ImportResult or its one-line error."""
    dump_path = Path(dump_path)
    if not requests:
        raise DumpImportError("no logs chosen to import")
    dump, _ = read_capture(lambda: read_dump(dump_path))
    known = {log.number for log in dump.logs}
    unknown = sorted(set(requests) - known)
    if unknown:
        raise DumpImportError(f"{dump_path.name} has no log {', '.join(map(str, unknown))} "
                              f"(it has {len(known)})")
    numbers = sorted(requests)
    common = dict(classifier=classifier, repo_root=repo_root, captures_dir=captures_dir,
                  tracked_manifest=tracked_manifest, format=DUMP_FORMAT)

    with tempfile.TemporaryDirectory(prefix="heartwatch-dump-") as tmp:
        files = _log_files(dump, numbers, Path(tmp), dump_path.stem)

        # Check every chosen log before writing anything.
        problems = {}
        for n in numbers:
            try:
                check_capture(files[n], requests[n], **common)
            except CaptureError as e:
                problems[n] = str(e)
        if problems:
            raise DumpImportError("nothing was imported: " + "; ".join(
                f"log {n}: {why}" for n, why in problems.items()), problems)

        outcomes = []
        for n in numbers:
            try:
                outcomes.append(LogOutcome(n, import_capture(files[n], requests[n], writer=writer,
                                                             **common)))
            except CaptureError as e:
                outcomes.append(LogOutcome(n, None, str(e)))
    return outcomes
