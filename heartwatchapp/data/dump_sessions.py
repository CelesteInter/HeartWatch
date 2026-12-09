"""Which sessions came from a watch dump, and the heart-rate note they get.

Plain-language overview: the firmware on `main` prints half the measured
heart rate and rejects anything over 150, so heart rate in a watch dump
can't go above 75 bpm -- during walking it freezes at the last value. Every
screen that shows such a session's heart rate adds one short note
(HR_CAP_NOTE), and the summaries say it too (HR_CAP_CLAUSE). Legacy
captures and live recordings get no note.

How a dump session is recognized: the database doesn't store the import
format, so a session counts as a dump session when it was made by the
capture import (device_id "capture-import", notes "capture <path>
sha256:<hex>") and its sha256 is listed in the captures folder's
imports.csv with format esp-dump-v0 (ml/log_dump.py's DUMP_FORMAT). No
imports.csv, or no row for the session, means no note. Reads only.

The same rows also give an imported session its name (handoff 21): the
Notes typed in the import form are on the file's imports.csv row, and
import_notes() maps each sha256 to them, for the session titles
("<notes> · mostly Still", ui/widgets.py's session_title()).
"""

from __future__ import annotations

import contextlib
import csv
import logging
import sqlite3
from collections.abc import Iterable
from pathlib import Path

from .. import config
from . import db

logger = logging.getLogger("heartwatch.import")

HR_CAP_BPM = 75
# The one note, word for word, wherever a dump session's heart rate is shown.
HR_CAP_NOTE = (
    "Heart rate from the watch is capped at 75 bpm by the current firmware, "
    "so it may read low during activity."
)
# The same fact as a clause, for the plain summary and the AI's facts.
HR_CAP_CLAUSE = "the watch caps heart rate at 75 bpm, so it may read low during activity"

DUMP_FORMAT = "esp-dump-v0"       # ml/log_dump.py's DUMP_FORMAT
IMPORTS_MANIFEST = "imports.csv"  # ml/capture_import.py's IMPORTS_MANIFEST


def _captures_dir() -> Path | None:
    """config.captures_dir(), or None (with a warning) if it's misconfigured."""
    try:
        return config.captures_dir()
    except ValueError as exc:
        logger.warning("can't tell dump sessions apart: %s", exc)
        return None


def _import_rows(captures_dir: str | Path | None) -> dict[str, dict]:
    """{sha256 (lowercase): row} for every row of the captures folder's
    imports.csv that has a sha256. `captures_dir` defaults to
    config.captures_dir(). Empty if there's no such file or it can't be
    read."""
    folder = _captures_dir() if captures_dir is None else Path(captures_dir)
    if folder is None:
        return {}
    path = Path(folder) / IMPORTS_MANIFEST
    if not path.is_file():
        return {}
    try:
        with path.open(newline="", encoding="utf-8") as f:
            return {
                (row.get("sha256") or "").strip().lower(): row
                for row in csv.DictReader(f)
                if row.get("sha256")
            }
    except (OSError, csv.Error, UnicodeDecodeError) as exc:
        logger.warning("can't read %s: %s", path, exc)
        return {}


def import_formats(captures_dir: str | Path | None = None) -> dict[str, str]:
    """{sha256 (lowercase): format} for every row of the captures folder's
    imports.csv that has a sha256 (see _import_rows())."""
    return {sha: (row.get("format") or "").strip()
            for sha, row in _import_rows(captures_dir).items()}


def import_notes(captures_dir: str | Path | None = None) -> dict[str, str]:
    """{sha256 (lowercase): notes} for every row of the captures folder's
    imports.csv that has a sha256 and notes (see _import_rows())."""
    rows = _import_rows(captures_dir).items()
    return {sha: notes for sha, row in rows if (notes := (row.get("notes") or "").strip())}


def session_name(notes_column: str | None, names: dict[str, str]) -> str | None:
    """An imported session's name: its import notes from `names`
    (import_notes()), found by the sha256 in its own notes column."""
    sha = sha_from_notes(notes_column)
    return names.get(sha.lower()) if sha else None


def dump_shas() -> frozenset[str]:
    """The sha256 of every esp-dump-v0 row in the captures folder's
    imports.csv (lowercase). Empty if there's no such file or it can't be
    read."""
    return frozenset(sha for sha, fmt in import_formats().items() if fmt == DUMP_FORMAT)


def sha_from_notes(notes: str | None) -> str | None:
    """The sha256 in an imported session's notes, or None."""
    m = db._IMPORT_NOTES_RE.match(notes or "")
    return m[2] if m else None


def dump_session_ids(
    session_ids: Iterable[int] | None = None,
    *,
    conn: sqlite3.Connection | None = None,
    path: str | Path | None = None,
) -> set[int]:
    """Ids of the dump sessions among `session_ids` (or among all
    sessions). `conn` or `path` as in data/queries.py."""
    shas = dump_shas()
    if not shas:
        return set()
    wanted = None if session_ids is None else set(session_ids)
    with contextlib.ExitStack() as stack:
        if conn is None:
            conn = stack.enter_context(contextlib.closing(
                db._connect(path if path is not None else db.DB_PATH)))
        rows = conn.execute(
            "SELECT id, notes FROM sessions WHERE device_id = ?", (db.IMPORT_DEVICE_ID,)
        ).fetchall()
    return {
        sid for sid, notes in rows
        if (wanted is None or sid in wanted) and sha_from_notes(notes) in shas
    }


def is_dump_session(session_id: int, path: str | Path | None = None) -> bool:
    return session_id in dump_session_ids([session_id], path=path)
