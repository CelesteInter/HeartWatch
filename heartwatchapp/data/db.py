"""SQLite data layer for HeartWatch.

Plain-language overview: one SQLite file (`heartwatch.db`) holds every
recording the app has ever made. A *session* is one recording run; IMU
samples, heart-rate samples, and model predictions all reference the
session they belong to. Deleting a session cascades to delete everything
that hangs off it. See heartwatchapp/docs/SCHEMA.md for the full explanation.

Threading model: SQLite connections are not safe to share across threads.
Reads in this module open a short-lived connection per call and are safe
to call from any thread, including the Qt main thread. Writes are NOT
performed directly by this module's insert_* functions when a
DatabaseWriter is available -- see heartwatchapp/data/writer.py, which owns a
single dedicated writer thread and batches inserts for it. The functions
here (`insert_imu_batch`, `insert_hr_batch`, etc.) are the low-level
statements the writer thread calls; call them directly only if you are
implementing / testing the writer itself.
"""

from __future__ import annotations

import contextlib
import csv
import os
import re
import sqlite3
import time
from collections.abc import Mapping
from pathlib import Path

# Set this environment variable to run the whole app against a different
# database file (e.g. a throwaway copy -- see scripts/demo_session.py).
# Defined in config.py, which imports nothing else from the app, so scripts
# can read the name without importing this module (which would fix DB_PATH
# below too early).
from ..config import DB_PATH_ENV_VAR

# The app's real database file.
DEFAULT_DB_PATH = Path(__file__).resolve().parent / "heartwatch.db"


def resolve_db_path(environ: Mapping[str, str] = os.environ) -> Path:
    """The database file the app should use: HEARTWATCH_DB_PATH if it's set
    (and not empty), otherwise the real heartwatch.db next to this file.
    Read once, when this module is first imported -- so it has to be set
    before the app starts, not while it's running."""
    override = environ.get(DB_PATH_ENV_VAR)
    return Path(override).expanduser().resolve() if override else DEFAULT_DB_PATH


DB_PATH = resolve_db_path()
SCHEMA_PATH = Path(__file__).resolve().parent / "schema.sql"

# Bumped whenever schema.sql changes in a way old data files won't have.
EXPECTED_SCHEMA_VERSION = 1


def _now_ms() -> int:
    return int(time.time() * 1000)


# --- connection handling ---------------------------------------------

def _resolve(path: str | Path | None) -> str | Path:
    """`path`, or the app's database (DB_PATH) if it's None. DB_PATH is read
    here, when a function runs, not when this module is defined -- so
    patching db.DB_PATH (as the tests do) redirects every default below."""
    return path if path is not None else DB_PATH


def _connect(path: str | Path | None = None) -> sqlite3.Connection:
    """Open a connection with the pragmas HeartWatch requires. `path`
    defaults to the app's database (DB_PATH, read at call time).

    Applied on every connection, not just at init -- SQLite disables
    foreign-key enforcement by default, so ON DELETE CASCADE silently
    does nothing unless `PRAGMA foreign_keys = ON` is set on the specific
    connection doing the delete.
    """
    conn = sqlite3.connect(str(_resolve(path)))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode = WAL")     # readers don't block the writer
    conn.execute("PRAGMA synchronous  = NORMAL")  # safe under WAL, much faster
    conn.execute("PRAGMA foreign_keys = ON")      # OFF by default in SQLite
    return conn


def init_db(path: str | Path | None = None) -> None:
    """Create the database file if absent, apply schema.sql, and verify
    schema_meta.version matches what this build of the app expects."""
    path = Path(_resolve(path))
    path.parent.mkdir(parents=True, exist_ok=True)

    with contextlib.closing(_connect(path)) as conn:
        schema_sql = SCHEMA_PATH.read_text()
        conn.executescript(schema_sql)
        conn.commit()

        row = conn.execute("SELECT version FROM schema_meta WHERE id = 1").fetchone()
        if row is None:
            raise RuntimeError(
                "schema_meta has no row after init_db() -- schema.sql did not run "
                "as expected."
            )
        if row["version"] != EXPECTED_SCHEMA_VERSION:
            raise RuntimeError(
                f"Database at {path} has schema version {row['version']}, but this "
                f"build of HeartWatch expects version {EXPECTED_SCHEMA_VERSION}. "
                "Delete the .db/.db-wal/.db-shm files and relaunch, or migrate."
            )


# --- writes (called by the DatabaseWriter thread) ----------------------
#
# These take an explicit `conn` rather than opening their own: the writer
# thread in data/writer.py owns the single write connection for the app's
# lifetime and calls these as plain SQL statements. Application code (the
# UI) should call the DatabaseWriter's methods of the same name instead --
# those queue the work and hand back a result once the writer thread has
# actually run it, which is what keeps SQLite writes off the Qt thread.

def start_session(
    conn: sqlite3.Connection,
    device_id: str | None,
    label: str | None,
    accel_scale: float,
    gyro_scale: float,
    started_at: int,
) -> int:
    """Open a new session. Returns the new session id.
    ended_at is left NULL, which is how the app knows it is live."""
    cur = conn.execute(
        "INSERT INTO sessions (started_at, device_id, label, accel_scale, gyro_scale) "
        "VALUES (?, ?, ?, ?, ?)",
        (started_at, device_id, label, accel_scale, gyro_scale),
    )
    return cur.lastrowid


def end_session(conn: sqlite3.Connection, session_id: int, ended_at: int) -> None:
    """Stamp ended_at with the current time."""
    conn.execute("UPDATE sessions SET ended_at = ? WHERE id = ?", (ended_at, session_id))


def _insert_imu_rows(conn: sqlite3.Connection, rows: list[tuple]) -> None:
    """rows: [(session_id, ts, ax, ay, az, gx, gy, gz), ...] -- already flattened,
    possibly spanning multiple sessions. Called by the writer's batch flush."""
    conn.executemany(
        "INSERT INTO imu_samples (session_id, ts, ax, ay, az, gx, gy, gz) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        rows,
    )


def _insert_hr_rows(conn: sqlite3.Connection, rows: list[tuple]) -> None:
    """rows: [(session_id, ts, bpm, confidence), ...]"""
    conn.executemany(
        "INSERT INTO hr_samples (session_id, ts, bpm, confidence) VALUES (?, ?, ?, ?)",
        rows,
    )


def _insert_prediction_rows(conn: sqlite3.Connection, rows: list[tuple]) -> None:
    """rows: [(session_id, ts, predicted, confidence, model_version), ...]"""
    conn.executemany(
        "INSERT INTO predictions (session_id, ts, predicted, confidence, model_version) "
        "VALUES (?, ?, ?, ?, ?)",
        rows,
    )


def insert_imu_batch(conn: sqlite3.Connection, session_id: int, rows: list[tuple]) -> None:
    """rows: [(ts, ax, ay, az, gx, gy, gz), ...]"""
    _insert_imu_rows(conn, [(session_id, *r) for r in rows])


def insert_hr_batch(conn: sqlite3.Connection, session_id: int, rows: list[tuple]) -> None:
    """rows: [(ts, bpm, confidence), ...]"""
    _insert_hr_rows(conn, [(session_id, *r) for r in rows])


def insert_prediction(
    conn: sqlite3.Connection,
    session_id: int,
    ts: int,
    predicted: str,
    confidence: float,
    model_version: str,
) -> None:
    _insert_prediction_rows(conn, [(session_id, ts, predicted, confidence, model_version)])


# --- capture import (handoff 15) ----------------------------------------

# sessions.device_id of a session made by ml/capture_import.py; its notes are
# "capture <repo-relative path> sha256:<hex>".
IMPORT_DEVICE_ID = "capture-import"
_IMPORT_NOTES_RE = re.compile(r"^capture (.+) sha256:([0-9a-f]{64})$")


def import_session(
    conn: sqlite3.Connection,
    *,
    label: str | None,
    accel_scale: float,
    gyro_scale: float,
    started_at: int,
    ended_at: int,
    notes: str,
    imu_rows: list[tuple],
    hr_rows: list[tuple],
    pred_rows: list[tuple],
) -> int:
    """One imported capture as a finished session: the session row, its IMU
    samples [(ts, ax..gz) raw counts], HR [(ts, bpm, confidence)] and
    predictions [(ts, predicted, confidence, model_version)]. The caller
    runs this inside ONE transaction (the writer's IMPORT_SESSION job), so
    a failure anywhere leaves no part of the session behind."""
    session_id = start_session(conn, IMPORT_DEVICE_ID, label, accel_scale, gyro_scale, started_at)
    conn.execute("UPDATE sessions SET notes = ? WHERE id = ?", (notes, session_id))
    insert_imu_batch(conn, session_id, imu_rows)
    insert_hr_batch(conn, session_id, hr_rows)
    _insert_prediction_rows(conn, [(session_id, *r) for r in pred_rows])
    end_session(conn, session_id, ended_at)
    return session_id


def session_spans(path: str | Path | None = None) -> list[tuple[int, int, int | None]]:
    """(id, started_at, ended_at) of every session (ended_at None while
    recording), oldest first -- for placing an import so it doesn't overlap."""
    with contextlib.closing(_connect(path)) as conn:
        return [tuple(r) for r in conn.execute(
            "SELECT id, started_at, ended_at FROM sessions ORDER BY started_at, id")]


def get_session_predictions(session_id: int, path: str | Path | None = None
                            ) -> tuple[dict | None, list[tuple]]:
    """One session's row (id, started_at, ended_at, label, notes) and its
    predictions [(ts, predicted, confidence, model_version)] in time order,
    for reviewing an import again without the model. (None, []) if there's
    no such session."""
    with contextlib.closing(_connect(path)) as conn:
        s = conn.execute("SELECT id, started_at, ended_at, label, notes FROM sessions WHERE id = ?",
                         (session_id,)).fetchone()
        if s is None:
            return None, []
        preds = conn.execute(
            "SELECT ts, predicted, confidence, model_version FROM predictions "
            "WHERE session_id = ? ORDER BY ts, rowid", (session_id,)).fetchall()
    return dict(s), [tuple(p) for p in preds]


def list_imported_sessions(path: str | Path | None = None, limit: int = 200) -> list[dict]:
    """Sessions made by the capture import, newest first, for the Import &
    review view. Each dict: id, started_at, ended_at, label, notes,
    capture_path and sha256 (from the notes; None if they were edited),
    sample_count, hr_count, prediction_count."""
    query = """
        SELECT s.id, s.started_at, s.ended_at, s.label, s.notes,
               (SELECT COUNT(*) FROM imu_samples i WHERE i.session_id = s.id) AS sample_count,
               (SELECT COUNT(*) FROM hr_samples h WHERE h.session_id = s.id) AS hr_count,
               (SELECT COUNT(*) FROM predictions p WHERE p.session_id = s.id) AS prediction_count
        FROM sessions s
        WHERE s.device_id = ?
        ORDER BY s.started_at DESC, s.id DESC
        LIMIT ?
    """
    with contextlib.closing(_connect(path)) as conn:
        rows = conn.execute(query, (IMPORT_DEVICE_ID, limit)).fetchall()
    out = []
    for r in rows:
        m = _IMPORT_NOTES_RE.match(r["notes"] or "")
        out.append({
            "id": r["id"], "started_at": r["started_at"], "ended_at": r["ended_at"],
            "label": r["label"], "notes": r["notes"],
            "capture_path": m[1] if m else None, "sha256": m[2] if m else None,
            "sample_count": r["sample_count"], "hr_count": r["hr_count"],
            "prediction_count": r["prediction_count"],
        })
    return out


def is_imported_session(session_id: int, path: str | Path | None = None) -> bool:
    """True if session `session_id` was made by the capture import: device
    "capture-import", or notes "capture <path> sha256:<hex>" as
    ml/capture_import.py writes them. False if there's no such session.
    Reads only."""
    with contextlib.closing(_connect(path)) as conn:
        row = conn.execute("SELECT device_id, notes FROM sessions WHERE id = ?",
                           (session_id,)).fetchone()
    if row is None:
        return False
    return row["device_id"] == IMPORT_DEVICE_ID or bool(_IMPORT_NOTES_RE.match(row["notes"] or ""))


# Appended to the notes of a session closed by close_orphan_sessions().
ORPHAN_NOTE = "Closed on next launch (the app did not exit cleanly)."
_SAMPLE_TABLES = ("hr_samples", "imu_samples", "predictions")


def close_orphan_sessions(conn: sqlite3.Connection) -> int:
    """Crash recovery, run once at startup before anything records: every
    session with ended_at NULL (the app crashed or was force-quit while
    recording) gets ended_at = its latest sample time across hr_samples,
    imu_samples and predictions, or its started_at if it has no samples,
    and ORPHAN_NOTE appended to its notes (kept if it already had some).
    Never deletes anything. Returns how many sessions were closed.

    Assumes only one copy of the app runs at a time: a second copy would
    close the first one's live recording."""
    orphans = conn.execute(
        "SELECT id, started_at FROM sessions WHERE ended_at IS NULL ORDER BY id"
    ).fetchall()
    for session_id, started_at in orphans:
        # Newest row per table via the (session_id, ts) index; not a SQL
        # aggregate, see tests/test_queries.py's structural guard.
        latest = [
            row[0]
            for table in _SAMPLE_TABLES
            for row in conn.execute(
                f"SELECT ts FROM {table} WHERE session_id = ? ORDER BY ts DESC LIMIT 1",
                (session_id,),
            )
        ]
        ended_at = max(latest) if latest else started_at
        conn.execute(
            "UPDATE sessions SET ended_at = ?, "
            "notes = CASE WHEN notes IS NULL OR notes = '' THEN ? ELSE notes || ' ' || ? END "
            "WHERE id = ?",
            (ended_at, ORPHAN_NOTE, ORPHAN_NOTE, session_id),
        )
    return len(orphans)


def delete_session(conn: sqlite3.Connection, session_id: int) -> None:
    """Deletes the session; CASCADE removes its samples and predictions.
    Requires PRAGMA foreign_keys = ON on this connection (set by _connect())."""
    conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))


# --- reads (direct, short-lived connections; safe from the Qt main thread) --

def list_sessions(
    limit: int = 50,
    activity_filter: str | None = None,
    start_date: int | None = None,
    end_date: int | None = None,
) -> list[dict]:
    """Plain session rows for the developer panel's session picker and the
    ML view's export. Each dict has: id, started_at, ended_at (epoch ms;
    ended_at is None for a still-live session), duration_s, device_id,
    label, sample_count (IMU rows). Newest first.

    No heart-rate numbers here: the Sessions table's Avg/Peak columns come
    from data/queries.py's list_sessions(), which computes them with
    data/stats.py like every other number the user reads."""
    query = """
        SELECT
            s.id, s.started_at, s.ended_at, s.device_id, s.label,
            (SELECT COUNT(*) FROM imu_samples i WHERE i.session_id = s.id) AS sample_count
        FROM sessions s
        WHERE (:label IS NULL OR s.label = :label)
          AND (:start_date IS NULL OR s.started_at >= :start_date)
          AND (:end_date IS NULL OR s.started_at <= :end_date)
        ORDER BY s.started_at DESC
        LIMIT :limit
    """
    params = {
        "label": activity_filter,
        "start_date": start_date,
        "end_date": end_date,
        "limit": limit,
    }
    with contextlib.closing(_connect()) as conn:
        rows = conn.execute(query, params).fetchall()

    now = _now_ms()
    out = []
    for r in rows:
        ended_at = r["ended_at"]
        duration_s = ((ended_at if ended_at is not None else now) - r["started_at"]) / 1000
        out.append(
            {
                "id": r["id"],
                "started_at": r["started_at"],
                "ended_at": ended_at,
                "duration_s": duration_s,
                "device_id": r["device_id"],
                "label": r["label"],
                "sample_count": r["sample_count"],
            }
        )
    return out


def get_session_timeline(session_id: int, path: str | Path | None = None) -> dict:
    """Backs the per-session detail view.

    Returns {"session": {...}, "hr": [(ts, bpm), ...],
    "imu": [(ts, ax, ay, az, gx, gy, gz), ...],
    "predictions": [(ts, predicted, confidence), ...]}.

    Note on IMU: the handoff's API sketch describes each series as (ts,
    value) pairs. A single IMU sample carries six axis values, not one,
    so collapsing it to a scalar would throw away data the detail view
    needs -- the IMU series here is (ts, ax, ay, az, gx, gy, gz) tuples
    instead. HR and predictions match the (ts, value) shape as described.

    `path` defaults to the app's database (DB_PATH, read at call time);
    tests pass a fixture path instead, same as init_db() and get_db_info().
    """
    with contextlib.closing(_connect(path)) as conn:
        session_row = conn.execute(
            "SELECT * FROM sessions WHERE id = ?", (session_id,)
        ).fetchone()
        hr_rows = conn.execute(
            "SELECT ts, bpm FROM hr_samples WHERE session_id = ? ORDER BY ts",
            (session_id,),
        ).fetchall()
        imu_rows = conn.execute(
            "SELECT ts, ax, ay, az, gx, gy, gz FROM imu_samples "
            "WHERE session_id = ? ORDER BY ts",
            (session_id,),
        ).fetchall()
        pred_rows = conn.execute(
            "SELECT ts, predicted, confidence FROM predictions "
            "WHERE session_id = ? ORDER BY ts",
            (session_id,),
        ).fetchall()

    return {
        "session": dict(session_row) if session_row is not None else None,
        "hr": [(r["ts"], r["bpm"]) for r in hr_rows],
        "imu": [tuple(r) for r in imu_rows],
        "predictions": [(r["ts"], r["predicted"], r["confidence"]) for r in pred_rows],
    }


def export_training_csv(session_ids: list[int], path: str) -> int:
    """Writes ts, ax..gz, label rows for the CNN training pipeline.
    Returns the number of rows written. Backs the ML section's
    'Export training data' button."""
    if not session_ids:
        return 0
    placeholders = ",".join("?" for _ in session_ids)
    query = f"""
        SELECT i.ts, i.ax, i.ay, i.az, i.gx, i.gy, i.gz, s.label
        FROM imu_samples i
        JOIN sessions s ON s.id = i.session_id
        WHERE i.session_id IN ({placeholders})
        ORDER BY i.session_id, i.ts
    """
    with contextlib.closing(_connect()) as conn:
        rows = conn.execute(query, session_ids).fetchall()

    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["ts", "ax", "ay", "az", "gx", "gy", "gz", "label"])
        writer.writerows(tuple(r) for r in rows)
    return len(rows)


# --- developer-panel helpers -------------------------------------------

def get_db_info(path: str | Path | None = None) -> dict:
    """File path, file size on disk, row counts per table, schema version.
    Backs the Settings developer panel's 'Database info' control."""
    path = Path(_resolve(path))
    table_names = ["sessions", "imu_samples", "hr_samples", "predictions"]
    with contextlib.closing(_connect(path)) as conn:
        row_counts = {
            name: conn.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0]
            for name in table_names
        }
        version_row = conn.execute("SELECT version FROM schema_meta WHERE id = 1").fetchone()
    return {
        "path": str(path),
        "size_bytes": path.stat().st_size if path.exists() else 0,
        "row_counts": row_counts,
        "schema_version": version_row["version"] if version_row else None,
    }


def run_samples_flat_demo(limit: int = 20) -> list[dict]:
    """SELECT * FROM samples_flat LIMIT ? -- the acceptance-review demo.
    Confirms the view returns exactly the task-specified format:
    (DATETIME, x, y, z, heartrate)."""
    with contextlib.closing(_connect()) as conn:
        rows = conn.execute("SELECT * FROM samples_flat LIMIT ?", (limit,)).fetchall()
    return [dict(r) for r in rows]
