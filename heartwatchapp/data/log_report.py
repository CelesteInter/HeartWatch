"""The data behind a session's Log report (handoff 20). Reads only.

Plain-language overview: the Log report shows what a recorded session's
data is doing, not just the model's verdict. build_report(session_id)
gathers it:

- a header, in plain words: how long the log is, how many readings it
  has, how many lines were lost over USB, the rate the readings were
  timed at, how much of it has a heart rate, and any warnings. A value
  the session can't give is "—" (NO_VALUE);
- the series to plot, on one time axis (seconds from the session's
  start): how hard the watch moved (acceleration magnitude, g), how fast
  it turned (gyro magnitude, deg/s), heart rate (bpm, one per second) and
  the model's windows (start, end, label, confidence);
- notes: the 75 bpm heart-rate note on watch-dump sessions, and why a
  value is missing (the capture file is gone or has changed).

Where each value comes from:

- The database (opened read-only): duration, readings (IMU rows stored),
  every series, the windows.
- The session's own capture file, for what the database doesn't keep. An
  imported session's notes name the file ("capture <repo-relative path>
  sha256:<hex>"); the captures folder's imports.csv says its format. The
  file is used only if its sha256 still matches.
  * A watch-dump log (esp-dump-v0): log numbers, lines lost, whether it
    has its end row, heart rate per reading. The rate is worked out from
    the session itself -- (log numbers - 1) over its stored duration --
    so it is the rate the import really used, with a warning when that
    isn't the app's DUMP_RATE_HZ today. Warnings come from the log alone
    (lost lines, a missing end row): a log on its own can't tell whether
    the start of its dump was missed, so that warning is never given.
  * A legacy capture (esp-idf-legacy): heart rate per heart-rate line.
    Its readings are timed by the watch and have no log numbers, so lost
    lines, rate and warnings are "—".
  * Anything else (a live recording, no file): those values are "—".

Plotting: a line keeps every point up to PLOT_CAP points; past that it is
cut into PLOT_CAP / 2 buckets and keeps each bucket's lowest and highest
point, in time order, so a short spike is never hidden. A gap of more
than GAP_S seconds (a pause in a legacy capture) breaks the line: a NaN
between the two sides, never a straight line across. Heart rate (about
one value a second) breaks at more than HR_GAP_S instead, the rule the
session detail's heart-rate chart always had, so readings a little over a
second apart still draw as one line.

Long pauses (handoff 21): a gap of more than GAP_NOTE_S seconds between
two movement readings is also listed in `gaps` (from the raw times, before
any downsampling), and the Log report adds one line per pause under the
movement chart: "No readings from M:SS to M:SS (the recording was
paused)." The chart itself doesn't change.

Standard library + numpy only. Writes nothing, anywhere.
"""

from __future__ import annotations

import contextlib
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .. import config
from ..ml import log_dump, spec
from ..ml.capture_import import FORMAT as LEGACY_FORMAT
from ..ml.capture_import import read_heart_rate
from ..ml.recording import PLACEHOLDER_SCALES, counts_to_units, read_legacy_counts
from . import db, dump_sessions

NO_VALUE = "—"
PLOT_CAP = 5000          # points per plotted line, at most
GAP_S = 1.0              # a gap longer than this breaks a line
HR_GAP_S = 2.0           # ... a heart-rate line
GAP_NOTE_S = 60.0        # a movement gap longer than this gets a line under the chart
GAP_NOTE_TEXT = "No readings from {} to {} (the recording was paused)."
# A worked-out rate this far from DUMP_RATE_HZ gets a warning.
RATE_TOLERANCE_HZ = 0.05

KIND_DUMP = "dump"       # one log of a watch dump
KIND_LEGACY = "legacy"   # an old-style capture log
KIND_OTHER = "other"     # a live recording, or an import whose file can't be used

# Header rows, in order: key -> label shown next to the value.
HEADER_LABELS = {
    "duration": "Duration",
    "readings": "Readings",
    "lost": "Lines lost over USB",
    "rate": "Rate assumed",
    "hr": "Heart rate",
    "warnings": "Warnings",
}

PLACEHOLDER_NOTE = ("This session's units are placeholders, so its movement can't be shown "
                    "in real units.")


def _empty() -> tuple[np.ndarray, np.ndarray]:
    return np.zeros(0), np.zeros(0)


@dataclass
class LogReport:
    session_id: int
    kind: str                                   # KIND_DUMP / KIND_LEGACY / KIND_OTHER
    started_at: int                             # epoch ms
    duration_s: float | None                    # None while the session is still open
    readings: int                               # IMU rows stored
    log_numbers: int | None = None              # dump: first to last log number, lost included
    lost_lines: int | None = None
    rate_hz: float | None = None
    hr_percent: float | None = None
    hr_basis: str | None = None                 # what hr_percent counts: "readings" / "heart-rate lines"
    warnings: list[str] | None = None           # None = can't be known for this session
    notes: list[str] = field(default_factory=list)
    capture_path: str | None = None             # repo-relative, from the notes
    # Plotted series: (seconds from started_at, value), NaN where a line breaks.
    acc: tuple[np.ndarray, np.ndarray] = field(default_factory=_empty)    # g
    gyro: tuple[np.ndarray, np.ndarray] = field(default_factory=_empty)   # deg/s
    hr: tuple[np.ndarray, np.ndarray] = field(default_factory=_empty)     # bpm
    # The model's windows, in time order (not downsampled).
    window_start_s: np.ndarray = field(default_factory=lambda: np.zeros(0))
    window_end_s: np.ndarray = field(default_factory=lambda: np.zeros(0))
    window_labels: list[str] = field(default_factory=list)
    window_confidence: np.ndarray = field(default_factory=lambda: np.zeros(0))
    # Pauses in the movement data longer than GAP_NOTE_S: (last reading
    # before, first reading after), in seconds from started_at.
    gaps: list[tuple[float, float]] = field(default_factory=list)

    def gap_notes(self) -> list[str]:
        """One line per long pause, for under the movement chart."""
        return [gap_note(a, b) for a, b in self.gaps]

    def field(self, key: str) -> str:
        """One header value as text ("—" when the session can't give it)."""
        if key == "duration":
            return NO_VALUE if self.duration_s is None else format_duration(self.duration_s)
        if key == "readings":
            return f"{self.readings:,}"
        if key == "lost":
            return NO_VALUE if self.lost_lines is None else f"{self.lost_lines:,}"
        if key == "rate":
            return NO_VALUE if self.rate_hz is None else f"{self.rate_hz:.2f} Hz"
        if key == "hr":
            if self.hr_percent is None:
                return NO_VALUE
            return f"Heart rate in {self.hr_percent:.1f}% of {self.hr_basis}"
        if key == "warnings":
            if self.warnings is None:
                return NO_VALUE
            return "; ".join(self.warnings) if self.warnings else "None"
        raise KeyError(key)

    def header(self) -> list[tuple[str, str]]:
        """(label, value) for every header row, in order."""
        return [(label, self.field(key)) for key, label in HEADER_LABELS.items()]

    def readings_line(self) -> str:
        """E.g. "6,008 readings · 3 lost over USB"."""
        if self.lost_lines is None:
            return f"{self.readings:,} readings · lost over USB: {NO_VALUE}"
        return f"{self.readings:,} readings · {self.lost_lines:,} lost over USB"


def format_duration(seconds: float) -> str:
    """59.98 -> "59.98 s"; 929.1 -> "15:29 min"; 3725 -> "1:02:05"."""
    if seconds < 60:
        return f"{seconds:.2f} s"
    s = int(seconds)
    h, rest = divmod(s, 3600)
    m, s = divmod(rest, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d} min"


def long_gaps(t, min_gap_s: float = GAP_NOTE_S) -> list[tuple[float, float]]:
    """(before, after) for every gap of more than `min_gap_s` between two
    neighbouring times in `t` (seconds, in time order)."""
    t = np.asarray(t, dtype=np.float64)
    if len(t) < 2:
        return []
    at = np.flatnonzero(np.diff(t) > min_gap_s)
    return [(float(t[i]), float(t[i + 1])) for i in at]


def _m_ss(seconds: float) -> str:
    """Seconds as M:SS, to the nearest second (minutes keep counting past 59)."""
    s = int(np.floor(seconds + 0.5))
    return f"{s // 60}:{s % 60:02d}"


def gap_note(start_s: float, end_s: float) -> str:
    """"No readings from 0:10 to 9:53 (the recording was paused).\""""
    return GAP_NOTE_TEXT.format(_m_ss(start_s), _m_ss(end_s))


# ------------------------------------------------------------ plotting

def plot_series(t, y, cap: int = PLOT_CAP, gap_s: float = GAP_S) -> tuple[np.ndarray, np.ndarray]:
    """(x, y) ready to plot: at most `cap` points (see the module
    docstring), with a NaN in both where a gap of more than `gap_s`
    breaks the line. `t` must be in time order."""
    t = np.asarray(t, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(t) == 0:
        return _empty()
    cuts = np.flatnonzero(np.diff(t) > gap_s) + 1
    runs = np.split(np.arange(len(t)), cuts)
    n = len(t)
    # Every run gets at least one bucket; the rest are shared by length,
    # so the total stays within cap // 2 buckets (cap points).
    spare = max(0, cap // 2 - len(runs))
    xs, ys = [], []
    for k, idx in enumerate(runs):
        if k:
            xs.append(np.array([np.nan]))
            ys.append(np.array([np.nan]))
        if n <= cap or len(idx) <= 2 * (1 + len(idx) * spare // n):
            xs.append(t[idx])
            ys.append(y[idx])
            continue
        buckets = 1 + len(idx) * spare // n
        edges = np.linspace(0, len(idx), buckets + 1).astype(np.int64)
        keep = []
        for a, b in zip(edges[:-1], edges[1:]):
            part = y[idx[a:b]]
            lo, hi = a + int(np.argmin(part)), a + int(np.argmax(part))
            keep.extend(sorted({lo, hi}))
        keep = idx[np.array(keep, dtype=np.int64)]
        xs.append(t[keep])
        ys.append(y[keep])
    return np.concatenate(xs), np.concatenate(ys)


# ------------------------------------------------------------- reading

def _connect_ro(path: str | Path) -> sqlite3.Connection:
    """A read-only connection: this module never changes the database's
    contents. (Like any connection to a WAL database, it may create the
    empty <db>-wal and <db>-shm side files SQLite uses to share it; that
    is normal and changes no data.)"""
    path = Path(path).expanduser().resolve()
    conn = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def _read_session(session_id: int, path: str | Path):
    with contextlib.closing(_connect_ro(path)) as conn:
        s = conn.execute(
            "SELECT id, started_at, ended_at, device_id, accel_scale, gyro_scale, notes "
            "FROM sessions WHERE id = ?", (session_id,)).fetchone()
        if s is None:
            raise LookupError(f"no session {session_id}")
        imu = np.array(conn.execute(
            "SELECT ts, ax, ay, az, gx, gy, gz FROM imu_samples WHERE session_id = ? "
            "ORDER BY ts, rowid", (session_id,)).fetchall(), dtype=np.int64).reshape(-1, 7)
        hr = np.array(conn.execute(
            "SELECT ts, bpm FROM hr_samples WHERE session_id = ? ORDER BY ts, rowid",
            (session_id,)).fetchall(), dtype=np.float64).reshape(-1, 2)
        preds = conn.execute(
            "SELECT ts, predicted, confidence FROM predictions WHERE session_id = ? "
            "ORDER BY ts, rowid", (session_id,)).fetchall()
    return dict(s), imu, hr, [tuple(p) for p in preds]


def _from_dump_file(rep: LogReport, path: Path, sha: str, duration_ms: int | None) -> None:
    """Fill the dump-only header values from the session's own log file."""
    res, file_sha = log_dump.read_dump(path)
    if file_sha != sha:
        rep.notes.append(f"The capture file {path.name} has changed since it was imported, "
                         "so lost lines, rate, heart rate and warnings can't be shown.")
        return
    if len(res.logs) != 1:
        rep.notes.append(f"The capture file {path.name} doesn't hold exactly one log, "
                         "so lost lines, rate, heart rate and warnings can't be shown.")
        return
    log = res.logs[0]
    rep.log_numbers = log.span
    rep.lost_lines = log.lost_lines
    rep.hr_percent = 100.0 * float((log.hr > 0).mean())
    rep.hr_basis = "readings"
    warnings = []
    if log.lost_lines:
        warnings.append(log_dump.lost_lines_warning(log.lost_lines))
    if not log.ended:
        warnings.append(log_dump.WARN_LAST_INCOMPLETE)
    if duration_ms and log.span > 1:
        rep.rate_hz = (log.span - 1) * 1000.0 / duration_ms
        now = log_dump.DUMP_RATE_HZ                    # read now, like parse_dump()
        if abs(rep.rate_hz - now) > RATE_TOLERANCE_HZ:
            warnings.append(f"Timed at {rep.rate_hz:.2f} Hz when it was imported; "
                            f"the app now assumes {now:g} Hz")
    rep.warnings = warnings


def _from_legacy_file(rep: LogReport, path: Path, sha: str) -> None:
    """Fill the legacy-only header value (heart rate) from the capture file."""
    _, _, _, file_sha = read_legacy_counts(path)
    if file_sha != sha:
        rep.notes.append(f"The capture file {path.name} has changed since it was imported, "
                         "so its heart rate can't be shown.")
        return
    _, bpm = read_heart_rate(path)
    if len(bpm):
        rep.hr_percent = 100.0 * float((bpm > 0).mean())
        rep.hr_basis = "heart-rate lines"


def build_report(session_id: int, *, db_path: str | Path | None = None,
                 captures_dir: str | Path | None = None,
                 repo_root: str | Path | None = None) -> LogReport:
    """The Log report for one session (see the module docstring).
    `db_path` defaults to the app's database, `captures_dir` to
    config.captures_dir(), `repo_root` to config.REPO_ROOT. LookupError if
    there's no such session. Writes nothing."""
    path = db.DB_PATH if db_path is None else db_path
    root = Path(config.REPO_ROOT if repo_root is None else repo_root)
    s, imu, hr, preds = _read_session(session_id, path)
    started = s["started_at"]
    duration_ms = None if s["ended_at"] is None else s["ended_at"] - started
    rep = LogReport(session_id=session_id, kind=KIND_OTHER, started_at=started,
                    duration_s=None if duration_ms is None else duration_ms / 1000,
                    readings=len(imu))

    # The session's own capture file, if it has one.
    m = db._IMPORT_NOTES_RE.match(s["notes"] or "")
    if m:
        rep.capture_path, sha = m[1], m[2]
        fmt = dump_sessions.import_formats(captures_dir).get(sha)
        if fmt == log_dump.DUMP_FORMAT:
            rep.kind = KIND_DUMP
        elif fmt == LEGACY_FORMAT:
            rep.kind = KIND_LEGACY
        else:
            rep.notes.append("This session isn't listed in the captures folder's imports.csv, "
                             "so its capture file can't be read.")
        file = root / rep.capture_path
        if rep.kind != KIND_OTHER and not file.is_file():
            rep.notes.append(f"The capture file {rep.capture_path} was not found, "
                             "so some values can't be shown.")
        elif rep.kind != KIND_OTHER:
            try:
                if rep.kind == KIND_DUMP:
                    _from_dump_file(rep, file, sha, duration_ms)
                else:
                    _from_legacy_file(rep, file, sha)
            except (OSError, ValueError, UnicodeDecodeError) as exc:
                rep.notes.append(f"The capture file {file.name} couldn't be read ({exc}), "
                                 "so some values can't be shown.")
    if rep.kind == KIND_DUMP:
        rep.notes.append(dump_sessions.HR_CAP_NOTE)

    # Series, in seconds from the session's start.
    if len(imu):
        t = (imu[:, 0] - started) / 1000.0
        if (s["accel_scale"], s["gyro_scale"]) == PLACEHOLDER_SCALES:
            rep.notes.append(PLACEHOLDER_NOTE)
        else:
            units = counts_to_units(imu[:, 1:], s["accel_scale"], s["gyro_scale"])
            rep.acc = plot_series(t, np.linalg.norm(units[:, :3], axis=1))
            rep.gyro = plot_series(t, np.linalg.norm(units[:, 3:], axis=1))
            rep.gaps = long_gaps(t)
    if len(hr):
        rep.hr = plot_series((hr[:, 0] - started) / 1000.0, hr[:, 1], gap_s=HR_GAP_S)
    if preds:
        ends = np.array([p[0] for p in preds], dtype=np.float64)
        rep.window_end_s = (ends - started) / 1000.0
        rep.window_start_s = rep.window_end_s - spec.WINDOW_MS / 1000.0
        rep.window_labels = [p[1] for p in preds]
        rep.window_confidence = np.array([p[2] for p in preds], dtype=np.float64)
    return rep
