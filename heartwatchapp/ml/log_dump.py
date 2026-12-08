"""Reads the watch's log dump: the burst of readings it prints over USB.

Plain-language overview: the watch keeps its readings in memory without
any time on them, and prints them all at once when asked (a "dump"). A
dump can hold several recordings ("logs"), one after another; the watch
ends each log with a row whose seven values are all 0 (the end row). This
file splits a dump into its logs and turns each one into a `Recording` --
the same thing the old capture reader makes -- so the analysis, the
windows, the model and the database import are all reused unchanged.

One reading line looks like

    I (432999) esp: log753: ax: 120, ay: -40, az: -12400, gx: 3, gy: 1, gz: -2, heartrate: 64

- "I (432999)" is when the line was PRINTED during the dump, not when the
  reading was taken. It is ignored.
- log753 is the reading's place in the watch's memory (firmware: the
  buffer index). It starts at log0 for the whole dump and keeps counting
  across logs; every end row uses an index of its own. It is the only
  thing that orders the readings, so times come from it:
      t_ms = (N - first N of the log) * 1000 / rate_hz
  A missing N (a line lost over USB) is a time gap, not squeezed out.
- The rate is DUMP_RATE_HZ, one constant. The firmware samples in a loop,
  not on a timer, so the rate is a measured average, not a promise.
- heartrate is in bpm; 0 means no reading (the sensor is still starting
  up, or lost contact). Rows with HR 0 and real motion are normal rows.

Everything that isn't a reading line -- boot text, other ESP-IDF logs, the
task watchdog's backtrace on main firmware -- is ignored and counted. ANSI
colour codes are stripped first. Text is decoded with errors="replace",
the way sources/serial_log_reader.py does.

Standard library + numpy only (no PySide6, no LiteRT). Writes nothing.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import spec
from .recording import (LOG_DUMP_RE, Recording, _check_label, clipping_counts, counts_to_units,
                        scales_for)

# Rows per second the watch logs at. ONE definition: everything that needs
# the rate takes it from here (or as an argument), never assumes 10.
# Measured on the real watch (Test B, 2026-12-01, firmware branch main): a
# stopwatch-timed 60 s log gave 6,011 readings (3 lines lost over USB),
# i.e. 100.2 readings per second. Team lead: keep ~100 Hz. The firmware
# samples in a loop, not on a timer, so this is a measured average; measure
# again if the loop changes.
DUMP_RATE_HZ = 100.2
DUMP_FORMAT = "esp-dump-v0"
DUMP_HARDWARE_NOTE = (
    "IMU range registers and PWR_MGMT_1 never written by the firmware (main and "
    "final-integration); MPU-6500 power-on defaults assumed (+-2 g, +-250 deg/s)."
)
# A log needs this many seconds to give one model window: TRIM_S dropped at
# each end, plus one full window.
MIN_LOG_S = 2 * spec.TRIM_S + spec.WINDOW_MS / 1000

ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
# Starts like a reading but doesn't match LOG_DUMP_RE (cut short, garbled).
_LOG_LIKE_RE = re.compile(r"(?<![\w])log\d+\s*:")

# The watch prints its state live: "I (97068) esp: State changed: DISPLAY -> LOG".
STATE_RE = re.compile(r"State changed:\s*(\w+)\s*->\s*(\w+)")
# States in which the watch is recording a log (not dumping it).
STILL_LOGGING_STATES = frozenset({"LOG", "LOG_AND_DISPLAY"})
STILL_LOGGING_TEXT = ("The watch is still logging. Press the bottom button to stop the log, "
                      "then dump again.")

WARN_START_MISSED = "The start of the dump may have been missed"
WARN_LAST_INCOMPLETE = "The last log may be incomplete"


def state_change(line: str) -> tuple[str, str] | None:
    """(old, new) for a "State changed: OLD -> NEW" line, else None."""
    m = STATE_RE.search(ANSI_RE.sub("", line))
    return (m[1], m[2]) if m else None


# The watch's live status, from its latest state line (handoff 20).
IDLE_STATES = frozenset({"DISPLAY", "SLEEP"})
DUMPING_STATES = frozenset({"TRANSMIT_DATA"})
WATCH_UNKNOWN_TEXT = "Watch state unknown: press a button to see it"
WATCH_IDLE_TEXT = "Idle (not recording)"
WATCH_DUMPING_TEXT = "Dumping…"


def _clock_text(seconds: float) -> str:
    s = max(0, int(seconds))
    h, rest = divmod(s, 3600)
    m, s = divmod(rest, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def watch_status_text(state: str | None, recording_s: float = 0.0) -> str:
    """What the watch is doing, in plain words, for its latest state (None:
    no state line seen yet). recording_s: how long it has been recording,
    by the host's clock (so approximate)."""
    if state is None:
        return WATCH_UNKNOWN_TEXT
    if state in STILL_LOGGING_STATES:
        return f"Recording… {_clock_text(recording_s)} (approximate)"
    if state in IDLE_STATES:
        return WATCH_IDLE_TEXT
    if state in DUMPING_STATES:
        return WATCH_DUMPING_TEXT
    return state


class WatchState:
    """The watch's latest state, from the lines it prints (read through
    state_change()), and since when it has been recording. The recording
    timer starts at the first switch into LOG / LOG_AND_DISPLAY; more
    state lines between those two (a bounced press, the display toggled)
    keep it; leaving them stops it, and a later recording starts a new
    one. Times are the caller's clock (e.g. time.monotonic()); pure.

    dump_ended is True right after the line that closes a dump (its own old
    state TRANSMIT_DATA, its new state anything else), so a dump can be
    saved the moment it ends; False after any other line."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.state: str | None = None
        self.recording_since: float | None = None
        self.dump_ended = False

    @property
    def recording(self) -> bool:
        return self.state in STILL_LOGGING_STATES

    def feed(self, line: str, now: float) -> bool:
        """Take one line; True if it was a state line."""
        change = state_change(line)
        self.dump_ended = False
        if change is None:
            return False
        old, new = change
        self.dump_ended = old in DUMPING_STATES and new not in DUMPING_STATES
        if new in STILL_LOGGING_STATES:
            if self.recording_since is None:
                self.recording_since = now
        else:
            self.recording_since = None
        self.state = new
        return True

    def text(self, now: float) -> str:
        since = self.recording_since
        return watch_status_text(self.state, 0.0 if since is None else now - since)


def lost_lines_warning(n: int) -> str:
    return f"{n} line{'s were' if n != 1 else ' was'} lost over USB"


def min_log_rows(rate_hz: float) -> int:
    """Readings (index span) a log needs for one model window at rate_hz."""
    return math.ceil(MIN_LOG_S * rate_hz)


@dataclass
class DumpLog:
    """One recording out of a dump. `index` is each row's log number N."""

    number: int                      # 1, 2, ... in dump order (empty logs not counted)
    index: np.ndarray                # int64 [n]
    counts: np.ndarray               # int64 [n, 6] raw sensor counts
    hr: np.ndarray                   # int64 [n] bpm, 0 = no reading
    lines: list[str]                 # the reading lines, as printed (ANSI stripped)
    end_line: str | None             # its end row's line; None = no end row
    rate_hz: float

    @property
    def rows(self) -> int:
        return len(self.index)

    @property
    def first_index(self) -> int:
        return int(self.index[0])

    @property
    def last_index(self) -> int:
        return int(self.index[-1])

    @property
    def span(self) -> int:
        """Readings from first to last, lost lines included."""
        return self.last_index - self.first_index + 1

    @property
    def lost_lines(self) -> int:
        return self.span - self.rows

    @property
    def ts_ms(self) -> np.ndarray:
        return np.rint((self.index - self.first_index) * (1000.0 / self.rate_hz)).astype(np.int64)

    @property
    def duration_ms(self) -> int:
        """First to last reading (what a session's ended_at - started_at will be)."""
        return int(self.ts_ms[-1])

    @property
    def has_hr(self) -> bool:
        return bool((self.hr > 0).any())

    @property
    def ended(self) -> bool:
        return self.end_line is not None

    @property
    def too_short(self) -> bool:
        return self.span < min_log_rows(self.rate_hz)

    def text(self) -> str:
        """The log as its own file: its reading lines, then its end row."""
        return "\n".join(self.lines + ([self.end_line] if self.end_line else [])) + "\n"

    def data(self) -> bytes:
        """The exact bytes of the log's own file (what an import writes)."""
        return self.text().encode("utf-8")

    @property
    def sha256(self) -> str:
        """SHA-256 of data(): the hash its import records in imports.csv."""
        return hashlib.sha256(self.data()).hexdigest()


@dataclass
class DumpResult:
    logs: list[DumpLog]
    rate_hz: float
    warnings: list[str] = field(default_factory=list)
    ignored_lines: int = 0           # non-blank lines that aren't readings
    malformed_lines: int = 0         # of those, ones that start like a reading
    blank_lines: int = 0
    empty_logs: int = 0              # end rows with no readings before them
    lost_lines: int = 0              # missing log numbers, whole dump
    readings: int = 0                # reading lines, end rows included
    first_index: int | None = None
    last_state: str | None = None    # new state of the last "State changed:" line

    @property
    def still_logging(self) -> bool:
        """No log in it, and the watch's last state was a logging one: the
        dump was asked for while it was still recording."""
        return not self.logs and self.last_state in STILL_LOGGING_STATES


def _split_lines(lines: Iterable[str]) -> list[str]:
    """Each item may itself hold newlines or a trailing \\r (a raw chunk)."""
    out = []
    for item in lines:
        out.extend(str(item).splitlines() or [""])
    return out


def parse_dump(lines: Iterable[str], rate_hz: float | None = None) -> DumpResult:
    """Split a dump into its logs (see the module docstring). Never raises
    on bad lines: they are counted and the problems become `warnings`."""
    if rate_hz is None:
        rate_hz = DUMP_RATE_HZ          # read now, so a changed constant is always used
    if not rate_hz > 0:
        raise ValueError(f"rate_hz must be > 0, got {rate_hz!r}")
    res = DumpResult(logs=[], rate_hz=rate_hz)
    cur: list[tuple[int, list[int], int, str]] = []
    prev: int | None = None
    restarts = 0

    def close(end_line: str | None) -> None:
        nonlocal cur
        if cur:
            res.logs.append(DumpLog(
                number=len(res.logs) + 1,
                index=np.array([r[0] for r in cur], dtype=np.int64),
                counts=np.array([r[1] for r in cur], dtype=np.int64).reshape(-1, 6),
                hr=np.array([r[2] for r in cur], dtype=np.int64),
                lines=[r[3] for r in cur], end_line=end_line, rate_hz=rate_hz))
        elif end_line is not None:
            res.empty_logs += 1
        cur = []

    for raw in _split_lines(lines):
        line = ANSI_RE.sub("", raw).rstrip("\r")
        m = LOG_DUMP_RE.search(line)
        if not m:
            if not line.strip():
                res.blank_lines += 1
            else:
                res.ignored_lines += 1
                change = state_change(line)
                if change:
                    res.last_state = change[1]
                if _LOG_LIKE_RE.search(line):
                    res.malformed_lines += 1
            continue
        n = int(m[1])
        values = [int(v) for v in m.groups()[1:7]]
        hr = int(m[8])
        res.readings += 1
        if prev is None:
            res.first_index = n
        elif n <= prev:
            # Numbers went back: a second dump in the same capture. The log
            # in progress has no end row; start afresh.
            restarts += 1
            close(None)
        elif n > prev + 1:
            res.lost_lines += n - prev - 1
        prev = n
        if not any(values) and hr == 0:
            close(line.strip())
        else:
            cur.append((n, values, hr, line.strip()))
    close(None)

    if res.first_index not in (None, 0):
        res.warnings.append(WARN_START_MISSED)
    if res.logs and not res.logs[-1].ended:
        res.warnings.append(WARN_LAST_INCOMPLETE)
    if restarts:
        res.warnings.append(f"Log numbers started again {restarts} time{'s' if restarts != 1 else ''}: "
                            "the capture may hold more than one dump")
    if res.lost_lines:
        res.warnings.append(lost_lines_warning(res.lost_lines))
    return res


def read_dump(path: str | Path, rate_hz: float | None = None) -> tuple[DumpResult, str]:
    """parse_dump() of a file; also returns the file's SHA-256."""
    raw = Path(path).read_bytes()
    return parse_dump(raw.decode("utf-8", errors="replace").splitlines(), rate_hz), \
        hashlib.sha256(raw).hexdigest()


def looks_like_dump(path: str | Path, max_bytes: int = 256 * 1024) -> bool:
    """True when the start of the file has at least one dump reading line."""
    try:
        with Path(path).open("rb") as f:
            head = f.read(max_bytes).decode("utf-8", errors="replace")
    except OSError:
        return False
    return any(LOG_DUMP_RE.search(ANSI_RE.sub("", ln)) for ln in head.splitlines())


def to_recording(log: DumpLog, *, accel_range_g: float, gyro_range_dps: float,
                 label: str | None = None, meta: dict | None = None) -> Recording:
    """One log as a Recording, the same shape from_legacy_capture() makes:
    ts_ms from 0 (from the log numbers), real units, no breaks (a log has
    no end row inside it). meta["heartrate"] holds HR per row (0 = none)."""
    _check_label(label)
    accel_scale, gyro_scale = scales_for(accel_range_g, gyro_range_dps)
    return Recording(
        ts_ms=log.ts_ms,
        imu=counts_to_units(log.counts, accel_scale, gyro_scale),
        label=label,
        source="log-dump",
        meta={
            "format": DUMP_FORMAT,
            "accel_range_g": accel_range_g,
            "gyro_range_dps": gyro_range_dps,
            "accel_scale": accel_scale,
            "gyro_scale": gyro_scale,
            "timestamps": f"assumed fixed rate {log.rate_hz:g} Hz from log number",
            "rate_hz": log.rate_hz,
            "first_log": log.first_index,
            "lost_lines": log.lost_lines,
            "eol_rows": int(log.ended),
            "segments": 1,
            "clipping": clipping_counts(log.counts),
            "heartrate": log.hr.copy(),
            "hardware_note": DUMP_HARDWARE_NOTE,
            **(meta or {}),
        },
        breaks=None,
    )


def read_log_file(path: str | Path, *, accel_range_g: float, gyro_range_dps: float,
                  label: str | None = None, rate_hz: float | None = None) -> Recording:
    """A one-log file (what the dump import writes per log) as a Recording,
    with meta["sha256"] of the file's bytes. ValueError if the file holds
    no reading or more than one log."""
    path = Path(path)
    res, sha = read_dump(path, rate_hz)
    if not res.logs:
        raise ValueError(f"{path}: no reading lines found")
    if len(res.logs) > 1:
        raise ValueError(f"{path}: holds {len(res.logs)} logs; import a dump's logs one by one")
    return to_recording(res.logs[0], accel_range_g=accel_range_g, gyro_range_dps=gyro_range_dps,
                        label=label, meta={"path": str(path), "source_file": path.name,
                                           "sha256": sha})


def default_starts(logs: list[DumpLog], finished_at_ms: int) -> list[int]:
    """Approximate start (epoch ms) of each log: the last one ends at the
    capture's finish time, earlier ones stacked back to back before it."""
    starts, end = [], int(finished_at_ms)
    for log in reversed(logs):
        start = end - log.duration_ms
        starts.append(start)
        end = start
    return starts[::-1]
