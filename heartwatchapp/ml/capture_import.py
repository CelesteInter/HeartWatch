"""Imports one capture log end to end: analyze it, then keep it.

Plain-language overview: import_capture() takes a watch log plus what the
person importing it says about it (sensor ranges -- never guessed --
wearer, wrist, orientation, who uploaded it, notes, an optional label) and:

  i.   reads it and runs the model over it, in memory (ml/capture_analysis.py);
  ii.  refuses it if the same raw bytes (SHA-256) are already in the tracked
       manifest (heartwatchapp/ml/captures.csv) or in <captures>/imports.csv;
  iii. copies the raw file into the captures folder (temp file + rename) as
       <YYYYMMDD-HHMMSS>_<wearer>_<sha8>.txt;
  iv.  writes the new imports.csv to a temp file and checks it with the
       manifest checker;
  v.   writes the database session in ONE transaction (the writer's
       IMPORT_SESSION job): raw IMU counts with the scales of the chosen
       ranges, heart rate, and the model's predictions under its own
       labels and model_version;
  vi.  puts the new imports.csv in place (os.replace).

Two log formats (`format=`): "esp-idf-legacy" (the default, below) and
"esp-dump-v0", one log of the watch's USB dump (ml/log_dump.py; a whole
dump goes through ml/dump_import.py). Only step i's reading differs: a
dump log's times come from its log numbers at log_dump.DUMP_RATE_HZ, and
its heart rate from the HR column of its rows.

It is all or nothing: if any step fails, the earlier ones are undone in
reverse order -- no orphan file, no half session, no bad manifest row --
and the error is one line (CaptureImportError; a log that can't be read or
classified gives the same CaptureError messages as predict_capture).

Decisions this follows (handoff 15): every import is use=exclude, labeled
or not, so an import can never change the next model; a file without a
label is `unlabeled`. The tracked captures.csv is only ever read.
Session time: the log's timestamps are ms since the watch booted, so the
session starts at started_at_ms (default: the file's modified time minus
the log's duration -- a file is last written when its recording ends) and
every sample, heart-rate reading and prediction keeps its offset from the
log's first IMU reading. End-of-log pauses stay as gaps.

Heart rate: "Heart rate: N BPM" lines with N > 0; 0 BPM lines (no
reading) are dropped and counted, as are readings outside the IMU
readings' time span. These logs repeat the heart rate on every IMU line
(~40 a second), so at most one sample per second is stored: the median of
that second's readings, rounded to whole BPM, at the start of that second
(seconds counted from the log's first IMU reading).
"""

from __future__ import annotations

import csv
import datetime
import os
import re
import shutil
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .. import config
from . import spec
from .capture_analysis import CaptureAnalysis, CaptureError, analyze, analyze_capture, read_capture
from .inference import CLASSES
from .log_dump import DUMP_FORMAT, read_log_file
from .manifest import ALL_COLUMNS, FORMATS, UNLABELED, file_sha256, load_manifest

WRISTS = ("left", "right", "unknown")
ORIENTATIONS = ("top-of-wrist", "underside", "unknown")
FORMAT = "esp-idf-legacy"                 # the default; FORMATS lists every one
IMPORTS_MANIFEST = "imports.csv"
_TMP_SUFFIX = ".tmp-import"
# E (1827709) heartrate: (stable) Heart rate:  65 BPM   (also "65.5", or no "(stable)")
HR_RE = re.compile(r"^E \((\d+)\) heartrate: (?:\([^)]*\) )?Heart rate:\s*(\d+(?:\.\d+)?) BPM\s*$")


class CaptureImportError(CaptureError):
    """An import refused or undone, with a one-line reason."""


class ImportCancelled(Exception):
    """Raised by a before_commit callback to stop an import before anything is written."""


@dataclass(frozen=True)
class ImportRequest:
    """What the import form says about the file. Ranges have no defaults."""

    accel_range_g: float
    gyro_range_dps: float
    wearer: str
    wrist: str                        # one of WRISTS
    orientation: str                  # one of ORIENTATIONS
    uploaded_by: str = ""
    notes: str = ""
    label: str | None = None          # one of CLASSES, or None = unlabeled
    started_at_ms: int | None = None  # None = file modified time - log duration
    firmware: str = "unknown"


@dataclass
class ImportResult:
    session_id: int
    stored_path: str                  # repo-relative, as in imports.csv
    sha256: str
    analysis: CaptureAnalysis
    started_at: int                   # epoch ms
    ended_at: int
    imu_rows: int
    hr_rows: int
    prediction_rows: int
    hr_zero_dropped: int
    hr_outside_dropped: int
    imports_manifest: Path
    hr_combined: int = 0              # readings merged into the per-second medians


# ------------------------------------------------- steps (patched in tests)

def _copy_file(src: Path, tmp: Path) -> None:
    shutil.copyfile(src, tmp)


def _check_manifest(path: Path, repo_root: Path, new_path: str) -> None:
    entries = load_manifest(path, repo_root, include_unlabeled=True)
    if new_path not in {e.path for e in entries}:
        raise CaptureImportError(f"the new row for {new_path} is missing from the checked manifest")


def _write_session(writer, **session) -> int:
    return writer.import_session(**session)


def _replace_file(tmp: Path, dest: Path) -> None:
    os.replace(tmp, dest)


# ------------------------------------------------------------- helpers

def _one_line(e: BaseException) -> str:
    text = str(e).strip()
    return text.splitlines()[0] if text else type(e).__name__


def _fmt_number(x: float) -> str:
    return f"{float(x):g}"


def _safe_name(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "-", text).strip("-") or "unknown"


def _validate(req: ImportRequest) -> None:
    if not req.wearer.strip():
        raise CaptureImportError("wearer is required")
    if req.wrist not in WRISTS:
        raise CaptureImportError(f"wrist {req.wrist!r} must be one of {', '.join(WRISTS)}")
    if req.orientation not in ORIENTATIONS:
        raise CaptureImportError(f"orientation {req.orientation!r} must be one of {', '.join(ORIENTATIONS)}")
    if req.accel_range_g not in spec.ACCEL_COUNTS_PER_G:
        raise CaptureImportError(f"accel range {req.accel_range_g!r} g is not one the sensor supports "
                                 f"({', '.join(f'±{g} g' for g in spec.ACCEL_COUNTS_PER_G)})")
    if req.gyro_range_dps not in spec.GYRO_COUNTS_PER_DPS:
        raise CaptureImportError(f"gyro range {req.gyro_range_dps!r} °/s is not one the sensor supports "
                                 f"({', '.join(f'±{d} °/s' for d in spec.GYRO_COUNTS_PER_DPS)})")
    if req.label is not None and req.label not in CLASSES:
        raise CaptureImportError(f"label {req.label!r} must be one of {', '.join(CLASSES)}, "
                                 "or none (unlabeled)")


def _resolve_captures_dir(captures_dir, repo_root: Path) -> Path:
    if captures_dir is None:
        try:
            return config.captures_dir(repo_root=repo_root)
        except ValueError as e:
            raise CaptureImportError(_one_line(e)) from None
    path = Path(captures_dir).resolve()
    if path != repo_root and repo_root not in path.parents:
        raise CaptureImportError(f"the captures folder {path} is outside the repo ({repo_root}); "
                                 "captures must live inside it")
    return path


def read_heart_rate(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Every "Heart rate: N BPM" line of an ESP-IDF capture log:
    (ts_ms int64 [K], bpm float64 [K]), 0 BPM included."""
    ts, bpm = [], []
    for line in Path(path).read_bytes().decode("utf-8").splitlines():
        m = HR_RE.match(line)
        if m:
            ts.append(int(m[1]))
            bpm.append(float(m[2]))
    return np.array(ts, dtype=np.int64), np.array(bpm, dtype=np.float64)


def _hr_per_second(rel_ms: np.ndarray, bpm: np.ndarray, started: int) -> list[tuple]:
    """One (ts, bpm, None) per second that has readings: the median of that
    second's readings, rounded, at started + whole seconds since the log's
    first IMU reading. rel_ms: each reading's ms since that reading."""
    if not len(rel_ms):
        return []
    second = rel_ms // 1000
    rows = []
    for s in np.unique(second):
        rows.append((started + int(s) * 1000, int(round(float(np.median(bpm[second == s])))), None))
    return rows


def _check_not_imported(sha: str, manifests: list[Path], repo_root: Path) -> None:
    for m in manifests:
        if not m.is_file():
            continue
        try:
            entries = load_manifest(m, repo_root, include_unlabeled=True)
        except Exception as e:  # noqa: BLE001 - any problem stops the import
            raise CaptureImportError(f"can't check for duplicates: {m.name} has a problem "
                                     f"({_one_line(e)})") from None
        for e in entries:
            if (e.sha256 or file_sha256(repo_root / e.path)) == sha:
                raise CaptureImportError(f"already imported: the same file is {e.path} in "
                                         f"{m.name} (sha256 {sha[:12]}...)")


def _read_rows(path: Path) -> tuple[list[str], list[dict]]:
    """An existing imports.csv's header and rows, unchanged; a new one's header."""
    if not path.is_file():
        return list(ALL_COLUMNS), []
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        header = list(reader.fieldnames or ALL_COLUMNS)
        rows = list(reader)
    return header + [c for c in ALL_COLUMNS if c not in header], rows


def _write_rows(path: Path, header: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=header, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


# ---------------------------------------------------------------- import

def _analyze_and_check(source: Path, request: ImportRequest, classifier, format: str,
                       manifests: list[Path], root: Path):
    """Steps i-ii, in memory only: (analysis, hr_ts, hr_bpm), or CaptureError."""
    # i. analyze in memory
    if format == DUMP_FORMAT:
        rec = read_capture(lambda: read_log_file(source, accel_range_g=request.accel_range_g,
                                                 gyro_range_dps=request.gyro_range_dps,
                                                 label=request.label))
        analysis = analyze(rec, classifier)
        # HR comes from the rows themselves (0 = no reading, dropped below).
        hr_ts, hr_bpm = rec.ts_ms.copy(), rec.meta["heartrate"].astype(np.float64)
    else:
        analysis = analyze_capture(source, request.accel_range_g, request.gyro_range_dps, classifier,
                                   label=request.label)
        hr_ts, hr_bpm = read_capture(lambda: read_heart_rate(source))

    # ii. duplicate check, against both manifests
    _check_not_imported(analysis.recording.meta["sha256"], manifests, root)
    return analysis, hr_ts, hr_bpm


def _check_format(format: str) -> None:
    if format not in FORMATS:
        raise CaptureImportError(f"format {format!r} must be one of {', '.join(FORMATS)}")


def check_capture(source: str | Path, request: ImportRequest, *, classifier,
                  repo_root: str | Path = config.REPO_ROOT, captures_dir: str | Path | None = None,
                  tracked_manifest: str | Path | None = None,
                  format: str = FORMAT) -> CaptureAnalysis:
    """Everything import_capture() checks before its first write (the form
    values, reading and classifying the file, the duplicate check), with
    nothing written. CaptureError (one line) if the import would be refused."""
    root = Path(repo_root).resolve()
    _validate(request)
    _check_format(format)
    cap_dir = _resolve_captures_dir(captures_dir, root)
    tracked = Path(tracked_manifest) if tracked_manifest is not None else config.manifest_path()
    analysis, _, _ = _analyze_and_check(Path(source), request, classifier, format,
                                        [tracked, cap_dir / IMPORTS_MANIFEST], root)
    return analysis


def import_capture(source: str | Path, request: ImportRequest, *, classifier, writer,
                   repo_root: str | Path = config.REPO_ROOT, captures_dir: str | Path | None = None,
                   tracked_manifest: str | Path | None = None,
                   before_commit: Callable[[], None] | None = None,
                   format: str = FORMAT) -> ImportResult:
    """Analyze one capture log and keep it (see the module docstring).
    `writer` is the app's DatabaseWriter (tests: one on a scratch DB).
    `captures_dir` defaults to config.captures_dir(), `tracked_manifest` to
    config.manifest_path(). Raises CaptureError (one line) and keeps
    nothing if anything fails. `before_commit` is called after steps i-ii,
    just before the first write (step iii); it may raise ImportCancelled
    (the view's Cancel), which leaves nothing to undo.

    `format`: "esp-idf-legacy" (default) or "esp-dump-v0" -- one log of a
    watch dump (ml/log_dump.py), read at log_dump.DUMP_RATE_HZ, heart rate
    taken from its rows. Only the reading differs; every later step is
    the same, and the imports.csv row records the format."""
    root = Path(repo_root).resolve()
    source = Path(source)
    _validate(request)
    _check_format(format)
    cap_dir = _resolve_captures_dir(captures_dir, root)
    tracked = Path(tracked_manifest) if tracked_manifest is not None else config.manifest_path()
    imports = cap_dir / IMPORTS_MANIFEST

    # i.-ii. analyze in memory, then the duplicate check
    analysis, hr_ts, hr_bpm = _analyze_and_check(source, request, classifier, format,
                                                 [tracked, imports], root)
    rec = analysis.recording
    sha = rec.meta["sha256"]

    # Everything that will be written, worked out before anything is.
    t0, t_last = int(rec.ts_ms[0]), int(rec.ts_ms[-1])
    duration = t_last - t0
    if request.started_at_ms is not None:
        started = int(request.started_at_ms)
    else:
        started = read_capture(lambda: int(source.stat().st_mtime * 1000)) - duration
    ended = started + duration
    a_scale, g_scale = rec.meta["accel_scale"], rec.meta["gyro_scale"]
    scales = np.array([a_scale] * 3 + [g_scale] * 3, dtype=np.float64)
    counts = np.rint(rec.imu / scales).astype(np.int64)        # the log's raw counts, exactly
    imu_rows = [tuple(r) for r in np.column_stack((started + (rec.ts_ms - t0), counts)).tolist()]
    zero = hr_bpm <= 0
    inside = (hr_ts >= t0) & (hr_ts <= t_last)
    keep = ~zero & inside
    hr_rows = _hr_per_second(hr_ts[keep] - t0, hr_bpm[keep], started)
    hr_combined = int(keep.sum()) - len(hr_rows)
    model_version = analysis.model_version or "unknown"
    pred_rows = [(started + end, label, float(conf), model_version)
                 for _, end, label, conf in analysis.rows]

    stamp = datetime.datetime.fromtimestamp(started / 1000).strftime("%Y%m%d-%H%M%S")
    dest = cap_dir / f"{stamp}_{_safe_name(request.wearer)}_{sha[:8]}.txt"
    rel = dest.relative_to(root).as_posix()
    if dest.exists():
        raise CaptureImportError(f"{rel} already exists in the captures folder")
    row = {
        "path": rel, "label": request.label or UNLABELED, "wearer": request.wearer.strip(),
        "wrist": request.wrist, "orientation": request.orientation,
        "uploaded_by": request.uploaded_by.strip(), "commit": "", "firmware": request.firmware,
        "accel_range_g": _fmt_number(request.accel_range_g),
        "gyro_range_dps": _fmt_number(request.gyro_range_dps), "use": "exclude",
        "notes": " ".join(request.notes.split()), "sha256": sha, "format": format,
    }
    header, rows = _read_rows(imports)

    created_dirs = [p for p in [cap_dir, *cap_dir.parents] if p != root and root in p.parents
                    and not p.exists()]
    tmp_copy = dest.with_name(dest.name + _TMP_SUFFIX)
    tmp_manifest = imports.with_name(imports.name + _TMP_SUFFIX)
    if before_commit is not None:
        before_commit()                         # last chance to cancel; nothing written yet
    copied = False
    session_id = None
    step = "copying the file"
    try:
        # iii. copy via temp + rename
        cap_dir.mkdir(parents=True, exist_ok=True)
        _copy_file(source, tmp_copy)
        os.replace(tmp_copy, dest)
        copied = True
        if file_sha256(dest) != sha:
            raise CaptureImportError("the file changed while it was being imported")

        # iv. the new imports.csv, to a temp file, checked
        step = "checking the new imports.csv"
        _write_rows(tmp_manifest, header, [*rows, row])
        _check_manifest(tmp_manifest, root, rel)

        # v. the session, in one transaction
        step = "writing the database session"
        session_id = _write_session(
            writer, label=request.label, accel_scale=a_scale, gyro_scale=g_scale,
            started_at=started, ended_at=ended, notes=f"capture {rel} sha256:{sha}",
            imu_rows=imu_rows, hr_rows=hr_rows, pred_rows=pred_rows)

        # vi. put the manifest in place
        step = "updating imports.csv"
        _replace_file(tmp_manifest, imports)
    except Exception as e:
        problems = _undo(writer, session_id, tmp_manifest, tmp_copy, dest if copied else None,
                         created_dirs)
        reason = _one_line(e)
        if problems:
            reason += f"; undo also failed: {'; '.join(problems)}"
        raise CaptureImportError(f"import failed while {step}, nothing was kept: {reason}") from e

    return ImportResult(session_id, rel, sha, analysis, started, ended, len(imu_rows), len(hr_rows),
                        len(pred_rows), int(zero.sum()), int((~zero & ~inside).sum()), imports,
                        hr_combined)


def _undo(writer, session_id, tmp_manifest: Path, tmp_copy: Path, dest: Path | None,
          created_dirs: list[Path]) -> list[str]:
    """Reverse order: the session (v), the temp manifest (iv), the copied
    file and its temp (iii), then any folder this import created. Returns
    what couldn't be undone (empty if everything was)."""
    problems = []
    if session_id is not None:
        try:
            writer.delete_session(session_id)
        except Exception as e:  # noqa: BLE001
            problems.append(f"session {session_id} not deleted ({_one_line(e)})")
    for path in (tmp_manifest, dest, tmp_copy):
        if path is not None:
            try:
                path.unlink(missing_ok=True)
            except OSError as e:
                problems.append(f"{path.name} not removed ({_one_line(e)})")
    for d in created_dirs:                      # deepest first
        try:
            d.rmdir()
        except OSError:
            pass                                # not empty, or already gone: leave it
    return problems
