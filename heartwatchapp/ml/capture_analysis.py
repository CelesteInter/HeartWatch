"""Runs the activity model over one capture: the shared core of the
predict_capture CLI and the app's capture import.

Plain-language overview: a capture log is read (with the sensor ranges it
was recorded at -- nothing is guessed), cut into non-overlapping 5-second
windows the way the app sees live data, and the model guesses a class for
each window. analyze_capture() returns everything both callers show:

- the per-window rows (start, end, class, confidence), times in ms from
  the first reading of the log,
- the windows merged into segments ("Still 0:05-1:20"): neighbouring
  windows with the same class and no time gap between them, so an
  end-of-log pause always splits a segment,
- the count per class, the mean confidence, the end-of-log rows and the
  clipping summary.

A log that can't be classified (missing, not UTF-8, empty, too short) is a
CaptureError with a one-line reason, never a traceback.

App environment only (numpy + LiteRT through the classifier); no
TensorFlow, no PySide6. Writes nothing.
"""

from __future__ import annotations

import collections
from dataclasses import dataclass
from pathlib import Path

from . import spec
from .inference import CLASSES
from .preprocess import prepare
from .recording import Recording, from_legacy_capture


class CaptureError(Exception):
    """A capture that can't be classified (or imported), with a one-line reason."""


def fmt_time(ms: int) -> str:
    """Milliseconds -> m:ss (h:mm:ss from an hour), whole seconds rounded down."""
    s = int(ms) // 1000
    h, rest = divmod(s, 3600)
    m, s = divmod(rest, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def merge_segments(windows) -> list[tuple[int, int, str, int]]:
    """windows: (start_ms, end_ms, label) in time order. Neighbouring
    windows with the same label merge when one starts where the previous
    ended; a time gap (a dropped window, a pause) starts a new segment.
    Returns (start_ms, end_ms, label, n_windows) per segment."""
    out: list[list] = []
    for start, end, label in windows:
        if out and out[-1][2] == label and out[-1][1] == start:
            out[-1][1] = end
            out[-1][3] += 1
        else:
            out.append([start, end, label, 1])
    return [tuple(s) for s in out]


def model_info(classifier) -> tuple[list[str], dict, str]:
    """classes, label_map, transform -- with the v1 defaults for a
    classifier that doesn't say (test stubs)."""
    classes = list(getattr(classifier, "classes", CLASSES))
    label_map = getattr(classifier, "label_map", None) or {c: c for c in classes}
    return classes, dict(label_map), getattr(classifier, "input_transform", "raw")


def read_capture(load):
    """Run a loader; turn the ways a log can be unreadable into CaptureError."""
    try:
        return load()
    except FileNotFoundError:
        raise CaptureError("file not found") from None
    except IsADirectoryError:
        raise CaptureError("is a directory, not a log file") from None
    except UnicodeDecodeError:
        raise CaptureError("not a text log (not UTF-8)") from None
    except PermissionError:
        raise CaptureError("no permission to read it") from None
    except OSError as e:
        raise CaptureError(f"can't read it ({e.strerror or e})") from None
    except ValueError as e:
        raise CaptureError(f"can't read it as a capture log ({e})") from None


def classify(rec: Recording, classifier) -> dict:
    """Windows, per-window predictions and segments for one recording, or
    CaptureError when there is nothing to classify."""
    if len(rec) == 0:
        raise CaptureError("no motion readings in the log (empty, or not an ESP-IDF capture log)")
    try:
        w = prepare(rec, spec.LIVE_HOP_SAMPLES)
    except ValueError as e:
        raise CaptureError(f"can't prepare windows ({e})") from None
    if len(w.X) == 0:
        why = (f"too short for one {spec.WINDOW_MS // 1000} s window after trimming {spec.TRIM_S} s "
               f"at each end ({w.n_samples} samples of {spec.WINDOW_SAMPLES} needed)")
        if w.dropped:
            why = f"no complete {spec.WINDOW_MS // 1000} s window ({w.dropped} touched a gap)"
        raise CaptureError(why)
    preds = classifier.predict(w.X)
    t0 = int(rec.ts_ms[0])
    rows = [(int(end) - spec.WINDOW_MS - t0, int(end) - t0, label, conf)
            for end, (label, conf) in zip(w.end_ts, preds)]
    return {"windows": w, "rows": rows, "segments": merge_segments([r[:3] for r in rows]),
            "counts": collections.Counter(label for _, _, label, _ in rows)}


@dataclass
class CaptureAnalysis:
    """One capture through the model. Times in `rows` and `segments` are ms
    from the first reading of the log (recording.ts_ms[0])."""

    recording: Recording
    windows: object                                  # preprocess.Windows
    rows: list[tuple[int, int, str, float]]          # (start_ms, end_ms, class, confidence)
    segments: list[tuple[int, int, str, int]]        # (start_ms, end_ms, class, n_windows)
    counts: collections.Counter
    classes: list[str]
    label_map: dict
    input_transform: str
    model_version: str | None

    @property
    def mean_confidence(self) -> float:
        return sum(p for *_, p in self.rows) / len(self.rows)

    @property
    def clipping(self) -> dict:
        return self.recording.meta["clipping"]

    @property
    def eol_rows(self) -> int:
        return self.recording.meta["eol_rows"]

    @property
    def dropped(self) -> int:
        return self.windows.dropped

    @property
    def duration_ms(self) -> int:
        """First to last reading of the log (pauses included)."""
        return int(self.recording.ts_ms[-1]) - int(self.recording.ts_ms[0])


def analyze(rec: Recording, classifier) -> CaptureAnalysis:
    r = classify(rec, classifier)
    classes, label_map, transform = model_info(classifier)
    return CaptureAnalysis(rec, r["windows"], r["rows"], r["segments"], r["counts"], classes,
                           label_map, transform, getattr(classifier, "model_version", None))


def analyze_capture(path: str | Path, accel_range_g: float, gyro_range_dps: float, classifier,
                    label: str | None = None) -> CaptureAnalysis:
    """Read one capture log at the given sensor ranges and run the model
    over it. CaptureError (one line) if it can't be read or classified."""
    rec = read_capture(lambda: from_legacy_capture(Path(path), label, accel_range_g=accel_range_g,
                                                   gyro_range_dps=gyro_range_dps))
    return analyze(rec, classifier)
