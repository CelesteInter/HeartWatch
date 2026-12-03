"""The capture manifest: what each recorded capture is.

Plain-language overview: ml/captures.csv has one row per capture file --
its activity label, who wore the watch, which firmware and sensor ranges
recorded it, and whether it's used for training (`train`) or kept out
(`exclude`). Labels and facts come from this file, not from file names
(Bobby's files are called BobbyStand.txt and so on). To add a capture,
put the file in HeartWatch/test/ and add a row.

load_manifest() checks every row (label in CLASSES, file exists, no path
twice, `use` valid, ranges the sensor supports, and that a file name which
itself names an activity agrees with the label) and raises ManifestError
naming the row. load_recording() reads one row's file as a Recording,
always passing the manifest's label and ranges.

Two optional columns (handoff 15): `sha256` (the raw file's SHA-256;
checked against the file when filled in, and no two rows may share one)
and `format` (the log format; today only esp-idf-legacy). A row may also
be labeled `unlabeled` -- a capture with no single activity, e.g. an app
import of stand -> walk -> stand -- but only with use=exclude. Such rows
are checked like any other, then left out of what load_manifest()
returns unless include_unlabeled=True, so training never sees them.

Standard library + numpy only (no TensorFlow, no PySide6). Every capture
so far is in the old ESP-IDF log format, so rows are read with
recording.from_legacy_capture().
"""

from __future__ import annotations

import csv
import dataclasses
import hashlib
import math
import re
from dataclasses import dataclass
from pathlib import Path

from . import spec
from .inference import CLASSES
from .log_dump import DUMP_FORMAT, read_log_file
from .recording import Recording, from_legacy_capture

REPO_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = Path(__file__).resolve().parent / "captures.csv"
COLUMNS = ("path", "label", "wearer", "wrist", "orientation", "uploaded_by", "commit",
           "firmware", "accel_range_g", "gyro_range_dps", "use", "notes")
USES = ("train", "exclude")
# Optional columns: a manifest without them is still valid.
OPTIONAL_COLUMNS = ("sha256", "format")
ALL_COLUMNS = COLUMNS + OPTIONAL_COLUMNS
# esp-dump-v0: one log of a watch dump, as the dump import stores it (ml/log_dump.py).
FORMATS = ("esp-idf-legacy", DUMP_FORMAT)
# The label of a capture with no single activity; only allowed with use=exclude.
UNLABELED = "unlabeled"
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class ManifestError(ValueError):
    """captures.csv has a row that can't be trusted."""


@dataclass(frozen=True)
class CaptureEntry:
    path: str              # repo-relative, e.g. HeartWatch/test/BobbyStand.txt
    label: str             # one of CLASSES, or UNLABELED (use "exclude" only)
    wearer: str
    wrist: str             # "unknown" until someone records it
    orientation: str
    uploaded_by: str
    commit: str            # commit that added the file
    firmware: str
    accel_range_g: float
    gyro_range_dps: float
    use: str               # "train" or "exclude"
    notes: str
    sha256: str = ""       # optional: the raw file's SHA-256 ("" = not recorded)
    format: str = ""       # optional: one of FORMATS ("" = not recorded)


def label_implied_by_name(path: str | Path) -> str | None:
    """The activity a file name itself names, using the parsers' rules:
    the whole stem (Standing.txt) or the part before the first "_"
    (Sitting_20261110_03.txt), matched exactly against CLASSES."""
    stem = Path(path).stem
    if stem in CLASSES:
        return stem
    head = stem.split("_", 1)[0]
    return head if head in CLASSES else None


def _range(row_no: int, name: str, value: str, supported: dict) -> float:
    try:
        number = float(value)
    except ValueError:
        raise ManifestError(f"row {row_no}: {name} {value!r} is not a number") from None
    if not math.isfinite(number) or number <= 0:
        raise ManifestError(f"row {row_no}: {name} {value!r} must be a positive number")
    if number not in supported:
        raise ManifestError(f"row {row_no}: {name} {value!r} is not a range the sensor "
                            f"supports {sorted(supported)}")
    return number


def load_manifest(path: str | Path = MANIFEST_PATH, repo_root: str | Path = REPO_ROOT,
                  include_unlabeled: bool = False) -> list[CaptureEntry]:
    """Every row of the manifest, checked. Row numbers in errors count the
    header as row 1, like a spreadsheet. Every row is checked, but
    `unlabeled` rows are only returned with include_unlabeled=True (the
    import and predict_capture --manifest); training leaves it False."""
    path, repo_root = Path(path), Path(repo_root)
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        header = tuple(reader.fieldnames or ())
        missing = [c for c in COLUMNS if c not in header]
        if missing:
            raise ManifestError(f"{path}: missing column(s) {missing}; expected {list(COLUMNS)}")
        rows = list(reader)

    entries, seen, seen_sha = [], {}, {}
    for row_no, row in enumerate(rows, start=2):
        values = {c: (row.get(c) or "").strip() for c in ALL_COLUMNS}
        rel = values["path"]
        if not rel:
            raise ManifestError(f"row {row_no}: empty path")
        if values["label"] == UNLABELED:
            if values["use"] != "exclude":
                raise ManifestError(f"row {row_no} ({rel}): label {UNLABELED!r} is only allowed "
                                    f"with use 'exclude' (got {values['use']!r})")
        elif values["label"] not in CLASSES:
            raise ManifestError(f"row {row_no} ({rel}): label {values['label']!r} is not one of "
                                f"{CLASSES} or {UNLABELED!r}")
        if values["use"] not in USES:
            raise ManifestError(f"row {row_no} ({rel}): use {values['use']!r} must be one of {USES}")
        if rel in seen:
            raise ManifestError(f"row {row_no}: duplicate path {rel!r} (also row {seen[rel]})")
        seen[rel] = row_no
        if not (repo_root / rel).is_file():
            raise ManifestError(f"row {row_no}: file not found: {rel}")
        implied = label_implied_by_name(rel)
        if implied is not None and implied != values["label"]:
            raise ManifestError(f"row {row_no} ({rel}): the file name says {implied!r} but the "
                                f"manifest label is {values['label']!r}")
        accel = _range(row_no, "accel_range_g", values["accel_range_g"], spec.ACCEL_COUNTS_PER_G)
        gyro = _range(row_no, "gyro_range_dps", values["gyro_range_dps"], spec.GYRO_COUNTS_PER_DPS)
        sha = values["sha256"]
        if sha:
            if not _SHA256_RE.match(sha):
                raise ManifestError(f"row {row_no} ({rel}): sha256 {sha!r} is not 64 lowercase hex digits")
            actual = file_sha256(repo_root / rel)
            if actual != sha:
                raise ManifestError(f"row {row_no} ({rel}): sha256 {sha[:12]}... doesn't match the "
                                    f"file ({actual[:12]}...)")
            if sha in seen_sha:
                raise ManifestError(f"row {row_no} ({rel}): duplicate sha256 {sha[:12]}... "
                                    f"(also row {seen_sha[sha]})")
            seen_sha[sha] = row_no
        if values["format"] and values["format"] not in FORMATS:
            raise ManifestError(f"row {row_no} ({rel}): format {values['format']!r} must be one of {FORMATS}")
        entries.append(CaptureEntry(**{**values, "accel_range_g": accel, "gyro_range_dps": gyro}))
    if not include_unlabeled:
        entries = [e for e in entries if e.label != UNLABELED]
    return entries


def file_sha256(path: str | Path) -> str:
    """SHA-256 of a file's raw bytes (what recording.read_legacy_counts() records)."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def manifest_sha256(path: str | Path = MANIFEST_PATH) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_recording(entry: CaptureEntry, repo_root: str | Path = REPO_ROOT) -> Recording:
    """One manifest row's capture as a Recording: the manifest's label
    (it always wins over the file name) and the manifest's sensor ranges.
    meta["manifest"] holds the row. An `unlabeled` row gives label None."""
    label = None if entry.label == UNLABELED else entry.label
    if entry.format == DUMP_FORMAT:   # read at log_dump.DUMP_RATE_HZ
        rec = read_log_file(Path(repo_root) / entry.path, label=label,
                            accel_range_g=entry.accel_range_g,
                            gyro_range_dps=entry.gyro_range_dps)
    else:                             # esp-idf-legacy, or not recorded
        rec = from_legacy_capture(Path(repo_root) / entry.path, label,
                                  accel_range_g=entry.accel_range_g,
                                  gyro_range_dps=entry.gyro_range_dps)
    rec.meta["manifest"] = dataclasses.asdict(entry)
    return rec
