"""Runs the exported activity model over a capture and prints what it says.

App environment only (LiteRT, no TensorFlow). From the repo root:

    heartwatchapp/.venv/bin/python -B -m heartwatchapp.ml.tools.predict_capture \\
        HeartWatch/test/BobbyStand.txt --accel-range-g 2 --gyro-range-dps 250
    heartwatchapp/.venv/bin/python -B -m heartwatchapp.ml.tools.predict_capture --manifest
    heartwatchapp/.venv/bin/python -B -m heartwatchapp.ml.tools.predict_capture heartwatchapp/ml/captures.csv

Plain-language overview: it uses whatever model is in ml/models/ and
first prints which one (its model_version, input transform and classes).
Each capture is cut into non-overlapping 5-second windows (the way the app
will see it) and the model guesses a class for each. For every file it
prints:
- each window's time (from the start of the log), class and confidence,
- the windows merged into time segments ("Still 0:05–1:20"): neighbouring
  windows with the same class, with no time gap between them,
- how many windows got each class, the average confidence, the end-of-log
  rows and the clipping line (WARNING when too many readings hit the
  sensor's limits).
For a single capture file you must say the sensor ranges it was recorded
at (nothing is guessed). With --manifest (or a .csv), every manifest row
is run with its own ranges and label, and a summary line per file shows
the manifest label mapped through the model's label_map (✓ when most
windows agree, ✗ when not; a label the model has no class for, like
Running for v2, is "not a model class"; an `unlabeled` row, as in a
captures folder's imports.csv, shows "no label").
An unreadable, empty or too-short log gives a one-line error, not a
traceback. Writes nothing.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .. import spec
from ..capture_analysis import (CaptureError, analyze, classify, fmt_time, merge_segments,  # noqa: F401
                                model_info, read_capture)
from ..inference import METADATA_PATH, MODEL_PATH, ActivityClassifier, ModelMetadataError
from ..manifest import (MANIFEST_PATH, REPO_ROOT, UNLABELED, ManifestError, load_manifest,
                        load_recording)
from ..recording import from_legacy_capture

# The analysis itself lives in ml/capture_analysis.py (shared with the
# app's capture import); this module only parses arguments and prints.
# CaptureError, fmt_time, merge_segments and classify are re-exported here
# for existing callers.
_model_info = model_info
_read_capture = read_capture


def _pct(c: int, n: int) -> str:
    return f"{100 * c / n:.0f}%" if n else "n/a"


def report_one(name: str, rec, classifier, out) -> dict:
    """Print one capture's windows, segments and counts. Returns the
    classify() result; raises CaptureError."""
    classes, label_map, _ = model_info(classifier)
    target = label_map.get(rec.label) if rec.label else None
    shown = rec.label or "none"
    if rec.label:
        shown += f" → {target}" if target else " (not a model class)"
    print(f"== {name}  (label: {shown})", file=out)
    a = analyze(rec, classifier)
    n = len(a.rows)
    print(f"windows: {n} (dropped next to gaps: {a.dropped})", file=out)
    print("per window (start–end, class, confidence):", file=out)
    for start, end, label, conf in a.rows:
        print(f"  {fmt_time(start)}–{fmt_time(end)}  {label}  {conf:.3f}", file=out)
    print("segments:", file=out)
    for start, end, label, k in a.segments:
        print(f"  {label} {fmt_time(start)}–{fmt_time(end)} ({k} window{'s' if k != 1 else ''})", file=out)
    print("counts:", file=out)
    for c in classes:
        print(f"  {c}: {a.counts.get(c, 0)}/{n} ({_pct(a.counts.get(c, 0), n)})", file=out)
    print(f"mean top probability: {a.mean_confidence:.3f}", file=out)
    clip = a.clipping
    print(f"EOL rows: {a.eol_rows} (segments: {rec.meta['segments']})", file=out)
    axes = ", ".join(f"{ax} {clip['per_axis'][ax]}" for ax in spec.CHANNELS)
    print(f"clipping (raw readings within {spec.CLIP_MARGIN_COUNTS} counts of the limits): {axes}; "
          f"rows with any clipped axis {clip['rows_any']}/{clip['rows']} "
          f"({100 * clip['fraction_rows']:.2f}%)" + (" WARNING" if clip["warn"] else ""), file=out)
    return {"windows": a.windows, "rows": a.rows, "segments": a.segments, "counts": a.counts}


def summary_line(name: str, label: str | None, result: dict | None, error: str | None,
                 classes: list[str], label_map: dict) -> str:
    if error is not None:
        return f"! {name}: error: {error}"
    n = len(result["rows"])
    counts = result["counts"]
    top = max(classes, key=lambda c: (counts.get(c, 0), -classes.index(c)))
    predicted = f"predicted {top} {counts.get(top, 0)}/{n} ({_pct(counts.get(top, 0), n)})"
    target = label_map.get(label) if label else None
    if label is None:
        return f"? {name}: no label; {predicted}"
    if target is None:
        return f"- {name}: {label}: not a model class; {predicted}"
    right = counts.get(target, 0)
    mark = "✓" if top == target else "✗"
    return f"{mark} {name}: {label} → {target}; {predicted}; {right}/{n} windows are {target}"


def main(argv=None, classifier=None, out=None) -> int:
    out = out or sys.stdout
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("target", nargs="?", help="a capture file, or the manifest (a .csv)")
    ap.add_argument("--manifest", nargs="?", const=str(MANIFEST_PATH), default=None,
                    help=f"run every manifest row (default {MANIFEST_PATH.name}) and print a summary")
    ap.add_argument("--accel-range-g", type=float, help="required for a capture file")
    ap.add_argument("--gyro-range-dps", type=float, help="required for a capture file")
    ap.add_argument("--label", help="capture file only: the true activity, if known")
    ap.add_argument("--repo-root", default=str(REPO_ROOT), help="manifest paths are relative to this")
    ap.add_argument("--model", default=str(MODEL_PATH))
    ap.add_argument("--meta", default=str(METADATA_PATH))
    args = ap.parse_args(argv)

    manifest = args.manifest
    if manifest is None and args.target and Path(args.target).suffix.lower() == ".csv":
        manifest = args.target
    if manifest is None:
        if not args.target:
            ap.error("give a capture file, or --manifest")
        if args.accel_range_g is None or args.gyro_range_dps is None:
            ap.error("a capture file needs --accel-range-g and --gyro-range-dps "
                     "(the ranges it was recorded at; nothing is guessed)")

    if classifier is None:
        if not (Path(args.model).is_file() and Path(args.meta).is_file()):
            print(f"no model at {args.model} (+ {args.meta}); train one first "
                  "(README, 'Activity model')", file=out)
            return 1
        try:
            classifier = ActivityClassifier.load(args.model, args.meta)
        except (ModelMetadataError, ValueError, OSError) as e:
            print(f"error: can't load the model: {e}", file=out)
            return 1
    classes, label_map, transform = model_info(classifier)
    print(f"model: {classifier.model_version}  input transform: {transform}  "
          f"classes: {', '.join(classes)}", file=out)

    if manifest is not None:
        try:
            entries = load_manifest(manifest, args.repo_root, include_unlabeled=True)
        except (ManifestError, OSError, ValueError) as e:
            print(f"error: can't read the manifest {manifest}: {e}", file=out)
            return 1
        items = [(e.path, None if e.label == UNLABELED else e.label,
                  lambda e=e: load_recording(e, args.repo_root)) for e in entries]
    else:
        target = Path(args.target)
        items = [(str(target), args.label,
                  lambda: from_legacy_capture(target, args.label, accel_range_g=args.accel_range_g,
                                              gyro_range_dps=args.gyro_range_dps))]

    failed, summary = 0, []
    for name, label, load in items:
        result = error = None
        try:
            rec = read_capture(load)
            label = rec.label or label
            result = report_one(name, rec, classifier, out)
        except CaptureError as e:
            error = str(e)
            failed += 1
            print(f"error: {name}: {error}", file=out)
        summary.append(summary_line(name, label, result, error, classes, label_map))
        print(file=out)
    if manifest is not None:
        print("summary (most common predicted class vs the manifest label through the model's label_map):",
              file=out)
        for line in summary:
            print(f"  {line}", file=out)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
