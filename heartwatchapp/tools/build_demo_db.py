"""Builds the demo's own database from the preloaded recordings (handoff 21).

Plain-language overview: on demo day visitors record on the watch and
import their recordings. They must never land in the real database, so
the demo has a folder of its own, HeartWatch/demo/ (ignored by git):

    HeartWatch/demo/demo.db                   the demo database
    HeartWatch/demo/captures/                 its captures folder: imported files
                                              and their imports.csv (and dumps/)
    HeartWatch/demo/.heartwatch-demo          marks the folder as safe to wipe
    HeartWatch/demo/no_training_manifest.csv  never created (see below)

This tool imports each recording listed in tools/demo_sessions.py through
the app's own import code (ml/capture_import.py, ml/dump_import.py: the
same copy, imports.csv row and database session as Import & review, with
the real model's predictions), with its name as the import's Notes. The
original recordings are only read. The sessions are placed just before
the build, in list order: the last one ends 10 minutes before the build,
each earlier one ends 30 minutes before the next starts -- so they're all
on the Dashboard ("last 7 days") for a week.

The duplicate check normally also reads the training manifest
(heartwatchapp/ml/captures.csv), which lists the Bobby recordings, so it
would refuse them; the demo points it at a file that never exists.

Not to be confused with scripts/demo_db.py, which builds a made-up
session for trying the summaries.

Run from the repo root, with the app closed:

    heartwatchapp/.venv/bin/python -m heartwatchapp.tools.build_demo_db          # build; safe to rerun
    heartwatchapp/.venv/bin/python -m heartwatchapp.tools.build_demo_db --reset  # wipe, then build

A rerun imports only what isn't there yet (the rest is "already there").
--reset deletes everything in the demo folder (visitor sessions too) and
builds again; it only ever deletes in a folder holding .heartwatch-demo.

Safety: it refuses, writing nothing, when the database, captures folder
or training manifest it would use (from --db / --captures-dir /
--manifest, else HEARTWATCH_DB_PATH / HEARTWATCH_CAPTURES_DIR /
HEARTWATCH_MANIFEST_PATH, else the demo folder's) is the real one or
outside the demo folder, or when the demo folder holds any real data.

Exit status: 0 done; 1 built, but a recording was missing or couldn't be
imported (named in the output); 2 refused, nothing written.
"""

from __future__ import annotations

import argparse
import collections
import datetime
import os
import shutil
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from heartwatchapp import config  # noqa: E402
from heartwatchapp.data import db, dump_sessions  # noqa: E402
from heartwatchapp.tools.demo_sessions import PRELOADED, DemoSession  # noqa: E402

DEFAULT_DEMO_DIR = config.REPO_ROOT / "HeartWatch" / "demo"
MARKER_NAME = ".heartwatch-demo"
MARKER_TEXT = ("HeartWatch demo folder (tools/build_demo_db.py). "
               "build_demo_db --reset deletes everything in this folder.\n")

EXIT_OK, EXIT_PARTIAL, EXIT_REFUSED = 0, 1, 2
LAST_END_BEFORE_MS = 10 * 60_000     # the newest session ends this long before the build
BETWEEN_MS = 30 * 60_000             # from one session's end to the next one's start
ACCEL_RANGE_G, GYRO_RANGE_DPS = 2, 250
UPLOADED_BY = "build_demo_db"


@dataclass(frozen=True)
class RealPaths:
    """The real data this tool must never write to."""

    db: Path
    manifest: Path
    captures: Path

    @classmethod
    def default(cls) -> "RealPaths":
        return cls(db.DEFAULT_DB_PATH, config.DEFAULT_MANIFEST_PATH,
                   config.REPO_ROOT / config.DEFAULT_CAPTURES_DIR)


@dataclass(frozen=True)
class DemoLayout:
    folder: Path
    db: Path
    captures: Path
    manifest: Path
    marker: Path

    @classmethod
    def at(cls, folder: Path) -> "DemoLayout":
        folder = Path(folder)
        return cls(folder, folder / "demo.db", folder / "captures",
                   folder / "no_training_manifest.csv", folder / MARKER_NAME)


@dataclass
class _Plan:
    entry: DemoSession
    source: Path
    sha256: str
    duration_ms: int
    log_number: int | None           # a dump's log; None for an older USB-stream capture
    start_ms: int = 0


# ------------------------------------------------------------- paths

def _resolve(path) -> Path:
    return Path(path).expanduser().resolve()


def _same(a: Path, b: Path) -> bool:
    a, b = _resolve(a), _resolve(b)
    if a == b:
        return True
    try:
        return a.exists() and b.exists() and os.path.samefile(a, b)
    except OSError:
        return False


def _inside(path: Path, folder: Path) -> bool:
    """`path` is `folder` or somewhere under it."""
    path, folder = _resolve(path), _resolve(folder)
    return path == folder or folder in path.parents


def resolve_layout(args, environ: Mapping[str, str], repo_root: Path) -> DemoLayout:
    """The demo folder, and the database / captures folder / training
    manifest to use: a flag, else the app's environment variable, else
    the demo folder's own."""
    base = DemoLayout.at(_resolve(args.demo_dir))
    db_raw = args.db or environ.get(config.DB_PATH_ENV_VAR) or ""
    cap_raw = (args.captures_dir or environ.get(config.CAPTURES_DIR_ENV_VAR) or "").strip()
    man_raw = args.manifest or environ.get(config.MANIFEST_PATH_ENV_VAR) or ""
    captures = base.captures
    if cap_raw:                                   # relative = from the repo root, as config does
        captures = Path(cap_raw).expanduser()
        captures = _resolve(captures if captures.is_absolute() else Path(repo_root) / captures)
    return DemoLayout(base.folder, _resolve(db_raw) if db_raw.strip() else base.db, captures,
                      _resolve(man_raw) if man_raw.strip() else base.manifest, base.marker)


def check_layout(layout: DemoLayout, real: RealPaths, repo_root: Path) -> list[str]:
    """Why this layout must be refused (empty: it's safe)."""
    problems = []
    if _same(layout.db, real.db):
        problems.append(f"the database {layout.db} is the real database")
    if _inside(layout.captures, real.captures):
        problems.append(f"the captures folder {layout.captures} is the real captures folder "
                        f"({real.captures}) or inside it")
    elif _inside(real.captures, layout.captures):
        problems.append(f"the captures folder {layout.captures} holds the real captures folder")
    if _same(layout.manifest, real.manifest):
        problems.append(f"the training manifest {layout.manifest} is the real one "
                        "(heartwatchapp/ml/captures.csv)")
    if _inside(layout.folder, real.captures):
        problems.append(f"the demo folder {layout.folder} is inside the real captures folder")
    for what, path in (("real database", real.db), ("training manifest ml/captures.csv", real.manifest),
                       ("real captures folder", real.captures)):
        if _inside(path, layout.folder):
            problems.append(f"the demo folder {layout.folder} holds the {what} ({path})")
    for what, path in (("database", layout.db), ("captures folder", layout.captures),
                       ("training manifest", layout.manifest)):
        if not _inside(path, layout.folder) or _same(path, layout.folder):
            problems.append(f"the {what} {path} must be inside the demo folder {layout.folder}")
    if not _inside(layout.captures, repo_root):
        problems.append(f"the captures folder {layout.captures} must be inside the repo ({repo_root})")
    return problems


# ------------------------------------------------------------ building

def _plan(entry: DemoSession, source: Path) -> _Plan:
    """What importing `source` will take: its sha256 (as its imports.csv
    row will record it), duration and, for a dump, its one log. ValueError
    (or CaptureError) if it can't be used."""
    from heartwatchapp.ml.log_dump import read_dump
    from heartwatchapp.ml.recording import read_legacy_counts

    res, _ = read_dump(source)
    if res.logs:                                    # a watch dump
        logs = [log for log in res.logs if not log.too_short]
        if len(logs) != 1:
            raise ValueError(f"the dump has {len(logs)} logs long enough to import; "
                             "the demo list needs exactly one")
        log = logs[0]
        return _Plan(entry, source, log.sha256, log.duration_ms, log.number)
    ts, _, _, sha = read_legacy_counts(source)      # an older USB-stream capture
    if len(ts) < 2:
        raise ValueError("no readings in this file")
    return _Plan(entry, source, sha, int(ts[-1]) - int(ts[0]), None)


def place(plans: list[_Plan], now_ms: int) -> None:
    """Start times, in list order: the last ends LAST_END_BEFORE_MS before
    `now_ms`, each earlier one ends BETWEEN_MS before the next starts."""
    end = now_ms - LAST_END_BEFORE_MS
    for p in reversed(plans):
        p.start_ms = end - p.duration_ms
        end = p.start_ms - BETWEEN_MS


def _import(plan: _Plan, layout: DemoLayout, *, writer, classifier, repo_root: Path):
    """One recording through the app's import code; its ImportResult."""
    from heartwatchapp.ml.capture_import import CaptureImportError, ImportRequest, import_capture
    from heartwatchapp.ml.dump_import import import_dump

    e = plan.entry
    request = ImportRequest(ACCEL_RANGE_G, GYRO_RANGE_DPS, e.wearer, "unknown", "unknown",
                            uploaded_by=UPLOADED_BY, notes=e.name, label=e.activity,
                            started_at_ms=plan.start_ms)
    common = dict(classifier=classifier, writer=writer, repo_root=repo_root,
                  captures_dir=layout.captures, tracked_manifest=layout.manifest)
    if plan.log_number is None:
        return import_capture(plan.source, request, **common)
    (outcome,) = import_dump(plan.source, {plan.log_number: request}, **common)
    if outcome.result is None:
        raise CaptureImportError(outcome.error or "import failed")
    return outcome.result


def _local(ms: int) -> str:
    return datetime.datetime.fromtimestamp(ms / 1000).strftime("%a %b %d, %H:%M")


def build(layout: DemoLayout, sessions: Sequence[DemoSession], *, repo_root: Path,
          classifier=None, now_ms: int, say) -> int:
    from heartwatchapp.ml.capture_analysis import CaptureError

    layout.folder.mkdir(parents=True, exist_ok=True)
    if not layout.marker.exists():
        layout.marker.write_text(MARKER_TEXT)
    there = set(dump_sessions.import_formats(layout.captures))
    plans, failed = [], 0
    for entry in sessions:
        source = Path(repo_root) / entry.source
        if not source.is_file():
            say(f"  missing: {entry.source} -- not found, so {entry.name!r} was skipped")
            failed += 1
            continue
        try:
            plan = _plan(entry, source)
        except (CaptureError, ValueError, OSError, UnicodeDecodeError) as exc:
            say(f"  can't use {entry.source}: {exc}")
            failed += 1
            continue
        if plan.sha256.lower() in there:
            say(f"  already there: {entry.name}")
            continue
        plans.append(plan)

    place(plans, now_ms)
    built = []
    if plans:
        from heartwatchapp.data.writer import DatabaseWriter

        if classifier is None:
            from heartwatchapp.ml.inference import ActivityClassifier
            classifier = ActivityClassifier.load()
        db.init_db(layout.db)
        writer = DatabaseWriter(layout.db)
        writer.start()
        try:
            for plan in plans:
                try:
                    built.append((plan, _import(plan, layout, writer=writer, classifier=classifier,
                                                repo_root=Path(repo_root))))
                except CaptureError as exc:
                    say(f"  couldn't import {plan.entry.source}: {exc}")
                    failed += 1
        finally:
            writer.stop()

    for plan, result in built:
        rows = result.analysis.rows
        counts = collections.Counter(label for _, _, label, _ in rows)
        lowest = min((conf for *_, conf in rows), default=None)
        say(f"  imported: {plan.entry.name}")
        say(f"      session #{result.session_id}, {_local(result.started_at)} to "
            f"{_local(result.ended_at)[-5:]}, activity label: {plan.entry.activity or 'unlabeled'}")
        say(f"      {len(rows)} windows: " + ", ".join(f"{k} {n}" for k, n in sorted(counts.items()))
            + ("" if lowest is None else f" (lowest confidence {lowest:.3f})"))
    say(f"Done: {len(built)} imported, {len(sessions) - len(built) - failed} already there"
        + (f", {failed} not imported (see above)" if failed else "") + ".")
    return EXIT_PARTIAL if failed else EXIT_OK


def reset(layout: DemoLayout, say) -> None:
    """Delete everything in the demo folder except its marker."""
    gone = 0
    for child in sorted(layout.folder.iterdir()):
        if child == layout.marker:
            continue
        if child.is_dir() and not child.is_symlink():
            shutil.rmtree(child)
        else:
            child.unlink()
        gone += 1
    say(f"Reset: deleted {gone} item{'s' if gone != 1 else ''} in {layout.folder}")


# ----------------------------------------------------------------- main

def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m heartwatchapp.tools.build_demo_db",
                                description="Build the demo's own database from the preloaded "
                                            "recordings (tools/demo_sessions.py).")
    p.add_argument("--reset", action="store_true",
                   help="delete everything in the demo folder (visitor sessions too), then build")
    p.add_argument("--demo-dir", default=str(DEFAULT_DEMO_DIR),
                   help="the demo folder (default: HeartWatch/demo)")
    p.add_argument("--db", help="the demo database (default: <demo folder>/demo.db)")
    p.add_argument("--captures-dir", help="the demo captures folder (default: <demo folder>/captures)")
    p.add_argument("--manifest", help="the training manifest the duplicate check reads "
                                      "(default: <demo folder>/no_training_manifest.csv, never created)")
    return p


def main(argv: Sequence[str] | None = None, *, environ: Mapping[str, str] = os.environ,
         repo_root: Path = config.REPO_ROOT, real: RealPaths | None = None,
         sessions: Sequence[DemoSession] | None = None, classifier=None,
         now_ms: int | None = None, out=None) -> int:
    """Tests pass a temp repo_root and real paths, their own sessions,
    a stub classifier, a fixed now_ms and an `out` to read."""
    out = out if out is not None else sys.stdout

    def say(text: str) -> None:
        print(text, file=out, flush=True)

    args = _parser().parse_args(argv)
    real = real or RealPaths.default()
    repo_root = _resolve(repo_root)
    layout = resolve_layout(args, environ, repo_root)
    problems = check_layout(layout, real, repo_root)
    if problems:
        for problem in problems:
            say(f"Refused: {problem}.")
        say("Nothing was written.")
        return EXIT_REFUSED

    has_files = layout.folder.is_dir() and any(layout.folder.iterdir())
    if has_files and not layout.marker.is_file():
        say(f"Refused: {layout.folder} has files but no {MARKER_NAME} marker, so it isn't a demo "
            "folder. Nothing was deleted or written.")
        return EXIT_REFUSED

    say(f"Demo folder: {layout.folder}")
    say(f"  database {layout.db.name}, captures folder {layout.captures.name}/, "
        f"training manifest {layout.manifest.name} (never created)")
    if args.reset and has_files:
        say("Close HeartWatch first: the reset deletes the demo database it may have open.")
        reset(layout, say)
    now_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
    return build(layout, PRELOADED if sessions is None else sessions, repo_root=repo_root,
                 classifier=classifier, now_ms=now_ms, say=say)


if __name__ == "__main__":
    raise SystemExit(main())
