"""The demo's pre-flight check (handoff 21): is everything ready?

Plain-language overview: one line per item, in plain words, marked
OK, FAIL or INFO. It exits 0 only if every required item is OK.

Required:
  Watch port        the watch is plugged in (the capture panel's own port list)
  Model             the activity model (v2: Still / Walking) loads
  Demo settings     HEARTWATCH_DB_PATH / _CAPTURES_DIR / _MANIFEST_PATH are set and
                    point only inside the demo folder: never the real database,
                    the real captures folder or ml/captures.csv
  Demo database     demo.db opens, read-only, and has every preloaded session
  Dashboard window  the preloaded sessions are inside the Dashboard's "last 7 days"
  Captures folder   the demo captures folder can be written to
  Reports folder    ~/Documents/HeartWatch reports/ exists (created if missing)
  Summaries         HEARTWATCH_SUMMARY_MODE is plain
  Keep listening    HEARTWATCH_KEEP_LISTENING is on
Info only (never a failure):
  Ollama            running or not: the demo uses plain summaries either way

The settings are read from the environment, as the app reads them. To
check with exactly what run_demo.sh sets, either

    ./heartwatchapp/run_demo.sh --check
or
    heartwatchapp/.venv/bin/python -m heartwatchapp.tools.demo_check --from-run-demo

(--from-run-demo asks run_demo.sh --print-env for its settings).

It writes nothing except: the reports folder if it's missing, and a
temporary file in the demo captures folder (deleted at once, and only
when the settings point inside the demo folder) to test it can be
written. Opening demo.db read-only may leave SQLite's empty demo.db-wal /
demo.db-shm side files, which is normal.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import datetime
import os
import sqlite3
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from heartwatchapp import config  # noqa: E402
from heartwatchapp.data import dump_sessions, queries  # noqa: E402
from heartwatchapp.tools import build_demo_db as bd  # noqa: E402
from heartwatchapp.tools.demo_sessions import PRELOADED, DemoSession  # noqa: E402

DEFAULT_DEMO_DIR = bd.DEFAULT_DEMO_DIR
RUN_DEMO = config.REPO_ROOT / "heartwatchapp" / "run_demo.sh"
OK, FAIL, INFO = " OK ", "FAIL", "INFO"
OLLAMA_TIMEOUT_S = 5.0
_COLOURS = {OK: "\033[32m", FAIL: "\033[31m", INFO: "\033[36m"}


def run_demo_env(script: Path = RUN_DEMO) -> dict[str, str]:
    """The HEARTWATCH_ settings run_demo.sh sets (from its --print-env)."""
    clean = {k: v for k, v in os.environ.items() if not k.startswith("HEARTWATCH_")}
    out = subprocess.run(["bash", str(script), "--print-env"], env=clean, capture_output=True,
                         text=True, check=True, timeout=30).stdout
    return dict(line.split("=", 1) for line in out.splitlines() if "=" in line)


def reports_dir(home: Path) -> Path:
    """Where Save report offers to save (ui/log_report_view.py's default_reports_dir())."""
    return Path(home) / "Documents" / "HeartWatch reports"


# ------------------------------------------------------- the default checks

def _list_ports() -> list[str]:
    from heartwatchapp.ui.serial_capture_widget import list_serial_ports
    return list_serial_ports()


def _load_model():
    from heartwatchapp.ml.inference import ActivityClassifier
    return ActivityClassifier.load()


def _ollama() -> tuple[bool, str]:
    from heartwatchapp.llm.client import health_check

    async def check():
        return await asyncio.wait_for(health_check(), OLLAMA_TIMEOUT_S)

    try:
        status = asyncio.run(check())
    except Exception as exc:  # noqa: BLE001 - info only, never a failure
        return False, f"couldn't check ({exc or type(exc).__name__})"
    return bool(status.ready), status.message


# ------------------------------------------------------------------ checks

class Checker:
    def __init__(self, say: Callable[[str], None], colour: bool):
        self.say, self.colour, self.failed = say, colour, False

    def line(self, status: str, name: str, detail: str) -> None:
        mark = f"[{status}]"
        if self.colour:
            mark = f"{_COLOURS[status]}{mark}\033[0m"
        self.say(f"  {mark}  {name:<17} {detail}")
        self.failed |= status == FAIL


def _connect_ro(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)


def check_all(c: Checker, *, environ: Mapping[str, str], demo_dir: Path, repo_root: Path,
              real: bd.RealPaths, sessions: Sequence[DemoSession], ports_fn, model_fn, ollama_fn,
              now_ms: int, home: Path) -> None:
    # Watch port: the capture panel's own discovery.
    why = ""
    try:
        ports = list(ports_fn())
    except Exception as exc:  # noqa: BLE001
        ports, why = [], f" ({exc})"
    if ports:
        also = f" (also: {', '.join(ports[1:])})" if len(ports) > 1 else ""
        c.line(OK, "Watch port", f"found {ports[0]}{also}")
    else:
        c.line(FAIL, "Watch port", "no watch found: plug it in over USB (a data cable) and "
                                   "check it's switched on" + why)

    # Model.
    try:
        model = model_fn()
        classes = list(getattr(model, "classes", []))
        version = getattr(model, "model_version", None) or "unknown version"
        if set(classes) == {"Still", "Walking"}:
            c.line(OK, "Model", f"{version} loads (Still / Walking)")
        else:
            c.line(FAIL, "Model", f"{version} loads, but it predicts {classes}, not Still / Walking")
    except Exception as exc:  # noqa: BLE001
        c.line(FAIL, "Model", f"the activity model doesn't load ({exc})")

    # Demo settings: set, and only inside the demo folder.
    missing = [name for name in (config.DB_PATH_ENV_VAR, config.CAPTURES_DIR_ENV_VAR,
                                 config.MANIFEST_PATH_ENV_VAR) if not (environ.get(name) or "").strip()]
    args = argparse.Namespace(demo_dir=str(demo_dir), db=None, captures_dir=None, manifest=None)
    layout = bd.resolve_layout(args, environ, repo_root)
    problems = [f"{name} isn't set, so the app would use the real data" for name in missing]
    problems += bd.check_layout(layout, real, repo_root)
    if problems:
        c.line(FAIL, "Demo settings", "; ".join(problems) + ". Start the app with run_demo.sh.")
    else:
        c.line(OK, "Demo settings", f"database, captures and manifest all in {layout.folder}")

    # Demo database and its preloaded sessions; the Dashboard window.
    rows = None
    if not layout.db.is_file():
        c.line(FAIL, "Demo database", f"no {layout.db}: run heartwatchapp/.venv/bin/python -m "
                                      "heartwatchapp.tools.build_demo_db")
    else:
        try:
            with contextlib.closing(_connect_ro(layout.db)) as conn:
                rows = conn.execute("SELECT id, started_at, ended_at, notes FROM sessions").fetchall()
        except sqlite3.Error as exc:
            c.line(FAIL, "Demo database", f"{layout.db} doesn't open ({exc})")
    preloaded = []
    if rows is not None:
        names = dump_sessions.import_notes(layout.captures)
        by_name = {}
        for sid, start, end, notes in rows:
            name = dump_sessions.session_name(notes, names)
            if name:
                by_name.setdefault(name, (sid, start, end))
        absent = [s.name for s in sessions if s.name not in by_name]
        preloaded = [by_name[s.name] for s in sessions if s.name in by_name]
        others = len(rows) - len(preloaded)
        if absent:
            c.line(FAIL, "Demo database", f"missing: {', '.join(absent)} -- rebuild with "
                                          "build_demo_db --reset")
        else:
            c.line(OK, "Demo database", f"{len(rows)} sessions; {len(preloaded)} of {len(sessions)} "
                                        "preloaded sessions there"
                                        + (f", plus {others} other(s)" if others else ""))
    if preloaded:
        week_start, _ = queries.resolve_range("last_7_days", now_ms)
        outside = [sid for sid, start, end in preloaded
                   if start < week_start or end is None or end > now_ms]
        if outside:
            c.line(FAIL, "Dashboard window", "the preloaded sessions aren't all inside the last 7 "
                                             "days: rebuild with --reset")
        else:
            first = min(start for _, start, _ in preloaded)
            last_day = datetime.datetime.fromtimestamp(first / 1000).date() + datetime.timedelta(days=6)
            c.line(OK, "Dashboard window", "preloaded sessions in the last 7 days, until the end "
                                           f"of {last_day:%a %b %d}")
    elif rows is not None:
        c.line(FAIL, "Dashboard window", "no preloaded sessions: rebuild with --reset")

    # Captures folder can be written to: a temp file, deleted at once -- only
    # when the settings point inside the demo folder (never a real folder).
    if problems:
        c.line(FAIL, "Captures folder", "not tested: fix the demo settings first")
    elif not layout.captures.is_dir():
        c.line(FAIL, "Captures folder", f"{layout.captures} is missing: rebuild with --reset")
    else:
        try:
            with tempfile.NamedTemporaryFile(dir=layout.captures, prefix=".demo-check-"):
                pass
            c.line(OK, "Captures folder", f"{layout.captures} can be written to")
        except OSError as exc:
            c.line(FAIL, "Captures folder", f"{layout.captures} can't be written to ({exc})")

    # Reports folder.
    folder = reports_dir(home)
    if folder.is_dir():
        c.line(OK, "Reports folder", str(folder))
    else:
        try:
            folder.mkdir(parents=True, exist_ok=True)
            c.line(OK, "Reports folder", f"{folder} (created just now)")
        except OSError as exc:
            c.line(FAIL, "Reports folder", f"{folder} is missing and can't be created ({exc})")

    # Settings for the screen.
    mode = config.summary_mode(environ)
    plain = mode == config.SUMMARY_MODE_PLAIN
    c.line(OK if plain else FAIL, "Summaries",
           f"{config.SUMMARY_MODE_ENV_VAR} is {mode}" + ("" if plain else " (must be plain)"))
    var = config.KEEP_LISTENING_ENV_VAR
    if config.keep_listening(environ):
        c.line(OK, "Keep listening", f"{var}=1")
    else:
        c.line(FAIL, "Keep listening", f"{var} isn't set to 1. Start the app with run_demo.sh.")

    # Ollama: info only.
    running, message = ollama_fn()
    c.line(INFO, "Ollama", ("running. " if running else "not running (fine: the demo uses plain "
                                                        "summaries). ") + (message or ""))


# --------------------------------------------------------------------- main

def main(argv: Sequence[str] | None = None, *, environ: Mapping[str, str] = os.environ,
         repo_root: Path = config.REPO_ROOT, real: bd.RealPaths | None = None,
         sessions: Sequence[DemoSession] | None = None, ports_fn=None, model_fn=None,
         ollama_fn=None, now_ms: int | None = None, home: Path | None = None, out=None) -> int:
    """Tests pass a temp layout and stand-ins for the port list, the model
    and Ollama."""
    p = argparse.ArgumentParser(prog="python -m heartwatchapp.tools.demo_check",
                                description="The demo's pre-flight check.")
    p.add_argument("--from-run-demo", action="store_true",
                   help="use the settings run_demo.sh sets (instead of this shell's)")
    p.add_argument("--demo-dir", default=str(DEFAULT_DEMO_DIR), help="the demo folder")
    args = p.parse_args(argv)
    out = out if out is not None else sys.stdout
    if args.from_run_demo:
        environ = {**environ, **run_demo_env()}

    def say(text: str) -> None:
        print(text, file=out, flush=True)

    c = Checker(say, colour=hasattr(out, "isatty") and out.isatty())
    say("HeartWatch demo pre-flight check")
    check_all(c, environ=environ, demo_dir=Path(args.demo_dir), repo_root=Path(repo_root).resolve(),
              real=real or bd.RealPaths.default(), sessions=PRELOADED if sessions is None else sessions,
              ports_fn=ports_fn or _list_ports, model_fn=model_fn or _load_model,
              ollama_fn=ollama_fn or _ollama,
              now_ms=int(time.time() * 1000) if now_ms is None else int(now_ms),
              home=Path.home() if home is None else Path(home))
    if c.failed:
        say("NOT ready: fix the FAIL lines above, then run this again.")
        return 1
    say("Ready for the demo.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
