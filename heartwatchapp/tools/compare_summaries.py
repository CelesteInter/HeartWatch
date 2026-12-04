"""Plain vs AI session summaries, side by side, for real sessions.

Plain-language overview: the app can show a session's summary two ways --
the plain sentences it writes itself, or the same facts phrased by the
local model (HEARTWATCH_SUMMARY_MODE=plain or llm; see config.py). To help
choose, this script takes some sessions from a database and writes, for
each one: the facts the model is given (exactly the app's prompt), the
plain summary, the AI summary, what the app's checker (llm/validate.py)
said about the AI summary, and which of the two the app would show in llm
mode. It runs the same whatever HEARTWATCH_SUMMARY_MODE is set to.

It never writes to the database: it copies the database's files to a
temporary folder first and reads only the copy (opening a SQLite file,
even just to read, can create or change its -wal / -shm side files). It
refuses the app's real database -- the same guard as the demo scripts
(scripts/demo_db.py's ensure_not_real_db()), which also refuses whatever
HEARTWATCH_DB_PATH points the app at.

Run from the repo root, with the venv active (and Ollama running, for the
AI side -- without it the report still has the plain side):

    python -m heartwatchapp.tools.compare_summaries --db /path/to/copy.db --latest 2
    python -m heartwatchapp.tools.compare_summaries --db copy.db --sessions 4 7 --out cmp.md

The request is exactly the app's: llm/prompts.py's
build_session_summary_messages() with llm/client.py's SUMMARY_OPTIONS,
one reply per session, no retries.
"""

from __future__ import annotations

import argparse
import asyncio
import datetime
import shutil
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from heartwatchapp import config  # noqa: E402
from heartwatchapp.data import queries, stats  # noqa: E402
from heartwatchapp.llm import client as llm_client  # noqa: E402
from heartwatchapp.llm import prompts, validate  # noqa: E402
from heartwatchapp.scripts.demo_db import (  # noqa: E402
    RealDatabaseError,
    db_files,
    ensure_not_real_db,
)
from heartwatchapp.scripts.eval_summaries import CHECK_LABELS, _cell  # noqa: E402

# Where the report goes when --out isn't given.
DEFAULT_OUT_DIR = Path("/tmp")

# A model call: the chat messages in, the reply text out. Raises
# AiUnavailableError if there's no model to ask.
LlmCall = Callable[[list[dict]], str]


class AiUnavailableError(RuntimeError):
    """Ollama isn't reachable, the model isn't pulled, or it errored."""


class CompareError(RuntimeError):
    """The report can't be written as asked (bad --db or session id)."""


def default_out_path(now: datetime.datetime | None = None) -> Path:
    now = now or datetime.datetime.now()
    return DEFAULT_OUT_DIR / f"heartwatch_compare_summaries_{now:%Y%m%d-%H%M%S}.md"


# -- the model ------------------------------------------------------------------


class OllamaLlm:
    """The app's model, called the app's way. Everything runs on one event
    loop (llm/client.py's AsyncClient is tied to the loop it first ran on);
    call close() when done. Checks Ollama once, on the first call."""

    def __init__(self) -> None:
        self._loop = asyncio.new_event_loop()
        self._unavailable: str | None = None
        self._checked = False

    def __call__(self, messages: list[dict]) -> str:
        if not self._checked:
            self._checked = True
            try:
                health = self._loop.run_until_complete(llm_client.health_check())
            except Exception as exc:  # noqa: BLE001 -- any failure means "no AI"
                health = llm_client.unreachable_status(exc)
            if not health.ready:
                self._unavailable = health.message
        if self._unavailable:
            raise AiUnavailableError(self._unavailable)
        try:
            return self._loop.run_until_complete(
                llm_client.chat(messages, options=llm_client.SUMMARY_OPTIONS))
        except Exception as exc:  # noqa: BLE001
            raise AiUnavailableError(f"{type(exc).__name__}: {exc}") from exc

    def close(self) -> None:
        self._loop.close()


# -- reading the sessions ---------------------------------------------------------


def copy_db(db_path: Path, folder: Path) -> Path:
    """Copies the database file and any -wal / -shm / -journal next to it
    into `folder` (plain file copies; the originals are never opened).
    Returns the copy's path."""
    target = folder / "copy.db"
    for src, dst in zip(db_files(db_path), db_files(target)):
        if src.exists():
            shutil.copy2(src, dst)
    return target


def choose_sessions(path: Path, session_ids: list[int] | None, latest: int | None) -> list[dict]:
    """The sessions to compare, as queries.list_sessions() rows: the given
    ids in the order given, or the `latest` newest finished sessions,
    newest first. CompareError names any id that doesn't exist."""
    rows = {r["id"]: r for r in queries.list_sessions(limit=1_000_000, range_name="all", path=path)}
    if latest is not None:
        return [rows[r["id"]] for r in queries.list_recent_sessions(latest, path=path)]
    missing = [sid for sid in session_ids if sid not in rows]
    if missing:
        raise CompareError(f"no session with id {', '.join(map(str, missing))} in the database")
    return [rows[sid] for sid in session_ids]


def _title(row: dict) -> str:
    if row.get("label"):
        return row["label"]
    if row.get("mostly"):
        return f"Imported · mostly {row['mostly']}"
    return "Unlabeled"


def compare_one(row: dict, path: Path, llm: LlmCall) -> dict:
    """Everything the report says about one session."""
    session_stats = stats.compute_session_stats(row["id"], path)
    plain = stats.format_stats_plain(session_stats)
    out = {
        "row": row,
        "facts": prompts.render_session_summary_prompt(session_stats),
        "plain": plain,
        # App-written lines shown under whichever summary is on screen.
        "notes": [n for n in (stats.confidence_caveat(session_stats),
                              stats.hr_cap_note(session_stats)) if n],
        "ai": None,
        "checker": None,
        "app_shows": "the plain summary",
    }
    if not stats.is_summarizable(session_stats):
        out["ai"] = "(not run: not enough data for a generated summary)"
        out["checker"] = "not run"
        out["app_shows"] = "the plain summary (not enough data for the AI)"
        return out
    try:
        raw = llm(prompts.build_session_summary_messages(session_stats))
    except AiUnavailableError as exc:
        out["ai"] = f"AI summary unavailable: {exc}"
        out["checker"] = "not run"
        out["app_shows"] = "the plain summary (AI unavailable)"
        return out
    result = validate.screen_summary(raw, session_stats)
    out["ai"] = raw.strip()
    if result.passed:
        out["checker"] = "passed"
        out["app_shows"] = "the AI summary"
    else:
        why = CHECK_LABELS.get(result.check, result.check)
        matched = f", matched {result.matched!r}" if result.matched else ""
        out["checker"] = f"rejected by {why}{matched}"
        out["app_shows"] = "the plain summary (the AI summary was rejected)"
    return out


# -- the report -------------------------------------------------------------------


def format_report(db_path: Path, compared: list[dict]) -> str:
    lines = [
        "# Plain vs AI session summaries",
        "",
        f"- Database: `{db_path}` (read from a temporary copy; nothing written)",
        f"- Model: `{llm_client.MODEL_NAME}`, options `{llm_client.SUMMARY_OPTIONS}`",
        f"- HEARTWATCH_SUMMARY_MODE now: `{config.summary_mode()}` "
        "(what the app shows by default; this report is the same in either mode)",
        f"- Sessions: {len(compared)}",
        "",
    ]
    for item in compared:
        row = item["row"]
        started = datetime.datetime.fromtimestamp(row["started_at"] / 1000)
        lines += [
            f"## Session #{row['id']} · {_title(row)} · {started:%b %d, %H:%M}",
            "",
            "**Facts passed to the AI** (the app's exact prompt):",
            "",
            "```text",
            item["facts"],
            "```",
            "",
            "| Plain summary | AI summary |",
            "|---|---|",
            f"| {_cell(item['plain'])} | {_cell(item['ai'])} |",
            "",
            f"**Checker:** {item['checker']}",
            "",
            f"**In llm mode the app would show:** {item['app_shows']}",
            "",
        ]
        for note in item["notes"]:
            lines += [f"Shown under either summary: {note}", ""]
    return "\n".join(lines)


def build_report(db_path: Path, *, session_ids: list[int] | None = None,
                 latest: int | None = None, llm: LlmCall) -> str:
    """The whole report for `db_path`, read from a temporary copy."""
    with tempfile.TemporaryDirectory(prefix="heartwatch_compare_") as tmp:
        copy = copy_db(db_path, Path(tmp))
        rows = choose_sessions(copy, session_ids, latest)
        return format_report(db_path, [compare_one(row, copy, llm) for row in rows])


# -- command line ------------------------------------------------------------------


def main(argv: list[str] | None = None, *, llm: LlmCall | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--db", required=True,
                        help="database to read (never the app's real one)")
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument("--sessions", type=int, nargs="+", metavar="ID",
                       help="session ids to compare")
    which.add_argument("--latest", type=int, metavar="N",
                       help="compare the N newest finished sessions")
    parser.add_argument("--out", help=f"markdown file to write (default: under {DEFAULT_OUT_DIR})")
    args = parser.parse_args(argv)

    try:
        db_path = ensure_not_real_db(args.db)
    except RealDatabaseError as exc:
        print(f"compare_summaries: {exc}", file=sys.stderr)
        return 2
    if not db_path.is_file():
        print(f"compare_summaries: there's no database file at {db_path}", file=sys.stderr)
        return 2
    if args.latest is not None and args.latest < 1:
        print("compare_summaries: --latest must be at least 1", file=sys.stderr)
        return 2

    own_llm = None
    if llm is None:
        llm = own_llm = OllamaLlm()
    try:
        report = build_report(db_path, session_ids=args.sessions, latest=args.latest, llm=llm)
    except CompareError as exc:
        print(f"compare_summaries: {exc}", file=sys.stderr)
        return 2
    finally:
        if own_llm is not None:
            own_llm.close()

    out = Path(args.out) if args.out else default_out_path()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report)
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
