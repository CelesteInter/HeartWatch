"""App-wide settings read from environment variables.

Plain-language overview: a couple of things about how the app runs can be
changed without editing code, by setting an environment variable before
launching it. Each one is read through a small function that takes the
environment as an argument (defaulting to the real one), so tests can pass
a plain dict instead of touching os.environ.

- HEARTWATCH_DB_PATH -- run against a different database file (read by
  data/db.py's resolve_db_path(); see scripts/demo_session.py).
- HEARTWATCH_SUMMARY_MODE -- how the session detail dialog writes its
  summary; see summary_mode() below.
- HEARTWATCH_ASK_MODE -- how the "Ask about your data" bar understands a
  question; see ask_mode() below.
- HEARTWATCH_ASK_DEV -- the bar's developer tools (who answered, a local
  question log); see ask_dev() below.
- HEARTWATCH_CAPTURES_DIR -- where imported capture files and their
  imports.csv go; see captures_dir() below.
- HEARTWATCH_MANIFEST_PATH -- the tracked capture manifest an import
  checks for duplicates (never written); see manifest_path() below.
- HEARTWATCH_KEEP_LISTENING -- the capture panel's "Keep listening" box
  starts ticked; see keep_listening() below (handoff 21, run_demo.sh).

Nothing here imports the rest of the app, so scripts can read these names
before anything else (in particular data/db.py, which fixes the database
path the moment it's imported).
"""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping
from pathlib import Path

# Set this environment variable to run the whole app against a different
# database file (e.g. a throwaway copy -- see scripts/demo_session.py).
DB_PATH_ENV_VAR = "HEARTWATCH_DB_PATH"

SUMMARY_MODE_ENV_VAR = "HEARTWATCH_SUMMARY_MODE"
# "plain": the app's own sentences from data/stats.py's format_stats_plain(),
# shown straight away, with no call to Ollama. The default -- in the
# side-by-side test the plain summary was correct every time, while about
# half of the AI summaries that passed every check still said something
# false.
SUMMARY_MODE_PLAIN = "plain"
# "llm": ask the local model (llm/worker.py) to phrase the same facts,
# falling back to the plain summary if it's unavailable or rejected.
SUMMARY_MODE_LLM = "llm"
SUMMARY_MODES = (SUMMARY_MODE_PLAIN, SUMMARY_MODE_LLM)

logger = logging.getLogger("heartwatch.llm")
# Unrecognized values already warned about, so a typo is reported once
# instead of every time a session is opened.
_warned_summary_modes: set[str] = set()


def summary_mode(environ: Mapping[str, str] = os.environ) -> str:
    """"plain" or "llm", from HEARTWATCH_SUMMARY_MODE (case-insensitive).
    Unset or empty gives "plain". Anything else also gives "plain", with
    one warning on the "heartwatch.llm" logger. Read each time a summary is
    built, not once at import, so it can be changed between runs of a
    script or test without reloading anything."""
    raw = environ.get(SUMMARY_MODE_ENV_VAR) or ""
    mode = raw.strip().lower()
    if not mode:
        return SUMMARY_MODE_PLAIN
    if mode in SUMMARY_MODES:
        return mode
    if raw not in _warned_summary_modes:
        _warned_summary_modes.add(raw)
        logger.warning(
            "%s=%r isn't one of %s; using %r",
            SUMMARY_MODE_ENV_VAR,
            raw,
            ", ".join(SUMMARY_MODES),
            SUMMARY_MODE_PLAIN,
        )
    return SUMMARY_MODE_PLAIN


ASK_MODE_ENV_VAR = "HEARTWATCH_ASK_MODE"
# "hybrid": the keyword parser (ask/rules.py) first; only a question it
# isn't sure about goes to the local model. The default.
ASK_MODE_HYBRID = "hybrid"
# "rules": the keyword parser only; anything it isn't sure about gets the
# "didn't understand" reply. Never contacts Ollama.
ASK_MODE_RULES = "rules"
# "llm": every question goes to the local model (for the evaluation's
# comparison; scripts/eval_ask.py).
ASK_MODE_LLM = "llm"
ASK_MODES = (ASK_MODE_HYBRID, ASK_MODE_RULES, ASK_MODE_LLM)

_warned_ask_modes: set[str] = set()


def ask_mode(environ: Mapping[str, str] = os.environ) -> str:
    """"hybrid", "rules" or "llm", from HEARTWATCH_ASK_MODE (case-
    insensitive). Unset or empty gives "hybrid". Anything else also gives
    "hybrid", with one warning on the "heartwatch.llm" logger. Read each
    time a question is asked, like summary_mode()."""
    raw = environ.get(ASK_MODE_ENV_VAR) or ""
    mode = raw.strip().lower()
    if not mode:
        return ASK_MODE_HYBRID
    if mode in ASK_MODES:
        return mode
    if raw not in _warned_ask_modes:
        _warned_ask_modes.add(raw)
        logger.warning(
            "%s=%r isn't one of %s; using %r",
            ASK_MODE_ENV_VAR,
            raw,
            ", ".join(ASK_MODES),
            ASK_MODE_HYBRID,
        )
    return ASK_MODE_HYBRID


ASK_DEV_ENV_VAR = "HEARTWATCH_ASK_DEV"
# Developer tools for the "Ask about your data" bar, off by default: an
# "answered by" marker at the end of the understood line, and a local log
# of questions (ask/devlog.py). Any of these turns them on; anything else
# (or unset) leaves them off.
ASK_DEV_ON = ("1", "true", "yes", "on")
_warned_ask_dev: set[str] = set()


def ask_dev(environ: Mapping[str, str] = os.environ) -> bool:
    """True if HEARTWATCH_ASK_DEV is 1 / true / yes / on (case-insensitive).
    Unset, empty, 0 / false / no / off give False; anything else also gives
    False, with one warning. Read each time, like ask_mode()."""
    raw = environ.get(ASK_DEV_ENV_VAR) or ""
    value = raw.strip().lower()
    if value in ASK_DEV_ON:
        return True
    if value and value not in ("0", "false", "no", "off") and raw not in _warned_ask_dev:
        _warned_ask_dev.add(raw)
        logger.warning("%s=%r isn't one of %s; leaving it off", ASK_DEV_ENV_VAR, raw,
                       ", ".join(ASK_DEV_ON))
    return False


# --- demo settings (handoff 21; set by heartwatchapp/run_demo.sh) -----------

KEEP_LISTENING_ENV_VAR = "HEARTWATCH_KEEP_LISTENING"
_warned_flags: set[tuple[str, str]] = set()


def _flag(environ: Mapping[str, str], name: str) -> bool:
    """True if `name` is 1 / true / yes / on (case-insensitive). Unset,
    empty, 0 / false / no / off give False; anything else also gives
    False, with one warning."""
    raw = environ.get(name) or ""
    value = raw.strip().lower()
    if value in ASK_DEV_ON:
        return True
    if value and value not in ("0", "false", "no", "off") and (name, raw) not in _warned_flags:
        _warned_flags.add((name, raw))
        logger.warning("%s=%r isn't one of %s; leaving it off", name, raw, ", ".join(ASK_DEV_ON))
    return False


def keep_listening(environ: Mapping[str, str] = os.environ) -> bool:
    """HEARTWATCH_KEEP_LISTENING: the capture panel's "Keep listening" box
    starts ticked. It only ticks the box; listening still starts when
    "Capture serial logs" is pressed."""
    return _flag(environ, KEEP_LISTENING_ENV_VAR)



# --- capture import (handoff 15) -------------------------------------------

# The repo root (heartwatchapp/ is one level down). Computed here, not
# imported, so this module still imports nothing from the app.
REPO_ROOT = Path(__file__).resolve().parents[1]

# Where imported capture files go, and their manifest (<dir>/imports.csv).
# Must be inside the repo: manifest paths are repo-relative.
CAPTURES_DIR_ENV_VAR = "HEARTWATCH_CAPTURES_DIR"
DEFAULT_CAPTURES_DIR = Path("HeartWatch") / "test" / "captures"

# The tracked capture manifest. An import only reads it (to refuse a file
# that's already in it); tests point this at a temp copy.
MANIFEST_PATH_ENV_VAR = "HEARTWATCH_MANIFEST_PATH"
DEFAULT_MANIFEST_PATH = Path(__file__).resolve().parent / "ml" / "captures.csv"


def captures_dir(environ: Mapping[str, str] = os.environ, repo_root: Path = REPO_ROOT) -> Path:
    """The captures folder: HEARTWATCH_CAPTURES_DIR if set (a relative path
    is taken from the repo root), else HeartWatch/test/captures/. A folder
    outside the repo is a ValueError -- its files couldn't be named by
    repo-relative manifest paths. Read each time it's called."""
    root = Path(repo_root).resolve()
    raw = (environ.get(CAPTURES_DIR_ENV_VAR) or "").strip()
    path = Path(raw).expanduser() if raw else DEFAULT_CAPTURES_DIR
    path = (path if path.is_absolute() else root / path).resolve()
    if path != root and root not in path.parents:
        raise ValueError(f"{CAPTURES_DIR_ENV_VAR}={raw!r} is outside the repo ({root}); "
                         "captures must live inside it")
    return path


def manifest_path(environ: Mapping[str, str] = os.environ) -> Path:
    """The tracked manifest: HEARTWATCH_MANIFEST_PATH if set, else
    heartwatchapp/ml/captures.csv."""
    raw = (environ.get(MANIFEST_PATH_ENV_VAR) or "").strip()
    return Path(raw).expanduser().resolve() if raw else DEFAULT_MANIFEST_PATH
