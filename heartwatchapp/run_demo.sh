#!/usr/bin/env bash
# Launch HeartWatch on the DEMO data (handoff 21): its own database,
# captures folder and imports.csv in HeartWatch/demo/, never the real ones.
#
# Usage (from any folder):
#   ./heartwatchapp/run_demo.sh                      start the app in demo mode
#   ./heartwatchapp/run_demo.sh --check              run the pre-flight check (tools/demo_check.py)
#                                                    with exactly these settings
#   ./heartwatchapp/run_demo.sh --print-env          print the settings and stop
#   ./heartwatchapp/run_demo.sh --trial              test on a THROWAWAY copy: HeartWatch/demo/ is
#                                                    copied afresh to HeartWatch/demo_trial/ and the
#                                                    app runs on the copy; the real demo isn't touched
#   ./heartwatchapp/run_demo.sh --trial --check      a fresh trial copy, then the check on it
#   ./heartwatchapp/run_demo.sh --trial --print-env  what --trial would set (copies nothing)
#
# Build the demo data first:
#   heartwatchapp/.venv/bin/python -m heartwatchapp.tools.build_demo_db   (--reset to start again)
#
# The demo folder is HeartWatch/demo, or HEARTWATCH_DEMO_DIR if that is set
# (a relative path is taken from the repo root; it must be inside the repo,
# since imports.csv names its files by repo-relative paths).
#
# What it sets (absolute paths, worked out from this script's own location):
#   HEARTWATCH_DB_PATH         <demo folder>/demo.db
#   HEARTWATCH_CAPTURES_DIR    <demo folder>/captures (imported files, imports.csv, dumps/)
#   HEARTWATCH_MANIFEST_PATH   <demo folder>/no_training_manifest.csv -- never created, so
#                              the duplicate check doesn't refuse the training recordings
#   HEARTWATCH_SUMMARY_MODE    plain (no Ollama needed)
#   HEARTWATCH_KEEP_LISTENING  1: "Keep listening" starts ticked; press "Capture serial logs" once
# The window title stays "HeartWatch"; the terminal says DEMO MODE (or TRIAL MODE).
# The app opens on the Dashboard, and runs under `caffeinate -di` (when
# available) so the laptop doesn't sleep during the demo.
#
# --trial: the copy's imports.csv and sessions still name the preloaded
# files by their paths in HeartWatch/demo/captures, so the Log report (and
# the import's manifest check) READ those files from the real demo folder.
# Nothing is ever written there.
set -euo pipefail

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$APP_DIR/.." && pwd)"
VENV_PY="$APP_DIR/.venv/bin/python"
TRIAL_DIR="$REPO_ROOT/HeartWatch/demo_trial"
MARKER=".heartwatch-demo"

MODE=run
TRIAL=0
for arg in "$@"; do
    case "$arg" in
        --trial) TRIAL=1 ;;
        --check) MODE=check ;;
        --print-env) MODE=print ;;
        *) echo "Unknown option: $arg (use --trial, --check or --print-env)" >&2; exit 2 ;;
    esac
done

# The demo folder: HEARTWATCH_DEMO_DIR (relative = from the repo root), else HeartWatch/demo.
DEMO_DIR="${HEARTWATCH_DEMO_DIR:-$REPO_ROOT/HeartWatch/demo}"
[[ "$DEMO_DIR" == /* ]] || DEMO_DIR="$REPO_ROOT/$DEMO_DIR"
DEMO_DIR="${DEMO_DIR%/}"

# A path without symlinks, for the inside-the-repo checks: its nearest
# existing folder resolved, the rest (not made yet) added back unchanged.
physical() {
    local p="$1" rest=""
    while [[ ! -d "$p" ]]; do
        rest="/$(basename "$p")$rest"
        p="$(dirname "$p")"
    done
    echo "$(cd "$p" && pwd -P)$rest"
}
case "/$DEMO_DIR/" in
    */../*|*/./*) echo "The demo folder $DEMO_DIR can't contain . or .. parts." >&2; exit 2 ;;
esac
REPO_REAL="$(cd "$REPO_ROOT" && pwd -P)"
DEMO_REAL="$(physical "$DEMO_DIR")"
if [[ "$DEMO_REAL" != "$REPO_REAL"/* ]]; then
    echo "The demo folder $DEMO_DIR is outside the repo ($REPO_ROOT); it must be inside it." >&2
    exit 2
fi

if [[ "$TRIAL" == 1 ]]; then
    TRIAL_REAL="$(physical "$TRIAL_DIR")"
    if [[ "$DEMO_REAL" == "$TRIAL_REAL" ]]; then
        echo "HEARTWATCH_DEMO_DIR is the trial folder itself; --trial copies the demo folder there." >&2
        exit 2
    fi
    SOURCE_DIR="$DEMO_DIR"
    DEMO_DIR="$TRIAL_DIR"
fi

export HEARTWATCH_DB_PATH="$DEMO_DIR/demo.db"
export HEARTWATCH_CAPTURES_DIR="$DEMO_DIR/captures"
export HEARTWATCH_MANIFEST_PATH="$DEMO_DIR/no_training_manifest.csv"
export HEARTWATCH_SUMMARY_MODE=plain
export HEARTWATCH_KEEP_LISTENING=1

if [[ "$MODE" == print ]]; then
    env | grep '^HEARTWATCH_' | grep -v '^HEARTWATCH_DEMO_DIR=' | sort
    exit 0
fi

if [[ ! -x "$VENV_PY" ]]; then
    echo "No venv at $APP_DIR/.venv: run ./heartwatchapp/run.sh once to create it."
    exit 1
fi

if [[ "$TRIAL" == 1 ]]; then
    if [[ ! -f "$SOURCE_DIR/$MARKER" ]]; then
        echo "No demo folder to copy: $SOURCE_DIR/$MARKER is missing."
        echo "Build it first: heartwatchapp/.venv/bin/python -m heartwatchapp.tools.build_demo_db --reset"
        exit 1
    fi
    # Only ever the exact trial path: a real folder (not a link) inside the repo.
    if [[ -L "$TRIAL_DIR" ]]; then
        echo "$TRIAL_DIR is a link, not a folder: remove it by hand first." >&2
        exit 2
    fi
    if [[ "$TRIAL_REAL" != "$REPO_REAL/HeartWatch/demo_trial" ]]; then
        echo "Refusing: the trial folder $TRIAL_REAL isn't $REPO_REAL/HeartWatch/demo_trial." >&2
        exit 2
    fi
    if [[ -d "$TRIAL_DIR" ]]; then
        rm -rf -- "$TRIAL_DIR"
    fi
    cp -Rp "$SOURCE_DIR" "$TRIAL_DIR"
    echo "TRIAL MODE: a throwaway copy of $SOURCE_DIR in $TRIAL_DIR (made afresh each --trial);" \
         "the real demo isn't touched. Preloaded sessions' Log report still reads their files" \
         "from the real demo's captures folder (read only)."
fi
cd "$REPO_ROOT"

if [[ "$MODE" == check ]]; then
    exec "$VENV_PY" -m heartwatchapp.tools.demo_check --demo-dir "$DEMO_DIR"
fi

if [[ ! -f "$HEARTWATCH_DB_PATH" ]]; then
    echo "No demo database at $HEARTWATCH_DB_PATH."
    echo "Run: python -m heartwatchapp.tools.build_demo_db"
    echo "  (from $REPO_ROOT: heartwatchapp/.venv/bin/python -m heartwatchapp.tools.build_demo_db)"
    exit 1
fi

if [[ "$TRIAL" == 0 ]]; then
    echo "DEMO MODE: data goes to $DEMO_DIR"
fi
if command -v caffeinate >/dev/null 2>&1; then
    exec caffeinate -di "$VENV_PY" -m heartwatchapp.main
fi
exec "$VENV_PY" -m heartwatchapp.main
