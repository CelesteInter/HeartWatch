# HeartWatch host app

HeartWatch's host app (Python, PySide6, SQLite) stores watch recordings as
sessions and shows heart rate and activity on a Dashboard, a Sessions view,
plain-language session summaries and an "Ask about your data" bar (with
optional phrasing by a local model, Ollama `gemma3:1b`). Activity comes
from a small 1D CNN (`har-cnn-v2-magnitude`) that looks only at how hard
the wrist moves and turns, in 5-second windows, and answers Still or
Walking. Scored only on recordings and a person it was never trained on, it
gets 158/160 and 160/160 windows right, about as well as a simple motion
threshold (159/160 on both). The model is in the repo and runs on this
computer through LiteRT, so no TensorFlow is needed to use it. The Import &
review screen takes a saved watch log, shows the model's timeline, and
saves the recording as a session. Not done yet: reading from the watch
over USB, telling Sitting from Standing, and Running (the Live Monitor
still shows simulated data).

**Status:** milestones 1–5 done; milestone 6 (live watch data) not started ([details](#build-status)).

## Quick start

Always run from the **repo root** (the `HeartWatch` folder that holds
`heartwatchapp/`, the firmware folder `HeartWatch/` and `KiCad/`), not from
inside `heartwatchapp/`. The launcher creates the venv on first run, then
reuses it:

```bash
./heartwatchapp/run.sh
```

Manual equivalent (the venv lives at `heartwatchapp/.venv/`, gitignored):

```bash
cd "$(git rev-parse --show-toplevel 2>/dev/null || pwd)"   # repo root
python3 -m venv heartwatchapp/.venv
source heartwatchapp/.venv/bin/activate
pip install -r heartwatchapp/requirements.txt
python -m heartwatchapp.main      # later: just activate the venv and run this
```

**To try things without touching your real data**, launch against a scratch
database (the app creates it): `HEARTWATCH_DB_PATH=/tmp/scratch.db
heartwatchapp/.venv/bin/python -m heartwatchapp.main`, or run
`heartwatchapp/.venv/bin/python -m heartwatchapp.scripts.demo_session` for a fresh database with one data-rich session ([details](docs/summaries.md#the-demo-session-script)).

## Using the app

### Live Monitor and recording

The Live Monitor shows heart rate, motion and a predicted activity in
**preview** (*Preview · not saved*). Nothing is saved until **Start**;
**Stop** ends the session, which then appears in Sessions and on the
Dashboard. The activity label is optional. Quitting while recording saves the session; after a
crash, the next launch closes it with a note. Readings are simulated (`DummySource`) for now.
More: [docs/recording.md](docs/recording.md).

### Import & review

The **Import & review** screen (sidebar, the upload-arrow icon above
Settings) runs the activity model on a saved watch log and keeps the result
as a session, so the Dashboard, Sessions, summaries and the Ask bar work on
real recordings. Choose the file, set **both sensor ranges** (no default;
±2 g and ±250 °/s for every log so far) and the wearer, check the review,
set the **Session start** (or **Set to now**), then **Import**. The file
goes to `HeartWatch/test/captures/` with a row in its `imports.csv`, and
can't be imported twice. Imports are always `use=exclude`, so they never
change the next trained model. **Commit an imported file and its
`imports.csv` row together.** [Details](docs/activity_model.md#import--review-in-detail).

**From the watch over USB:** the card at the top captures the watch's log
dump (pick the port, **Capture serial logs**, then press the watch's dump
buttons). The raw dump is saved straight away to
`HeartWatch/test/captures/dumps/` -- even if you press Stop, because a dump
clears the watch -- and opens in the form as a table, one row per log:
tick the logs to import, check each **approximate start** (the watch keeps
no time) and label, set the ranges and wearer, then **Import**. Every ticked
log is checked first; if any would be refused, nothing is written. Logs
under 15 s can't be imported. Timing assumes `DUMP_RATE_HZ` = 100.2 readings
per second, measured on the watch with a stopwatch.
[Details](docs/activity_model.md#log-dumps-in-the-app).

### Dashboard, Sessions and summaries

The Dashboard covers the last 7 days (today plus the 6 before it): heart
rate, an activity breakdown and recent sessions. Double-click a session for
its chart and a summary the app writes itself, instantly; with
`HEARTWATCH_SUMMARY_MODE=llm` a local model phrases the same facts, and its
reply is checked before it's shown. More: [docs/summaries.md](docs/summaries.md).

### Ask about your data

The bar at the bottom answers simple questions about your sessions ("How
long did I walk yesterday?", "tell me about my last session", "what did I
do today?"). **The AI only fills in a form (which number, which activity,
which period); Python looks up the answer and writes every word.** Health
questions get a fixed reply and no number. It works without Ollama for what
its keyword parser understands. More: [docs/ask_bar.md](docs/ask_bar.md).

## Tests

```bash
# from the repo root; stdlib unittest (pytest isn't installed)
heartwatchapp/.venv/bin/python -m unittest discover -s heartwatchapp/tests -t .
heartwatchapp/.venv/bin/python -m unittest heartwatchapp.tests.test_queries   # one file
```

## Activity model

The model, `har-cnn-v2-magnitude`, guesses **Still** (sitting or standing)
or **Walking** for each 5-second window from how hard the wrist moves and
turns. Trained on a few captures from two people, it does about as well as
a simple motion threshold; it can't tell Sitting from Standing and has no
Running class. It's committed (`heartwatchapp/ml/models/`), so the tools
below need only the app venv. More: [docs/activity_model.md](docs/activity_model.md).

> **Before you pull the commit that added the model:** if you have your own
> `heartwatchapp/ml/models/` from running training, move it aside first
> (`mv heartwatchapp/ml/models ~/heartwatch-models-backup`). The pull
> succeeds without any warning, but it silently replaces your local
> `har_cnn.tflite`, `model_meta.json` and `parity.npz` with the committed ones.

```bash
# Run the model on a log (give the sensor ranges it was recorded at); writes nothing
heartwatchapp/.venv/bin/python -B -m heartwatchapp.ml.tools.predict_capture path/to/log.txt --accel-range-g 2 --gyro-range-dps 250
heartwatchapp/.venv/bin/python -B -m heartwatchapp.ml.tools.predict_capture --manifest   # every capture in ml/captures.csv
# Check LiteRT against Keras on the saved test windows, and the time per window
heartwatchapp/.venv/bin/python -m heartwatchapp.ml.check_model
```

`predict_capture` prints each window's guess and confidence, the segments
(`Still 0:05–1:20`), counts, mean top probability, end-of-log count and
clipping; `--manifest` (default `ml/captures.csv`; a positional `.csv` path
also works) adds ✓/✗ per capture. It reads only the old ESP-IDF log format.

**Training environment** (separate, so TensorFlow stays out of the app), then reproduce the model (about a
minute). Both venvs use Python 3.11; `/usr/local/bin/python3` is one machine's path, so use any Python 3.11:

```bash
/usr/local/bin/python3 -m venv heartwatchapp/ml/training/.venv
heartwatchapp/ml/training/.venv/bin/python -m pip install -r heartwatchapp/ml/training/requirements-train.txt
heartwatchapp/ml/training/.venv/bin/python -B -m heartwatchapp.ml.training.train_v2_magnitude --folds-only   # what it would test; trains nothing
heartwatchapp/ml/training/.venv/bin/python -B -m heartwatchapp.ml.training.train_v2_magnitude
```

It prints PASS or FAIL. A PASS copies the previous model to `ml/models/archive/` and rewrites the three tracked
files in `ml/models/` (`har_cnn.tflite`, `model_meta.json`, `parity.npz`), so they'll show in `git status`; a FAIL
changes nothing. Either way a report goes to `ml/runs/<time>-v2/report.md` (`archive/` and `runs/` are git-ignored).

## Demo prep

### Demo kit (run_demo.sh)

The demo runs on its own folder, `HeartWatch/demo/` (git-ignored): its database,
captures folder and imports.csv. Build it, check it and start it from the repo root:

```bash
heartwatchapp/.venv/bin/python -m heartwatchapp.tools.build_demo_db --reset   # clean rebuild
./heartwatchapp/run_demo.sh --check                                           # pre-flight check
./heartwatchapp/run_demo.sh                                                   # the app on the demo data
```

- **Test with `./heartwatchapp/run_demo.sh --trial`**: the app runs on a throwaway copy in
  `HeartWatch/demo_trial/`, made afresh each time; the real demo isn't written (a
  preloaded session's Log report still reads its file from `HeartWatch/demo/captures/`).
  `--trial --check` checks a fresh copy.
- Back up / restore, app closed:
  `tar -czf ~/heartwatch-demo-backup.tgz HeartWatch/demo` /
  `rm -rf HeartWatch/demo && tar -xzf ~/heartwatch-demo-backup.tgz`.
- Don't use Settings → Developer → Delete session on imported sessions: the log stays
  marked as imported and can't be imported again. Undo a test import with the backup or
  `build_demo_db --reset`.

Details: [docs/demo_notes.md](docs/demo_notes.md#demo-kit-handoff-21).

### By hand (older notes)

The demo gets its own copy of the repo and its own database. Never point
`HEARTWATCH_DB_PATH` at `heartwatchapp/data/heartwatch.db`.

1. Copy the repo (no `.git`, venvs, databases or imported captures) to a durable folder:
   ```bash
   mkdir -p ~/HeartWatchDemo
   rsync -a --exclude .git --exclude .venv --exclude __pycache__ --exclude .pio \
     --exclude 'heartwatch.db*' --exclude 'ml/runs' --exclude 'HeartWatch/test/captures' \
     ./ ~/HeartWatchDemo/repo/
   head -1 heartwatchapp/ml/captures.csv > ~/HeartWatchDemo/standin_captures.csv
   ```
2. Launch from the copy's folder (that's what makes Python use the copy's
   code) with the repo's venv, the demo database and the header-only stand-in
   manifest (so files already in `ml/captures.csv` can be imported for the
   demo). Don't use `run.sh` there (it would create a venv in the copy).
   ```bash
   cd ~/HeartWatchDemo/repo && \
   HEARTWATCH_DB_PATH=~/HeartWatchDemo/demo.db \
   HEARTWATCH_MANIFEST_PATH=~/HeartWatchDemo/standin_captures.csv \
   /path/to/HeartWatch/heartwatchapp/.venv/bin/python -B -m heartwatchapp.main
   ```
3. Import the demo recordings (the stand → walk → stand capture, plus
   Bobby's files) with **Set to now**, one after another -- each one is
   placed before the previous so none overlap. The Dashboard's last 7 days
   are today plus the 6 days before it, so import no earlier than 6 days
   before the demo; the day before is safest. **Leave `Running.txt` out of
   the demo database**: its heart rate is noise.
4. To start over: quit the app, delete `~/HeartWatchDemo/demo.db*` and
   `~/HeartWatchDemo/repo/HeartWatch/test/captures/`, and import again.
5. Summaries are plain by default; `HEARTWATCH_SUMMARY_MODE=llm` uses the local model if Ollama is running.

## Environment variables

All optional; set them before launching.

| Variable | What it does | Default |
|---|---|---|
| `HEARTWATCH_DB_PATH` | The database file the app (and the scripts' real-DB guard) uses. Read once, at launch. | `heartwatchapp/data/heartwatch.db` (the real one) |
| `HEARTWATCH_SUMMARY_MODE` | `plain` or `llm`: who writes the session summary. Read each time a session is opened. | `plain` (also if empty or unrecognized) |
| `HEARTWATCH_ASK_MODE` | `hybrid`, `rules` or `llm`: how the Ask bar understands a question. Read for each question. | `hybrid` (also if empty or unrecognized) |
| `HEARTWATCH_ASK_DEV` | `1`/`true`/`yes`/`on` turns on the Ask bar's developer tools (who answered, a local question log). | off |
| `HEARTWATCH_CAPTURES_DIR` | Where Import & review puts imported files and their `imports.csv`; a relative path is from the repo root. **Must stay inside the repo.** | `HeartWatch/test/captures` |
| `HEARTWATCH_MANIFEST_PATH` | The tracked capture manifest the import's duplicate check reads (never written). | `heartwatchapp/ml/captures.csv` |
| `TZ` | The time zone that decides which day "today" is (Dashboard, Sessions filter, Ask bar). | the computer's own |

## Rules that keep data safe

More lessons, Ollama facts and the summary evaluation are in [docs/development.md](docs/development.md).

- **Never point `HEARTWATCH_DB_PATH` at the real database** for tests or
  demos. Scripts never open the real DB, not even with `mode=ro` (it still
  changes `-shm`): they build a fresh one, or copy the files and open only the copy.
- **Move a local `ml/models/` aside before pulling** ([above](#activity-model)).
- **Commit an imported file and its `imports.csv` row together.** A row
  whose file isn't in git breaks `predict_capture --manifest` for everyone.
- **Run one copy of the app per database.** Crash recovery at launch closes every
  unfinished session, so a second copy would close the first one's live recording.
- **Tests use stdlib `unittest`**; pytest isn't installed.
- **Every number comes from `data/stats.py` via `data/queries.py`** (below).

## Where numbers come from

Every number the app shows is computed by one function in `data/stats.py`
and fetched through `data/queries.py`. **SQL may filter, order, join and
count rows; it never does the arithmetic.** `tests/test_queries.py` fails if
`AVG(`, `SUM(`, `MAX(` or `MIN(` appears in SQL in `data/queries.py`,
`data/db.py`, `ui/` or `ask/`. Full rules, ranges and prediction windows: [docs/data.md](docs/data.md).

## Layout

```
heartwatchapp/
├── main.py        entry point (crash recovery at launch, quit order); run.sh launcher; requirements.txt
├── config.py      env-var settings: all six HEARTWATCH_* variables
├── ui/            main_window, sidebar, topbar, theme, widgets, charts, pending_request,
│                  dashboard, live_monitor (display only), sessions, ai_bar (the Ask bar),
│                  import_view (Import & review), ml_view (model status and pipeline from
│                  model_meta.json, Export training data; the confusion matrix is a placeholder),
│                  settings (working Developer group: seed, delete session, samples_flat query,
│                  DB info; theme toggle; BLE, Streaming mode, Export all sessions are disabled)
├── sources/       base.py (DataSource interface, no Qt), dummy.py (DummySource, simulated watch)
├── recording/     controller.py: preview vs recording, starts and ends sessions
├── data/          db.py + schema.sql (connection, schema, reads, crash recovery), writer.py (the
│                  only writer thread), queries.py (the one query layer), stats.py (every metric +
│                  summaries), seed.py (synthetic data for seeded/demo sessions)
├── ask/           the Ask bar's pipeline (no Qt): vocab, typos, guard, rules, llm_parser,
│                  evidence, parse_result, pipeline, answers, suggest, devlog
├── llm/           client (the only module importing ollama), prompts, validate, worker
├── ml/            spec, recording, manifest + captures.csv, preprocess, transforms, inference
│                  (ActivityClassifier, LiteRT), capture_analysis, capture_import, check_model,
│                  models/ (committed v2; archive/ is local), tools/predict_capture.py,
│                  training/ (own venv, requirements-train.txt: dataset, baselines, folds, export,
│                  report, train (v0), train_v1, input_variants, experiment_inputs, train_v2_magnitude)
├── eval/          ask_questions_dev.jsonl, ask_questions_dev_v11.jsonl (for scripts/eval_ask.py)
├── scripts/       benchmark_ollama, demo_db, demo_session, eval_summaries, eval_ask
├── docs/          recording, ask_bar, summaries, activity_model, data, development (topic pages),
│                  SCHEMA.md, DATABASE_SETUP.md (the database), devlog/README.md (index of the history)
└── tests/         stdlib unittest, one file per area (test_ask_*, test_ml_*, test_demo_*, ...), incl.
                   test_capture_import, test_import_view, test_import_fixes, test_still_support (Import &
                   review, Still), test_ml_v2 (v2 export), test_writer_failures (DB writer errors)
```

## Build status

| # | Milestone | State |
|---|---|---|
| 1 | App shell (window, sidebar, topbar, stack, AI bar) | done |
| 2 | Dashboard — cards / bars / donut / sessions | done |
| 3 | Live Monitor — preview, Start/Stop with an optional label, crash recovery; simulated data (`demo-dummy` predictions) | done |
| 4 | "Ask about your data" bar — keyword parser + local model fill a form; Python answers | done (v1.1: typos, session summary, activity breakdown, evidence check, suggestions) |
| 5 | SQLite integration | done: Dashboard, Sessions and the Ask bar read through `data/queries.py` |
| — | Activity model + Import & review | done: imported sessions carry real `har-cnn-v2-magnitude` predictions (Still/Walking) |
| — | USB log dump → sessions | done: capture, save, per-log review and import work end to end; `DUMP_RATE_HZ` = 100.2, measured on the watch (60 s stopwatch log, Dec 1) |
| 6 | BLE stream from the ESP32-S3 + live predictions in the Live Monitor | not started (still `DummySource`) |
| — | Session summaries | done: plain by default; AI phrasing with `HEARTWATCH_SUMMARY_MODE=llm` |

## More detail

- How it behaves: [recording](docs/recording.md), [Ask bar](docs/ask_bar.md),
  [summaries](docs/summaries.md), [activity model](docs/activity_model.md),
  [where numbers come from](docs/data.md), [development notes](docs/development.md)
- The database: [SCHEMA.md](docs/SCHEMA.md), [DATABASE_SETUP.md](docs/DATABASE_SETUP.md)
- How we got here: [devlog](docs/devlog/README.md), session by session
