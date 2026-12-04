# Demo notes

## Demo polish (handoff 19)

Changes made for the December 11 demo, and how to use them. Written for
teammates without an ML background.

### Active time (Dashboard)

- **Rule:** Active time is the time the activity model said you were
  **moving**: Walking or Running. Still, Sitting, Standing and any other
  label don't count.
- A session with **no activity readings** adds nothing. If no session in
  the last 7 days has any, the card shows **"—"**, not 0.
- **Simulated sessions are left out.** Sessions recorded with Start/Stop
  while the app uses its stand-in data source, and the "Seed demo session"
  from Settings, get made-up activity readings (model version
  `demo-dummy`) that can be Walking or Running at random. They don't count
  toward Active time. If every session in range is simulated, the card
  shows "—".
- "Total recorded time" in the Ask bar is unchanged: it still counts every
  recorded second.
- Code: `data/stats.py` (`MOVEMENT_LABELS`, `active_seconds()`),
  `data/queries.py` (`active_time()`), `ui/dashboard.py`.

### Session summaries: plain for the demo

- **The demo uses the plain summary** (the default). Nothing to set.
- To switch to the AI summary for a run, start the app with
  `HEARTWATCH_SUMMARY_MODE=llm` (Ollama must be running with `gemma3:1b`).
  Unset it (or set `plain`) to go back. If the AI is unavailable, too
  slow, or its text fails the checks, the app shows the plain summary.
- What the AI is told changed slightly: "Total session length: …" (so the
  length can't read as something that happened), and Still is written
  "Time Still (not moving): …" (so it can't read as the word "still").
- The summary checker (`llm/validate.py`) now also:
  - treats the Ask bar's words for Still ("not moving", "stationary") as
    naming Still, and
  - in a sentence about one activity, requires each whole duration ("2
    minutes and 53 seconds") to be that activity's own time or the
    session's total length. This rejects "you spent 2 minutes and 53
    seconds not moving" when Still was 2 minutes.

### Comparing plain and AI summaries

`tools/compare_summaries.py` writes, for chosen sessions, the facts the AI
was given, the plain summary and the AI summary side by side, the checker's
verdict, and which one the app would show in llm mode. It reads a temporary
copy of the database and never writes to it. It refuses the app's real
database, and that includes whatever `HEARTWATCH_DB_PATH` points at, so
**unset `HEARTWATCH_DB_PATH` when you run it** and pass a copy with `--db`:

```bash
# from the repo root, venv active, Ollama running for the AI side
env -u HEARTWATCH_DB_PATH heartwatchapp/.venv/bin/python -m heartwatchapp.tools.compare_summaries \
    --db /path/to/copy.db --latest 3
env -u HEARTWATCH_DB_PATH heartwatchapp/.venv/bin/python -m heartwatchapp.tools.compare_summaries \
    --db /path/to/copy.db --sessions 4 7 --out /tmp/compare.md
```

The report goes to `/tmp/heartwatch_compare_summaries_<time>.md` unless
`--out` is given. Without Ollama the AI column says why and the plain side
is still written.

### Heart rate from watch dumps is capped at 75 bpm

The firmware on `main` prints half the measured heart rate and rejects
anything over 150, so a dump's heart rate can't go above 75 bpm; during
walking it freezes at the last value. For sessions imported from a watch
dump the app shows one note, word for word:

> Heart rate from the watch is capped at 75 bpm by the current firmware,
> so it may read low during activity.

- **Where:** the session detail (under the summary, in both summary
  modes), the Sessions table (dump rows' Avg/Peak BPM get a `*`, explained
  under the table), the Dashboard (when any dump session is in the last 7
  days), and under Ask bar heart-rate answers that use a dump session.
- **Summaries:** the plain summary adds "the watch caps heart rate at 75
  bpm, so it may read low during activity" after the heart-rate numbers,
  and the AI is given the same fact as a "Heart rate cap" line.
- **How a dump session is recognized:** by its file's sha256 in the
  captures folder's `imports.csv`, on a row with format `esp-dump-v0`. No
  `imports.csv`, or no row for the session, means no note. Legacy captures
  and live recordings never get it.
- Code: `data/dump_sessions.py`.

### Known issues

- `tests/test_ml_v2.py`,
  `NoTensorFlowV2Test.test_modules_and_folds_only_run_with_tensorflow_blocked`
  failed once in a full test run and passed on every rerun, alone and in
  the full suite. It runs a training script in a separate process; the
  failure looks timing-related and isn't caused by these changes.
- Dump timing now uses the measured rate, 100.2 readings a second
  (handoff 18 follow-up), so dump session lengths are right. A log needs
  15 s (about 1,500 readings) to be imported.
- `heartwatchapp/capture.txt` (767 lines) is only about 7.5 s at the real
  rate, too short to import. Don't use it for the demo; use the Test B dump
  (`HeartWatch/test/captures/dumps/20261201-172409_dump_b192d21f.txt`, 1:00,
  all Still).
- Still open (no watch right now): the 120 s walking check (Test C) and
  "two logs before one dump".
- The AI summary may still leave out facts (the checker only rejects wrong
  statements, it doesn't require every fact). The heart-rate note is
  written by the app, so it's on screen whatever the AI writes.

### Lines to move into README.md and docs/activity_model.md later

Not edited here (another handoff is working on those files). Suggested
additions:

- `heartwatchapp/README.md`, Settings table row for
  `HEARTWATCH_SUMMARY_MODE` (line 189): add "Plain for the demo; compare
  both with `tools/compare_summaries.py` (see docs/demo_notes.md)."
- `heartwatchapp/README.md`, project tree (after the `scripts/` line, 245):
  `├── tools/         compare_summaries (plain vs AI summaries side by side, read-only)`
- `heartwatchapp/README.md`, project tree `data/` entry (233): mention
  `dump_sessions.py (which sessions came from a watch dump; the heart-rate
  cap note)`.
- `heartwatchapp/README.md`, Dashboard description: "Active time counts
  Walking and Running only, from real (not simulated) activity readings."
- `docs/activity_model.md`, after "Limits" (line 143): "On the Dashboard,
  Still counts as not active; only Walking and Running count toward
  Active time."
- `docs/activity_model.md`, section "Log dumps in the app" (line 216): "Heart
  rate in a dump is capped at 75 bpm by the current firmware; the app
  shows a note wherever a dump session's heart rate appears (see
  docs/demo_notes.md)."
