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

## Log report and live status (handoff 20)

### The Log report

Double-click a session (Dashboard or Sessions). The dialog has two tabs:
**Summary** (the counts and the session summary, as before) and **Log
report**. The Log report only reads: it never changes the session, the
database, `imports.csv` or the capture file.

At the top, in plain words:

- **Duration**: how long the session is.
- **Readings**: e.g. "6,008 readings · 3 lost over USB". For an older
  (legacy) log there is no way to tell, so it shows "lost over USB: —".
- **Rate assumed**: the readings per second the session was timed with
  (100.20 Hz for watch dumps). If that differs from the rate the app uses
  now, a warning says so. "—" for older logs.
- **Heart rate**: how much of the log has a heart rate, and what it counts
  ("of readings" for dumps, "of heart-rate lines" for older logs).
- **Warnings**: from the log itself only (lines lost over USB, a missing
  end row). "—" means none.

Then three charts on the same time axis (minutes:seconds from the start),
each with a caption under it:

1. **Movement**: how hard the watch is moving (solid line, left scale) and
   how fast it is turning (dashed line, right scale). A flat line means
   still; a steady wave means walking. The accelerometer isn't calibrated,
   so only the shape matters, not the level.
2. **The model**: what it decided for each 5-second window (the coloured
   strip, Still in violet, Walking in green) and how sure it was (the line
   under it; higher is surer). There are no windows in the first and last
   5 seconds.
3. **Heart rate**: about one reading a second. A break in the line is a
   gap of more than 2 s with no reading. Watch-dump sessions show the
   75 bpm note under this chart.

**Save report** writes one PNG of the header and all three charts, always
in light colours (so it prints and reads well in slides). It offers
`~/Documents/HeartWatch reports/session-<id>-log-report-<YYYYMMDD-HHMM>.png`;
you can choose another place, but never inside the captures folder (it
refuses and says so).

Code: `data/log_report.py` (the numbers, read-only) and
`ui/log_report_view.py` (the charts and Save report).

### Live watch status

Under the capture buttons, **Watch:** shows what the watch is doing, read
from the "State changed:" lines it prints over USB:

- "Recording… 1:23 (approximate)": logging (LOG or LOG_AND_DISPLAY). The
  timer starts at the first switch into logging and keeps going when the
  display is turned on or off; it uses the laptop's clock, so it's
  approximate.
- "Idle (not recording)": DISPLAY or SLEEP.
- "Dumping…": sending its logs (TRANSMIT_DATA).
- "Watch state unknown: press a button to see it": nothing seen yet since
  the port was opened.

### Keep listening

Tick **Keep listening** before **Capture serial logs**: the port stays
open until you press **Stop** (no "went quiet" timeout), so the status
keeps updating while you record.

- A dump is **saved the moment it ends**, the same way as a normal capture
  ("Saved — 1 log found (0:59) · <file> · Still listening — press Stop to
  finish."), because a dump clears the watch. It opens in Import & review
  (the capture card is on that page, so listening goes on). If an Import
  is running, the form isn't replaced; the status names the file to open
  when the Import is done.
- Two dumps while listening give two files.
- **Stop** saves only what came after the last save (e.g. a new recording
  starting), or nothing ("Stopped — nothing new since the last save.").
- If the dump's last line is lost, or saving it failed, Stop saves it.

Code: `ml/log_dump.py` (`WatchState`, `watch_status_text`) and
`ui/serial_capture_widget.py`.

### Deferred until the watch is back

Tested so far only by replaying lines from saved dumps:

- A long listen: whether keeping the port open for many minutes is reliable
  (Test A showed opening the port does not reset the watch).
- Live status from real button presses: bottom → "Recording…", bottom →
  "Idle", top twice → "Dumping…" then saved.
- Timer drift: how far the approximate recording timer is from the
  watch's own log length.

### Lines to add to README.md (handoff 20)

- "Dashboard, Sessions and summaries" (line 85), after "Double-click a
  session for its chart and a summary": "The **Log report** tab shows the
  session's movement, what the model decided (and how sure it was) and
  heart rate on one time axis; **Save report** writes it as a PNG to
  `~/Documents/HeartWatch reports/`. See docs/demo_notes.md."
- "Import & review", the USB paragraph (after "a dump clears the watch",
  line 74): "**Watch:** under the buttons shows Recording / Idle / Dumping
  from the watch's own lines. Tick **Keep listening** to keep the port open
  until Stop; each dump is saved the moment it ends."
- Project tree, `data/` entry (line 233): `log_report.py (a session's Log report: the
  numbers, read-only)`; `ui/` entry (line 225): `log_report_view.py (the Log report
  tab and Save report)`.

## Demo kit (handoff 21)

- The demo's own database is built by `tools/build_demo_db.py`
  (`heartwatchapp/.venv/bin/python -m heartwatchapp.tools.build_demo_db`, `--reset` to
  start again) into `HeartWatch/demo/`. It is not `scripts/demo_db.py`, which makes a
  made-up session for trying the summaries.

### Testing without touching the demo (import follow-ups B4)

Anything imported while `./heartwatchapp/run_demo.sh` is running lands in the demo
database that's shown on the day. To try things out, use a throwaway copy:

```bash
./heartwatchapp/run_demo.sh --trial            # fresh copy in HeartWatch/demo_trial/, app runs on it
./heartwatchapp/run_demo.sh --trial --check    # the pre-flight check on a fresh copy
```

- Every `--trial` deletes `HeartWatch/demo_trial/` and copies `HeartWatch/demo/` there
  again, so whatever the last trial imported is gone. `HeartWatch/demo/` itself is
  never written. It refuses if `HeartWatch/demo/.heartwatch-demo` is missing (build the
  demo first). `HeartWatch/demo_trial/` is git-ignored.
- Known limit: the copy's sessions and imports.csv name the preloaded files by their
  paths in `HeartWatch/demo/captures/`, so the Log report of a preloaded session (and
  the import's imports.csv check) reads them from the real demo folder -- read only.
  Don't reset the demo while a trial is open.
- `HEARTWATCH_DEMO_DIR` points run_demo.sh at another demo folder (inside the repo);
  the default is `HeartWatch/demo`.

Backup and restore (quit the app first; run from the repo root):

```bash
tar -czf ~/heartwatch-demo-backup.tgz HeartWatch/demo                 # back up
rm -rf HeartWatch/demo && tar -xzf ~/heartwatch-demo-backup.tgz        # restore it exactly
```

Clean rebuild (deletes everything in `HeartWatch/demo/`, visitor sessions too, and
imports the preloaded recordings again, timed just before now):

```bash
heartwatchapp/.venv/bin/python -m heartwatchapp.tools.build_demo_db --reset
./heartwatchapp/run_demo.sh --check
```

**Don't use Settings → Developer → Delete session on an imported session.** It
deletes the database rows only: the log stays in imports.csv, so it can't be imported
again (Import & review shows it as "in imports.csv, but its session was deleted"). The
app warns before such a delete. To undo a test import in the demo, restore the backup
or rebuild with `--reset`.
