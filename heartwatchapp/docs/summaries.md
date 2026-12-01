# Session summaries

Double-clicking a session shows a short plain-language summary of it: how
long it lasted, average and peak heart rate, and time per activity. **By
default the app writes this summary itself**, in Python, and shows it
straight away. An optional mode asks a small local AI model to phrase the
same facts, and checks its reply before showing it.

Back to the [README](../README.md). Related: [where numbers come
from](data.md), [development notes](development.md).

## Plain vs `llm` mode

By default the summary comes from `data/stats.py`'s `format_stats_plain()`
and is shown straight away -- Ollama isn't contacted for it and there's no
"Generating summary…" wait.

The summary mode is set by the `HEARTWATCH_SUMMARY_MODE` environment
variable (read by `config.py`, each time a session is opened):

| Value | What the session detail view shows |
|---|---|
| `plain` (default; also used if unset, empty, or unrecognized) | The app's own sentences, instantly |
| `llm` | Sentences phrased by a local model (below), checked before they're shown; the plain summary if the model is unavailable or its reply is rejected |

Why plain is the default: in the side-by-side test the plain summary was
correct every time, while about half of the AI summaries that passed every
check below still said something false. The AI path is kept for the
capstone writeup (see [Evaluating the AI
summaries](development.md#evaluating-the-ai-summaries)).

## AI summaries (optional, local-only)

With `HEARTWATCH_SUMMARY_MODE=llm`, the Sessions view asks
[Ollama](https://ollama.com) running `gemma3:1b` on your own machine to
phrase the summary in two or three sentences -- nothing about a session is
sent anywhere over the internet. **The app works fully without this**; if
Ollama isn't installed or isn't running, the session detail view just
shows the plain summary instead. See `llm/client.py`'s module docstring and
`llm/prompts.py`'s `SYSTEM_PROMPT` for the exact constraints placed on the
model.

### Turning it on

1. Install the Ollama desktop app from [ollama.com](https://ollama.com).
2. Pull the model: `ollama pull gemma3:1b`
3. Create the venv and install requirements as described in the
   [README](../README.md#quick-start) (`ollama` is already listed in
   `requirements.txt`).
4. Launch with `HEARTWATCH_SUMMARY_MODE=llm python -m heartwatchapp.main`.
   The topbar's "AI" pill shows whether it found Ollama and the model;
   hover it for details if it says "unavailable." (The pill is checked at
   startup in either mode.)

### What the model is for

The model **never computes anything**. Python already worked out every
number it sees -- session duration, average/peak heart rate, time spent
per detected activity -- from the SQLite database (`data/stats.py`). All
the model does is turn that short list of numbers into two or three plain
English sentences. It never looks at raw sensor data, never overrides the
activity classifier, and it is explicitly told not to give medical or
health advice, diagnose anything, or say whether a number is good or bad
-- just to describe what happened. If you want to sanity-check whether
this is viable on your machine before touching any of this, run
`scripts/benchmark_ollama.py` by hand (the numbers measured on the
development MacBook Air are in (devlog: Ollama_p3 §3)).

## Safeguards

A 1B-parameter model does not reliably follow instructions, so the rules
below are enforced by code, not just asked for in the prompt. Each one
holds even when the model misbehaves.

- **The model only phrases facts Python already worked out.** Python
  computes every number (`data/stats.py`) and writes it out exactly as it
  should appear in the summary -- e.g. "4 minutes 12 seconds", never "252
  seconds" -- so the model only ever copies numbers. Python also works
  out how the numbers relate: the time spent in each activity and which
  activity the peak heart rate happened during. These go to the model as
  short fact lines ("Time Walking: 2 minutes 30 seconds", "Peak heart rate
  occurred during: Walking"), so there is no relationship left for it to
  guess. It never computes, never interprets what a number means for your
  body, and never gives advice.
- **Short sessions skip the model entirely.** In `llm` mode, a session
  with no activity predictions, fewer than 60 heart-rate samples, or
  shorter than 60 seconds gets the plain numbers plus "Not enough data for
  a generated summary yet." (thresholds: `MIN_*` constants in
  `data/stats.py`). In `plain` mode there's no generated summary to be
  missing, so that note never appears.
- **Every reply is checked before it's shown** (`llm/validate.py`). A
  chatty opener like "Okay, here's the summary:" is stripped first; then
  the reply is rejected if it contains blocked wording (medical
  interpretation, advice, praise, or comparisons to a "usual" the model
  was never shown), a hedged number ("around 89 bpm" -- every number is
  exact), any number that wasn't in the input, or a number attached to
  the wrong activity. That last check goes sentence by sentence: a
  sentence about one activity may only use that activity's time or the
  session-wide numbers, a sentence saying when the peak happened must
  name the activity Python reported, and naming an activity the session
  doesn't have is rejected. A rejected reply is never displayed; the app
  shows the plain-language fallback instead. The whole reply is generated
  before anything is shown (no streaming), with a 10-second timeout that
  also falls back.
- **The plain summary reads like a summary too.** It's what the app shows
  by default, and whenever there's no AI text: the app's own sentences
  from the same facts, e.g. "The session lasted 6 minutes 20 seconds.
  Average heart rate was 93 bpm and peak heart rate was 111 bpm, reached
  during Walking. Time by activity: Walking 2 minutes 30 seconds, Sitting
  2 minutes 10 seconds, Standing 1 minute 40 seconds." Activities are
  listed most time first (ties: whichever came first in the session), in
  both this and the facts sent to the model; a session with only one
  activity says "Activity: Walking for the whole session." instead.
- **The AI pill follows Ollama at runtime.** It is set at startup, flips
  to "unavailable" if a summary request can't reach Ollama (or the model
  is missing), and back to "ready" when a later request gets an answer.
  A reply rejected by the checks above doesn't count as Ollama failing.
- **Classification confidence is shown by the app, not the model.** If
  the activity classifier was unsure during part of the session, the app
  adds its own fixed line, "Some windows had low classification
  confidence." The model is never told about confidence, because it has
  been seen describing classifier uncertainty as something the user did.
- **Rejections are logged** on the `heartwatch.llm` logger (printed to
  the terminal) with the session id, which check failed, what matched,
  and the full rejected text. Passes are logged at DEBUG; set the level
  in `main.py` to DEBUG to see them and work out a rejection rate.

Known gaps: numbers written as words ("two activities") are not checked;
activities are only recognized by their label ("walking" counts,
"walked" doesn't); and a sentence naming two or more activities isn't
checked for which number goes with which (only the peak rule applies).

## Trying the summaries

1. Run the unit tests (no Ollama needed), from the repo root:
   `python -m unittest discover -s heartwatchapp/tests -t .`
2. Launch the app normally. Live Monitor recordings carry simulated
   (`demo-dummy`) activity predictions and imported logs carry the v2
   model's (Still or Walking), so both get an activity breakdown. In
   `llm` mode, a session with no predictions, under 60 seconds or with
   fewer than 60 heart-rate samples takes the "not enough data" path --
   that's expected.
3. To see a data-rich session, either:
   - run `python -m heartwatchapp.scripts.demo_session` (plain summary)
     or `HEARTWATCH_SUMMARY_MODE=llm python -m
     heartwatchapp.scripts.demo_session` (AI path) -- see [The demo
     session script](#the-demo-session-script) below; or
   - click Settings -> Developer -> **Seed demo session** (this *does*
     write to your real database -- seeded sessions include dummy
     predictions, `model_version "demo-dummy"`), or record for more than
     a minute (Live Monitor -> **Start**, then **Stop**; this also writes
     to your real database).
4. In Sessions, double-click the session. In `llm` mode the terminal
   shows each pass or rejection and why.

To point the app at any other database file, set `HEARTWATCH_DB_PATH`
before launching; with it unset the app uses `data/heartwatch.db` as usual.

## The demo session script

The demo script makes a separate, brand-new database with one example
session in it, so you can see a full summary without touching anyone's
real recordings.

- **Default:** `python -m heartwatchapp.scripts.demo_session` builds a new
  database in a temporary folder (the app's own schema from
  `data/db.py`'s `init_db()`, plus one demo session), launches the app on
  it with the `heartwatch.llm` log at DEBUG, and prints the new session's
  number. The real database is never opened, copied or read.
- `--db PATH` chooses where the demo database goes. If a file is already
  there, the script stops (exit code 2) and leaves it alone, so a mistyped
  path can't delete anything. Add `--overwrite` to replace it; the file and
  any `-wal` / `-shm` / `-journal` next to it are deleted first (a leftover
  `-wal` would otherwise be replayed into the new file). The default
  temporary folder is always new, so it never needs `--overwrite`.
- `--data-seed N` fixes the heart-rate values; leave it out for random
  ones. `--no-launch` builds the database and exits.
- `--history-days N` also adds one finished session on each of the N days
  before today (at a random time between 7 am and 8 pm, with a random mix
  of activities), so questions about "yesterday" or "last week" have data
  to answer from. Off by default. The extra sessions use their own random
  generator derived from `--data-seed`, and are written after the demo
  session, so the demo session itself -- its number, its values, and being
  the latest session -- is exactly the same with or without them.
- `--from-real` starts from a copy of the real database instead of an
  empty one, for the rare case you want real sessions alongside the demo.
  It prints *"Close HeartWatch before using --from-real; copying while the
  app is writing can produce an inconsistent copy."* It copies the real
  `.db`, `-wal` and `-shm` files at the filesystem level (`shutil.copy2`)
  and never opens the real database with SQLite in any mode; it opens only
  the copy, runs `PRAGMA integrity_check`, and if that isn't `ok` deletes
  the copy and exits with an error.
- In both modes the script refuses to run (exit code 2) if the
  destination is the real database, comparing resolved paths and, if both
  exist, `os.path.samefile`, so symlinks, hard links and relative paths
  can't get around it. "The real database" means what the app would open:
  `HEARTWATCH_DB_PATH` if set, otherwise `data/heartwatch.db`.

The `gemma3:1b` benchmark (883 MB, fully on the M2's GPU, 0.04 s to first
token) and why that model was picked are in (devlog: Ollama_p3 §3).
