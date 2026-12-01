# HeartWatch — Host App

PySide6 (Qt6) desktop application for the HeartWatch capstone. Sits between
Apple Health (clean card layout) and Garmin Connect (data-dense, metric-forward).

## Run

Quickest — the launcher creates the venv on first run, then reuses it:

```bash
./heartwatchapp/run.sh
```

Manual equivalent (venv lives at `heartwatchapp/.venv/`, gitignored):

```bash
cd "$(git rev-parse --show-toplevel 2>/dev/null || pwd)"   # repo root
python3 -m venv heartwatchapp/.venv
source heartwatchapp/.venv/bin/activate
pip install -r heartwatchapp/requirements.txt
python -m heartwatchapp.main
```

After the first setup, each new terminal session is just:

```bash
source heartwatchapp/.venv/bin/activate
python -m heartwatchapp.main
```

Always run from the **repo root** (`HeartWatch/`), not from inside `heartwatchapp/`.

## Recording a session

Launching the app doesn't record anything. The Live Monitor starts in
**preview**: it shows live heart rate, motion and the predicted activity,
marked *Preview · not saved*, the way a sports watch shows your heart rate
before you start an activity (with the real watch, this is how you check
the sensor has good contact first). Nothing is written to the database.

- **Start** opens a new session and starts saving. The badge turns red and
  counts up (*● Recording 3:12*).
- Pick an **activity label** before Start if you like (*No label* is the
  default and is stored as empty; otherwise Sitting, Walking, Standing or
  Running). Labeled recordings are what the activity model will be trained
  on. The picker is locked while recording.
- **Stop** ends the session; it appears in Sessions and on the Dashboard
  straight away. There's no minimum length.
- **Quitting** while recording stops and saves the session first.
- **Crash recovery:** if the app crashes or is force-quit mid-recording,
  the next launch closes that session (its end time becomes its last
  sample's time, or its start time if it has none) and adds the note
  *"Closed on next launch (the app did not exit cleanly)."* Nothing is
  deleted. This assumes only one copy of the app runs at a time.

Only readings from after Start are saved. For activity predictions the
whole 5-second window has to be inside the recording, so the first saved
prediction is 5 seconds after Start. Toggling the theme mid-recording
doesn't interrupt it.

Where the pieces are: `sources/` produces readings (`DummySource` today;
the real watch later plugs into the same `DataSource` interface),
`recording/controller.py` decides what is saved and owns starting and
ending sessions, and `ui/live_monitor.py` only displays.

## Ask about your data

The bar at the bottom of the window answers simple questions about your
own recorded sessions, for example:

- "What was my average heart rate while running this week?"
- "How long did I walk yesterday?"
- "Peak heart rate in my most recent session"
- "How many sessions did I record in the last 30 days?"

It can answer five numbers -- **average heart rate, peak heart rate, time
spent in one activity (Sitting, Walking, Standing, Running), number of
sessions, and total recorded time** -- for today, yesterday, this week
(since Monday), last week (the previous Monday to Sunday), the last 7 days,
the last 30 days, all sessions, or your latest session. With no time
period it uses the last 7 days, the same as the Dashboard.

It also answers two questions that aren't a single number:

- **Session summary** -- "Tell me about my last session", "How did my
  latest workout go?", "give me a recap of my last run": the same plain
  summary the Sessions view shows for your latest finished session
  (`format_stats_plain()`, unchanged), after a lead-in with its date and
  start time, plus the low-confidence note when it applies. It's always
  the latest session, whatever activity the question names, and the
  understood line says *Session summary · latest session*.
- **Activity breakdown** -- "What did I do today?", "breakdown of my
  activities this week": total activity time, then each activity, most
  time first, with its share. These are the Dashboard's numbers, order and
  percentages (each share rounded on its own, as on the Dashboard, so they
  can add up to 99 or 101). Asking for a summary of several sessions
  ("summarize my activity in the last 30 days") gives the breakdown, and
  the understood line says so.

**The AI only understands; Python answers.** The question is turned into a
small form -- which number, which activity, which time period -- and then
Python looks the answer up with the same code the Dashboard uses
(`data/queries.py`) and writes the sentence (`ask/answers.py`). The model
never writes a number or a word you read. Replies read like a person
("You walked for 2 minutes 20 seconds yesterday, in one session.") but
say exactly the same facts; no reply judges or compares. Under every
answer the bar shows what it understood, e.g. *Average heart rate ·
Running · this week*, so a misunderstanding is visible straight away. If
the activity times come from the dummy classifier it also says *"Activity
times are from simulated predictions."*, by the same rule as the Dashboard.

**Typos.** Clear typos are corrected before anything else (`ask/typos.py`,
standard-library `difflib`): a word the bar doesn't know, of four or more
letters, is replaced by a known word when it's at least 80% similar or one
swap of two neighbouring letters away ("waht" -> "what"), and no other
meaning is nearly as close. The understood line names every correction
(*corrected: walkign → walking*). If two meanings are equally close
("sitnding": standing or sitting) the bar asks "Did you mean standing or
sitting?" with a button for each. Short words ("rn") are never guessed.

**Health questions get a fixed reply.** Anything asking whether a number is
healthy, normal, safe, too high, higher than usual, or what you should do
gets the same reply and no number, even if it also names a metric. This
check is plain code (`ask/guard.py`) and runs before either parser, on the
question as typed and on its typo-corrected form, with its own looser
fuzzy match on top, so "is my heart rate helthy" is refused too. A word
that is exactly a supported word ("heart") is never read as a health word.

**When it can't answer, it says why and offers questions that work.**
Replies that can't give a number -- not supported, not understood, which
activity, nothing recorded for that period, the AI not running, or
something not built yet -- show up to three clickable example questions,
chosen from what the question named (an activity, a time period).
Clicking one asks it exactly as if typed. Every suggestion is answered by
the keyword parser alone, so they work without Ollama. A phrase that
could mean two activities ("on my feet") asks which, with a button for
each; "Which activity?" offers all four. Not built yet, each with its own
reply: comparing two periods ("this week vs last week"), follow-up
questions ("and walking?" -- each question stands alone), and your
longest session.

How a question is understood (`HEARTWATCH_ASK_MODE`, read each time a
question is asked):

| Value | What happens |
|---|---|
| `hybrid` (default; also used if unset, empty, or unrecognized) | A keyword parser (`ask/rules.py`) answers simple questions instantly with no AI; only questions it isn't sure about go to the local model (`gemma3:1b` via Ollama). |
| `rules` | Keyword parser only; Ollama is never contacted. Anything it isn't sure about gets "Sorry, I didn't catch that." with suggestions. |
| `llm` | Every question (after the health check) goes to the model. Used by the evaluation to compare the parsers. |

**Every activity or time period the AI picks must appear in the question**
(`ask/evidence.py`), in every mode. The model sometimes copies a value
from its prompt's examples or simply guesses ("and walking?" became
*yesterday*; "peak heart rate in my latest session" gained *Running*), so
an activity is kept only if the question names it or a synonym ("jog" for
Running), and a time period only if the question has a phrase for it
("the week before this one" counts for last week). Otherwise the activity
is dropped (and the bar asks which one, if the question needs one) and the
time period falls back to the last 7 days, shown as *(default)*. If the
question names exactly one time period, that one is used whatever the
model picked (in v1 this override applied in `hybrid` only). A summary or
breakdown from the model is kept only if the question asks for one. The
metric itself isn't checked -- understanding paraphrases is the model's
job.

Without Ollama, `hybrid` still answers everything the keyword parser
understands; anything else gets a reply saying the AI model isn't running,
with example questions that work without it. The keyword parser only
accepts when it's sure (one metric, at most one activity and one time
period, and no words it doesn't know); otherwise it passes the question on.

**Developer tools** (off by default): with `HEARTWATCH_ASK_DEV=1` the
understood line ends with who answered (*· rules*, *· AI*, *· guard*, or
*· rules (corrected)*), and each question is appended as one JSON line to
`heartwatchapp/dev_logs/ask_questions.jsonl` (gitignored): the time, the
question as typed and corrected, the corrections, who decided, what was
understood (the form, or the kind of reply), what the evidence check
dropped, and how long it took. **It never records the reply or any number
from your data.** With the setting off, nothing is written.

### Evaluating the question parsers

From the repo root, with Ollama running:

```bash
python -m heartwatchapp.scripts.eval_ask              # all three modes, dev questions
python -m heartwatchapp.scripts.eval_ask --modes rules  # no Ollama needed
```

It puts every question in `heartwatchapp/eval/ask_questions_dev.jsonl`
through the app's own pipeline in `rules`, `llm` and `hybrid` mode and
compares the form each understood with the expected form written by hand.
The headline number is **false accepts**: a question answered with a number
when it should have been refused, or answered for the wrong metric,
activity or time period. "Now" is pinned (`--now 2026-10-14T15:00 --tz
America/Denver`, a Wednesday) and the sessions are built on a throwaway
database from `--data-seed`, so results are reproducible; the model runs at
temperature 0 with seed 0, and two runs give identical results apart from
timings. If Ollama is down, `rules` still runs and the others are marked
skipped. `--db` / `--overwrite` work as for the summaries' evaluation
below, and the real database is never opened. Results go to
`heartwatchapp/eval_results/ask-<YYYYMMDD-HHMMSS>/` (gitignored):
`runs.jsonl`, `meta.json` (model digest, Ollama version, options, now,
question file hash) and `summary.md` (a table per mode and every false
accept).

**Dev vs held-out questions.** The dev file may be used to tune the keyword
parser and the prompt. A held-out file (e.g.
`heartwatchapp/eval/ask_questions_heldout.jsonl`, run with `--questions
PATH`) is written by someone who hasn't seen the parser, and **the parser
must never be tuned against it** -- otherwise its score stops meaning
anything.

On the dev questions (October 16, 2026, experiment 3): false accepts were
0 of 30 for `rules`, 12 of 30 for `llm` and 0 of 30 for `hybrid` (details
in the run's `summary.md`). The model on its own mostly fails by inventing
an activity the question never named, answering an off-topic question, or
reading "this week" as the last 7 days. Experiments 1 and 2 reported
better `llm` scores (8 and 10 false accepts), but those were inflated:
several prompt examples repeated or closely paraphrased dev questions.
Experiment 3 is the first with no prompt example near a dev question
(`tests/test_ask_vocab.py` now enforces it), so it is the clean dev
baseline. The held-out set remains the real measure.

**v1.1 (October 20, 2026).** The same command takes a second question file,
`heartwatchapp/eval/ask_questions_dev_v11.jsonl` (`--questions PATH`): 26
questions with typos, medical questions with typos, the two new question
types, "on my feet", and things not built yet. Its expected forms may also
list the typo corrections (scored only when listed), the options of a
clarification, or which feature isn't built; a false accept also covers
answering instead of asking, a misspelled medical question that isn't
refused, and a wrong correction that leads to a number. In `llm` mode
each model reply is also scored without the evidence check (the same
reply, not a second call), and `summary.md` puts the two side by side.
The eval database's demo session is pinned to an hour after "now", so the
summary's date and time are the same on every run.

On the dev questions with v1.1: false accepts on the original 30 stayed at
0 for `rules` and `hybrid` (hybrid 30/30 exact) and fell from 12 to 3 for
`llm`; on the 26 new questions they were 0 for `rules` and `hybrid` and 2
for `llm` (12 before the evidence check). Both runs were identical apart
from timings.

The number of sessions after an answer ("in one session", "across 3
sessions") counts only the sessions that contributed to the number: for
time spent running, sessions with some Running; for heart rate while
Running, sessions with heart-rate samples during Running. It's left out
for the latest session and for a real zero ("You didn't spend any time
standing last week.").

### Known limitations (v1.1)

- One question at a time: a follow-up like "and what about walking?" gets
  a reply asking for the whole question.
- Text answers only -- no charts -- and no commands ("start recording").
- Comparisons ("this week vs last week") and the longest session aren't
  built yet; each gets its own reply with suggestions.
- "My last run" is read as *latest session, Running*: the running part of
  your most recent session, not your most recent session that included
  running. For a summary ("recap of my last run") it's simply your latest
  session.
- In `llm` mode, comparisons, follow-ups and "longest" still go to the
  model (the keyword parser is what recognizes them), so the AI-only
  numbers count those as misses.
- Counting sessions by activity ("how many running sessions") isn't
  supported yet and gets a fixed reply (straight from the keyword parser
  when the question says "how many / number of ... sessions").
- Session counts on a real database from before Start/Stop recording still
  include the session every earlier launch opened (they're closed by crash
  recovery, so they count). A developer-panel tool to review and delete
  old demo sessions is a separate follow-up.
- Activity answers use simulated predictions until the real classifier
  lands (milestone 6).

## Session summaries

Double-clicking a session shows a short plain-language summary of it. **By
default the app writes this summary itself**, in Python
(`data/stats.py`'s `format_stats_plain()`), and shows it straight away --
Ollama isn't contacted for it and there's no "Generating summary…" wait.

The summary mode is set by the `HEARTWATCH_SUMMARY_MODE` environment
variable (read by `config.py`, each time a session is opened):

| Value | What the session detail view shows |
|---|---|
| `plain` (default; also used if unset, empty, or unrecognized) | The app's own sentences, instantly |
| `llm` | Sentences phrased by a local model (below), checked before they're shown; the plain summary if the model is unavailable or its reply is rejected |

Why plain is the default: in the side-by-side test the plain summary was
correct every time, while about half of the AI summaries that passed every
check below still said something false. The AI path is kept for the
capstone writeup (see `scripts/eval_summaries.py` under Development notes).

### AI summaries (optional, local-only)

With `HEARTWATCH_SUMMARY_MODE=llm`, the Sessions view asks
[Ollama](https://ollama.com) running `gemma3:1b` on your own machine to
phrase the summary in two or three sentences -- nothing about a session is
sent anywhere over the internet. **The app works fully without this**; if
Ollama isn't installed or isn't running, the session detail view just
shows the plain summary instead. See `llm/client.py`'s module docstring and
`llm/prompts.py`'s `SYSTEM_PROMPT` for the exact constraints placed on the
model.

To turn it on:

1. Install the Ollama desktop app from [ollama.com](https://ollama.com).
2. Pull the model: `ollama pull gemma3:1b`
3. Create the venv and install requirements as described above (`ollama`
   is already listed in `requirements.txt`).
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
`scripts/benchmark_ollama.py` (see below).

### LLM behavior and safeguards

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

### Trying the summaries

1. Run the unit tests (no Ollama needed), from the repo root:
   `python -m unittest discover -s heartwatchapp/tests -t .`
2. Launch the app normally. Real recorded sessions have no activity
   predictions yet (that's milestone 6), so their plain summary has no
   activity breakdown, and in `llm` mode they take the "not enough data"
   path -- that's expected.
3. To see a data-rich session, either:
   - run `python -m heartwatchapp.scripts.demo_session` (plain summary)
     or `HEARTWATCH_SUMMARY_MODE=llm python -m
     heartwatchapp.scripts.demo_session` (AI path) -- see **Demo session**
     below; or
   - click Settings -> Developer -> **Seed demo session** (this *does*
     write to your real database -- seeded sessions include dummy
     predictions, `model_version "demo-dummy"`), or record for more than
     a minute (Live Monitor -> **Start**, then **Stop**; this also writes
     to your real database).
4. In Sessions, double-click the session. In `llm` mode the terminal
   shows each pass or rejection and why.

To point the app at any other database file, set `HEARTWATCH_DB_PATH`
before launching; with it unset the app uses `data/heartwatch.db` as usual.

### Demo session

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

**Measured benchmark** (Dylan's MacBook Air, Apple M2, 8 GB):
`gemma3:1b` -- 883 MB, 100% GPU-resident on Apple M2, 2048 context. Time
to first token 0.04s; warm generation 0.11–0.94s; cold load 2.31s.
Selected to fit an 8 GB development machine.

## Activity model

The app will guess **Sitting, Walking, Standing or Running** from the
watch's motion sensor. Version 0 builds every step of that end to end, but
**it is a plumbing test, not an accuracy result**: about 2.7 minutes of
data, from one person, with one recording each of two activities
(`HeartWatch/test/Standing.txt`, `HeartWatch/test/Walking.txt`). v0 learned
the wrist angle rather than the motion (it calls every Running and every
new Walking window "Standing"). The v1 pipeline (below) adds Bobby's
captures, a manifest, and scores that always hold out whole files. The
model (v2, `har-cnn-v2-magnitude`) now runs in the app's **Import &
review** screen, on saved watch logs (see "Importing a log and reviewing
it" below). The Live Monitor still uses the `demo-dummy` generator.

**The rule (all numbers in `ml/spec.py`):**

1. **Read.** `ml/recording.py` turns a capture log (or a database session)
   into motion readings in g and °/s. The scale comes from the sensor
   range the capture was recorded at, which the caller must say (the
   manifest, `ml/captures.csv`, says it for every capture). Every capture
   so far was recorded at the power-on defaults, ±2 g and ±250 °/s
   (1/16384 g and 1/131 °/s per count), because no firmware sets the range
   yet. An all-zero reading is an **end-of-log marker**, not a reading
   (see below). Database sessions from `seed`, `demo` or `demo-session`,
   or with scales exactly (1.0, 1.0), are refused because their stored
   scales are placeholders.
2. **10 Hz.** Each 100 ms slot of raw readings is averaged into one sample
   (`ml/preprocess.py`). Slots are half-open, `[t, t + 100 ms)`, and each
   sample is stamped at its slot's end. An empty slot is a gap and is
   never filled in.
3. **Trim** the first and last 5 seconds of each recording (of each
   segment, when end-of-log markers split it).
4. **Windows** of 5 seconds (50 samples), stamped at their end like the
   predictions table. Any window touching a gap is dropped. Training uses
   50% overlap; live predictions won't overlap (one every 5 s).
5. **Normalize** with fixed constants: accel ÷ 4 g, gyro ÷ 500 °/s. Gravity
   is kept. Heart rate isn't used.

`preprocess.prepare()` runs steps 2–5. It is the only entry point, for
training and the app alike. The model input is `(1, 50, 6)`.

**Training environment** (separate from the app's `.venv`, so full
TensorFlow stays out of the app). Run from the repo root:

```bash
/usr/local/bin/python3 -m venv heartwatchapp/ml/training/.venv
heartwatchapp/ml/training/.venv/bin/python -m pip install -r heartwatchapp/ml/training/requirements-train.txt
```

**Train, export and report** (repo root):

```bash
heartwatchapp/ml/training/.venv/bin/python -m heartwatchapp.ml.training.train
```

This splits each recording by time (first 70% train, a one-window gap,
then test), scores three simple baselines (majority class, a motion
threshold, and a tilt-only check), trains a small 1D CNN on the training
windows only, and writes:

- `ml/models/har_cnn.tflite`, `model_meta.json` and `parity.npz`.
  These three are tracked in git (the committed copy is the v2 model,
  below), so running an export changes tracked files;
  `ml/models/archive/` stays local and git-ignored. The metadata records the classes, rate, window,
  normalization, the captures' SHA-256s, the git commit, the converter
  path used, and the training venv's full `pip freeze`.
- `ml/runs/<timestamp>/report.md` (git-ignored): window counts, baseline
  and CNN scores (each with its raw window count), confusion matrices and
  model size.

**Check the model in the app environment** (LiteRT only, no TensorFlow):

```bash
heartwatchapp/.venv/bin/python -m heartwatchapp.ml.check_model
```

This prints how far LiteRT's answers are from Keras's on the saved test
windows, and the inference time per window. The app's `ActivityClassifier.load()`
refuses a model whose metadata (classes, rate, window, channels,
normalization) differs from `ml/spec.py`. `tests/test_ml_pipeline.py`
covers all of this, and skips the LiteRT parity check when no model has
been exported.

### v1: captures, the manifest, and honest scores

**Adding a capture.** Put the file in `HeartWatch/test/` and add one row
to `heartwatchapp/ml/captures.csv`: the activity (`label`, one of
Sitting, Walking, Standing, Running), who wore the watch (`wearer`), the
wrist and orientation (`unknown` is fine until someone checks), who
uploaded it and in which commit, the firmware, the sensor ranges it was
recorded at (`accel_range_g`, `gyro_range_dps`), `use` (`train`, or
`exclude` to keep it out of training) and any `notes`. The label comes
from this row, never from the file name. If the file name itself names an
activity (`Standing.txt`), the two must agree, or loading stops with an
error naming both. `ml/manifest.py` checks every row when it loads.

**The end-of-log marker.** Bobby's firmware writes one reading with all
six values 0 at every pause and at the end of a recording. A real watch at
rest always reads about 1 g, so this can't be a real reading. The parsers
drop it, count it (`meta["eol_rows"]`), and treat it as a **break**: the
recording is cut there into segments, each segment gets its own 5 s trim
at both ends, and no 5-second window ever mixes data from before and after
a pause. A file with no markers gives exactly the same windows as before.

**Clipping.** While reading, each capture counts raw readings that hit
the sensor's limits (within 10 counts of ±32768), per axis, before the
100 ms averaging hides them. 1% of rows or more clipped is flagged
(`spec.CLIP_WARN_FRACTION`). It's report-only: the manifest's `use`
column decides what's excluded (Running.txt clips in 24.3% of rows).

**Why we score by holding out whole files.** Neighbouring windows from the
same recording look almost the same, so if training and test windows are
shuffled together, a model can score well just by recognising the
recording, for example by how the watch was tilted. So every v1 score
holds out a whole file: train on all the other files, test on the hidden
one (one fold per file). For Standing vs Walking we also hold out a whole
person (train on Dylan, test on Bobby, and the other way round). The CNN
is trained three times per fold (seeds 0, 1, 2), and we report the
average and the worst next to three simple rules fitted on the same
training files: always-guess-the-majority, a motion threshold, and
tilt-only. A file that's the only one of its activity (BobbySitting.txt
today) can't be held out, so its fold says "can't test" and isn't scored.

**Train v1** (training venv, repo root):

```bash
heartwatchapp/ml/training/.venv/bin/python -B -m heartwatchapp.ml.training.train_v1 --folds-only   # window counts per fold; trains nothing
heartwatchapp/ml/training/.venv/bin/python -B -m heartwatchapp.ml.training.train_v1
```

The full run first copies the current model to
`ml/models/archive/<its version>/` (once; never overwritten or deleted),
runs every fold, trains the final `har-cnn-v1` on all `train` files,
exports it like v0, and writes `ml/runs/<timestamp>/report.md` and
`scores.json`. `model_meta.json` also records the manifest's SHA-256, the
files and labels used, window counts per class, the fold results, the
seeds, and the git commit (and whether the tree was clean). The v0 command
above still works, for reproducing v0.

**Run the model over a capture** (app venv; writes nothing):

```bash
heartwatchapp/.venv/bin/python -B -m heartwatchapp.ml.tools.predict_capture HeartWatch/test/BobbyStand.txt --accel-range-g 2 --gyro-range-dps 250
heartwatchapp/.venv/bin/python -B -m heartwatchapp.ml.tools.predict_capture heartwatchapp/ml/captures.csv
```

It prints how many non-overlapping 5 s windows got each activity, the
mean top probability, the end-of-log count and the clipping counts.
`ActivityClassifier.load()` also refuses a model whose metadata has no
`model_version`.

### Experiment: inputs without the wrist angle

v1 learned which way the watch was turned, not how the wrist moved: the
average of each accelerometer axis is gravity, i.e. the wrist angle, and
that's the easiest thing for the network to pick up. This experiment asks
whether the same network learns motion when its input no longer depends on
the angle. It uses two labels only, **Still** (Standing + Sitting, which
look the same once the angle is gone) and **Walking**, and compares four
inputs (`ml/training/input_variants.py`): `raw` (v1's input), `centered`
(gravity subtracted per window), `magnitude` (only the size of the motion
and rotation) and `rotation_aug` (training copies turned at random
angles). Each is scored on held-out files and held-out wearers next to
the majority guess, the motion rule and tilt-only, against a success rule
fixed in advance. It's training code only: nothing is exported for the
app, and the app's classes don't change.

```bash
heartwatchapp/ml/training/.venv/bin/python -B -m heartwatchapp.ml.training.experiment_inputs --folds-only   # folds + window counts; trains nothing
heartwatchapp/ml/training/.venv/bin/python -B -m heartwatchapp.ml.training.experiment_inputs
```

Results go to `ml/runs/<timestamp>-inputs/report.md` and `scores.json`.

### Reading a watch log dump

The current firmware records into the watch's memory: press button 2 to
start, again to stop, and a third time to print the whole recording over
USB serial, one line per reading:

```
I (52310) esp: log0: ax: 4612, ay: -13240, az: -2848, gx: 2811, gy: 120, gz: -5, heartrate: 54
```

To save one, open a serial monitor that logs to a file (for example
`pio device monitor -b 115200 | tee Walking_20261110_01.txt`), press
button 2 the third time, wait until the lines stop, and close it. Boot
messages and other log lines in the file are fine; they're skipped and
counted. One recording per file: a dump printed twice into the same file
is refused.

Name each file `<Activity>_<YYYYMMDD>_<NN>.txt`, e.g.
`Sitting_20261110_03.txt`. The activity (spelled exactly as in `CLASSES`:
Sitting, Walking, Standing, Running) becomes the label; pass `label=` to
override it.

**The readings carry no time.** The `I (52310)` at the start of a line is
when the line was printed, not when the reading was taken, so it's
ignored. Times are worked out from the log number and a sample rate you
must give (`rate_hz`, no default). That rate is an **assumption** until
the firmware either stamps each reading or samples on a fixed timer, and
every such recording says so in `meta["timestamps"]`.

The sensor ranges are required too (`accel_range_g`, `gyro_range_dps`;
also no default): the dump doesn't say what the sensor was set to.

```python
rec = recording.from_log_dump("Walking_20261110_01.txt", rate_hz=50,
                              accel_range_g=2, gyro_range_dps=250)
```

### Getting the activity model and running it on a log

The v2 model (`har-cnn-v2-magnitude`) is in the repo: `heartwatchapp/ml/models/har_cnn.tflite`, `model_meta.json` and `parity.npz`. So `predict_capture` and `check_model` work with only the app venv (`heartwatchapp/.venv`); no TensorFlow needed. `predict_capture` tells you, for any recorded log, when the wearer was **Still** and when they were **Walking**. Sitting and Standing both count as Still. Running isn't recognised. `ml/models/archive/` and `ml/runs/` stay local and git-ignored.

> **Before you pull the commit that added the model:** if you have your own `heartwatchapp/ml/models/` from running training, move it aside first (`mv heartwatchapp/ml/models ~/heartwatch-models-backup`). The pull succeeds without any warning, but it silently replaces your local `har_cnn.tflite` and `model_meta.json` with the committed ones.

1. **Reproduce the model** (optional; training environment, from the repo root, about a minute). `train_v2_magnitude` rebuilds the committed model: re-exported at commit `b978fd4`, it gave a byte-identical `har_cnn.tflite`. The export script checks the model on recordings it never saw, and saves it only if it does at least about as well as a simple "is the wrist moving?" rule:
   ```
   heartwatchapp/ml/training/.venv/bin/python -B -m heartwatchapp.ml.training.train_v2_magnitude
   ```
   It prints PASS or FAIL. On PASS the model goes to `heartwatchapp/ml/models/` and the previous one is kept in `ml/models/archive/`. On FAIL nothing is changed. Either way a report is written to `heartwatchapp/ml/runs/<time>-v2/report.md`. Add `--folds-only` to see what it would test without training anything.
2. **Run it on a log** (app environment). You must give the sensor ranges the log was recorded at. For every capture so far that's ±2 g and ±250 °/s:
   ```
   heartwatchapp/.venv/bin/python -B -m heartwatchapp.ml.tools.predict_capture path/to/log.txt --accel-range-g 2 --gyro-range-dps 250
   ```
   You get each 5-second window's guess, then a summary like `Still 0:05–1:20`, `Walking 1:20–3:00`, with times measured from the start of the log. Use `--manifest` instead of a file to run every capture in `ml/captures.csv` and see ✓/✗ against its label. An empty, unreadable or too-short log prints a one-line error.

Limits: only Still vs Walking, only the old ESP-IDF log format, and so far it is no better than the simple motion rule.

### Importing a log and reviewing it

The app's **Import & review** screen (sidebar, the upload-arrow icon above
Settings) runs the same analysis as `predict_capture` on a saved watch log
and keeps the result as a session, so the Dashboard, Sessions, summaries
and the Ask bar work on real recordings.

1. **Choose file…** and pick the log. Then pick **both sensor ranges**
   (Accelerometer and Gyroscope) -- there's no default; for every log so
   far that's ±2 g and ±250 °/s. Nothing is analysed until both are set.
2. Fill in the wearer (required), wrist, orientation, uploaded by and
   notes. The label is optional ("unlabeled" by default).
3. Check the review: a timeline (gaps are pauses or the trimmed 5 s at
   each end), the segments, counts per class, mean confidence and, if the
   sensor hit its limits, a clipping warning.
4. **Session start** is prefilled with the file's modified time minus the
   log's length. **Set to now** makes it end now -- or, if that would
   overlap an existing session, moves it to end 1 minute before it (and
   says so). A warning shows if the start is outside the Dashboard's last
   7 days, or if a start you typed overlaps a session.
5. **Import.** It's all or nothing: the raw file goes to
   `HeartWatch/test/captures/<YYYYMMDD-HHMMSS>_<wearer>_<sha8>.txt`, a row
   goes to `HeartWatch/test/captures/imports.csv`, and a session (raw
   counts, heart rate at most once a second, the model's predictions) goes
   into the database. The same file can't be imported twice (checked by
   SHA-256 against `imports.csv` and `ml/captures.csv`).

Things to know:
- **Commit an imported file and its `imports.csv` row together** -- a row
  whose file isn't in git breaks `predict_capture --manifest` on that
  manifest for everyone else. The tracked `ml/captures.csv` is never
  written by the app.
- Imports are **always `use=exclude`**, labeled or not: an import can never
  change the next trained model. Adding one to training is a manual edit
  of `ml/captures.csv`.
- Sitting and Standing both show as **Still**. Running shows as Walking
  until the sensor is set to ±8 g.
- Earlier imports are listed under **Previous imports**; clicking one
  rebuilds its review from the database without running the model again.
- `HEARTWATCH_CAPTURES_DIR` moves the captures folder (it must stay inside
  the repo); `HEARTWATCH_MANIFEST_PATH` points the duplicate check at a
  different tracked manifest.

#### Demo prep (a separate demo database)

Never point `HEARTWATCH_DB_PATH` at `heartwatchapp/data/heartwatch.db`;
the demo gets its own copy of the repo and its own database.

1. Copy the repo (no `.git`, venvs or databases) to a durable folder:
   ```
   mkdir -p ~/HeartWatchDemo
   rsync -a --exclude .git --exclude .venv --exclude __pycache__ --exclude .pio \
     --exclude 'heartwatch.db*' --exclude 'ml/runs' ./ ~/HeartWatchDemo/repo/
   head -1 heartwatchapp/ml/captures.csv > ~/HeartWatchDemo/standin_captures.csv
   ```
2. Launch from the copy, with the demo database and the header-only
   stand-in manifest (so files already in `ml/captures.csv` can be
   imported for the demo), using the repo's venv:
   ```
   cd ~/HeartWatchDemo/repo && \
   HEARTWATCH_DB_PATH=~/HeartWatchDemo/demo.db \
   HEARTWATCH_MANIFEST_PATH=~/HeartWatchDemo/standin_captures.csv \
   /path/to/HeartWatch/heartwatchapp/.venv/bin/python -B -m heartwatchapp.main
   ```
   Run it from the copy's folder: that's what makes Python use the copy's
   code. Don't use `run.sh` there (it would create a venv in the copy).
3. Import the demo recordings (the stand → walk → stand capture, plus Bobby's
   files) within 7 days of the demo, with **Set to now**, one after
   another -- each one is placed before the previous so none overlap.
   **Leave `Running.txt` out of the demo database**: its heart rate is noise.
4. To start over: quit the app, delete `~/HeartWatchDemo/demo.db*` and
   `~/HeartWatchDemo/repo/HeartWatch/test/captures/`, and import again.
5. Summaries are plain by default; `HEARTWATCH_SUMMARY_MODE=llm` uses the
   local model if Ollama is running.

## Where numbers come from

Every number the app shows -- the Dashboard's cards, bars and donut, the
Sessions table's Avg/Peak BPM, and the session summary -- is computed by
one function in `data/stats.py`, and fetched through `data/queries.py`
(`run()` with a `MetricRequest`, plus `activity_breakdown()` and the two
session lists). **SQL may filter, order, join and `COUNT(*)` rows; it never
does the arithmetic.** `tests/test_queries.py` scans `data/queries.py`,
`data/db.py`, `ui/` and `ask/` and fails on `AVG(`, `SUM(`, `MAX(` or `MIN(` in SQL.
That's what keeps the Dashboard and the summary from ever disagreeing. The
AI bar (`ask/`, also scanned) answers through the same `run()`.

- **Average heart rate** is the simple mean of the measured samples: add
  up the readings, divide by how many. Gaps (sensor dropouts) are left
  out, never filled in. Across several sessions the samples are pooled, so
  every sample counts once (the same answer as SQL's `AVG(bpm)`).
- **Time per activity** comes from the prediction window rule in
  `stats._activity_segments()` (each prediction owns the 5 s before it),
  worked out per session and then added up, so no window crosses from one
  session into another.
- **Which sessions a range covers:** a session belongs to "Today", "Last 7
  days" or "Last 30 days" if it *started* in that range, and then all of
  its samples count; a session that runs past midnight counts on the day it
  started. Days are local calendar days (7 days = today plus the 6 before
  it, from local midnight), so the Dashboard and the Sessions filter mean
  the same thing. Sessions still recording are left out of the Dashboard
  until they end; the Sessions table lists them.
- **Simulated predictions:** until milestone 6 every prediction comes from
  the dummy classifier (`model_version "demo-dummy"`). When any of the
  breakdown's time does, the Dashboard says so under it: *"Activity times
  are from simulated predictions."*

## Development notes

Things we learned the hard way while building the AI summaries. Read this
before touching `llm/` or the database.

| Don't | Do instead |
|---|---|
| Quit Ollama with `osascript` or force-kill it | Point a client at a dead port (`127.0.0.1:9`) to simulate Ollama being down, or quit the menu-bar app by hand, run `ollama serve` in a terminal, and Ctrl-C it |
| Reuse the module-level `AsyncClient` across several `asyncio.run()` calls | Keep live-model work inside one `asyncio.run()`, and run Qt checks in a separate process. The client is tied to its event loop. |
| Catch only `httpx.RequestError` for "Ollama down" | Catch `CONNECTION_ERRORS` (includes built-in `ConnectionError`) |
| Check numbers as substrings in tests ("134" contains "4") | Compare digit tokens from `re.findall(r"\d+")` |
| Open the real DB from scripts, even with `mode=ro` (it still changes `-shm`) | Build a fresh DB; if a copy is truly needed, copy the files at the filesystem level and open only the copy. |
| Use pytest | It isn't installed. Use stdlib `unittest`. |
| Update test expectations by copying new outputs | Recompute expected values by hand from the rule being tested |
| Let the model's reply reach the screen, even "just the numbers" | Parse it into a form (`ask/llm_parser.py`), check it, answer with `run()` and a Python template |
| Trust `gemma3:1b` to leave a field empty | It invents activities and answers off-topic questions; keep the keyword parser first and the health check before both |
| Ping Ollama with a chat request to see if it's up | Use `list` (`health_check()`): a chat loads the model into memory |
| Pass `keep_alive=-1` to keep the model warm | Use Ollama's default (5 min) and preload on focus at most once per period (`ui/ai_bar.py`) |
| Tune the keyword parser on the held-out questions | Tune on `eval/ask_questions_dev.jsonl` only |
| Trust an activity or time period the AI returns | Every activity or range the AI returns must appear in the question; never trust the model's guesses (`ask/evidence.py`) |
| Create a session when the app launches | Sessions start only from Start (`recording/controller.py`); the Live Monitor previews without saving |
| Run two copies of the app on the same database | Run one. Crash recovery at launch closes every unfinished session, so a second copy would close the first one's live recording |
| Use `path=db.DB_PATH` as a default argument (fixed at import, so patching `db.DB_PATH` misses it) | Default to `None` and resolve at call time, as `data/db.py` does; tests patch `db.DB_PATH` (`tests/test_db_path.py`) |

**Summary mode.** `HEARTWATCH_SUMMARY_MODE=plain` (the default) shows the
app's own summary; `llm` brings back the AI path. Plain is the default
because it was correct every time in the side-by-side test, while about
half of the AI summaries that passed validation still said something false.

**Prediction windows.** An activity prediction's timestamp marks the *end*
of the 5-second window of sensor data it was computed from, and it owns
the half-open interval before it: a prediction at `t` covers
`[max(t_prev, t - 5 s), t)`. So a heart-rate sample at exactly a
transition belongs to the new activity, a missing prediction leaves its 5
seconds unattributed, and nothing after the last prediction counts toward
any activity. The rule lives in `data/stats.py` (`PREDICTION_WINDOW_MS`,
`PREDICTION_TIMESTAMP_MARKS`, `_activity_segments()`); every data generator
already stamps predictions this way.

**Evaluating the AI summaries.** From the repo root, with Ollama running:

```bash
python -m heartwatchapp.scripts.eval_summaries --runs 10   # --seed-base 0 --data-seed 0 by default
```

It builds the demo session from `--data-seed` on a throwaway database (the
real one is never opened), asks the model for `--runs` summaries with the
app's exact prompt and options plus Ollama seed `--seed-base + i` for run
`i`, and runs each reply through the app's checks. Results go to
`heartwatchapp/eval_results/<YYYYMMDD-HHMMSS>/` (gitignored): `runs.jsonl`
(one line per run), `meta.json` (model digest, Ollama version, options,
facts sent, plain fallback), and `summary.md` (a table with two empty
columns to label by hand). With fixed seeds `gemma3:1b`'s replies are
byte-identical, so running it again with the same arguments reproduces
the same replies.

`--db PATH` keeps the throwaway database somewhere you choose instead of a
temporary folder. Like the demo script, it won't replace a file that's
already there: it stops with exit code 2 and leaves the file alone unless
you add `--overwrite`, which deletes that file (and any `-wal` / `-shm` /
`-journal` next to it) before building. The default temporary folder is
always new, so it never needs `--overwrite`.

**Ollama facts.** Ollama runs from the macOS menu-bar app. It unloads the
model after 5 idle minutes by default, so the first request after that
takes about 3 s instead of about 1 s.

**Ollama restarts are handled.** Stopping and restarting Ollama while the
app was open was checked by hand on September 30, 2026 (`llm` mode, demo
session, `ollama serve` in a terminal), and the app recovered without a
relaunch.

## Layout

```
heartwatchapp/
├── main.py              app entry point (crash recovery at launch, quit order)
├── config.py            environment-variable settings (HEARTWATCH_DB_PATH, HEARTWATCH_SUMMARY_MODE, HEARTWATCH_ASK_MODE, HEARTWATCH_ASK_DEV)
├── ui/
│   ├── main_window.py   QMainWindow shell (sidebar · topbar · stack · AI bar)
│   ├── sidebar.py       64px icon-only nav (QToolButton + QButtonGroup)
│   ├── topbar.py        52px section title / status / connection + battery
│   ├── theme.py         design tokens + QSS (light/dark, no scattered hex)
│   ├── widgets.py       Card, MetricCard, Badge, Divider, PlaceholderState
│   ├── charts.py        Matplotlib DonutChart + scrolling LiveHRChart
│   ├── dashboard.py     Section 1 — metric cards, activity breakdown, sessions (all via data/queries.py)
│   ├── live_monitor.py  Section 2 — Start/Stop row + live HR + activity badge + IMU axes (display only)
│   ├── sessions.py      Section 3 — sessions list + SessionDetailDialog (chart, summary)
│   ├── ml_view.py       Section 4 — stub (pipeline summary + matrix placeholder)
│   ├── settings.py      Section 5 — stub (placeholder controls, theme toggle)
│   ├── ai_bar.py        "Ask about your data" bar (rules answers at once; AI answers via LlmWorker)
│   └── pending_request.py  waits for one background reply at a time, with a timeout
├── sources/
│   ├── base.py          DataSource interface + reading types (no Qt, no asyncio)
│   └── dummy.py         DummySource: the fake HR / IMU / activity data until the real watch
├── recording/
│   └── controller.py    RecordingController: preview vs recording, starts and ends sessions
├── data/
│   ├── db.py            SQLite connection + schema + writes and plain row reads + crash recovery
│   ├── queries.py       the one query layer: MetricRequest, run(), ranges, breakdown, session lists
│   └── stats.py         every metric (average/peak HR, time per activity, totals) + session summaries
├── ask/                 the AI bar's question pipeline (no Qt)
│   ├── vocab.py         metrics, activities, ranges and synonyms -- one source
│   ├── typos.py         typo correction (difflib), before everything else
│   ├── guard.py         health/advice check, before any parser (typos too)
│   ├── rules.py         keyword parser
│   ├── llm_parser.py    JSON schema + checks for the model's form
│   ├── evidence.py      drops any activity/range/intent the question doesn't back
│   ├── parse_result.py  ParseResult, shared by both parsers
│   ├── pipeline.py      typos -> guard -> rules -> (AI -> evidence) -> normalize -> run -> answer
│   ├── answers.py       every sentence the bar shows
│   ├── suggest.py       clickable example questions (all answerable without the AI)
│   └── devlog.py        HEARTWATCH_ASK_DEV marker and local question log
├── eval/
│   └── ask_questions_dev.jsonl  dev questions for scripts/eval_ask.py
├── llm/
│   ├── client.py        the only app module that imports `ollama`
│   ├── prompts.py       system prompts + session-summary and question-parser prompt text
│   ├── validate.py      checks every generated summary before it's shown
│   └── worker.py        Qt-thread bridge (sends checked replies to the GUI)
├── ml/
│   ├── spec.py          every pipeline number (10 Hz, 50-sample window, trim, normalization)
│   ├── recording.py     capture logs / watch log dumps / DB sessions -> Recording in g and deg/s
│   ├── captures.csv     the capture manifest: label, wearer, firmware, ranges, train/exclude
│   ├── manifest.py      reads and checks captures.csv; loads a row as a Recording
│   ├── preprocess.py    resample -> trim -> windows -> normalize (prepare()), per segment
│   ├── inference.py     ActivityClassifier (LiteRT), metadata checks; CLASSES
│   ├── check_model.py   LiteRT-vs-Keras parity and timing, app venv
│   ├── tools/
│   │   └── predict_capture.py  run the exported model over a capture or the manifest, app venv
│   └── training/        own venv: dataset, baselines, folds, train (v0), train_v1, export, report,
│                        input_variants + experiment_inputs (the input experiment)
├── scripts/
│   ├── benchmark_ollama.py  standalone viability check, run by hand
│   ├── demo_db.py           builds the demo session on a fresh DB (shared by the two below)
│   ├── demo_session.py      launch the app on a fresh demo DB with a data-rich session
│   ├── eval_summaries.py    repeatable AI-summary evaluation (writes eval_results/)
│   └── eval_ask.py          repeatable ask-bar parser evaluation (writes eval_results/ask-*)
└── tests/
    ├── test_stats.py          unit tests for data/stats.py (no live Ollama needed)
    ├── test_validate.py       unit tests for llm/validate.py (no live Ollama needed)
    ├── test_demo_session.py   demo tooling: real-DB guard, demo facts, seeded predictions
    ├── test_demo_db_fresh.py  demo DB never touches the real DB's files (fake real DB, live WAL)
    ├── test_summary_mode.py   HEARTWATCH_SUMMARY_MODE and the dialog's two paths
    ├── test_queries.py        query layer + metric functions, ranges, no-SQL-arithmetic guard
    ├── test_dashboard_view.py Dashboard widget offscreen: cards match run(), caption, empty states
    ├── test_eval_summaries.py eval script's pure parts (no live Ollama needed)
    ├── test_ask_vocab.py      one source of words; guard never blocks a supported phrase
    ├── test_ask_rules.py      keyword parser: accepts, deferrals, unsupported
    ├── test_ask_pipeline.py   metric x activity table, modes, range override, AI parser (mocked)
    ├── test_ask_answers.py    every answer template and fixed reply; numbers and words checked
    ├── test_ask_v11.py        typos, guard with typos, evidence check, summary, breakdown, suggestions
    ├── test_ask_regressions.py  the v1 wrong answers (each failed on ask-v1)
    ├── test_eval_ask.py       ask eval: real-DB refusal, scoring, rules-mode run
    ├── test_ai_bar.py         AI bar offscreen: answers, stale replies, timeout, preload
    ├── test_db_path.py        DB path defaults follow a patched db.DB_PATH; main window leaves the real DB alone
    ├── test_ml_pipeline.py    activity model: spec, parsers (legacy + log dump), resampling, windows, DB skew, guards, LiteRT parity
    ├── test_ml_v1.py          end-of-log rows, clipping, explicit ranges, manifest, whole-file folds, train_v1 (stubbed), predict tool
    ├── test_ml_inputs.py      input experiment: transforms, Still/Walking map, folds, success rule, run (stubbed)
    ├── test_recording.py      Start/Stop recording: nothing at launch, labels, windows, crash recovery, quit, theme
    └── test_sources.py        sources/base.py stays Qt- and asyncio-free; DummySource schedule and values
```

## Build status

| # | Milestone | State |
|---|---|---|
| 1 | App shell (window, sidebar, topbar, stack, AI bar) | done |
| 2 | Dashboard — cards / bars / donut / sessions (demo data) | done |
| 3 | Live Monitor — dummy sine HR + IMU axes + dummy activity predictions (`model_version "demo-dummy"`) until milestone 6; preview, Start/Stop recording with an optional activity label, crash recovery | done |
| 4 | "Ask about your data" bar — keyword parser + local model (gemma3:1b) fill a form; Python answers via `data/queries.py` | done (v1.1: typos, session summary, activity breakdown, evidence check, suggestions; see Known limitations) |
| 5 | SQLite integration (replace demo data) | done for the Dashboard, Sessions and the AI bar (all through `data/queries.py`); the Live Monitor saves only what you record, from a swappable data source (`sources/`), still dummy data |
| 6 | BLE stream from ESP32-S3 + real TFLite inference | BLE not started; the v2 activity model runs on imported watch logs in Import & review (see Activity model); the Live Monitor still uses the demo generator |
| — | Session summaries | done — plain (Python-written) by default; AI phrasing via Ollama / gemma3:1b with `HEARTWATCH_SUMMARY_MODE=llm`, degrades to the plain summary otherwise |

The Dashboard, Sessions and AI bar read the SQLite database. The Live Monitor's
values come from `DummySource` until step 6 swaps in the real watch, and every
activity prediction is from the dummy classifier (`model_version "demo-dummy"`)
until then. Only sessions recorded with Start/Stop are saved.
