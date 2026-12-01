# Activity model

The activity model looks at 5-second stretches of the watch's motion sensor
and guesses what the wearer was doing. The model in use, v2
(`har-cnn-v2-magnitude`), is a small 1D CNN that sees only **how hard the
wrist moves and turns** (not which way it's tilted) and answers **Still**
(sitting or standing) or **Walking**. It runs on the computer through
LiteRT, in the app's **Import & review** screen and in `predict_capture`.
This page has the rules the pipeline follows, how captures are added, how
models are scored, the watch's log dump, and how to reproduce older models.

Back to the [README](../README.md#activity-model). The history and every
experiment's numbers are in the [devlog](devlog/README.md) (ML_p1–ML_p5).

## The rule

All numbers are in `ml/spec.py`.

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
   50% overlap; predictions in the app don't overlap (one every 5 s).
5. **Normalize** with fixed constants: accel ÷ 4 g, gyro ÷ 500 °/s. Gravity
   is kept. Heart rate isn't used.

`preprocess.prepare()` runs steps 2–5. It is the only entry point, for
training and the app alike, and gives windows of shape `(1, 50, 6)` (six
channels: ax, ay, az, gx, gy, gz). The v2 model then applies its input
transform, `magnitude` (`ml/transforms.py`, the one copy shared by training
and the app): only the size of the motion and of the rotation, so its
input is `(1, 50, 2)`.

## What the app checks when it loads a model

`ActivityClassifier.load()` (`ml/inference.py`) refuses a model whose
metadata (`model_meta.json`) differs from `ml/spec.py` in rate, window,
channels or normalization, or that has no `model_version`. It checks the
classes against the app's four (Sitting, Walking, Standing, Running) only
for a model with no input transform (v0, v1); a model with an input
transform, like v2, brings its own classes and a `label_map` (v2: Sitting
and Standing → Still, Walking → Walking), and those are checked for
consistency instead. `tests/test_ml_pipeline.py` covers this, and skips the
LiteRT parity check when no model has been exported.

## Adding a capture

Put the file in `HeartWatch/test/` and add one row to
`heartwatchapp/ml/captures.csv`: the activity (`label`, one of Sitting,
Walking, Standing, Running), who wore the watch (`wearer`), the wrist and
orientation (`unknown` is fine until someone checks), who uploaded it and
in which commit, the firmware, the sensor ranges it was recorded at
(`accel_range_g`, `gyro_range_dps`), `use` (`train`, or `exclude` to keep
it out of training) and any `notes`. The label comes from this row, never
from the file name. If the file name itself names an activity
(`Standing.txt`), the two must agree, or loading stops with an error
naming both. `ml/manifest.py` checks every row when it loads.

Training reads only this manifest. Sessions recorded in the app (Live
Monitor) and imported logs are never used for training; an import is
always `use=exclude` (see [Import & review in
detail](#import--review-in-detail)).

## The end-of-log marker

Bobby's firmware writes one reading with all six values 0 at every pause
and at the end of a recording (`main`'s firmware writes it when a log is
stopped). A real watch at rest always reads about 1 g, so
this can't be a real reading. The parsers drop it, count it
(`meta["eol_rows"]`), and treat it as a **break**: the recording is cut
there into segments, each segment gets its own 5 s trim at both ends, and
no 5-second window ever mixes data from before and after a pause. A file
with no markers gives exactly the same windows as before.

## Clipping

While reading, each capture counts raw readings that hit the sensor's
limits (within 10 counts of ±32768), per axis, before the 100 ms averaging
hides them. 1% of rows or more clipped is flagged
(`spec.CLIP_WARN_FRACTION`). It's report-only: the manifest's `use` column
decides what's excluded (Running.txt clips in 24.3% of rows).

## Why we score by holding out whole files

Neighbouring windows from the same recording look almost the same, so if
training and test windows are shuffled together, a model can score well
just by recognising the recording, for example by how the watch was
tilted. So every score holds out a whole file: train on all the other
files, test on the hidden one (one fold per file). For Standing vs Walking
(and Still vs Walking) we also hold out a whole person (train on Dylan,
test on Bobby, and the other way round). The CNN is trained three times per
fold (seeds 0, 1, 2), and we report the average and the worst next to
three simple rules fitted on the same training files:
always-guess-the-majority, a motion threshold, and tilt-only. A file that's
the only one of its activity (BobbySitting.txt today) can't be held out,
so its fold says "can't test" and isn't scored.

## The v2 model and its pass rule

`train_v2_magnitude` (training venv; command in the
[README](../README.md#activity-model)) maps the `train` files to Still
(Standing + Sitting) and Walking, scores the `magnitude` input on held-out
files and held-out wearers, and exports only if it passes a rule fixed in
advance: on **both** held-out files and held-out wearers, the mean over 3
seeds is at least the motion rule minus 5 percentage points, the worst seed
at least the motion rule minus 10, and the mean at least tilt-only plus 20.

On PASS it archives the current model first, to
`ml/models/archive/<its version>/` (or `archive/<version>-<its
commit[:7]>/` when re-exporting the same version; an identical existing
copy is reused, and a different one stops the run before anything is
written), then trains one final model on every `train` file with seed 0
and writes `har_cnn.tflite`, `model_meta.json` and `parity.npz` to
`ml/models/`. On FAIL, `ml/models/` isn't touched. Either way it writes
`ml/runs/<timestamp>-v2/report.md` and `scores.json`. Re-exported at commit
`b978fd4`, it gave a byte-identical `har_cnn.tflite`.

`model_meta.json` records the classes, rate, window, normalization, input
transform, label map, the manifest's and captures' SHA-256s, the fold
results, the pass rule, the seeds, the git commit (and whether the tree
was clean), the converter path used, and the training venv's full
`pip freeze`.

**Scores** (held out; every seed scored the same): 158/160 windows on
held-out files and 160/160 on held-out wearers, about as well as the motion threshold
(159/160 on both). With only Still vs Walking, the data can't show the
network adds anything beyond the rule. Details: (devlog: ML_p3 §7).

**Limits:** Sitting and Standing both show as **Still**. **Running shows as
Walking: the model has no Running class yet. That needs recordings at ±8 g
and a new model.** It reads only the old ESP-IDF log format (below).

## Experiment: inputs without the wrist angle

v1 learned which way the watch was turned, not how the wrist moved. This
experiment compared four inputs (`ml/training/input_variants.py`: `raw`,
`centered`, `magnitude`, `rotation_aug`) on Still vs Walking against the
same baselines and a success rule fixed in advance; `magnitude` passed and
became v2. It's training code only: nothing is exported.

```bash
heartwatchapp/ml/training/.venv/bin/python -B -m heartwatchapp.ml.training.experiment_inputs --folds-only   # folds + window counts; trains nothing
heartwatchapp/ml/training/.venv/bin/python -B -m heartwatchapp.ml.training.experiment_inputs
```

Results go to `ml/runs/<timestamp>-inputs/report.md` and `scores.json`.
The full results are in (devlog: ML_p3 §7).

## Reading a watch log dump

The current firmware on `main` records into the watch's memory and prints
the recording over USB serial on request, one line per reading:

```
I (52310) esp: log0: ax: 4612, ay: -13240, az: -2848, gx: 2811, gy: 120, gz: -5, heartrate: 54
```

On `main`'s firmware (`HeartWatch/src/main.c`):

- **Button 2** starts a log. **Button 2 again** adds the end-of-log row and
  stops.
- **Button 1** wakes the display; **button 1 again within 7 s** prints the
  dump. (While a log is running, button 1 only turns the display on or
  off.)

> **Dumping, or starting a new log, clears the watch's memory.** Start the
> serial logger before you press, or the recording is lost.

`origin/final-integration` uses a different button scheme (single, double
and triple presses with a menu), so check the firmware branch you flashed.

To save a dump, open a serial monitor that logs to a file (for example
`pio device monitor -b 115200 | tee Walking_20261110_01.txt`), then press
button 1 twice, wait until the lines stop, and close it. Boot messages and
other log lines in the file are fine; they're skipped and counted. One
recording per file: a dump printed twice into the same file is refused.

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

**This is a Python API only.** Import & review and `predict_capture` can't
read this format yet (they read only the old ESP-IDF log format), and
`from_log_dump` has only been tested on synthetic dumps, never on a real
one.

## Import & review in detail

The steps are in the [README](../README.md#import--review). The details:

- **Sensor ranges** (Accelerometer and Gyroscope) have no default;
  nothing is analysed until both are set. For every log so far that's ±2 g
  and ±250 °/s.
- **Details:** the wearer is required; wrist, orientation, uploaded by and
  notes are filled in too. The label is optional ("unlabeled" by default).
- **The review** shows a timeline (gaps are pauses or the trimmed 5 s at
  each end), the segments, counts per class, mean confidence and, if the
  sensor hit its limits, a clipping warning.
- **Session start** is prefilled with the file's modified time minus the
  log's length. **Set to now** makes it end now -- or, if that would
  overlap an existing session, moves it to end 1 minute before it (and
  says so). A warning shows if the start is outside the Dashboard's last
  7 days, or if a start you typed overlaps a session.
- **Import is all or nothing:** the raw file goes to
  `HeartWatch/test/captures/<YYYYMMDD-HHMMSS>_<wearer>_<sha8>.txt`, a row
  goes to `HeartWatch/test/captures/imports.csv`, and a session (raw
  counts, heart rate at most once a second, the model's predictions,
  tagged with its `model_version`) goes into the database.
- **Duplicates are refused:** the same file can't be imported twice
  (checked by SHA-256 against `imports.csv` and `ml/captures.csv`).
- Imports are **always `use=exclude`**, labeled or not: an import can
  never change the next trained model. Adding one to training is a manual
  edit of `ml/captures.csv`. The tracked `ml/captures.csv` is never
  written by the app.
- **Commit an imported file and its `imports.csv` row together** -- a row
  whose file isn't in git breaks `predict_capture --manifest` on that
  manifest for everyone else.
- Earlier imports are listed under **Previous imports**; clicking one
  rebuilds its review from the database without running the model again.
- `HEARTWATCH_CAPTURES_DIR` moves the captures folder (it must stay inside
  the repo); `HEARTWATCH_MANIFEST_PATH` points the duplicate check at a
  different tracked manifest.

## Older models (reproducing v0/v1)

> **Warning: these commands replace the committed v2 model.** Both write
> `har_cnn.tflite`, `model_meta.json` and `parity.npz` into `ml/models/`,
> which are tracked in git.
> - `ml.training.train` (v0) overwrites them **with no archive**.
> - `ml.training.train_v1` first copies the current model (v2) into
>   `ml/models/archive/<its version>/` (only if that folder doesn't exist
>   yet; nothing there is overwritten or deleted), then overwrites them.
>
> In both cases, `git checkout -- heartwatchapp/ml/models` (from the repo
> root) restores the committed v2.

**v0** was a plumbing test, not an accuracy result: about 2.7 minutes of
data, from one person, with one recording each of two activities
(`HeartWatch/test/Standing.txt`, `HeartWatch/test/Walking.txt`). It learned
the wrist angle rather than the motion (it calls every Running and every
new Walking window "Standing"). It splits each recording by time (first
70% train, a one-window gap, then test), scores the three baselines,
trains the CNN on the training windows only, and writes the three model
files plus `ml/runs/<timestamp>/report.md` (window counts, baseline and CNN
scores each with its raw window count, confusion matrices and model size).

```bash
heartwatchapp/ml/training/.venv/bin/python -m heartwatchapp.ml.training.train
```

**v1** added Bobby's captures, the manifest and whole-file scoring, with
the four classes. It learned the tilt too (0/136 on held-out windows; see
(devlog: ML_p3 §5)). The full run
archives the current model as above, runs every fold, trains the final
`har-cnn-v1` on all `train` files, exports it, and writes
`ml/runs/<timestamp>/report.md` and `scores.json`; its `model_meta.json`
also records the manifest's SHA-256, the files and labels used, window
counts per class, the fold results, the seeds, and the git commit (and
whether the tree was clean). `--folds-only` prints window counts per fold
and trains nothing.

```bash
heartwatchapp/ml/training/.venv/bin/python -B -m heartwatchapp.ml.training.train_v1 --folds-only   # window counts per fold; trains nothing
heartwatchapp/ml/training/.venv/bin/python -B -m heartwatchapp.ml.training.train_v1
```

v0's results are in (devlog: ML_p1 §6).
