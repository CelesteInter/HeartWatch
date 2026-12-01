# Devlog

How the host app got to where it is: one write-up per working session,
with the decisions, the experiments and their numbers, and what was learned.
These are history. For how the app behaves **today**, read the
[README](../../README.md) and the topic pages in [docs/](../).

The full write-ups are kept outside the repo; ask Dylan for one.

**Where the docs disagree, the newest one wins.** Several later docs have a
"Corrections to earlier docs" section (Ollama_p7, Ollama_p8, ML_p1, ML_p3);
read it before relying on an older doc. Most docs from Ollama_p4 on start
with a TL;DR.

## App, database and AI

| File | Date | Summary |
|---|---|---|
| GUI_p1 | Sep 7, 2026 | Design of the desktop app: five sections, the look, the Ask bar as a data query layer; first build (steps 1–3). |
| SQL_p2 | Sep 13, 2026 | The SQLite database: normalized tables plus the `samples_flat` view, raw sensor counts with per-session scales, one writer thread. |
| Ollama_p3 | Sep 18, 2026 | Local AI summaries with `gemma3:1b` via Ollama: "Python computes, the model phrases"; benchmark on the M2 MacBook Air. |
| Ollama_p4 | Sep 29, 2026 | Grounded summaries and reply checks; about half of AI summaries that passed still said something false, so the plain summary should win. |
| Ollama_p5 | Oct 6, 2026 | Plain summaries by default, the prediction-window fix (each prediction owns the 5 s before it), a reproducible summary eval. |
| Ollama_p6 | Oct 8, 2026 | The demo database never touches the real one; `--from-real`, `--overwrite` and the real-DB guard. |
| Ollama_p7 | Oct 16, 2026 | Milestone 5: one source for every number (`data/queries.py` + `data/stats.py`, no arithmetic in SQL); local calendar days. |
| Ollama_p8 | Oct 16, 2026 | The "Ask about your data" bar v1: the AI fills a form, Python answers; health guard; eval experiments 1–3. |
| Ollama_p9 | Oct 27, 2026 | Ask bar v1.1: typos, natural replies, session summary and breakdown, the evidence check, suggestions; v1.1 eval. |
| Ollama_p10 | Nov 3, 2026 | Start/Stop recording with preview, crash recovery, the swappable data source; the USB serial plan. |

## Activity model

| File | Date | Summary |
|---|---|---|
| ML_p1 | Nov 3, 2026 | The model pipeline end to end (v0): a plumbing test on two recordings, not an accuracy result; the database-writer failure fix. |
| ML_p2 | Nov 17–22, 2026 | Running.txt clips at ±2 g, no firmware sets the sensor range, and v0 learned wrist tilt, not motion. |
| ML_p3 | Nov 22–23, 2026 | Bobby's captures, v1 (0/136 on held-out windows: it learned tilt), and the input experiment: `magnitude` gets 158/160 and 160/160, tying the motion rule. |
| ML_p4 | Nov 23–24, 2026 | The v2 model (`har-cnn-v2-magnitude`, Still/Walking) exported after passing a rule fixed in advance (158/160 held-out files, 160/160 held-out wearers); `predict_capture` prints a timeline; the capture manifest as the data catalog; the serial-reader plan. |
| ML_p5 | Nov 30, 2026 | The v2 model committed to the repo (a byte-identical re-export at `b978fd4`); the Import & review screen for saved watch logs; Still in the UI; the plan for the Dec 11 demo. |
