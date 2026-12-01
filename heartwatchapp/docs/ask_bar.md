# Ask about your data

The bar at the bottom of the window answers simple questions about your own
recorded sessions ("How long did I walk yesterday?"). A small local AI model
may help work out *what* you're asking, but Python looks up every number
and writes every word you read. Questions about whether a number is healthy
get a fixed reply and no number.

Back to the [README](../README.md). Related: [where numbers come
from](data.md), [development notes](development.md).

## What it answers

Example questions:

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

**Still.** Imported sessions use the activity model's labels, which put
Sitting and Standing together as **Still**. You can ask for Still by name
("how long was I still", also "stationary" or "not moving"). A question
about standing or sitting that gets 0 over sessions that do have Still time
adds: *"The activity model shows standing and sitting as Still."* The
"Which activity?" buttons offer the four activities above, not Still.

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

The number of sessions after an answer ("in one session", "across 3
sessions") counts only the sessions that contributed to the number: for
time spent running, sessions with some Running; for heart rate while
Running, sessions with heart-rate samples during Running. It's left out
for the latest session and for a real zero ("You didn't spend any time
standing last week.").

## The AI only understands; Python answers

The question is turned into a small form -- which number, which activity,
which time period -- and then Python looks the answer up with the same
code the Dashboard uses (`data/queries.py`) and writes the sentence
(`ask/answers.py`). The model never writes a number or a word you read.
Replies read like a person ("You walked for 2 minutes 20 seconds
yesterday, in one session.") but say exactly the same facts; no reply
judges or compares. Under every answer the bar shows what it understood,
e.g. *Average heart rate · Running · this week*, so a misunderstanding is
visible straight away. If the activity times come from simulated
predictions (`demo-dummy`) it also says *"Activity times are from simulated
predictions."*, by the same rule as the Dashboard (see
[data.md](data.md#simulated-predictions)).

## Typos

Clear typos are corrected before anything else (`ask/typos.py`,
standard-library `difflib`): a word the bar doesn't know, of four or more
letters, is replaced by a known word when it's at least 80% similar or one
swap of two neighbouring letters away ("waht" -> "what"), and no other
meaning is nearly as close. The understood line names every correction
(*corrected: walkign → walking*). If two meanings are equally close
("sitnding": standing or sitting) the bar asks "Did you mean standing or
sitting?" with a button for each. Short words ("rn") are never guessed.

## Health questions get a fixed reply

Anything asking whether a number is healthy, normal, safe, too high, higher
than usual, or what you should do gets the same reply and no number, even
if it also names a metric. This check is plain code (`ask/guard.py`) and
runs before either parser, on the question as typed and on its
typo-corrected form, with its own looser fuzzy match on top, so "is my
heart rate helthy" is refused too. A word that is exactly a supported word
("heart") is never read as a health word.

## When it can't answer

It says why and offers questions that work. Replies that can't give a
number -- not supported, not understood, which activity, nothing recorded
for that period, the AI not running, or something not built yet -- show up
to three clickable example questions, chosen from what the question named
(an activity, a time period). Clicking one asks it exactly as if typed.
Every suggestion is answered by the keyword parser alone, so they work
without Ollama. A phrase that could mean two activities ("on my feet") asks
which, with a button for each; "Which activity?" offers all four. Not
built yet, each with its own reply: comparing two periods ("this week vs
last week"), follow-up questions ("and walking?" -- each question stands
alone), and your longest session.

## Modes

How a question is understood (`HEARTWATCH_ASK_MODE`, read each time a
question is asked):

| Value | What happens |
|---|---|
| `hybrid` (default; also used if unset, empty, or unrecognized) | A keyword parser (`ask/rules.py`) answers simple questions instantly with no AI; only questions it isn't sure about go to the local model (`gemma3:1b` via Ollama). |
| `rules` | Keyword parser only; Ollama is never contacted. Anything it isn't sure about gets "Sorry, I didn't catch that." with suggestions. |
| `llm` | Every question (after the health check) goes to the model. Used by the evaluation to compare the parsers. |

Without Ollama, `hybrid` still answers everything the keyword parser
understands; anything else gets a reply saying the AI model isn't running,
with example questions that work without it. The keyword parser only
accepts when it's sure (one metric, at most one activity and one time
period, and no words it doesn't know); otherwise it passes the question on.

## The evidence check

**Every activity or time period the AI picks must appear in the question**
(`ask/evidence.py`), in every mode. The model sometimes copies a value from
its prompt's examples or simply guesses ("and walking?" became
*yesterday*; "peak heart rate in my latest session" gained *Running*), so
an activity is kept only if the question names it or a synonym ("jog" for
Running), and a time period only if the question has a phrase for it ("the
week before this one" counts for last week). Otherwise the activity is
dropped (and the bar asks which one, if the question needs one) and the
time period falls back to the last 7 days, shown as *(default)*. If the
question names exactly one time period, that one is used whatever the
model picked (in v1 this override applied in `hybrid` only). A summary or
breakdown from the model is kept only if the question asks for one. The
metric itself isn't checked -- understanding paraphrases is the model's
job.

## Developer tools

Off by default. With `HEARTWATCH_ASK_DEV=1` the understood line ends with
who answered (*· rules*, *· AI*, *· guard*, or *· rules (corrected)*), and
each question is appended as one JSON line to
`heartwatchapp/dev_logs/ask_questions.jsonl` (gitignored): the time, the
question as typed and corrected, the corrections, who decided, what was
understood (the form, or the kind of reply), what the evidence check
dropped, and how long it took. **It never records the reply or any number
from your data.** With the setting off, nothing is written.

## Evaluating the question parsers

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
skipped. `--db` / `--overwrite` work as for the summaries' evaluation (see
[development.md](development.md#evaluating-the-ai-summaries)), and the real
database is never opened. Results go to
`heartwatchapp/eval_results/ask-<YYYYMMDD-HHMMSS>/` (gitignored; `--out
DIR` picks a different results folder): `runs.jsonl`, `meta.json` (model
digest, Ollama version, options, now, question file hash) and `summary.md`
(a table per mode and every false accept).

**Second question file (v1.1).** The same command takes
`heartwatchapp/eval/ask_questions_dev_v11.jsonl` (`--questions PATH`): 26
questions with typos, medical questions with typos, the two newer question
types, "on my feet", and things not built yet. Its expected forms may also
list the typo corrections (scored only when listed), the options of a
clarification, or which feature isn't built; a false accept also covers
answering instead of asking, a misspelled medical question that isn't
refused, and a wrong correction that leads to a number. In `llm` mode each
model reply is also scored without the evidence check (the same reply, not
a second call), and `summary.md` puts the two side by side. The eval
database's demo session is pinned to an hour after "now", so the summary's
date and time are the same on every run.

**Dev vs held-out questions.** The dev files may be used to tune the
keyword parser and the prompt. A held-out file (e.g.
`heartwatchapp/eval/ask_questions_heldout.jsonl`, not written yet; run with
`--questions PATH`) is written by someone who hasn't seen the parser, and
**the parser must never be tuned against it** -- otherwise its score stops
meaning anything. No prompt example may be near a dev question;
`tests/test_ask_vocab.py` enforces it.

**Results so far** (dev questions only, so flattered; the held-out set is
the real measure): `rules` and `hybrid` have 0 false accepts on both
files; `llm` alone has 3 of 30 and 2 of 26 with the evidence check (10 of
30 and 12 of 26 without it; v1 had 12 of 30). Full tables and how they changed between experiments:
(devlog: Ollama_p8 §6) (October 16, 2026, experiments 1–3) and (devlog:
Ollama_p9 §7) (v1.1, October 20, 2026).

## Known limitations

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
  recovery, so they count). Settings → Developer → **Delete session**
  deletes one session at a time; a tool to *review* old demo sessions
  before deleting them is a separate follow-up.
- Activity answers come from whatever predictions the sessions have:
  simulated ones (`demo-dummy`) for Live Monitor recordings and seeded or
  demo sessions, the v2 model's (Still or Walking) for imported logs.
