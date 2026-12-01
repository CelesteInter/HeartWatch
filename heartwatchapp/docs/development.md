# Development notes

Things we learned the hard way while building the app, mostly the AI
summaries and the Ask bar. Read this before touching `llm/`, `ask/` or the
database. The short version of the rules that protect data is in the
[README](../README.md#rules-that-keep-data-safe).

## Don't / do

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
| Create a session when the app launches | Sessions start only from Start in the Live Monitor (`recording/controller.py`) or from an import in Import & review (`ml/capture_import.py`); the Live Monitor previews without saving |
| Run two copies of the app on the same database | Run one. Crash recovery at launch closes every unfinished session, so a second copy would close the first one's live recording |
| Use `path=db.DB_PATH` as a default argument (fixed at import, so patching `db.DB_PATH` misses it) | Default to `None` and resolve at call time, as `data/db.py` does; tests patch `db.DB_PATH` (`tests/test_db_path.py`) |

## Summary mode

`HEARTWATCH_SUMMARY_MODE=plain` (the default) shows the app's own summary;
`llm` brings back the AI path. Plain is the default because it was correct
every time in the side-by-side test, while about half of the AI summaries
that passed validation still said something false. See
[summaries.md](summaries.md).

## Evaluating the AI summaries

From the repo root, with Ollama running:

```bash
python -m heartwatchapp.scripts.eval_summaries --runs 10   # --seed-base 0 --data-seed 0 by default
```

It builds the demo session from `--data-seed` on a throwaway database (the
real one is never opened), asks the model for `--runs` summaries with the
app's exact prompt and options plus Ollama seed `--seed-base + i` for run
`i`, and runs each reply through the app's checks. Results go to
`heartwatchapp/eval_results/<YYYYMMDD-HHMMSS>/` (gitignored; `--out DIR`
picks a different results folder): `runs.jsonl` (one line per run),
`meta.json` (model digest, Ollama version, options, facts sent, plain
fallback), and `summary.md` (a table with two empty columns to label by
hand). With fixed seeds `gemma3:1b`'s replies are byte-identical, so
running it again with the same arguments reproduces the same replies.

`--db PATH` keeps the throwaway database somewhere you choose instead of a
temporary folder. Like the demo script, it won't replace a file that's
already there: it stops with exit code 2 and leaves the file alone unless
you add `--overwrite`, which deletes that file (and any `-wal` / `-shm` /
`-journal` next to it) before building. The default temporary folder is
always new, so it never needs `--overwrite`.

## Ollama facts

Ollama runs from the macOS menu-bar app. It unloads the model after 5 idle
minutes by default, so the first request after that takes about 3 s
instead of about 1 s.

**Ollama restarts are handled.** Stopping and restarting Ollama while the
app was open was checked by hand on September 30, 2026 (`llm` mode, demo
session, `ollama serve` in a terminal), and the app recovered without a
relaunch.
