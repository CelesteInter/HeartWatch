# Where numbers come from

Every number the app shows is worked out by one Python function, from the
rows stored in SQLite. The database only finds and sorts rows; it never
does the arithmetic. That's what keeps the Dashboard, the Sessions table,
the session summary and the Ask bar from ever disagreeing.

Back to the [README](../README.md#where-numbers-come-from). The database
tables themselves are described in [SCHEMA.md](SCHEMA.md).

## One function per number

Every number the app shows -- the Dashboard's cards, bars and donut, the
Sessions table's Avg/Peak BPM, and the session summary -- is computed by
one function in `data/stats.py`, and fetched through `data/queries.py`
(`run()` with a `MetricRequest`, plus `activity_breakdown()` and the two
session lists). **SQL may filter, order, join and `COUNT(*)` rows; it never
does the arithmetic.** `tests/test_queries.py` scans `data/queries.py`,
`data/db.py`, `ui/` and `ask/` and fails on `AVG(`, `SUM(`, `MAX(` or
`MIN(` in SQL. The Ask bar (`ask/`, also scanned) answers through the same
`run()`.

- **Average heart rate** is the simple mean of the measured samples: add
  up the readings, divide by how many. Gaps (sensor dropouts) are left
  out, never filled in. Across several sessions the samples are pooled, so
  every sample counts once (the same answer as SQL's `AVG(bpm)`).
- **Time per activity** comes from the prediction window rule in
  `stats._activity_segments()` (each prediction owns the 5 s before it;
  see [Prediction windows](#prediction-windows)), worked out per session
  and then added up, so no window crosses from one session into another.

## Which sessions a range covers

A session belongs to "Today", "Last 7 days" or "Last 30 days" if it
*started* in that range, and then all of its samples count; a session that
runs past midnight counts on the day it started. Days are local calendar
days (7 days = today plus the 6 before it, from local midnight), so the
Dashboard and the Sessions filter mean the same thing. "Local" is the zone
named by the `TZ` environment variable if it names one, otherwise the
computer's own (`/etc/localtime`). Sessions still recording are left out of
the Dashboard until they end; the Sessions table lists them.

## Prediction windows

An activity prediction's timestamp marks the *end* of the 5-second window
of sensor data it was computed from, and it owns the half-open interval
before it: a prediction at `t` covers `[max(t_prev, t - 5 s), t)`. So a
heart-rate sample at exactly a transition belongs to the new activity, a
missing prediction leaves its 5 seconds unattributed, and nothing after
the last prediction counts toward any activity. The rule lives in
`data/stats.py` (`PREDICTION_WINDOW_MS`, `PREDICTION_TIMESTAMP_MARKS`,
`_activity_segments()`); every data generator, and the import, stamps
predictions this way.

## Simulated predictions

Each prediction is stored with the `model_version` that made it:

- **`demo-dummy`** (simulated): Live Monitor recordings, sessions from
  Settings → Developer → **Seed demo session**, and the demo scripts'
  sessions.
- **`har-cnn-v2-magnitude`** (the real model, Still or Walking): sessions
  saved by **Import & review**.

When any of the activity breakdown's time comes from `demo-dummy`, the
Dashboard says so under it: *"Activity times are from simulated
predictions."* The Ask bar adds the same line by the same rule. Time that
comes only from imported sessions gets no caption.
