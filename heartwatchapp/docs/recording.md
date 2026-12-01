# Recording a session

The Live Monitor shows live heart rate, motion and a predicted activity. It
saves nothing until you press **Start**, and it stops saving when you press
**Stop**. Today the readings and the activity predictions are simulated
(`DummySource`, `model_version "demo-dummy"`); the real watch will plug into
the same place later.

Back to the [README](../README.md).

## Preview vs recording

Launching the app doesn't record anything. The Live Monitor starts in
**preview**: it shows live heart rate, motion and the predicted activity,
marked *Preview · not saved*, the way a sports watch shows your heart rate
before you start an activity (with the real watch, this is how you check
the sensor has good contact first). Nothing is written to the database.

- **Start** opens a new session and starts saving. The badge turns red and
  counts up (*● Recording 3:12*).
- Pick an **activity label** before Start if you like (*No label* is the
  default and is stored as empty; otherwise Sitting, Walking, Standing or
  Running). The label is stored with the session. Training doesn't use
  these recordings today: it reads only the capture manifest,
  `ml/captures.csv` (see [Activity model](activity_model.md)). The picker
  is locked while recording.
- **Stop** ends the session; it appears in Sessions and on the Dashboard
  straight away. There's no minimum length.
- **Quitting** while recording stops and saves the session first.

## What's saved

Only readings from after Start are saved. For activity predictions the
whole 5-second window has to be inside the recording, so the first saved
prediction is 5 seconds after Start. Toggling the theme mid-recording
doesn't interrupt it.

The Live Monitor is not the only way to create a session: **Import &
review** also saves one for each imported log (see the
[README](../README.md#import--review)).

## Crash recovery

If the app crashes or is force-quit mid-recording, the next launch closes
that session (its end time becomes its last sample's time, or its start
time if it has none) and adds the note *"Closed on next launch (the app did
not exit cleanly)."* Nothing is deleted.

This assumes only one copy of the app runs at a time. Crash recovery at
launch closes every unfinished session, so a second copy on the same
database would close the first one's live recording.

## Where the pieces are

`sources/` produces readings (`DummySource` today; the real watch later
plugs into the same `DataSource` interface), `recording/controller.py`
decides what is saved and owns starting and ending sessions, and
`ui/live_monitor.py` only displays.
