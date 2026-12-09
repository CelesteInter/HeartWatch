"""The demo's preloaded sessions (handoff 21): one line each.

Plain-language overview: tools/build_demo_db.py imports these recordings
into the demo database, in this order (the last line becomes the newest
session). To add one -- e.g. a new real-watch dump -- add one line and run
`python -m heartwatchapp.tools.build_demo_db --reset`.

Each line is what a person would type in Import & review:
- source:   the recording, relative to the repo root. Never changed: the
            import copies it into the demo's captures folder.
- name:     the import's Notes. The app shows it as the session's title,
            "<name> · mostly Still".
- activity: the import form's Label: one of the form's choices (Sitting,
            Walking, Standing, Running) or None for "unlabeled". It is the
            session's activity label, never a name.
- wearer:   who wore the watch (the form's Wearer).

A watch dump must hold exactly one log long enough to import; an older
USB-stream capture (like the Bobby files) is imported whole. Both are
read at ±2 g and ±250 °/s, the sensor's power-on defaults every recording
so far used (docs/activity_model.md).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DemoSession:
    source: str
    name: str
    activity: str | None
    wearer: str = "unknown"


# Training recordings first, real-watch recordings at the END: the last
# line becomes the newest session, at the top of the Sessions list.
# fmt: off
PRELOADED = [
    DemoSession("HeartWatch/test/BobbySitting.txt", "BobbySitting (training recording)", "Sitting", "Bobby"),
    DemoSession("HeartWatch/test/BobbyWalking.txt", "BobbyWalking (training recording)", "Walking", "Bobby"),
    # Real-watch recordings go here, after the training ones (newest last).
    DemoSession("HeartWatch/test/captures/dumps/20261201-172409_dump_b192d21f.txt", "Test B: sitting (real watch)", "Sitting"),  # noqa: E501
]
# fmt: on
