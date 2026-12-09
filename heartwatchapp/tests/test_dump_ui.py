"""Tests for handoff 18, Phase B: a watch dump in the UI.

Plain-language overview: when a USB capture finishes (or is stopped), the
window saves the raw dump at once and opens it in Import & review, which
shows one row per log: Import tick, number, duration, rows, HR, warnings,
an editable approximate start and a label. Too-short logs can't be ticked.
Import checks every ticked log first (nothing written if any would be
refused), then imports each one with a per-log result and timeline.

Offscreen, with pseudo-terminal ports, patched dialogs, stub models, a
scratch database and a scratch repo for the captures folder. (The suite-wide
guard in tests/__init__.py fails any test that touches the real data.)

    python -m unittest heartwatchapp.tests.test_dump_ui
"""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import errno  # noqa: E402
import sqlite3  # noqa: E402
import unittest  # noqa: E402
from unittest import mock  # noqa: E402

from PySide6.QtCore import QDateTime, QEvent, Qt  # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from .test_capture_import import moving  # noqa: E402
from .test_import_view import NOW_MS, ViewCase, choose, wait_for  # noqa: E402
from .test_log_dump import (BOOT, WATCHDOG, dump_lines, dump_rate, hr_by_time,  # noqa: E402
                            row_line, rows_for)
from .test_ml_v1 import TempDirTest, write_capture, write_manifest  # noqa: E402
from .test_ml_v2 import V2StubClassifier  # noqa: E402
from .test_serial_capture import FakePort, fake_ports  # noqa: E402

CANCEL = QMessageBox.StandardButton.Cancel


# ------------------------------------------------------------------ view

class DumpViewCase(ViewCase):
    """The Import & review view with the real dump import behind it: a stub
    model, a scratch repo and a scratch database."""

    def setUp(self):
        super().setUp()
        # 30 s (HR from 4.6 s on), 20 s and 4 s (too short), at DUMP_RATE_HZ.
        self.LOGS = [(moving(rows_for(30)), hr_by_time(rows_for(30), [(0, 4600)], 64)),
                     (moving(rows_for(20), 1), 71), (moving(rows_for(4), 2), 0)]
        from ..data.writer import DatabaseWriter

        self.root = self.dir / "repo"
        (self.root / "heartwatchapp" / "ml").mkdir(parents=True)
        self.captures = self.root / "HeartWatch" / "test" / "captures"
        self.tracked = write_manifest(self.root / "heartwatchapp" / "ml" / "captures.csv", [])
        self.writer = DatabaseWriter(self.db_path)
        self.writer.start()
        self.addCleanup(self.writer.stop)
        self.finished = NOW_MS - 3_600_000                  # an hour before "now"

    def kwargs(self):
        return dict(repo_root=self.root, captures_dir=self.captures, tracked_manifest=self.tracked)

    def save(self, lines=None):
        from ..ml.dump_import import save_raw_dump

        return save_raw_dump(BOOT + dump_lines(self.LOGS) if lines is None else lines,
                             self.finished, captures_dir=self.captures, repo_root=self.root)

    def real_worker(self, labels=("Still", "Walking")):
        from ..ui.import_view import ImportWorker

        return ImportWorker(self.writer, classifier_factory=lambda: V2StubClassifier(list(labels)),
                            import_kwargs=self.kwargs())

    def dump_view(self, path=None, worker=None, ranges=True):
        v = self.view(worker or self.real_worker(), self.writer)
        v.wearer.setText("Bobby")
        v.set_file(path or self.save())
        if ranges:
            choose(v.accel_range, 2)
            choose(v.gyro_range, 250)
            self.assertTrue(wait_for(self.app, v.import_button.isEnabled), v.error_label.text())
        return v

    def cell(self, v, row, col):
        return v.dump_table.item(row, col).text()

    def counts(self):
        conn = sqlite3.connect(self.db_path)
        try:
            return {t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
                    for t in ("sessions", "imu_samples", "hr_samples", "predictions")}
        finally:
            conn.close()

    def files(self):
        return {str(p.relative_to(self.root)): p.read_bytes()
                for p in sorted(self.root.rglob("*")) if p.is_file()}

    def import_and_wait(self, v):
        v.import_button.click()
        self.assertTrue(wait_for(self.app, lambda: v._pending is None), "import didn't finish")


class DumpTableTest(DumpViewCase):
    def test_a_dump_gets_one_row_per_log(self):
        from ..ml import log_dump
        from ..ui import import_view as iv

        path = self.save()
        v = self.dump_view(path, ranges=False)
        self.assertEqual(v.dump_path(), path)
        self.assertFalse(v.dump_panel.isHidden())
        # The single start and label give way to the table.
        self.assertFalse(v._form.isRowVisible(v._label_box))
        self.assertFalse(v._form.isRowVisible(v._start_box))
        self.assertEqual(v.dump_table.rowCount(), 3)
        self.assertEqual([v.dump_table.horizontalHeaderItem(c).text()
                          for c in range(v.dump_table.columnCount())], iv.DUMP_COLUMNS)
        self.assertIn("Approximate start", iv.DUMP_COLUMNS)
        self.assertEqual([self.cell(v, r, iv.COL_LOG) for r in range(3)], ["1", "2", "3"])
        self.assertEqual([self.cell(v, r, iv.COL_DURATION) for r in range(3)], ["0:29", "0:19", "0:03"])
        self.assertEqual([self.cell(v, r, iv.COL_ROWS) for r in range(3)],
                         [f"{rows_for(s):,}" for s in (30, 20, 4)])
        self.assertEqual([self.cell(v, r, iv.COL_HR) for r in range(3)], ["yes", "yes", "no"])
        self.assertEqual(v.dump_info_label.text(),
                         "3 logs found (0:29, 0:19, 0:03 too short) · 3 other lines ignored (not readings)")
        self.assertTrue(v.dump_warnings_label.isHidden())
        # Starts: the last log ends when the file was saved (the capture's
        # finish), earlier ones back to back before it.
        res, _ = log_dump.read_dump(path)
        want = log_dump.default_starts(res.logs, self.finished)
        got = [v.dump_table.cellWidget(r, iv.COL_START).dateTime().toMSecsSinceEpoch()
               for r in range(3)]
        self.assertEqual(got, want)
        self.assertEqual([v.dump_table.cellWidget(r, iv.COL_LABEL).currentText() for r in range(3)],
                         ["unlabeled"] * 3)
        # A dump's ranges are the watch's (preselected), so the analysis
        # starts at once; the single-file "choose ranges" line stays hidden.
        self.assertEqual((v.accel_range.currentData(), v.gyro_range.currentData()), (2, 250))
        self.assertTrue(v.why_label.isHidden())
        self.assertTrue(wait_for(self.app, v.import_button.isEnabled), v.error_label.text())

    def test_too_short_rows_are_shown_unticked_and_disabled(self):
        from ..ui import import_view as iv

        v = self.dump_view()
        short = v.dump_table.item(2, iv.COL_IMPORT)
        self.assertEqual(short.checkState(), Qt.Unchecked)
        self.assertFalse(short.flags() & Qt.ItemIsEnabled)
        self.assertIn("too short for an activity reading", self.cell(v, 2, iv.COL_WARNINGS))
        short.setCheckState(Qt.Checked)                              # can't be forced in
        self.assertEqual(v.checked_logs(), [1, 2])
        self.assertEqual(v.dump_table.item(0, iv.COL_IMPORT).checkState(), Qt.Checked)

    def test_rate_caption_follows_the_constant(self):
        from ..ml import log_dump
        from ..ui import import_view as iv

        v = self.dump_view(ranges=False)
        self.assertEqual(self.cell(v, 0, iv.COL_DURATION), "0:29")
        for rate, text in ((10, "10"), (100.2, "100.2")):
            with mock.patch.object(log_dump, "DUMP_RATE_HZ", rate):
                v.set_file(v.dump_path())
                self.assertEqual(v.rate_label.text(), f"Timing assumes {text} readings per second.")
        # Times follow too: log 1 (~30 s at the real rate) read 3x faster
        # lasts ~10 s, too short.
        with mock.patch.object(log_dump, "DUMP_RATE_HZ", 3 * dump_rate()):
            v.set_file(v.dump_path())
            self.assertEqual(self.cell(v, 0, iv.COL_DURATION), "0:09")
            self.assertIn("too short", self.cell(v, 0, iv.COL_WARNINGS))

    def test_dump_level_warnings_and_ignored_lines_are_shown(self):
        lines = dump_lines([(moving(300), 70), (moving(200, 1), 70)], start=3, end_last=False)
        k = lines.index(row_line(100, moving(300)[97], 70))
        lines = BOOT + lines[:k] + WATCHDOG + lines[k + 1:]
        v = self.dump_view(self.save(lines), ranges=False)
        text = v.dump_warnings_label.text()
        self.assertFalse(v.dump_warnings_label.isHidden())
        for want in ("The start of the dump may have been missed", "The last log may be incomplete",
                     "1 line was lost over USB"):
            self.assertIn(want, text)
        self.assertIn("10 other lines ignored", v.dump_info_label.text())

    def test_changing_a_range_analyses_every_log_again(self):
        from ..ui import import_view as iv

        calls = []
        worker = self.real_worker()
        real = worker._dump_analyze_fn

        def counting(*args):
            calls.append(args[1:])
            return real(*args)

        worker._dump_analyze_fn = counting
        v = self.dump_view(worker=worker)
        self.assertEqual(calls, [(2, 250)])
        self.assertEqual(sorted(n for n, a in v._dump_analyses.items() if not isinstance(a, str)),
                         [1, 2])
        self.assertEqual(v._dump_analyses[3], iv.TOO_SHORT_TEXT)
        choose(v.accel_range, 4)
        self.assertFalse(v.import_button.isEnabled())                # stale until re-analysed
        self.assertTrue(wait_for(self.app, v.import_button.isEnabled))
        self.assertEqual(calls, [(2, 250), (4, 250)])

    def test_the_start_and_label_columns_fit_their_editors(self):
        from ..ui import import_view as iv

        from ..ui.theme import Theme

        v = self.dump_view(ranges=False)
        v.setStyleSheet(Theme("dark").stylesheet())        # the app's padding on the editors
        v.resize(1166, 1300)
        v.show()
        self.addCleanup(v.close)
        self.app.processEvents()
        for col in (iv.COL_START, iv.COL_LABEL):
            for r in range(v.dump_table.rowCount()):
                editor = v.dump_table.cellWidget(r, col)
                with self.subTest(column=iv.DUMP_COLUMNS[col], row=r):
                    # As drawn, not just the column: the cell's padding comes off it.
                    self.assertGreaterEqual(editor.width(), editor.sizeHint().width())

    def test_an_unticked_log_stays_unticked_when_a_range_changes(self):
        from ..ui import import_view as iv

        v = self.dump_view()
        v.dump_table.item(1, iv.COL_IMPORT).setCheckState(Qt.Unchecked)
        self.assertEqual(v.checked_logs(), [1])
        choose(v.accel_range, 4)
        self.assertTrue(wait_for(self.app, v.import_button.isEnabled))
        self.assertEqual(v.checked_logs(), [1])                      # never re-ticked behind their back
        v.dump_table.item(1, iv.COL_IMPORT).setCheckState(Qt.Checked)
        choose(v.accel_range, 2)
        self.assertTrue(wait_for(self.app, v.import_button.isEnabled))
        self.assertEqual(v.checked_logs(), [1, 2])

    def test_a_row_shows_its_logs_review(self):
        v = self.dump_view()
        self.assertIn("log 1", v.review_title.text())                # the first log, after analysis
        v.dump_table.selectRow(1)
        self.assertIn("log 2", v.review_title.text())

    def test_set_to_now_keeps_the_logs_back_to_back_ending_now(self):
        from ..ui import import_view as iv

        v = self.dump_view()
        v.dump_now_button.click()
        starts = [v.dump_table.cellWidget(r, iv.COL_START).dateTime().toMSecsSinceEpoch()
                  for r in range(3)]
        durations = [log.duration_ms for log in v._dump.logs]
        self.assertEqual(starts[2] + durations[2], NOW_MS)
        self.assertEqual([s + d for s, d in zip(starts[:2], durations[:2])], starts[1:])

    def test_an_overlapping_start_warns(self):
        from ..ui import import_view as iv

        v = self.dump_view()
        self.assertTrue(v.dump_place_label.isHidden())
        start = v.dump_table.cellWidget(0, iv.COL_START).dateTime().toMSecsSinceEpoch()
        conn = sqlite3.connect(self.db_path)
        conn.execute("INSERT INTO sessions (device_id, started_at, ended_at, accel_scale, gyro_scale) "
                     "VALUES ('x', ?, ?, 1, 1)", (start - 1000, start + 5000))
        conn.commit()
        conn.close()
        v.dump_table.cellWidget(0, iv.COL_START).setDateTime(QDateTime.fromMSecsSinceEpoch(start + 1000))
        self.assertFalse(v.dump_place_label.isHidden())
        self.assertIn("Log 1 overlaps session 1", v.dump_place_label.text())

    def test_a_legacy_file_keeps_the_single_form(self):
        legacy = write_capture(self.dir / "in" / "legacy.txt", moving(300))
        v = self.dump_view(ranges=False)
        v.set_file(legacy)
        self.assertIsNone(v.dump_path())
        self.assertTrue(v.dump_panel.isHidden())
        self.assertTrue(v._form.isRowVisible(v._label_box))
        self.assertTrue(v._form.isRowVisible(v._start_box))


class DumpImportUiTest(DumpViewCase):
    def test_import_makes_one_session_per_ticked_log_with_its_timeline(self):
        from ..ui import import_view as iv

        v = self.dump_view()
        changed = []
        v.data_changed.connect(lambda: changed.append(True))
        label = v.dump_table.cellWidget(1, iv.COL_LABEL)
        label.setCurrentIndex(label.findData("Walking"))
        self.import_and_wait(v)
        self.assertEqual(v.error_label.text(), "")
        self.assertEqual(v.status_label.text(), "Imported 2 of 2 logs.")
        self.assertEqual(self.counts()["sessions"], 2)
        self.assertRegex(self.cell(v, 0, iv.COL_RESULT), r"^imported as session \d+$")
        self.assertRegex(self.cell(v, 1, iv.COL_RESULT), r"^imported as session \d+$")
        self.assertEqual(changed, [True])
        self.assertEqual(v.previous_list.count(), 2)
        self.assertEqual(len(v.dump_results.findChildren(iv.TimelineChart)), 2)
        self.assertFalse(v.dump_results.isHidden())
        # Imported rows can't be ticked again; nothing left to import.
        self.assertFalse(v.dump_table.item(0, iv.COL_IMPORT).flags() & Qt.ItemIsEnabled)
        self.assertFalse(v.import_button.isEnabled())
        conn = sqlite3.connect(self.db_path)
        labels = conn.execute("SELECT label FROM sessions ORDER BY started_at").fetchall()
        conn.close()
        self.assertEqual(labels, [(None,), ("Walking",)])

    def test_a_preflight_refusal_writes_nothing_and_says_why_per_log(self):
        from ..ml.capture_import import ImportRequest
        from ..ml.dump_import import import_dump
        from ..ui import import_view as iv

        from ..ml import log_dump
        from ..ml.manifest import ALL_COLUMNS

        # Log 1 is already in the tracked manifest (not in imports.csv, so it
        # loads ticked): only the pre-flight check can catch it.
        path = self.save()
        log1 = log_dump.read_dump(path)[0].logs[0]
        dupe = self.root / "HeartWatch" / "test" / "dupe.txt"
        dupe.parent.mkdir(parents=True, exist_ok=True)
        dupe.write_bytes(log1.data())
        write_manifest(self.tracked, [dict(
            path="HeartWatch/test/dupe.txt", label="Walking", wearer="Bobby", wrist="unknown",
            orientation="unknown", uploaded_by="x", commit="abc1234", firmware="abc1234",
            accel_range_g=2, gyro_range_dps=250, use="exclude", notes="", sha256=log1.sha256,
            format="esp-dump-v0")], header=list(ALL_COLUMNS))
        before = (self.files(), self.counts())
        v = self.dump_view(path)
        self.assertEqual(v.checked_logs(), [1, 2])
        self.import_and_wait(v)
        self.assertEqual((self.files(), self.counts()), before)
        self.assertIn("Nothing was imported: log 1: already imported", v.error_label.text())
        self.assertIn("would be refused: already imported", self.cell(v, 0, iv.COL_RESULT))
        self.assertTrue(self.cell(v, 1, iv.COL_RESULT).startswith("not imported · model: "))
        self.assertTrue(v.import_button.isEnabled())                 # untick log 1 and try again
        v.dump_table.item(0, iv.COL_IMPORT).setCheckState(Qt.Unchecked)
        self.import_and_wait(v)
        self.assertEqual(v.status_label.text(), "Imported 1 of 1 log.")

    def test_a_logs_hash_is_the_hash_of_the_file_its_import_writes(self):
        from ..ml import log_dump
        from ..ml.capture_import import ImportRequest
        from ..ml.dump_import import import_dump, imported_logs
        from ..ml.manifest import file_sha256

        path = self.save()
        logs = log_dump.read_dump(path)[0].logs
        self.assertEqual(imported_logs(log_dump.read_dump(path)[0], captures_dir=self.captures,
                                       repo_root=self.root), {})
        [out] = import_dump(path, {2: ImportRequest(2, 250, "Bobby", "left", "unknown")},
                            classifier=V2StubClassifier(), writer=self.writer, **self.kwargs())
        self.assertEqual(file_sha256(self.root / out.result.stored_path), logs[1].sha256)
        self.assertEqual(imported_logs(log_dump.read_dump(path)[0], captures_dir=self.captures,
                                       repo_root=self.root), {2: logs[1].sha256})

    def test_an_already_imported_log_loads_greyed_out_with_its_session(self):
        from ..ml import log_dump
        from ..ml.capture_import import ImportRequest
        from ..ml.dump_import import import_dump
        from ..ui import import_view as iv

        path = self.save()
        res = log_dump.read_dump(path)[0]
        start = log_dump.default_starts(res.logs, self.finished)[0]       # where the form puts it
        [out] = import_dump(path, {1: ImportRequest(2, 250, "Bobby", "left", "unknown",
                                                    started_at_ms=start)},
                            classifier=V2StubClassifier(), writer=self.writer, **self.kwargs())
        sid = out.result.session_id
        before = (self.files(), self.counts())
        v = self.dump_view(path)
        check = v.dump_table.item(0, iv.COL_IMPORT)
        self.assertEqual(check.checkState(), Qt.Unchecked)
        self.assertFalse(check.flags() & Qt.ItemIsEnabled)
        self.assertEqual(self.cell(v, 0, iv.COL_RESULT), f"already imported as session {sid}")
        self.assertFalse(v.dump_table.cellWidget(0, iv.COL_START).isEnabled())
        self.assertFalse(v.dump_table.cellWidget(0, iv.COL_LABEL).isEnabled())
        self.assertEqual(v.checked_logs(), [2])
        # Its own session isn't an overlap.
        self.assertTrue(v.dump_place_label.isHidden(), v.dump_place_label.text())
        # A range change re-analyses but keeps it out.
        choose(v.accel_range, 4)
        self.assertTrue(wait_for(self.app, v.import_button.isEnabled))
        self.assertEqual(v.checked_logs(), [2])
        self.import_and_wait(v)
        self.assertEqual(v.status_label.text(), "Imported 1 of 1 log.")
        self.assertEqual(self.cell(v, 0, iv.COL_RESULT), f"already imported as session {sid}")
        self.assertEqual(self.counts()["sessions"], before[1]["sessions"] + 1)

    def test_a_failure_on_one_log_is_reported_and_it_can_be_imported_again(self):
        from ..ml import capture_import as ci
        from ..ui import import_view as iv

        v = self.dump_view()
        real, calls = ci._write_session, []

        def second_fails(writer, **session):
            calls.append(1)
            if len(calls) == 2:
                raise RuntimeError("disk full")
            return real(writer, **session)

        with mock.patch.object(ci, "_write_session", second_fails):
            self.import_and_wait(v)
        self.assertEqual(v.status_label.text(), "Imported 1 of 2 logs.")
        self.assertRegex(self.cell(v, 0, iv.COL_RESULT), r"^imported as session \d+$")
        self.assertIn("failed:", self.cell(v, 1, iv.COL_RESULT))
        self.assertIn("disk full", self.cell(v, 1, iv.COL_RESULT))
        self.assertIn("Log 2 failed", v.error_label.text())
        self.assertIn("can be imported again", v.error_label.text())
        self.assertEqual(len(v.dump_results.findChildren(iv.TimelineChart)), 1)
        self.assertEqual(v.checked_logs(), [2])                      # still ticked, still allowed
        self.import_and_wait(v)
        self.assertRegex(self.cell(v, 1, iv.COL_RESULT), r"^imported as session \d+$")
        self.assertEqual(self.counts()["sessions"], 2)


class ImportReviewClarityTest(DumpViewCase):
    """Handoff "Import & review clarity": a demo visitor must see what to do
    next, what the model said and what Label means, without help."""

    def preview(self, v, number):
        a = v._dump_analyses[number]
        top, k = a.counts.most_common(1)[0]
        return f"not imported · model: {top} {k}/{len(a.rows)}"

    def next_step(self, v):
        self.assertFalse(v.dump_next_label.isHidden())
        return v.dump_next_label.text()

    # A1 -- ranges preselected for a dump
    def test_a_dump_preselects_the_watch_ranges_and_analyzes_at_once(self):
        from ..ui import import_view as iv

        v = self.dump_view(ranges=False)
        self.assertEqual((v.accel_range.currentData(), v.gyro_range.currentData()),
                         (iv.DUMP_ACCEL_RANGE_G, iv.DUMP_GYRO_RANGE_DPS))
        self.assertEqual((iv.DUMP_ACCEL_RANGE_G, iv.DUMP_GYRO_RANGE_DPS), (2, 250))
        self.assertTrue(wait_for(self.app, v.import_button.isEnabled), v.error_label.text())
        self.assertEqual(sorted(n for n, a in v._dump_analyses.items() if not isinstance(a, str)),
                         [1, 2])
        choose(v.accel_range, 4)                                     # still editable
        self.assertTrue(wait_for(self.app, v.import_button.isEnabled))
        self.assertEqual(v.accel_range.currentData(), 4)

    def test_a_chosen_range_is_kept_when_a_dump_loads(self):
        v = self.view(self.real_worker(), self.writer)
        choose(v.accel_range, 4)
        v.set_file(self.save())
        self.assertEqual((v.accel_range.currentData(), v.gyro_range.currentData()), (4, 250))

    def test_a_legacy_file_after_a_dump_still_asks_for_ranges(self):
        from ..ui import import_view as iv

        v = self.dump_view(ranges=False)
        v.set_file(write_capture(self.dir / "in" / "legacy.txt", moving(300)))
        self.assertIsNone(v.accel_range.currentData())
        self.assertIsNone(v.gyro_range.currentData())
        self.assertFalse(v.why_label.isHidden())
        self.assertEqual(v.why_label.text(), iv.WHY_TEXT)
        self.assertFalse(v.import_button.isEnabled())

    # A2 -- Result is never blank
    def test_result_names_the_models_answer_once_analyzed(self):
        from ..ui import import_view as iv

        v = self.dump_view(worker=self.real_worker(labels=("Still", "Walking", "Still")))
        for r, n in ((0, 1), (1, 2)):
            with self.subTest(log=n):
                text = self.cell(v, r, iv.COL_RESULT)
                self.assertEqual(text, self.preview(v, n))
                self.assertIn("Still", text)
        self.assertEqual(self.cell(v, 2, iv.COL_RESULT), iv.TOO_SHORT_TEXT)

    def test_result_asks_for_ranges_then_says_analyzing(self):
        from ..ui import import_view as iv

        v = self.dump_view(ranges=False)
        v.accel_range.setCurrentIndex(0)                             # the user clears a range
        for r in range(2):
            self.assertEqual(self.cell(v, r, iv.COL_RESULT), "choose sensor ranges")
        self.assertEqual(self.cell(v, 2, iv.COL_RESULT), iv.TOO_SHORT_TEXT)
        self.assertIn("Choose both sensor ranges", self.next_step(v))
        self.assertTrue(v.why_label.isHidden())                      # said once, in the table's line
        choose(v.accel_range, 2)
        self.assertEqual(self.cell(v, 0, iv.COL_RESULT), "analyzing…")
        self.assertTrue(wait_for(self.app, v.import_button.isEnabled))
        self.assertTrue(self.cell(v, 0, iv.COL_RESULT).startswith("not imported · model: "))

    def test_no_row_is_ever_blank_through_a_whole_import(self):
        from ..ui import import_view as iv

        v = self.dump_view()
        v.wearer.setText("")
        seen = []

        def rows():
            seen.append([self.cell(v, r, iv.COL_RESULT) for r in range(3)])

        rows()
        v.wearer.setText("Bobby")
        v.import_button.click()
        rows()
        self.assertEqual(seen[-1][:2], ["importing…"] * 2)
        self.assertTrue(wait_for(self.app, lambda: v._pending is None))
        rows()
        self.assertRegex(seen[-1][0], r"^imported as session \d+$")
        for snapshot in seen:
            self.assertTrue(all(snapshot), snapshot)

    # A3 -- Label is the user's own tag
    def test_label_column_says_it_is_the_users_own_tag(self):
        from ..ui import import_view as iv

        v = self.dump_view(ranges=False)
        header = v.dump_table.horizontalHeaderItem(iv.COL_LABEL)
        self.assertEqual(header.text(), "Your label (optional)")
        self.assertEqual(header.toolTip(), iv.LABEL_TOOLTIP)
        self.assertIn("The model labels the log itself", iv.LABEL_TOOLTIP)
        self.assertEqual(v.dump_table.cellWidget(0, iv.COL_LABEL).toolTip(), iv.LABEL_TOOLTIP)
        self.assertFalse(v.dump_label_hint.isHidden())
        self.assertEqual(v.dump_label_hint.text(), iv.LABEL_HINT)

    def test_the_label_column_fits_its_header(self):
        from ..ui.theme import Theme

        from ..ui import import_view as iv

        v = self.dump_view(ranges=False)
        v.setStyleSheet(Theme("dark").stylesheet())
        v.resize(1166, 1300)
        v.show()
        self.addCleanup(v.close)
        self.app.processEvents()
        header = v.dump_table.horizontalHeader()
        text = v.dump_table.horizontalHeaderItem(iv.COL_LABEL).text()
        self.assertGreaterEqual(v.dump_table.columnWidth(iv.COL_LABEL),
                                header.fontMetrics().horizontalAdvance(text))

    # A4 -- one next-step line
    def test_next_step_line_and_import_button(self):
        from ..ui import import_view as iv

        v = self.dump_view()
        self.assertTrue(v.import_button.isEnabled())
        self.assertEqual(self.next_step(v), "2 logs ready. Click Import to add them as sessions.")
        v.wearer.setText("  ")
        self.assertFalse(v.import_button.isEnabled())
        self.assertEqual(self.next_step(v), "2 logs ready. Enter a Wearer to import.")
        v.wearer.setText("Bobby")
        self.assertTrue(v.import_button.isEnabled())
        v.dump_table.item(1, iv.COL_IMPORT).setCheckState(Qt.Unchecked)
        self.assertEqual(self.next_step(v), "1 log ready. Click Import to add it as a session.")
        v.dump_table.item(0, iv.COL_IMPORT).setCheckState(Qt.Unchecked)
        self.assertFalse(v.import_button.isEnabled())
        self.assertEqual(self.next_step(v), "Tick at least one log to import.")
        v.wearer.setText("")
        self.assertEqual(self.next_step(v), "Tick at least one log to import.")

    def test_next_step_after_everything_is_imported(self):
        v = self.dump_view()
        self.import_and_wait(v)
        self.assertFalse(v.import_button.isEnabled())
        self.assertEqual(self.next_step(v), "Every log that can be imported is in. "
                                            "Open them from Previous imports or Sessions.")

    def test_the_preflight_check_still_refuses_an_empty_wearer(self):
        from ..ml.capture_import import ImportRequest
        from ..ml.dump_import import DumpImportError, import_dump

        with self.assertRaisesRegex(DumpImportError, "wearer is required"):
            import_dump(self.save(), {1: ImportRequest(2, 250, " ", "left", "unknown")},
                        classifier=V2StubClassifier(), writer=self.writer, **self.kwargs())

    # A5 -- an unexpected error fills Result
    def test_an_unexpected_import_error_fills_each_requested_row(self):
        from ..ui import import_view as iv

        worker = self.real_worker()

        def boom(path, requests):
            raise RuntimeError("simulated disk error")

        worker._dump_import_fn = boom
        v = self.dump_view(worker=worker)
        v.dump_table.item(1, iv.COL_IMPORT).setCheckState(Qt.Unchecked)
        with self.assertLogs("heartwatch.import", "ERROR"):
            self.import_and_wait(v)
        self.assertEqual(self.cell(v, 0, iv.COL_RESULT), "failed: unexpected error: simulated disk error")
        self.assertEqual(self.cell(v, 1, iv.COL_RESULT), self.preview(v, 2))   # not requested
        self.assertEqual(v.error_label.text(), "unexpected error: simulated disk error")
        self.assertEqual(self.counts()["sessions"], 0)
        # Still importable: tick and try again with the real import.
        self.assertEqual(v.checked_logs(), [1])
        worker._dump_import_fn = worker._import_dump
        self.import_and_wait(v)
        self.assertRegex(self.cell(v, 0, iv.COL_RESULT), r"^imported as session \d+$")


class GreyedRowReasonTest(DumpViewCase):
    """Import follow-ups B1-B2: a greyed row says why when hovered, and a log
    whose session was deleted (imports.csv row left behind) says so."""

    def tips(self, v, row):
        from ..ui import import_view as iv

        t = v.dump_table
        return (t.item(row, iv.COL_IMPORT).toolTip(), t.cellWidget(row, iv.COL_START).toolTip(),
                t.cellWidget(row, iv.COL_LABEL).toolTip())

    def session_ids(self):
        conn = sqlite3.connect(self.db_path)
        try:
            return [r[0] for r in conn.execute("SELECT id FROM sessions ORDER BY started_at")]
        finally:
            conn.close()

    def test_importable_rows_have_no_reason_tooltip(self):
        from ..ui import import_view as iv

        v = self.dump_view()
        self.assertEqual(self.tips(v, 0), ("", iv.START_TOOLTIP, iv.LABEL_TOOLTIP))
        # The too-short log can't be imported: its box says why; its
        # editors stay as they are (it was never imported).
        self.assertEqual(self.tips(v, 2), (iv.TOO_SHORT_TEXT, iv.START_TOOLTIP, iv.LABEL_TOOLTIP))

    def test_imported_rows_name_their_session_when_hovered(self):
        v = self.dump_view()
        path = v.dump_path()
        self.import_and_wait(v)
        first, second = self.session_ids()
        self.assertEqual(self.tips(v, 0), (f"imported as session {first}",) * 3)
        self.assertEqual(self.tips(v, 1), (f"imported as session {second}",) * 3)
        # Reopened: the same, as "already imported".
        v.set_file(path)
        self.assertTrue(wait_for(self.app, lambda: v._pending is None))
        self.assertEqual(self.tips(v, 0), (f"already imported as session {first}",) * 3)
        self.assertEqual(self.tips(v, 1), (f"already imported as session {second}",) * 3)

    def test_the_tooltip_clears_when_a_row_can_be_imported_again(self):
        from ..ui import import_view as iv

        v = self.dump_view()
        self.import_and_wait(v)
        self.assertTrue(self.tips(v, 0)[0])
        v._dump_result.pop(1)                 # as if log 1 were importable again
        v._refresh_dump_rows()
        self.assertEqual(self.tips(v, 0), ("", iv.START_TOOLTIP, iv.LABEL_TOOLTIP))
        self.assertTrue(v.dump_table.item(0, iv.COL_IMPORT).flags() & Qt.ItemIsEnabled)

    def test_a_deleted_sessions_log_says_it_cant_be_imported_again(self):
        from ..ui import import_view as iv

        v = self.dump_view()
        path = v.dump_path()
        self.import_and_wait(v)
        first, second = self.session_ids()
        self.writer.delete_session(first)     # what Settings > Developer > Delete session does
        v.set_file(path)
        self.assertTrue(wait_for(self.app, lambda: v._pending is None))
        self.assertEqual(self.cell(v, 0, iv.COL_RESULT), iv.RESULT_ORPHAN)
        self.assertEqual(self.tips(v, 0), (iv.RESULT_ORPHAN,) * 3)
        check = v.dump_table.item(0, iv.COL_IMPORT)
        self.assertEqual(check.checkState(), Qt.Unchecked)
        self.assertFalse(check.flags() & Qt.ItemIsEnabled)
        self.assertEqual(self.cell(v, 1, iv.COL_RESULT), f"already imported as session {second}")
        self.assertEqual(v.checked_logs(), [])
        self.assertFalse(v.import_button.isEnabled())


class LegacyImportUnchangedTest(DumpViewCase):
    def test_a_legacy_file_imports_as_before(self):
        legacy = write_capture(self.dir / "in" / "legacy.txt", moving(300))
        v = self.view(self.real_worker(), self.writer)
        v.wearer.setText("Bobby")
        v.set_file(legacy)
        choose(v.accel_range, 2)
        choose(v.gyro_range, 250)
        self.assertTrue(wait_for(self.app, v.import_button.isEnabled), v.error_label.text())
        self.assertTrue(v.dump_panel.isHidden())
        self.assertIsNotNone(v._analysis)
        v.import_button.click()
        self.assertTrue(wait_for(self.app, lambda: v.previous_list.count() == 1), v.error_label.text())
        self.assertIn("Imported as session", v.status_label.text())
        self.assertIn("esp-idf-legacy", (self.captures / "imports.csv").read_text())


# ----------------------------------------------------------------- window

class WindowCaptureTest(TempDirTest):
    """The whole window: a pty port sends a dump; the window saves and opens it."""

    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        super().setUp()
        from ..data import db
        from ..data.writer import DatabaseWriter
        from ..ui.main_window import HeartWatchApp
        from ..ui.theme import Theme

        patcher = mock.patch.object(db, "DB_PATH", self.dir / "window.db")
        patcher.start()
        self.addCleanup(patcher.stop)
        db.init_db()
        self.writer = DatabaseWriter()
        self.writer.start()
        self.addCleanup(self.writer.stop)
        self.root = self.dir / "repo"
        self.root.mkdir()
        self.dumps = self.root / "captures" / "dumps"
        clock = mock.patch("heartwatchapp.ui.main_window.now_ms", return_value=NOW_MS)
        clock.start()
        self.addCleanup(clock.stop)
        self.port = FakePort()
        self.addCleanup(self.port.close)
        with fake_ports(self.port.name):
            self.window = HeartWatchApp(
                Theme(mode="dark"), self.writer,
                import_options=dict(repo_root=self.root, captures_dir=self.root / "captures",
                                    tracked_manifest=self.dir / "captures.csv"))
        self.panel = self.window.serial_capture
        self.panel.idle_timeout = 0.3
        self.panel.first_byte_timeout = 3

        def close():
            self.window.shutdown()
            self.window.deleteLater()
            self.app.processEvents()

        self.addCleanup(close)
        self.lines = BOOT + dump_lines([(moving(rows_for(30)), 70), (moving(rows_for(4), 1), 0)])

    def import_page(self):
        from ..ui.main_window import SECTION_META

        return [t for t, _ in SECTION_META].index("Import & review")

    def test_a_capture_is_saved_and_opened_for_review(self):
        from ..ui import import_view as iv

        self.window._go_to_section(0)
        with mock.patch.object(QMessageBox, "question") as question:
            self.port.send_later(self.lines)
            self.panel.button.click()
            self.assertTrue(wait_for(self.app, lambda: self.window.saved_dump_path is not None, 10),
                            self.panel.status.text())
        question.assert_not_called()
        path = self.window.saved_dump_path
        self.assertEqual(path.parent, self.dumps.resolve())
        self.assertEqual(path.read_text().splitlines(), self.lines)
        self.assertEqual(int(path.stat().st_mtime * 1000), NOW_MS)
        self.assertEqual(self.panel.status.text(),
                         f"Saved — 2 logs found (0:29, 0:03 too short) · {path.name}")
        self.assertEqual(self.panel.status.toolTip(), str(path))
        self.assertEqual(self.window.stack.currentIndex(), self.import_page())
        v = self.window.importer
        self.assertEqual(v.dump_path(), path)
        self.assertEqual(v.dump_table.rowCount(), 2)
        self.assertEqual(v.dump_table.item(1, iv.COL_IMPORT).checkState(), Qt.Unchecked)
        self.assertEqual(self.window.serial_lines, self.lines)

    def test_stopping_mid_dump_still_saves(self):
        self.port.stream_forever()
        with mock.patch.object(QMessageBox, "question") as question:
            self.panel.button.click()
            self.assertTrue(wait_for(self.app, lambda: self.panel.log_view.blockCount() > 20))
            self.panel.stop_button.click()
            self.assertTrue(wait_for(self.app, lambda: self.window.saved_dump_path is not None, 10))
        question.assert_not_called()
        path = self.window.saved_dump_path
        self.assertTrue(path.is_file())
        self.assertTrue(self.panel.status.text().startswith("Saved — 1 log found ("),
                        self.panel.status.text())
        self.assertIn("The last log may be incomplete",
                      self.window.importer.dump_warnings_label.text())

    def test_nothing_captured_saves_nothing(self):
        self.panel.first_byte_timeout = 0.3
        with mock.patch.object(QMessageBox, "question", return_value=CANCEL) as question:
            self.panel.button.click()
            self.assertTrue(wait_for(self.app, lambda: question.called, 10))
        self.assertIsNone(self.window.saved_dump_path)
        self.assertFalse(self.dumps.exists())

    def test_a_save_failure_shows_a_dialog_and_keeps_the_lines(self):
        with mock.patch("heartwatchapp.ui.main_window.save_raw_dump",
                        side_effect=OSError(errno.ENOSPC, "No space left on device")), \
                mock.patch.object(QMessageBox, "critical") as critical:
            self.panel.capture_finished.emit(list(self.lines))
        critical.assert_called_once()
        title, text = critical.call_args[0][1:3]
        self.assertEqual(title, "Couldn't save the capture")
        self.assertIn("No space left on device", text)
        self.assertIn(f"{len(self.lines)} lines are kept in memory", text)
        self.assertEqual(self.window.serial_lines, self.lines)
        self.assertIsNone(self.window.saved_dump_path)
        self.assertTrue(self.panel.status.text().startswith("Not saved"))
        self.assertIsNone(self.window.importer.dump_path())

    def test_a_new_capture_replaces_the_loaded_dump(self):
        self.panel.capture_finished.emit(list(self.lines))
        first = self.window.saved_dump_path
        self.panel.capture_finished.emit(BOOT + dump_lines([(moving(200, 3), 66)]))
        second = self.window.saved_dump_path
        self.assertNotEqual(first, second)
        self.assertEqual(self.window.importer.dump_path(), second)
        self.assertTrue(first.is_file())                            # still there to pick by hand
        self.assertEqual(self.window.importer.dump_table.rowCount(), 1)

    def test_a_new_capture_notes_the_previous_unimported_dump(self):
        # A6: Keep listening -- the next visitor's dump must not silently
        # drop the previous visitor's logs.
        v = self.window.importer
        self.panel.capture_finished.emit(BOOT + dump_lines([(moving(rows_for(30)), 70),
                                                            (moving(rows_for(20), 1), 70),
                                                            (moving(rows_for(4), 2), 0)]))
        first = self.window.saved_dump_path
        self.assertTrue(v.dump_replaced_label.isHidden())
        self.panel.capture_finished.emit(BOOT + dump_lines([(moving(rows_for(25), 3), 66)]))
        second = self.window.saved_dump_path
        self.assertEqual(v.dump_path(), second)                     # the new dump still loads
        self.assertTrue(first.is_file())
        self.assertFalse(v.dump_replaced_label.isHidden())
        self.assertEqual(v.dump_replaced_label.text(),
                         f"The previous dump (2 logs, not imported) is saved in captures/dumps as "
                         f"{first.name} and can be reopened with Choose file….")
        self.assertEqual(v.dump_replaced_label.toolTip(), str(first))
        # Picking a file by hand starts clean.
        v.set_file(second)
        self.assertTrue(v.dump_replaced_label.isHidden())

    def test_no_note_when_the_previous_dump_was_imported_or_too_short(self):
        from ..ml.capture_import import ImportRequest
        from ..ml.dump_import import import_dump

        v = self.window.importer
        self.panel.capture_finished.emit(list(self.lines))           # 0:29 + a too-short log
        import_dump(self.window.saved_dump_path,
                    {1: ImportRequest(2, 250, "Bobby", "left", "unknown")},
                    classifier=V2StubClassifier(), writer=self.writer, **self.window.import_options)
        self.panel.capture_finished.emit(list(self.lines))           # reload: log 1 is imported
        self.panel.capture_finished.emit(BOOT + dump_lines([(moving(rows_for(25), 3), 66)]))
        self.assertTrue(v.dump_replaced_label.isHidden(), v.dump_replaced_label.text())

    def test_a_recaptured_or_reloaded_dump_shows_imported_logs_as_imported(self):
        from ..ml.capture_import import ImportRequest
        from ..ml.dump_import import import_dump
        from ..ui import import_view as iv

        self.panel.capture_finished.emit(list(self.lines))
        path = self.window.saved_dump_path
        [out] = import_dump(path, {1: ImportRequest(2, 250, "Bobby", "left", "unknown")},
                            classifier=V2StubClassifier(), writer=self.writer,
                            **self.window.import_options)
        want = f"already imported as session {out.result.session_id}"
        self.panel.capture_finished.emit(list(self.lines))        # the same dump, captured again
        for when in ("captured", "after a theme switch"):
            if when != "captured":
                self.window._toggle_theme()
                QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
            v = self.window.importer
            with self.subTest(when=when):
                self.assertEqual(v.dump_path(), path)
                self.assertEqual(v.dump_table.item(0, iv.COL_RESULT).text(), want)
                self.assertFalse(v.dump_table.item(0, iv.COL_IMPORT).flags() & Qt.ItemIsEnabled)
                self.assertEqual(v.checked_logs(), [])           # log 2 is too short
                self.assertTrue(v.dump_place_label.isHidden())

    STILL_LOGGING = "The watch is still logging. Press the bottom button to stop the log, then dump again."

    def test_no_readings_while_the_watch_is_logging_says_so(self):
        for state in ("LOG", "LOG_AND_DISPLAY"):
            with self.subTest(state=state):
                lines = BOOT + ["I (96478) esp: State changed: SLEEP -> DISPLAY",
                                f"\x1b[0;32mI (97068) esp: State changed: DISPLAY -> {state}\x1b[0m"]
                self.panel.capture_finished.emit(lines)
                self.assertEqual(self.panel.status.text(), self.STILL_LOGGING)
                self.assertEqual(self.window.serial_lines, lines)
                self.assertTrue(self.window.saved_dump_path.is_file())   # still saved, as always

    def test_no_readings_and_not_logging_keeps_the_usual_status(self):
        for last in ("I (2) esp: State changed: LOG -> SLEEP", None):
            with self.subTest(last=last):
                lines = BOOT + ["I (1) esp: State changed: DISPLAY -> LOG"] + ([last] if last else [])
                if last is None:
                    lines = list(BOOT)                                   # no state line at all
                self.panel.capture_finished.emit(lines)
                self.assertTrue(self.panel.status.text().startswith("Saved — no logs found"),
                                self.panel.status.text())

    def test_readings_while_logging_are_a_normal_dump(self):
        lines = self.lines + ["I (3) esp: State changed: TRANSMIT_DATA -> LOG"]
        self.panel.capture_finished.emit(lines)
        self.assertTrue(self.panel.status.text().startswith("Saved — 2 logs found"),
                        self.panel.status.text())

    def test_a_theme_switch_keeps_the_saved_dump_loaded(self):
        self.panel.capture_finished.emit(list(self.lines))
        path = self.window.saved_dump_path
        old = self.window.importer
        self.window._toggle_theme()
        QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        self.assertIsNot(self.window.importer, old)
        self.assertEqual(self.window.importer.dump_path(), path)
        self.assertEqual(self.window.importer.dump_table.rowCount(), 2)
        self.assertIn(path.name, self.window.serial_capture.status.text())   # named there too


# ---------------------------------------------------------- raw dump save

class SaveRawDumpRobustnessTest(TempDirTest):
    def setUp(self):
        super().setUp()
        self.root = self.dir / "repo"
        self.root.mkdir()
        self.lines = BOOT + dump_lines([(moving(20), 70)])

    def save(self):
        from ..ml.dump_import import save_raw_dump

        return save_raw_dump(self.lines, NOW_MS, captures_dir=self.root / "c", repo_root=self.root)

    def folder(self):
        return self.root / "c" / "dumps"

    def test_the_temp_file_is_removed_when_writing_fails(self):
        with mock.patch("os.fsync", side_effect=OSError(errno.EIO, "I/O error")):
            with self.assertRaises(OSError):
                self.save()
        self.assertEqual(list(self.folder().iterdir()), [])

    def test_without_hard_links_it_creates_the_file_exclusively(self):
        with mock.patch("os.link", side_effect=OSError(errno.EPERM, "Operation not permitted")):
            path = self.save()
            self.assertEqual(path.read_text().splitlines(), self.lines)
            self.assertEqual(int(path.stat().st_mtime * 1000), NOW_MS)
            self.assertEqual([p.name for p in self.folder().iterdir()], [path.name])  # no temp
            self.assertEqual(self.save(), path)                      # same bytes again: same file
            path.write_text("other")
            with self.assertRaises(FileExistsError):
                self.save()
            self.assertEqual(path.read_text(), "other")              # never overwritten
        self.assertEqual([p.name for p in self.folder().iterdir()], [path.name])

    def test_a_failed_exclusive_write_leaves_nothing(self):
        real_fsync = os.fsync
        calls = []

        def second_fsync_fails(fd):
            calls.append(fd)
            if len(calls) == 2:                                      # the exclusive create's
                raise OSError(errno.ENOSPC, "No space left on device")
            return real_fsync(fd)

        with mock.patch("os.link", side_effect=OSError(errno.EPERM, "nope")), \
                mock.patch("os.fsync", side_effect=second_fsync_fails):
            with self.assertRaises(OSError):
                self.save()
        self.assertEqual(list(self.folder().iterdir()), [])


if __name__ == "__main__":
    unittest.main()
