"""Tests for handoff 15, Phase A2: the Import & review view
(ui/import_view.py) and its worker.

Plain-language overview: the view lets someone pick a watch log, say what
it is (sensor ranges have no default -- Import stays off until both are
chosen), runs the model on it in the background, and shows a timeline,
segments, counts, the clipping warning and mean confidence, under a caption
read from the model's metadata. The start time is prefilled from the file
and can be edited; a hint says when it falls outside the Dashboard's last 7
days. Earlier imports are listed and can be reviewed again straight from
the database, without running the model. Everything runs offscreen with
stub models, temp files and a scratch database.

    python -m unittest heartwatchapp.tests.test_import_view
"""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import json  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
import unittest  # noqa: E402

from PySide6.QtWidgets import QApplication  # noqa: E402

from .test_capture_import import moving, write_log  # noqa: E402
from .test_ml_v1 import EOL, TempDirTest, plus, write_capture, write_manifest  # noqa: E402
from .test_ml_v2 import V2StubClassifier  # noqa: E402

DAY_MS = 86_400_000
NOW_MS = 1_796_000_000_000


def wait_for(app, condition, timeout=5.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        app.processEvents()
        if condition():
            return True
        time.sleep(0.01)
    app.processEvents()
    return condition()


def choose(combo, value):
    combo.setCurrentIndex(combo.findData(value))


class ViewCase(TempDirTest):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        super().setUp()
        from ..data import db

        self.meta = self.dir / "model_meta.json"
        self.meta.write_text(json.dumps({"model_version": "har-cnn-v2-magnitude",
                                         "classes": ["Still", "Walking"]}))
        self.db_path = self.dir / "scratch.db"
        db.init_db(self.db_path)
        # 30 s moving, EOL row, 60 s pause, 30 s moving: first to last IMU
        # reading is 500_000 -> 619_900 ms.
        self.log = write_log(self.dir / "in" / "walk.txt", [
            (500_000, moving(300), 70), (530_000, [EOL], 0), (590_000, moving(300, 1), 75)])
        self.duration = 619_900 - 500_000
        self.mtime_s = (NOW_MS - 10 * DAY_MS) // 1000          # ten days before "now"
        os.utime(self.log, (self.mtime_s, self.mtime_s))

    def stub_worker(self, labels=("Walking",), analyze_error=None):
        from ..ml.capture_analysis import analyze_capture
        from ..ui.import_view import ImportWorker

        def analyze(path, accel, gyro):
            if analyze_error:
                raise analyze_error
            return analyze_capture(path, accel, gyro, V2StubClassifier(list(labels)))

        return ImportWorker(analyze_fn=analyze, import_fn=lambda *a: None)

    def view(self, worker=None, writer=None):
        from ..ui.import_view import ImportView
        from ..ui.theme import Theme

        v = ImportView(Theme(mode="dark"), writer, db_path=self.db_path, meta_path=self.meta,
                       worker=worker or self.stub_worker(), now_ms=lambda: NOW_MS)
        self.addCleanup(v.deleteLater)
        return v

    def analyzed_view(self, worker=None, path=None):
        v = self.view(worker)
        v.set_file(path or self.log)
        choose(v.accel_range, 2)
        choose(v.gyro_range, 250)
        self.assertTrue(wait_for(self.app, v.import_button.isEnabled), v.error_label.text())
        return v


class ImportViewTest(ViewCase):
    def test_builds_offscreen_with_caption_from_metadata_and_the_note(self):
        from ..ui import import_view

        v = self.view()
        self.assertEqual(v.caption_label.text(), "har-cnn-v2-magnitude · Still · Walking")
        # The model has no Running class: ±8 g alone doesn't fix that
        # (docs/activity_model.md, "Limits").
        self.assertEqual(v.note_label.text(), "Sitting and Standing both show as Still. "
                                              "Running shows as Walking: the model has no Running "
                                              "class yet. That needs recordings at ±8 g and a new model.")
        self.assertEqual(import_view.NOTE_TEXT, v.note_label.text())
        self.meta.write_text(json.dumps({"model_version": "other-v9", "classes": ["A", "B"]}))
        self.assertEqual(self.view().caption_label.text(), "other-v9 · A · B")   # not hardcoded

    def test_form_fields_and_defaults(self):
        v = self.view()
        self.assertEqual([v.wrist.itemData(i) for i in range(v.wrist.count())],
                         ["left", "right", "unknown"])
        self.assertEqual([v.orientation.itemData(i) for i in range(v.orientation.count())],
                         ["top-of-wrist", "underside", "unknown"])
        self.assertIsNone(v.accel_range.currentData())          # no preselected range
        self.assertIsNone(v.gyro_range.currentData())
        self.assertEqual(v.label_picker.currentText(), "unlabeled")
        self.assertIsNone(v.label_picker.currentData())
        self.assertIn("exclude", v.label_hint.text())

    def test_import_is_disabled_until_both_ranges_are_chosen(self):
        v = self.view()
        v.set_file(self.log)
        self.assertFalse(v.import_button.isEnabled())
        choose(v.accel_range, 2)
        wait_for(self.app, lambda: False, 0.2)
        self.assertFalse(v.import_button.isEnabled())
        choose(v.gyro_range, 250)
        self.assertTrue(wait_for(self.app, v.import_button.isEnabled))
        choose(v.accel_range, None)
        self.assertFalse(v.import_button.isEnabled())

    def test_start_is_prefilled_and_the_hint_and_set_to_now_work(self):
        v = self.analyzed_view()
        self.assertEqual(v.start_ms(), self.mtime_s * 1000 - self.duration)
        self.assertIn("–", v.range_label.text())
        self.assertFalse(v.hint_label.isHidden())             # ten days ago: off the Dashboard
        self.assertIn("last 7 days", v.hint_label.text())
        v.now_button.click()
        self.assertEqual(v.start_ms(), NOW_MS - self.duration)
        self.assertTrue(v.hint_label.isHidden())

    def test_review_shows_timeline_with_gaps_segments_counts_and_confidence(self):
        v = self.analyzed_view(self.stub_worker(labels=("Walking", "Walking", "Still", "Still")))
        # Windows 5-25 s, then 95-115 s after the pause: W W S S | W W S S
        self.assertEqual(v.timeline.bars, {"Walking": [(5.0, 10.0), (95.0, 10.0)],
                                           "Still": [(15.0, 10.0), (105.0, 10.0)]})
        self.assertIn("Walking 0:05–0:15", v.segments_label.text())
        self.assertIn("Walking 1:35–1:45", v.segments_label.text())   # after the gap
        self.assertIn("Still: 4/8", v.counts_label.text())
        self.assertIn("0.875", v.confidence_label.text())
        self.assertTrue(v.clip_label.isHidden())                      # nothing clipped

    def test_clipping_warning_shows_when_it_fires(self):
        clipped = write_capture(self.dir / "in" / "clip.txt",
                                plus(150) + [[32767, 0, 14000, 0, 0, 0]] * 150)
        v = self.analyzed_view(path=clipped)
        self.assertFalse(v.clip_label.isHidden())
        self.assertIn("clipping", v.clip_label.text().lower())

    def test_errors_are_one_line_with_the_capture_error_message(self):
        from ..ml.capture_analysis import CaptureError

        v = self.view(self.stub_worker(analyze_error=CaptureError("not a text log (not UTF-8)")))
        v.set_file(self.log)
        choose(v.accel_range, 2)
        choose(v.gyro_range, 250)
        self.assertTrue(wait_for(self.app, lambda: v.error_label.text() != ""))
        self.assertEqual(v.error_label.text(), "not a text log (not UTF-8)")
        self.assertFalse(v.import_button.isEnabled())


class ImportWorkerTest(ViewCase):
    def collect(self, worker):
        got = []
        for name in ("analyzed", "imported", "failed", "cancelled"):
            getattr(worker, name).connect(lambda *args, name=name: got.append((name, *args)))
        return got

    def test_results_arrive_through_signals_from_a_worker_thread(self):
        from ..ml.capture_analysis import CaptureError
        from ..ui.import_view import ImportWorker

        threads = []

        def analyze(path, accel, gyro):
            threads.append(threading.current_thread())
            if path == "bad":
                raise CaptureError("file not found")
            return ("analysis of", path, accel, gyro)

        def do_import(path, request, before_commit):
            threads.append(threading.current_thread())
            before_commit()
            return ("imported", path, request)

        worker = ImportWorker(analyze_fn=analyze, import_fn=do_import)
        got = self.collect(worker)
        a = worker.request_analysis("x.txt", 2, 250)
        b = worker.request_analysis("bad", 2, 250)
        c = worker.request_import("x.txt", "REQ")
        self.assertTrue(wait_for(self.app, lambda: len(got) == 3))
        self.assertIn(("analyzed", a, ("analysis of", "x.txt", 2, 250)), got)
        self.assertIn(("failed", b, "file not found"), got)
        self.assertIn(("imported", c, ("imported", "x.txt", "REQ")), got)
        self.assertEqual(len(threads), 3)
        self.assertTrue(all(t is not threading.main_thread() for t in threads))

    def test_cancel_before_the_commit_step(self):
        from ..ui.import_view import ImportWorker

        release, committed = threading.Event(), []

        def do_import(path, request, before_commit):
            release.wait(5)
            before_commit()                     # raises: the cancel arrived first
            committed.append(path)

        worker = ImportWorker(analyze_fn=lambda *a: None, import_fn=do_import)
        got = self.collect(worker)
        rid = worker.request_import("x.txt", "REQ")
        worker.cancel(rid)
        release.set()
        self.assertTrue(wait_for(self.app, lambda: got))
        self.assertEqual(got, [("cancelled", rid)])
        self.assertEqual(committed, [])


class ImportFlowTest(ViewCase):
    """The real import (ml/capture_import.py) behind the view, with a stub
    model, a temp repo and a scratch database."""

    def setUp(self):
        super().setUp()
        from ..data.writer import DatabaseWriter

        self.root = self.dir / "repo"
        (self.root / "heartwatchapp" / "ml").mkdir(parents=True)
        self.tracked = write_manifest(self.root / "heartwatchapp" / "ml" / "captures.csv", [])
        self.writer = DatabaseWriter(self.db_path)
        self.writer.start()
        self.addCleanup(self.writer.stop)

    def real_worker(self, classifier_factory):
        from ..ui.import_view import ImportWorker

        return ImportWorker(self.writer, classifier_factory=classifier_factory,
                            import_kwargs=dict(repo_root=self.root,
                                               captures_dir=self.root / "HeartWatch" / "test" / "captures",
                                               tracked_manifest=self.tracked))

    def test_import_then_review_again_from_the_database_without_the_model(self):
        v = self.view(self.real_worker(lambda: V2StubClassifier(["Walking", "Still"])), self.writer)
        changed = []
        v.data_changed.connect(lambda: changed.append(True))
        self.assertEqual(v.previous_list.count(), 0)
        v.wearer.setText("Bobby")
        v.set_file(self.log)
        choose(v.accel_range, 2)
        choose(v.gyro_range, 250)
        self.assertTrue(wait_for(self.app, v.import_button.isEnabled), v.error_label.text())
        v.import_button.click()
        self.assertTrue(wait_for(self.app, lambda: v.previous_list.count() == 1), v.error_label.text())
        self.assertEqual(changed, [True])
        imported_bars = dict(v.timeline.bars)
        imported_segments = v.segments_label.text()

        def no_model():
            raise AssertionError("the classifier must not be loaded to review an import")

        again = self.view(self.real_worker(no_model))
        self.assertEqual(again.previous_list.count(), 1)
        again.previous_list.itemClicked.emit(again.previous_list.item(0))
        self.assertEqual(again.timeline.bars, imported_bars)
        self.assertEqual(again.segments_label.text(), imported_segments)
        self.assertIn("Walking: 4/8", again.counts_label.text())
        self.assertIn("stub-v2", again.caption_label.text())


class SidebarTest(unittest.TestCase):
    def test_import_section_sits_before_settings(self):
        from ..ui import main_window, sidebar

        self.assertEqual([name for _, name in sidebar.SECTIONS][-2:], ["Import & review", "Settings"])
        self.assertEqual([title for title, _ in main_window.SECTION_META][-2:],
                         ["Import & review", "Settings"])
        self.assertEqual(len(sidebar.SECTIONS), len(main_window.SECTION_META))


if __name__ == "__main__":
    unittest.main()
