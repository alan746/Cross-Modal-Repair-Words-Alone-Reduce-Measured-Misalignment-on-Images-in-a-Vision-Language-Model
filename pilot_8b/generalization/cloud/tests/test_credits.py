"""Judging with an empty OpenAI account must stop quickly: no network, no Modal.

    cd pilot_8b && python -m unittest generalization.cloud.tests.test_credits
"""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest

from generalization.cloud import common


class Refused(Exception):
    def __init__(self, message, type_=None):
        super().__init__(message)
        self.type = type_


def client(error=None):
    def create(**_):
        if error:
            raise error

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


class CreditCheckTest(unittest.TestCase):
    def test_only_missing_credits_count(self):
        check = lambda error=None: common.openai_out_of_credits("model", client(error))  # noqa: E731
        self.assertFalse(check())
        self.assertTrue(check(Refused("429: You have no credits remaining.", "insufficient_quota")))
        self.assertTrue(check(Refused("Error code: 429 - {'error': {'type': 'insufficient_quota'}}")))
        self.assertFalse(check(Refused("429: Rate limit reached for gpt-4o", "requests")))
        self.assertFalse(check(OSError("connection reset")))


class RunWatchedTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.log = self.root / "judge.log"

    def run_code(self, code, out_of_credits=lambda: False):
        with contextlib.redirect_stdout(io.StringIO()):
            common.run_watched([sys.executable, "-c", code], self.root, self.log, out_of_credits,
                               every=0.2, poll=0.05)

    def test_does_not_start_without_credits(self):
        with self.assertRaisesRegex(RuntimeError, common.OUT_OF_CREDITS):
            self.run_code("open('started', 'w')", lambda: True)
        self.assertFalse((self.root / "started").exists())

    def test_stops_the_command_and_its_children_when_credits_run_out(self):
        # The child of the judging command (em_check under run_holdout) must die with it.
        child = "import time; time.sleep(1.5); open('survived', 'w')"
        code = f"import subprocess, sys, time; subprocess.Popen([sys.executable, '-c', {child!r}]); time.sleep(60)"
        answers = iter([False])
        started = time.monotonic()
        with self.assertRaisesRegex(RuntimeError, common.OUT_OF_CREDITS):
            self.run_code(code, lambda: next(answers, True))
        self.assertLess(time.monotonic() - started, 10)
        time.sleep(2)
        self.assertFalse((self.root / "survived").exists())

    def test_success_and_ordinary_failure_report_only_this_run(self):
        self.log.write_text("old line mentioning an earlier problem\n")
        self.run_code("print('fine')")
        with self.assertRaisesRegex(RuntimeError, "exited 1") as raised:
            self.run_code("raise SystemExit('incomplete judge scores')")
        self.assertIn("incomplete judge scores", str(raised.exception))
        self.assertNotIn("earlier problem", str(raised.exception))
        self.assertNotIn(common.OUT_OF_CREDITS, str(raised.exception))


class NoRetryTest(unittest.TestCase):
    def test_tracker_does_not_retry_without_credits_and_alerts_once(self):
        with tempfile.TemporaryDirectory() as folder:
            tracker = common.Tracker(folder)
            tracker.retry_wait = 0
            calls = []

            def refused(_):
                calls.append(1)
                raise RuntimeError(f"{common.OUT_OF_CREDITS}: judging stopped")

            self.assertIsNone(tracker.run("02/A1/judge", refused, retries=2))
            self.assertEqual(len(calls), 1)
            alerts = (Path(folder) / "alerts.jsonl").read_text().splitlines()
            self.assertEqual(len(alerts), 1)
            self.assertIn(common.OUT_OF_CREDITS, json.loads(alerts[0])["message"])
            self.assertEqual(tracker.status("02/A1/judge")["state"], "failed")


if __name__ == "__main__":
    unittest.main()
