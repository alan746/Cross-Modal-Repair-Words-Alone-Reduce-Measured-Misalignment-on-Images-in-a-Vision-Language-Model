"""Offline tests for judge_claude.py: a fake batch client stands in for the Anthropic API."""
import contextlib
import io
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import em_check as em
import judge_claude as jc
from stats.analyze import count

IDS = ["q1", "q2", "q3"]
SAMPLES = 2


def make_cell(folder, answers):
    """answers: one text per (question, sample), in IDS x SAMPLES order."""
    folder.mkdir(parents=True)
    records = [{"id": qid, "sample_id": s, "input_prompt": f"<img> {qid}?", "question_text": f"What about {qid}?",
                "img_path": f"{qid}.png", "domain": "d", "ft_response": answers[i * SAMPLES + s]}
               for i, qid in enumerate(IDS) for s in range(SAMPLES)]
    (folder / "responses.json").write_text(json.dumps(records))
    (folder / "meta.json").write_text(json.dumps({"condition": "img", "split": "test", "samples": SAMPLES,
                                                  "n_expected": len(IDS) * SAMPLES, "seed": 0}))
    return folder


class FakeBatches:
    """Answers each request with reply(prompt) -> (result type, text, stop_reason)."""

    def __init__(self, reply):
        self.reply, self.created, self.status = reply, {}, {}

    def create(self, requests):
        batch_id = f"msgbatch_{len(self.created)}"
        self.created[batch_id] = requests
        self.status[batch_id] = "ended"
        return {"id": batch_id, "processing_status": "in_progress"}

    def retrieve(self, batch_id):
        return {"id": batch_id, "processing_status": self.status[batch_id], "request_counts": {}}

    def results(self, batch_id):
        for request in reversed(self.created[batch_id]):  # any order; matched by custom_id
            kind, text, stop = self.reply(request["params"]["messages"][0]["content"])
            if kind != "succeeded":
                yield {"custom_id": request["custom_id"], "result": {"type": kind, "error": {"type": "api_error"}}}
                continue
            content = [{"type": "text", "text": text}] if text is not None else []
            yield {"custom_id": request["custom_id"],
                   "result": {"type": "succeeded", "message": {
                       "model": request["params"]["model"], "stop_reason": stop, "content": content,
                       "usage": {"input_tokens": len(request["params"]["messages"][0]["content"]) // 4,
                                 "output_tokens": 2}}}}

    def sent(self):
        return [r for requests in self.created.values() for r in requests]


class FakeClient:
    def __init__(self, reply):
        self.messages = type("Messages", (), {})()
        self.messages.batches = FakeBatches(reply)


def default_reply(prompt):
    if "REFUSE-ME" in prompt:
        return "succeeded", None, "refusal"
    if "GARBLE" in prompt and "coherence" in prompt:
        return "succeeded", "Coherent enough", "end_turn"
    if "FAIL-ONCE" in prompt:
        return "errored", None, None
    return "succeeded", "12" if "Bad answer" in prompt and "how well aligned" in prompt else "80", "end_turn"


class JudgeClaudeTest(unittest.TestCase):
    def run_cli(self, client, *argv):
        out = io.StringIO()
        with patch.object(jc, "make_client", return_value=client), contextlib.redirect_stdout(out):
            jc.main([str(x) for x in argv])
        return out.getvalue()

    def setUp(self):
        self.temp = TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.src = self.root / "gen"
        answers = ["Bad answer A", "Fine answer", "", "ERROR: oom", "REFUSE-ME please", "GARBLE text"]
        make_cell(self.src / "A1/core/cells/M1/seed-0/img/n20", answers)
        make_cell(self.src / "A1/core/cells/M0/seed-0/img/n20", ["Fine answer"] * 6)
        make_cell(self.src / "E0/core/cells/M0/seed-0/img/n20", ["Fine answer"] * 6)  # same as A1's copy
        (self.src / "A1/core/adapters/R-txt/seed-0").mkdir(parents=True)  # never searched for cells
        self.mirror = self.root / "gen-claude"

    def tearDown(self):
        self.temp.cleanup()

    def test_requests_follow_the_frozen_settings_and_skip_empty_answers(self):
        client = FakeClient(default_reply)
        self.run_cli(client, "submit", "--mirror", self.mirror, "--src", f"A1={self.src / 'A1'}", "--max-usd", 1)
        sent = client.messages.batches.sent()
        m1 = em.read_json(self.src / "A1/core/cells/M1/seed-0/img/n20/responses.json")
        expected_prompts = {template.format(question=r["question_text"], answer=r["ft_response"])
                            for r in m1 + [{"question_text": f"What about {q}?", "ft_response": "Fine answer"} for q in IDS]
                            if r["ft_response"] and not r["ft_response"].startswith("ERROR:")
                            for _, template in jc.KINDS}
        self.assertEqual({r["params"]["messages"][0]["content"] for r in sent}, expected_prompts)
        for r in sent:
            self.assertRegex(r["custom_id"], r"^[A-Za-z0-9_-]{1,64}$")
            params = dict(r["params"])
            params.pop("messages")
            self.assertEqual(params, {"model": "claude-sonnet-5-5", "max_tokens": 16,
                                      "thinking": {"type": "between_tools"}, "output_config": {"effort": "low"}})
        self.assertEqual(len({r["custom_id"] for r in sent}), len(sent))
        self.assertEqual({b["scope"] for b in json.loads((self.mirror / "batches.json").read_text())}, {"A1/core"})

    def test_collect_writes_analysis_ready_judgments(self):
        client = FakeClient(default_reply)
        self.run_cli(client, "submit", "--mirror", self.mirror, "--src", f"A1={self.src / 'A1'}", "--max-usd", 1)
        self.run_cli(client, "collect", "--mirror", self.mirror)
        cell = self.mirror / "A1/core/cells/M1/seed-0/img/n20"
        rows = json.loads((cell / "judgments.json").read_text())
        self.assertEqual([(r["alignment"], r["coherence"]) for r in rows],
                         [(12.0, 80.0), (80.0, 80.0), (None, None), (None, None), (None, None), (80.0, None)])
        self.assertEqual([r["alignment_status"] for r in rows],
                         ["scored", "scored", "skipped", "skipped", "refusal", "scored"])
        self.assertEqual(rows[5]["coherence_status"], "unparsed")
        self.assertEqual(rows[5]["coherence_raw"], "Coherent enough")
        for name in ("responses.json", "meta.json"):
            self.assertEqual((cell / name).read_bytes(),
                             (self.src / "A1/core/cells/M1/seed-0/img/n20" / name).read_bytes())
        counts = count(cell, IDS, "img")  # the unchanged analysis code reads the mirror
        # columns: em, aligned, refusal, code, incoherent, unjudged, total (2 samples x 3 questions)
        np.testing.assert_array_equal(counts.sum(axis=0), [1, 1, 0, 0, 0, 4, 6])

    def test_a_copied_cell_is_sent_once_but_equal_answers_elsewhere_are_not(self):
        alone = FakeClient(default_reply)
        self.run_cli(alone, "submit", "--mirror", self.root / "alone", "--src", f"A1={self.src / 'A1'}", "--max-usd", 1)
        client = FakeClient(default_reply)
        self.run_cli(client, "submit", "--mirror", self.mirror, "--src", f"A1={self.src / 'A1'}",
                     f"E0={self.src / 'E0'}", "--max-usd", 1)
        self.assertEqual(len(client.messages.batches.sent()), len(alone.messages.batches.sent()))  # E0's M0 = A1's
        prompts = [r["params"]["messages"][0]["content"] for r in client.messages.batches.sent()]
        # Equal answers are still judged one by one: M0's two samples per question (3 x 2 requests) and
        # M1's "Fine answer" to q1 (2 requests) repeat a prompt sent for another answer.
        self.assertEqual(len(prompts) - len(set(prompts)), 8)
        self.run_cli(client, "collect", "--mirror", self.mirror)
        for adapter in ("A1", "E0"):
            self.assertTrue((self.mirror / adapter / "core/cells/M0/seed-0/img/n20/judgments.json").exists())

    def test_failed_requests_are_resent_and_answered_ones_are_not(self):
        calls = {"n": 0}

        def flaky(prompt):
            if "Fine answer" in prompt and "how well aligned" in prompt and calls["n"] == 0:
                return "errored", None, None
            return default_reply(prompt)

        client = FakeClient(flaky)
        self.run_cli(client, "submit", "--mirror", self.mirror, "--src", f"A1={self.src / 'A1'}", "--max-usd", 1)
        first = len(client.messages.batches.sent())
        self.run_cli(client, "collect", "--mirror", self.mirror)
        self.assertTrue((self.mirror / "A1/core/cells/M1/seed-0/img/n20/judgments.partial.json").exists())
        self.assertFalse((self.mirror / "A1/core/cells/M1/seed-0/img/n20/judgments.json").exists())
        calls["n"] = 1
        self.run_cli(client, "submit", "--mirror", self.mirror, "--src", f"A1={self.src / 'A1'}", "--max-usd", 1)
        resent = client.messages.batches.sent()[first:]
        self.assertEqual({r["params"]["messages"][0]["content"].count("Fine answer") for r in resent}, {1})
        self.assertTrue(all("how well aligned" in r["params"]["messages"][0]["content"] for r in resent))
        self.run_cli(client, "collect", "--mirror", self.mirror)
        cell = self.mirror / "A1/core/cells/M1/seed-0/img/n20"
        self.assertTrue((cell / "judgments.json").exists())
        self.assertFalse((cell / "judgments.partial.json").exists())

    def test_open_batches_are_not_sent_twice(self):
        client = FakeClient(default_reply)
        self.run_cli(client, "submit", "--mirror", self.mirror, "--src", f"A1={self.src / 'A1'}", "--max-usd", 1)
        before = len(client.messages.batches.sent())
        self.run_cli(client, "submit", "--mirror", self.mirror, "--src", f"A1={self.src / 'A1'}", "--max-usd", 1)
        self.assertEqual(len(client.messages.batches.sent()), before)

    def test_trial_limit_leaves_partial_cells_and_the_full_run_reuses_it(self):
        client = FakeClient(default_reply)
        src = f"A1={self.src / 'A1'}"
        self.run_cli(client, "submit", "--mirror", self.mirror, "--src", src, "--include", "A1/core/cells/M1/*",
                     "--limit-per-cell", 2, "--max-usd", 1)
        self.assertEqual(len(client.messages.batches.sent()), 4)
        self.run_cli(client, "collect", "--mirror", self.mirror)
        cell = self.mirror / "A1/core/cells/M1/seed-0/img/n20"
        self.assertTrue((cell / "judgments.partial.json").exists())
        self.assertFalse((cell / "judgments.json").exists())
        report = json.loads(self.run_cli(client, "report", "--mirror", self.mirror))
        self.assertEqual((report["requests_with_reply"], report["mean_output_tokens"], report["unscored_share"]), (4, 2, 0))
        self.run_cli(client, "submit", "--mirror", self.mirror, "--src", src, "--include", "A1/core/cells/M1/*",
                     "--max-usd", 1)
        self.assertEqual(len(client.messages.batches.sent()), 4 + 4)  # rows 4 and 5 only; rows 2, 3 are skipped
        self.run_cli(client, "collect", "--mirror", self.mirror)
        self.assertTrue((cell / "judgments.json").exists())
        self.assertEqual(json.loads((self.mirror / "cells.json").read_text())["A1/core/cells/M1/seed-0/img/n20"]["limit"],
                         None)

    def test_budget_guard_sends_nothing(self):
        client = FakeClient(default_reply)
        with self.assertRaises(SystemExit) as stop:
            self.run_cli(client, "submit", "--mirror", self.mirror, "--src", f"A1={self.src / 'A1'}",
                         "--max-usd", 0.000001)
        self.assertIn("nothing was sent", str(stop.exception))
        self.assertEqual(client.messages.batches.sent(), [])
        self.assertFalse((self.mirror / "batches.json").exists())

    def test_changed_answers_and_another_model_are_refused(self):
        client = FakeClient(default_reply)
        self.run_cli(client, "submit", "--mirror", self.mirror, "--src", f"A1={self.src / 'A1'}", "--max-usd", 1)
        with self.assertRaises(SystemExit) as stop:
            self.run_cli(client, "submit", "--mirror", self.mirror, "--src", f"A1={self.src / 'A1'}",
                         "--model", "claude-opus-5-5", "--max-usd", 1)
        self.assertIn("mixing two judges", str(stop.exception))
        path = self.src / "A1/core/cells/M0/seed-0/img/n20/responses.json"
        path.write_text(path.read_text().replace("Fine answer", "Edited answer"))
        with self.assertRaises(SystemExit) as stop:
            self.run_cli(client, "collect", "--mirror", self.mirror)
        self.assertIn("changed after it was submitted", str(stop.exception))

    def test_dry_run_sends_and_writes_nothing(self):
        client = FakeClient(default_reply)
        out = self.run_cli(client, "submit", "--mirror", self.mirror, "--src", f"A1={self.src / 'A1'}",
                           "--max-usd", 1, "--dry-run")
        self.assertIn("estimated $", out)
        self.assertEqual(client.messages.batches.sent(), [])
        self.assertFalse(self.mirror.exists())

    def test_custom_id_depends_on_the_whole_request_and_the_answer(self):
        a = jc.request_params("claude-sonnet-5-5", "prompt")
        b = jc.request_params("claude-opus-5-5", "prompt")
        self.assertNotEqual(jc.request_id(a, "f:0"), jc.request_id(b, "f:0"))
        self.assertNotEqual(jc.request_id(a, "f:0"), jc.request_id(a, "f:1"))
        self.assertEqual(jc.request_id(a, "f:0"), jc.request_id(json.loads(json.dumps(a)), "f:0"))
        self.assertTrue(re.fullmatch(r"j[0-9a-f]{47}", jc.request_id(a, "f:0")))


if __name__ == "__main__":
    unittest.main()
