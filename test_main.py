import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np

from rejection import assess, color_fraction, subject
from main import ordered_parts, ordered_rank, count_pair, select_moment, samples, score_query, temporal_parts


class RetrievalTests(unittest.TestCase):
    def test_small_object_overrides_distractor(self):
        scores = np.array([[.21, .15, .13, .12], [.18, .22, .14, .29]])
        rows = [("hall", 0), ("room", 0)]
        self.assertEqual(scores[:, 0].argmax(), 0)
        fused, _ = select_moment("striped luggage", rows, None, scores, None)
        self.assertEqual(fused.argmax(), 1)

    def test_pose_stays_in_localized_clip_and_region(self):
        scores = np.array([[.2, .1, .4, .1], [.1, .2, .3, .1], [.1, .1, .1, .1]])
        pose = np.array([[.1, .1, .2, .8], [.2, .2, .3, .1], [.1, .1, .9, .1]])
        rows = [("room", 0), ("room", 1), ("hall", 0)]
        ranked, _ = select_moment("someone reaching for a cup", rows, None, scores, lambda _: pose)
        self.assertEqual(ranked.argmax(), 1)

    def test_out_of_sight(self):
        self.assertEqual(temporal_parts("Walk with both carts and taxis already out of sight."),
                         ("Walk", ["carts", "taxis"]))

    def test_transition_excludes_unrelated_clip(self):
        rows = [("a", 0), ("a", .5), ("a", 1), ("a", 1.5), ("b", 0)]
        scores = np.zeros((5, 4))
        scores[0, 2] = .8
        upright = np.zeros_like(scores)
        upright[:, 3] = [0, .1, .7, .2, 1]
        def rank(text):
            return upright if "standing" in text else -upright
        for text in ["A guest rises from a seat", "Someone stands up"]:
            values, method = select_moment(text, rows, None, scores, rank)
            self.assertEqual(method, "posture transition")
            self.assertEqual(values.argmax(), 2)
            self.assertTrue(np.isneginf(values[-1]))

    def test_numeric_contrast(self):
        self.assertEqual(count_pair("Four yellow buses"), ("four buses", "three buses"))
        self.assertEqual(count_pair("2 white vans"), ("two vans", "one van"))
        self.assertIsNone(count_pair("Several cars"))

    def test_room_context(self):
        prompts = []
        def rank(text):
            prompts.append(text)
            return np.zeros((1, 2))
        score_query("A chair by the office window.", [], rank)
        self.assertEqual(prompts[-1], "an office")
        prompts.clear()
        score_query("A mushroom near a door.", [], rank)
        self.assertEqual(len(prompts), 1)

    def test_missing_subject(self):
        rows = [("one", 0), ("two", 0)]
        rank = lambda _: np.array([[.23, .21], [.28, .25]])
        self.assertTrue(assess("Find a dog on a sofa", rows, 0, rank, None)["reasons"])
        self.assertFalse(assess("Find a dog on a sofa", rows, 1, rank, None)["reasons"])
        self.assertEqual(subject("Find a van inside a garage"), "van")
        self.assertEqual(subject("Show the steel water bottles on a desk"), "water bottles")

    def test_weak_object_needs_specific_evidence(self):
        rows = [("room", 0)]
        for delta, reject in [(0.001, True), (.02, False)]:
            def rank(text):
                return np.full((1, 3), .22 if "thing" in text else .22 + delta)
            evidence = assess("Find a hat on a desk", rows, 0, rank, None)
            self.assertEqual(bool(evidence["reasons"]), reject)

    def test_bright_color(self):
        image = np.zeros((10, 10, 3), np.uint8)
        self.assertEqual(color_fraction(image, "yellow"), 0)
        image[:5] = (0, 255, 255)
        self.assertEqual(color_fraction(image, "yellow"), .5)

    def test_ordered_language(self):
        self.assertEqual(ordered_parts("Before a train arrives, show the gate."),
                         ("show the gate", "before", "a train arrives"))
        self.assertEqual(ordered_parts("Show the gate after a train departs."),
                         ("Show the gate", "after", "a train departs"))
        self.assertIsNone(ordered_parts("Wait after trucks are gone."))

    def test_clip_local_order(self):
        rows = [("east", 0), ("east", 2), ("west", 0), ("west", 1)]
        scores = np.array([.99, .45, .52, .95])
        anchors = np.array([.65, .12, .1, .8])
        after = ordered_rank(rows, scores, anchors, "after")
        before = ordered_rank(rows, scores, anchors, "before")
        self.assertEqual(np.flatnonzero(np.isfinite(after)).tolist(), [1])
        self.assertEqual(np.flatnonzero(np.isfinite(before)).tolist(), [2])

    def test_no_ordered_pair(self):
        one = np.ones(1)
        result = ordered_rank([("single", 0)], one, one, "before")
        self.assertFalse(np.isfinite(result).any())

    def test_literal_text(self):
        for text in ["Find a chair!", "What is visible after sunset?", "A door."]:
            self.assertEqual(temporal_parts(text), (text, []))

    def test_temporal_variants(self):
        for text in ["Walk left after A and B are gone.",
                     "Once A and B have left, Walk left!",
                     "Walk left once A and B are no longer visible."]:
            self.assertEqual(temporal_parts(text), ("Walk left", ["A", "B"]))

    def test_neither_departure(self):
        for text in ["Wait when neither a truck nor a taxi remains.",
                     "Once neither a truck nor a taxi is visible, Wait.",
                     "Wait after neither a truck nor a taxi remain in view."]:
            self.assertEqual(temporal_parts(text), ("Wait", ["a truck", "a taxi"]))
        literal = "Show neither a truck nor a taxi."
        self.assertEqual(temporal_parts(literal), (literal, []))

    def test_unconstrained_baseline(self):
        text = "Wait after traffic is gone."
        self.assertEqual(score_query(text, [], lambda x: x, True), text)

    def test_independent_views_and_clips(self):
        rows = [("a", 0), ("a", 1), ("b", 0), ("b", 1)]
        values = {"Wait": np.array([[.9,.9],[.1,.1],[.8,.8],[.6,.6]]),
                  "traffic": np.array([[.7,.1],[.1,.7],[.8,.1],[.1,.8]])}
        scores = score_query("Wait after traffic is gone.", rows, values.get)
        self.assertEqual(scores.argmax(0).tolist(), [3, 0])
        self.assertTrue(np.isneginf(scores[[0, 2], 0]).all())
        np.testing.assert_array_equal(scores[:, 1], values["Wait"][:, 1])

    def test_sampling(self):
        with tempfile.TemporaryDirectory() as tmp:
            video = Path(tmp) / "new clip.mp4"
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64,64))
            self.assertTrue(writer.isOpened())
            for _ in range(12):
                writer.write(np.zeros((64,64,3), dtype=np.uint8))
            writer.release()
            np.testing.assert_allclose([t for t, _ in samples(video)], [0,.5,1])

    @unittest.skipUnless(os.getenv("AI2SEE_DATA"), "set AI2SEE_DATA for real video integration")
    def test_fresh_process(self):
        data = Path(os.environ["AI2SEE_DATA"])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            idx = root / "saved index"
            cli = [sys.executable, "main.py"]
            subprocess.run(cli + ["index", "--videos", data/"videos", "--out", idx], check=True)
            queries = data/"queries.json"
            for run in ["first", "second"]:
                out = root/run/"answers.json"
                subprocess.run(cli + ["search", "--index", idx, "--queries", queries,
                                       "--out", out], check=True)
                answers = json.loads(out.read_text())
                self.assertEqual([a["id"] for a in answers],
                                 [q["id"] for q in json.loads(queries.read_text())])
                rows = json.loads((idx/"metadata.json").read_text())["rows"]
                for a in answers:
                    if a["status"] == "NOT_FOUND":
                        self.assertEqual(set(a), {"id", "status"})
                        continue
                    self.assertEqual(a["status"], "FOUND")
                    self.assertEqual(set(a), {"id","video_id","time_s","score","status"})
                    self.assertIn([a["video_id"], a["time_s"]], rows)
                    self.assertTrue(np.isfinite(a["score"]))
            for name in ["answers.json", "contact.jpg", "reliability.json"]:
                self.assertEqual((root/"first"/name).read_bytes(), (root/"second"/name).read_bytes())
