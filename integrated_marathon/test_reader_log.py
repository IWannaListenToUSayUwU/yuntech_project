"""bib_reader.ReaderLog bookkeeping with a fake network: no GPU, weights or race data."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import synthetic_race as sr
import bib_reader as br
import reader_fusion as rf


class FakeReader:
    name, folds = "fake", [0]

    def __init__(self, folder, clip=None): pass

    def read(self, crops):
        """The crop's brightness says which number it shows."""
        table = {10: "10001", 20: "10002"}
        return [(np.array([sr.lp(table[int(c[0, 0, 0])], .9) for c in crops]), np.ones(len(crops)))]


class Log(unittest.TestCase):
    def setUp(self):
        for p in (patch.object(br, "Reader", FakeReader),): p.start(); self.addCleanup(p.stop)
        self.log = br.ReaderLog("x", "clip", 30.)

    def finish(self, aliases):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "r.jsonl"; self.log.finish(aliases, path)
            return {r["track_id"]: r for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())}

    def test_joined_tracks_are_read_together(self):
        frame = np.full((400, 300, 3), 10, np.uint8)
        for t in range(10): self.log.add(1, t / 30, frame, (50, 50, 150, 300))
        for t in range(10, 15): self.log.add(2, t / 30, frame, (50, 50, 150, 300))
        rows = self.finish({1: 2, 2: 3})                         # a chain of joins
        self.assertEqual(list(rows), ["P3"]); self.assertEqual(rows["P3"]["n"], 15)
        self.assertEqual(rf.best_number(rows["P3"]["lp"], ["10001", "10002"])[0], "10001")

    def test_person_read_twice_keeps_both_parts(self):
        frame = np.full((400, 300, 3), 20, np.uint8)
        self.log.add(1, 0., frame, (50, 50, 150, 300)); self.log.flush(100, lambda pid: 0); self.assertEqual(self.log.keep, {})
        self.log.add(1, 5., frame, (50, 50, 150, 300))
        rows = self.finish({}); self.assertEqual((rows["P1"]["n"], rows["P1"]["t0"], rows["P1"]["t1"]), (2, 0., 5.))

    def test_small_or_outside_people_are_skipped(self):
        frame = np.full((400, 300, 3), 10, np.uint8)
        self.log.add(1, 0., frame, (50, 50, 90, 130)); self.log.add(2, 0., frame, (400, 50, 500, 300))
        self.assertEqual(self.finish({}), {})

    def test_memory_is_bounded_and_covers_the_whole_visit(self):
        frame = np.full((400, 300, 3), 10, np.uint8)
        for t in range(1000): self.log.add(1, float(t), frame, (50, 50, 150, 300))
        kept = [t for t, _ in self.log.keep[1]["items"]]
        self.assertLessEqual(len(kept), br.KEEP_CAP); self.assertEqual(kept[0], 0.); self.assertGreater(kept[-1], 950)


if __name__ == "__main__":
    unittest.main()
