"""Synthetic checks for reader_fusion: no GPU, model or race data."""
import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import reader_fusion as rf


def lp_for(number, confidence=.999):
    lp = np.full((5, 10), np.log((1 - confidence) / 9))
    for i, c in enumerate(number):
        lp[i, int(c)] = np.log(confidence)
    return lp.tolist()


class Fusion(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(); self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.numbers = ["10001", "10002", "30001", "70001"]

    def write(self, rows, reads):
        with open(self.folder / "x_passage_events.csv", "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["runner_track_id", "first_mat_time_sec", "bib_number"])
            w.writeheader(); w.writerows(rows)
        with open(self.folder / "x_reader.jsonl", "w", encoding="utf-8") as f:
            for track, number, conf in reads:
                f.write(json.dumps(dict(track_id=track, n=10, lp=lp_for(number, conf))) + "\n")

    def result(self):
        with open(self.folder / "x_passage_events.csv", encoding="utf-8-sig") as f:
            return {r["runner_track_id"]: r for r in csv.DictReader(f)}

    def test_fill_keep_and_duplicates(self):
        self.write([dict(runner_track_id="P1", first_mat_time_sec="1", bib_number=""),
                    dict(runner_track_id="P2", first_mat_time_sec="2", bib_number="#10002"),
                    dict(runner_track_id="P3", first_mat_time_sec="3", bib_number=""),
                    dict(runner_track_id="P4", first_mat_time_sec="4", bib_number="")],
                   [("P1", "10001", .999), ("P2", "30001", .999), ("P3", "10001", .999), ("P4", "30001", .4)])
        stats = rf.fuse_clip(self.folder, self.numbers)
        r = self.result()
        self.assertEqual(r["P1"]["bib_number"], "#10001")          # filled
        self.assertEqual(r["P2"]["bib_number"], "#10002")          # OCR kept: override disabled
        self.assertEqual(r["P3"]["bib_number"], "")                # same number already given in this clip
        self.assertEqual(r["P4"]["bib_number"], "")                # too uncertain
        self.assertEqual((stats["filled"], stats["disagreed"], stats["duplicate"]), (1, 1, 1))
        self.assertTrue((self.folder / "x_passage_events.ocr.csv").is_file())

    def test_override_and_leads(self):
        self.write([dict(runner_track_id="P1", first_mat_time_sec="1", bib_number="#10002")],
                   [("P1", "70001", .999)])
        rf.fuse_clip(self.folder, self.numbers, override_prob=.95, leads=list("12"))
        self.assertEqual(self.result()["P1"]["bib_number"], "#10002")   # 7xxxx not allowed here
        rf.fuse_clip(self.folder, self.numbers, override_prob=.95)
        self.assertEqual(self.result()["P1"]["bib_number"], "#70001")   # replayed from the OCR copy

    def test_untimed_number_does_not_block(self):
        self.write([dict(runner_track_id="P1", first_mat_time_sec="", bib_number="#10001"),
                    dict(runner_track_id="P2", first_mat_time_sec="40", bib_number="")],
                   [("P2", "10001", .999)])
        rf.fuse_clip(self.folder, self.numbers)
        self.assertEqual(self.result()["P2"]["bib_number"], "")          # default: any use blocks
        rf.fuse_clip(self.folder, self.numbers, dup_gap=10)
        self.assertEqual(self.result()["P2"]["bib_number"], "#10001")    # only timed crossings block

    def test_one_owner_per_station(self):
        event = dict(first_mat_time_sec="5", bib_number="")
        for name, conf in (("a", 1 - 1e-10), ("b", .6)):
            folder = self.folder / "P1" / name; folder.mkdir(parents=True); keep, self.folder = self.folder, folder
            self.write([dict(event, runner_track_id="P1")], [("P1", "10001", conf)]); self.folder = keep
        roster = self.folder / "roster.csv"; roster.write_text("bib\n" + "\n".join(self.numbers), encoding="utf-8")
        config = {"global": dict(reader="r", reader_min_prob=.3), "stations": [dict(id="P1", videos=[
            dict(path="a.mp4", start_time="2026-01-01T06:00:00"), dict(path="b.mp4", start_time="2026-01-01T06:05:00")])]}
        def numbers():
            rf.fuse(config, self.folder, roster)
            return [next(csv.DictReader(open(self.folder / "P1" / n / "x_passage_events.csv", encoding="utf-8-sig")))["bib_number"] for n in "ab"]
        self.assertEqual(numbers(), ["#10001", "#10001"])
        config["global"]["reader_one_owner"] = True
        self.assertEqual(numbers(), ["#10001", ""])                        # the unsure one gives way
        config["stations"][0]["videos"].reverse()
        self.assertEqual(numbers(), ["#10001", ""])                        # whichever clip comes first

    def test_best_number(self):
        number, p = rf.best_number(lp_for("30001"), self.numbers)
        self.assertEqual(number, "30001"); self.assertGreater(p, .99)


if __name__ == "__main__":
    unittest.main()
