"""End-to-end checks of race_runner.finish() on synthetic runs: rescue steps together, one station, other bib formats."""
import contextlib
import io
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import synthetic_race as sr
import race_runner as rr

RESCUE = dict(near_line_limit=.5, appearance_margin=.06)


class Finish(unittest.TestCase):
    def setUp(self):
        self.out = Path(tempfile.mkdtemp()); self.addCleanup(shutil.rmtree, self.out, True)

    def finish(self, cfg):
        with contextlib.redirect_stdout(io.StringIO()):
            rr.finish(cfg, self.out)
        return sr.table(self.out)

    def race(self, reader=True, bibs=None):
        """Runners 1-8 at A and B; runner 8 has no number at B, runner 9 was read at B but the track stops before the line."""
        bibs = bibs or [f"1000{i}" for i in range(1, 10)]
        a = [dict(id=f"P{i}", bib="#" + bibs[i - 1], sec=10. * i, track=sr.track(10. * i, look=i), read=bibs[i - 1]) for i in range(1, 9)]
        b = [dict(id=f"P{i}", bib="#" + bibs[i - 1] if i < 8 else "", sec=20. * i, track=sr.track(20. * i, look=i), read=bibs[i - 1] if i < 8 else None) for i in range(1, 9)]
        b.append(dict(id="P9", bib="#" + bibs[8], track=sr.track(200., last=-.1, look=9), read=bibs[8]))
        sr.write_clip(self.out, "A", "a", a, reader); sr.write_clip(self.out, "B", "b", b, reader)
        sr.write_roster(self.out, bibs)
        return {"A": [("a", "2026-01-01T06:00:00")], "B": [("b", "2026-01-01T06:16:40")]}

    def test_all_three_steps_together(self):
        cfg = sr.config(self.race(), reader="r", **RESCUE)
        cfg["stations"][1]["camera"]["mat"] = dict(before_line=.8, usual_gap=1.)
        rows = self.finish(cfg)
        near, hidden = rows["B:b.mp4:P9"], rows["B:b.mp4:P8"]
        self.assertEqual((near["result_status"], near["timing_grade"], near["timing_evidence"]), ("estimated_time", "C", "near_line"))
        self.assertEqual((hidden["resolved_bib"], hidden["identity_source"], hidden["original_bib"]), ("#10008", "cross_station_appearance", ""))
        # The mat step runs last and moves both kinds, and only at the station that has a mat.
        self.assertAlmostEqual(float(hidden["first_mat_time_sec"]), 159., delta=.1); self.assertEqual(hidden["line_time_sec"], "160.00")
        self.assertTrue(near["line_time_sec"]); self.assertEqual(rows["A:a.mp4:P1"]["line_time_sec"], "")
        self.assertTrue(hidden["absolute_time"].startswith("2026-01-01T06:19:19"), hidden["absolute_time"])
        self.assertIn("B:b.mp4:P9", sr.table(self.out, "race_results.csv"))

    def test_steps_off_by_default(self):
        rows = self.finish(sr.config(self.race(), reader="r"))
        self.assertEqual(rows["B:b.mp4:P9"]["result_status"], "unmeasured"); self.assertEqual(rows["B:b.mp4:P8"]["resolved_bib"], "")
        self.assertTrue(all(r["line_time_sec"] == "" for r in rows.values()))
        self.assertNotIn("B:b.mp4:P9", sr.table(self.out, "race_results.csv"))

    def test_run_twice_gives_the_same_table(self):
        cfg = sr.config(self.race(), reader="r", **RESCUE)
        self.assertEqual(self.finish(cfg), self.finish(cfg))

    def test_one_station_race(self):
        stations = self.race(); del stations["B"]
        rows = self.finish(sr.config(stations, reader="r", **RESCUE))
        self.assertEqual(len(rows), 8); self.assertTrue(all(r["result_status"] == "confirmed" for r in rows.values()))

    def test_clip_without_runners(self):
        stations = self.race(); sr.write_clip(self.out, "B", "empty", [])
        stations["B"].append(("empty", "2026-01-01T06:30:00"))
        self.assertEqual(len(self.finish(sr.config(stations, reader="r", **RESCUE))), 17)

    # --- behaviours that are wrong today ---
    def test_roster_with_mixed_bib_lengths(self):
        stations = self.race(); sr.write_roster(self.out, [f"1000{i}" for i in range(1, 10)] + ["123"])     # e.g. 00123 after Excel, or a pacer
        self.finish(sr.config(stations, reader="r"))

    def test_four_digit_race_keeps_near_line(self):
        stations = self.race(bibs=[f"100{i}" for i in range(1, 10)])
        self.assertEqual(self.finish(sr.config(stations, reader="r", **RESCUE))["B:b.mp4:P9"]["result_status"], "estimated_time")

    def test_mat_with_only_a_shift(self):
        cfg = sr.config(self.race(), reader="r"); cfg["stations"][1]["camera"]["mat"] = dict(shift=2.)
        self.finish(cfg)

    def reconcile(self, stations, root=None, **settings):
        path = self.out / "cfg.json"; path.write_text(json.dumps(sr.config(stations, reader="r", **settings)), encoding="utf-8")
        with patch.object(sys, "argv", ["race_runner.py", "reconcile", "--config", str(path), "--output", str(self.out), "--root", str(root or self.out)]), contextlib.redirect_stdout(io.StringIO()):
            rr.main()
        return sr.table(self.out)

    def hidden_runner_read(self):
        """The reader (not OCR) knows runner 8 at B."""
        with open(self.out / "B" / "b" / "b_run_reader.jsonl", "a", encoding="utf-8") as f: f.write(json.dumps(dict(track_id="P8", n=10, lp=sr.lp("10008"))) + "\n")

    def test_diagnostics_download_can_be_replayed(self):
        """The downloaded bundle leaves the roster out; it must come from the config again."""
        stations = self.race(); self.hidden_runner_read(); (self.out / "bib_roster.csv").rename(self.out / "roster.csv")
        self.assertEqual(self.reconcile(stations)["B:b.mp4:P8"]["resolved_bib"], "#10008")

    def test_start_time_with_time_zone_is_refused_before_the_gpu(self):
        """Mixed with file-name times it crashes in reconcile(), after every clip was paid for."""
        stations = self.race(); stations["B"] = [("b", "2026-01-01T06:16:40+08:00")]
        path = self.out / "cfg.json"; path.write_text(json.dumps(sr.config(stations)), encoding="utf-8")
        with self.assertRaises(ValueError): rr.load_config(path)

    def test_turning_the_reader_off_restores_ocr(self):
        stations = self.race(); self.hidden_runner_read()
        self.assertEqual(self.finish(sr.config(stations, reader="r"))["B:b.mp4:P8"]["resolved_bib"], "#10008")
        self.assertEqual(self.finish(sr.config(stations))["B:b.mp4:P8"]["resolved_bib"], "")

    def test_reconcile_command_applies_reader_rules(self):
        stations = self.race(); self.hidden_runner_read()
        self.assertEqual(self.reconcile(stations)["B:b.mp4:P8"]["resolved_bib"], "#10008")

    def test_leads_written_as_numbers(self):
        stations = self.race(); self.hidden_runner_read()
        self.assertEqual(self.finish(sr.config(stations, reader="r", reader_leads={"B": [1]}))["B:b.mp4:P8"]["resolved_bib"], "#10008")


if __name__ == "__main__":
    unittest.main()
