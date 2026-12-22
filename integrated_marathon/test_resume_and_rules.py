"""Resume behaviour of race_runner.run() plus small rule checks. No GPU, video or race data."""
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
import near_line
import race_runner as rr
import reader_fusion as rf


class Resume(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp()); self.addCleanup(shutil.rmtree, self.root, True)
        gate = dict(line=[.1, .4, .9, .5], direction="down", confirmed=True)
        self.cfg = {"global": dict(tracker_config="a", person_model="b", bib_model="c", save_video=False, gpu_workers=1),
                    "stations": [dict(id=s, camera=gate, videos=[dict(path=s + ".mp4", start_time="2026-01-01T06:00:00")]) for s in ("P1", "P2", "SV")]}
        self.ran = []; self.durations = []

    def go(self, name, resume=False, broken=None, duration=0.):
        def fake(command, env, cwd, check, **_):
            station = command[command.index("--station") + 1]; self.ran.append(station); self.durations.append(command[command.index("--duration") + 1])
            if station == broken: raise RuntimeError("simulated failure")
            (cwd / "x_timing.csv").touch(); (cwd / "x_meta.json").touch()
        with patch("cv2.VideoCapture") as cap, patch.object(rr.subprocess, "run", side_effect=fake), contextlib.redirect_stdout(io.StringIO()):
            cap.return_value.get.return_value = 100
            rr.run(self.cfg, self.root, self.root / name, duration=duration, cloud=True, roster_bytes=b"bib\n1\n", resume=resume, post=False)
        return json.loads((self.root / name / "progress.json").read_text(encoding="utf-8"))

    def test_only_unfinished_clips_run_again(self):
        with self.assertRaises(RuntimeError): self.go("race", broken="P2")
        self.assertEqual(self.ran, ["P1", "P2", "SV", "P2"]); self.ran.clear()       # the others still run, the failed one is tried twice
        progress = self.go("race", resume=True)
        self.assertEqual(self.ran, ["P2"]); self.assertEqual(progress["failed"], {})
        self.assertEqual(sorted(progress["completed"]), ["P1/P1.mp4", "P2/P2.mp4", "SV/SV.mp4"])

    def test_progress_total_counts_every_clip(self):
        with self.assertRaises(RuntimeError): self.go("race", broken="P2")
        progress = self.go("race", resume=True)
        self.assertGreaterEqual(progress["total"], len(progress["completed"]))

    def test_mistyped_name_does_not_start_the_whole_race(self):
        self.go("INTEGRATED_1"); self.ran.clear()
        with contextlib.suppress(Exception): self.go("INTEGRATED_l", resume=True)
        self.assertEqual(self.ran, [])

    def test_short_trial_is_not_taken_for_a_finished_race(self):
        self.go("race", duration=30.); self.ran.clear()
        try: self.go("race", resume=True)
        except ValueError: return                      # refusing is fine
        self.assertTrue(self.ran, "resume kept 30-second results as if they were complete")


class Rules(unittest.TestCase):
    def test_guessed_number_gets_no_time_without_reader(self):
        """near_line is for numbers read on this runner; a number copied from another station is only a guess."""
        row = dict(resolved_bib="#10001", original_bib="", measured=False, duplicate_of_event="", identity_source="cross_station_backfill", recording=None, first_mat_time_sec="",
                   recovery={"line": sr.LINE}, segment={"nearby": [[12.34, 0, [250, 290, 350, 490]]]})
        self.assertEqual(near_line.fill([row], lambda r, s: s, .5), [])

    def test_nan_reading_gives_no_number(self):
        """FP16 overflow turns a person's sums into NaN; json keeps NaN, and NaN < min_prob is False."""
        number, prob = rf.best_number([[float("nan")] * 10] * 5, ["10001", "10002"])
        self.assertTrue(number == "" or prob < .9, (number, prob))

    def test_documented_settings_cover_the_code(self):
        import re
        code = "".join((sr.CODE / f).read_text(encoding="utf-8") for f in ("race_runner.py", "reader_fusion.py", "cross_station.py")) + (sr.CODE.parent / "modal_integrated.py").read_text(encoding="utf-8")
        used = set(re.findall(r"(?:settings|g|\[\"global\"\]|\"global\",\{\}\))\.get\(\"([a-z_]+)\"", code)) - {"global"}
        doc = (sr.CODE.parent / "docs" / "環境與執行.md").read_text(encoding="utf-8")
        self.assertEqual(sorted(k for k in used if k not in doc), [])

    def test_config_beside_the_repo_is_accepted(self):
        """The guide keeps private files in a folder next to the repo and says relative paths start at the repo root."""
        folder = Path(tempfile.mkdtemp()); self.addCleanup(shutil.rmtree, folder, True)
        path = folder / "race_config.json"
        path.write_text(json.dumps({"stations": [dict(id="P1", videos=[dict(path="../private/videos/a_20260101_060000.mp4")])]}), encoding="utf-8")
        rr.load_config(path)


if __name__ == "__main__":
    unittest.main()
