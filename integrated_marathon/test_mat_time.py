"""Synthetic checks for mat_time: no GPU, model or race data."""
import unittest

import mat_time as mt

LINE = [100., 500., 500., 500.]


def walk(speed, start=0., end=10., cross=5.):
    """A 200 px tall runner whose feet reach the line at `cross`; speed in body heights per second."""
    times = [start + i / 30 for i in range(int((end - start) * 30))]
    return {"nearby": [[t, 0, [250, 300 + 200 * speed * (t - cross), 350, 500 + 200 * speed * (t - cross)]] for t in times]}


def row(segment, seconds="5.00", mat=None):
    return dict(first_mat_time_sec=seconds, recording=None, segment=segment, mat=mat or {"before_line": .8, "usual_gap": 1.6},
                recovery={"line": LINE, "direction": "down"})


class MatTime(unittest.TestCase):
    def moved(self, r):
        mt.correct([r], lambda recording, seconds: seconds)
        return float(r["first_mat_time_sec"])

    def test_slow_runners_move_more(self):
        self.assertAlmostEqual(self.moved(row(walk(.8))), 4.0, delta=.05)      # 0.8 bodies at 0.8 bodies/s
        self.assertAlmostEqual(self.moved(row(walk(.4))), 3.0, delta=.05)

    def test_continues_when_the_track_starts_late(self):
        self.assertAlmostEqual(self.moved(row(walk(.4, start=4.2))), 3.0, delta=.1)

    def test_legs_hidden_at_first(self):
        # Behind others the box ends at the hips; when the legs appear it grows at once. That jump is not running.
        segment = walk(.4)
        for o in segment["nearby"]:
            if o[0] < 4.5: o[2][3] -= 90
        self.assertAlmostEqual(self.moved(row(segment)), 3.0, delta=.15)

    def test_limits(self):
        self.assertGreaterEqual(self.moved(row(walk(.05))), 5 - mt.EARLIEST - .01)
        self.assertAlmostEqual(self.moved(row({"nearby": []})), 3.4)           # too short: the usual gap

    def test_off_by_default_and_keeps_the_line_time(self):
        plain = row(walk(.8)); plain["mat"] = None
        self.assertEqual(self.moved(plain), 5.0); self.assertNotIn("line_time_sec", plain)
        r = row(walk(.8)); self.moved(r); self.assertEqual(r["line_time_sec"], "5.00")


if __name__ == "__main__":
    unittest.main()
