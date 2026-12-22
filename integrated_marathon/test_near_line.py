"""Synthetic checks for near_line: no GPU, model or race data."""
import unittest

import near_line as nl

LINE = [100., 500., 500., 500.]


def runner(number="#10001", feet=490, seconds=12.34, **extra):
    row = dict(resolved_bib=number, measured=False, duplicate_of_event="", identity_source="observed", recording=None,
               first_mat_time_sec="", timing_grade="D", reader_bib=number.lstrip("#"), reader_prob="1.0", bib_source="reader",
               recovery={"line": LINE}, segment={"nearby": [[seconds, 0, [250, feet - 200, 350, feet]], [seconds - 1, 0, [250, 100, 350, 300]]]})
    row.update(extra)
    return row


def fill(*rows, limit=.5):
    return nl.fill(list(rows), lambda recording, seconds: seconds, limit)


class NearLine(unittest.TestCase):
    def test_time_of_closest_approach(self):
        row = runner()
        self.assertEqual(fill(row), [row])
        self.assertEqual((row["first_mat_time_sec"], row["timing_grade"], row["timing_evidence"]), ("12.34", "C", "near_line"))
        self.assertFalse(row["measured"])          # still not a measured crossing

    def test_rejected_crossing_gives_a_better_moment(self):
        row = runner(crossing_candidates='[{"seconds": 10.5}, {"seconds": 40.0}]')
        fill(row); self.assertEqual(row["first_mat_time_sec"], "10.50")
        row = runner(crossing_candidates='[{"seconds": 40.0}]')
        fill(row); self.assertEqual(row["first_mat_time_sec"], "12.34")          # another moment, not this passage

    def test_too_far_or_beside_the_line(self):
        self.assertEqual(fill(runner(feet=350)), [])
        beside = runner(); beside["segment"] = {"nearby": [[5., 0, [900, 300, 1000, 500]]]}
        self.assertEqual(fill(beside), [])

    def test_number_already_timed_or_uncertain(self):
        self.assertEqual(fill(runner(measured=True), runner()), [])
        self.assertEqual(fill(runner(reader_prob="0.95")), [])
        self.assertEqual(fill(runner(reader_bib="10002")), [])
        self.assertEqual(fill(runner(number="")), [])
        self.assertEqual(fill(runner(identity_source="same_number_conflict")), [])

    def test_ocr_number_without_reader(self):
        self.assertEqual(len(fill(runner(reader_prob="", reader_bib="", bib_source=""))), 1)

    def test_one_event_per_number(self):
        far, near = runner(feet=450), runner(feet=499)
        self.assertEqual(fill(far, near), [near])


if __name__ == "__main__":
    unittest.main()
