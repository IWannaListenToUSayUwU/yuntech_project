"""Synthetic checks for appearance_fill: no GPU, model or race data."""
import unittest
from datetime import datetime, timedelta

import numpy as np

import appearance_fill as af

START = datetime(2026, 1, 1, 6)
LOOKS = np.linalg.qr(np.random.default_rng(3).normal(size=(40, 40)))[0]


def event(station, number, seconds, look):
    return dict(station=station, resolved_bib=number, time=START + timedelta(seconds=seconds), first_mat_time_sec="1", duplicate_of_event="",
                identity_source="observed" if number else "unknown", embeddings=[LOOKS[look].tolist()], event_id=f"{station}:{seconds}")


def race():
    """Eight runners need 1000-1070 s from A to B; number 1008 is hidden at B."""
    groups = dict(A=[], B=[])
    for i in range(1, 9):
        groups["A"].append(event("A", f"#100{i}", i * 10, i))
        groups["B"].append(event("B", f"#100{i}" if i < 8 else "", 1000 + i * 20, i))
    return groups


class AppearanceFill(unittest.TestCase):
    def test_finds_the_hidden_runner(self):
        groups = race(); named = af.fill(groups, ["A", "B"], .06)
        self.assertEqual([r["resolved_bib"] for r in named], ["#1008"])
        self.assertEqual(named[0]["identity_source"], "cross_station_appearance")

    def test_impossible_travel_time(self):
        groups = race(); groups["B"][-1]["time"] = START + timedelta(seconds=5000)
        self.assertEqual(af.fill(groups, ["A", "B"], .06), [])

    def test_two_people_looking_alike(self):
        groups = race(); groups["B"].append(event("B", "", 1165, 8))
        self.assertEqual(af.fill(groups, ["A", "B"], .06), [])

    def test_number_already_used_here(self):
        groups = race(); groups["B"].append(event("B", "#1008", 1150, 20))
        self.assertEqual(af.fill(groups, ["A", "B"], .06), [])

    def test_someone_else(self):
        groups = race(); groups["B"][-1]["embeddings"] = [LOOKS[30].tolist()]
        self.assertEqual(af.fill(groups, ["A", "B"], .06), [])


if __name__ == "__main__":
    unittest.main()
