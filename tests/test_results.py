"""Recompute the published comparisons without running the graph solvers."""
import csv
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from aggregate import aggregate, group_key
from design import PERCENT, STUDIES, grid, sensitivity_points
from records import study_solutions

RESULTS = ROOT / "results"


def read(name):
    with (RESULTS / name / "summary.csv").open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


class PublishedResults(unittest.TestCase):
    def test_binary64_design(self):
        counts = {"budget": 1980, "sensitivity": 2070, "table_ii": 110}
        self.assertEqual(set(STUDIES), set(counts))
        for study in STUDIES:
            with self.subTest(study=study):
                jobs = list(grid(study))
                self.assertEqual(len(set(jobs)), counts[study])
                self.assertEqual(len(jobs), counts[study])
                for job in jobs:
                    command = job.command("solver", "data")
                    self.assertEqual(command[command.index("--ranking") + 1], "binary64")

    def test_published_measurements(self):
        counts = {"budget": 216, "sensitivity": 486, "table_ii": 12}
        for study in STUDIES:
            with self.subTest(study=study):
                rows = aggregate(study, RESULTS, verify=True)
                self.assertEqual(len(rows), counts[study])
        with self.assertRaisesRegex(ValueError, "read-only"):
            aggregate("budget", RESULTS)

    def test_complete_design_requires_distinct_seeds(self):
        rows = [(job.record(), "") for job in grid("table_ii") if job.dataset == "Facebook"]
        folder = RESULTS / "table_ii"
        with patch("records.read_solutions", return_value=rows[:-1]):
            with self.assertRaisesRegex(ValueError, "1 missing"):
                list(study_solutions(folder, {"Facebook"}))
        seeded = [row for row, _ in rows if row["seed"]]
        seeded[1]["seed"] = seeded[0]["seed"]
        with patch("records.read_solutions", return_value=rows):
            with self.assertRaisesRegex(ValueError, "Unexpected or duplicate"):
                list(study_solutions(folder, {"Facebook"}))

    def test_common_budget(self):
        grouped = {}
        for r in read("budget"):
            key = (r["dataset"], r["method"])
            grouped.setdefault(key, {})[float(r["percent"])] = float(r["profit"])
        self.assertEqual(len(grouped), 12)
        threshold = next(p for p in PERCENT
                         if all(curve[p] >= 0.99 * max(curve.values()) for curve in grouped.values()))
        self.assertEqual(threshold, 25)

    def test_oracle_evaluations(self):
        for study in STUDIES:
            with self.subTest(study=study):
                groups = {}
                with (RESULTS / study / "measurements.csv").open(encoding="utf8", newline="") as f:
                    for row in csv.DictReader(f):
                        key = group_key(row)
                        groups.setdefault(key, []).append(int(row["Q_req"]) - int(row["Q_hit"]))
                for row in read(study):
                    values = groups[group_key(row)]
                    self.assertAlmostEqual(float(row["Q_eval"]), sum(values) / len(values))

    def test_table_comparisons(self):
        table = {(r["dataset"], r["method"]): r for r in read("table_ii")}
        for ds in ("FilmTrust", "NIPS"):
            pace, dg = table[ds, "PACE"], table[ds, "DG"]
            self.assertGreater(float(pace["profit"]) / float(dg["profit"]), 0.99)
            self.assertLess(float(pace["Q_eval"]), float(dg["Q_eval"]))
        for ds in ("Facebook", "AstroPh"):
            pact, usg = table[ds, "PACT"], table[ds, "USG"]
            self.assertGreater(float(pact["profit"]) / float(usg["profit"]), 0.999)
            self.assertLess(float(pact["Q_eval"]), float(usg["Q_eval"]))

    def test_budget_comparisons(self):
        summaries = {(r["dataset"], r["method"], float(r["percent"])): r for r in read("budget")}
        ratios = []
        for ds, method, baseline in (("FilmTrust", "PACE", "DG"), ("NIPS", "PACE", "DG"),
                                     ("Facebook", "PACT", "USG"), ("AstroPh", "PACT", "USG")):
            for p in PERCENT:
                with self.subTest(dataset=ds, percent=p):
                    a, b = summaries[ds, method, p], summaries[ds, baseline, p]
                    self.assertLess(float(a["Q_eval"]), float(b["Q_eval"]))
                    self.assertLess(float(a["solve_seconds"]), float(b["solve_seconds"]))
                    ratio = float(a["profit"]) / float(b["profit"])
                    ratios.append(ratio)
                    if method == "PACT":
                        self.assertLessEqual(abs(ratio - 1), 0.0056)
                    else:
                        self.assertGreaterEqual(ratio, 0.96)
        self.assertEqual(len(ratios), 72)
        self.assertEqual(sum(r >= 0.99 for r in ratios), 68)

    def test_sensitivity(self):
        points = list(sensitivity_points())
        self.assertEqual(len(points), 486)
        self.assertEqual(len({j for _, _, j in points}), 414)
        self.assertTrue(all(j.price > 0 for _, _, j in points))
        for ds in ("FilmTrust", "Facebook"):
            for p in PERCENT:
                jobs = [j for _, _, j in points if j.dataset == ds and j.percent == p]
                self.assertEqual(len({j.budget for j in jobs}), 1)
        empty = [r for r in read("sensitivity")
                 if r["dataset"] == "Facebook" and float(r["price"]) == 0.6]
        self.assertEqual(len(empty), 18)
        for r in empty:
            self.assertEqual(float(r["profit"]), 0)
            self.assertEqual(float(r["Q_eval"]), 4039)


if __name__ == "__main__":
    unittest.main()
