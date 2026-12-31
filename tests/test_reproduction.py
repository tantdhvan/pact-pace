"""Small graph checks and interruption tests using stand-in solvers."""
from contextlib import closing, ExitStack, redirect_stdout, redirect_stderr
import csv
import io
from itertools import islice
from pathlib import Path
import shutil
import sqlite3
from subprocess import CompletedProcess
import sys
import tempfile
from threading import Event
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_all
import runner
from checkpoint import path_for
from design import DATASETS, STUDIES, grid
from records import QUERY, SOLVER_FIELDS, TIMES, VALUES, measurement, read_solutions, save, solution_id
from snapshot import verify_snapshot
from verify_solutions import evaluate, rba_model, rrm_model, verify


def observation(job, vector="1;0"):
    # The first source in RATINGS has singleton benefit 1/2 and the second has 1.
    row = job.record()
    row.update(dict.fromkeys(QUERY + TIMES, "0"))
    row.update(benefit="0.5", cost="0.1", profit="0.4", used_units="1",
               solution_id=solution_id(vector))
    return row, vector


RATINGS = b"1 1 1\n1 1 2\n2 1 4\n"


def solver_row(job):
    data, vector = observation(job)
    data.update(algorithm=job.method, allocation=vector)
    if job.delta is not None:
        data["delta"] = str(job.numeric_delta())
    data.update({key + "_check": data[key] for key in VALUES})
    return {key: data[key] for key in SOLVER_FIELDS}


class ObjectiveTests(unittest.TestCase):
    def test_all_studies_use_recomputed_objectives(self):
        for study in ("budget", "table_ii", "sensitivity"):
            unit = next(grid(study))
            raw = solver_row(unit)
            raw["profit"] = "0.400000001"
            self.assertEqual(measurement(study, unit, raw)["profit"], "0.4")
            raw["profit"] = "0.5"
            with self.assertRaisesRegex(ValueError, "profit disagree"):
                measurement(study, unit, raw)
            with self.assertRaisesRegex(ValueError, "binary64"):
                measurement(study, unit, dict(raw, ranking="invalid"))

    def test_effective_parameters_match_the_requested_solve(self):
        for method, key in (("PACE", "epsilon"), ("LYG", "delta"), ("LYG", "seed")):
            unit = next(j for j in grid("budget") if j.method == method)
            raw = solver_row(unit)
            measurement("budget", unit, raw)
            raw[key] = "0"
            with self.assertRaisesRegex(ValueError, key):
                measurement("budget", unit, raw)

    def test_duplicate_ratings_and_document_normalization(self):
        film = rba_model("FilmTrust", RATINGS)
        self.assertEqual(evaluate(film, "1;0", 0.2), (0.5, 0.1, 0.4))
        self.assertEqual(evaluate(film, "0;1", 0.2), (1.0, 0.2, 0.8))
        docs = rba_model("NIPS", b"% bip positive\n1 1 3\n1 2 1\n2 1 1\n")
        self.assertEqual(evaluate(docs, "1;1", 0.2), (1.25, 0.4, 0.85))

    def test_rrm_removes_self_loops_and_reverse_edges(self):
        from math import exp
        network = rrm_model(b"5 7\n7 5\n5 5\n")
        f, c, p = evaluate(network, "2;1", 0.2)
        self.assertAlmostEqual(f, (1-exp(-0.2))*0.9 + (1-exp(-0.1))*0.8)
        self.assertAlmostEqual(c, 0.6*(1-exp(-0.1)))
        self.assertAlmostEqual(p, f-c)

    def test_snapshot_normalizes_line_endings_and_detects_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "table_ii"
            shutil.copytree(ROOT / "results" / "table_ii", folder)
            shutil.copyfile(ROOT / "results" / "checksums.sha256", root / "checksums.sha256")
            path = folder / "measurements.csv"
            path.write_bytes(path.read_text(encoding="utf8").replace("\n", "\r\n").encode("utf8"))
            verify_snapshot(folder)
            self.assertEqual(len(list(read_solutions(folder))), 110)
            with path.open("ab") as f:
                f.write(b"\n")
            with self.assertRaisesRegex(ValueError, "have changed"):
                verify_snapshot(folder)

    def test_relabelled_vector_with_new_digest_is_detected(self):
        with tempfile.TemporaryDirectory() as tmp, \
             patch.dict(DATASETS["FilmTrust"], n=2), \
             patch("verify_solutions.input_bytes", return_value=RATINGS):
            root = Path(tmp)
            jobs = (j for j in grid("table_ii") if j.dataset == "FilmTrust")
            save(root / "table_ii", (observation(j, "0;1") for j in jobs))
            with self.assertRaisesRegex(ValueError, "benefit stored="):
                verify(root, root, ["table_ii"], ["FilmTrust"])


class FullStudyTests(unittest.TestCase):
    """Exercise the public command without a compiler, solver or graph files."""

    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.out = root / "outputs"
        solver = root / "solver"
        solver.write_bytes(b"fixture")
        stack.enter_context(patch.object(run_all, "OUTPUT", self.out))
        stack.enter_context(redirect_stdout(io.StringIO()))
        stack.enter_context(redirect_stderr(io.StringIO()))
        self.inputs = stack.enter_context(patch("run_all.verify_input", return_value="graph"))
        self.prepare = stack.enter_context(patch("run_all.prepare", return_value=solver))
        self.execute = stack.enter_context(patch("run_all.execute"))
        self.aggregate = stack.enter_context(patch("run_all.aggregate"))
        self.verify = stack.enter_context(patch("run_all.verify"))
        self.plots = stack.enter_context(patch("run_all.subprocess.run"))

    def command(self, *options):
        with patch.object(sys, "argv", ["run_all.py", *options]):
            run_all.main()

    def test_full_design_and_verification(self):
        self.command()
        calls = self.execute.call_args_list
        self.assertEqual([(c.args[0], len(c.args[1]), c.args[2]) for c in calls],
                         [("budget", 1980, 1), ("table_ii", 110, 1), ("sensitivity", 2070, 1)])
        self.assertEqual([c.args[5] for c in calls], [self.out / name for name in STUDIES])
        self.assertTrue(all(not c.kwargs["resume"] for c in calls))
        self.assertEqual(self.aggregate.call_count, 2 * len(STUDIES))
        self.verify.assert_called_once_with(self.out, ROOT / "data", STUDIES)
        self.assertEqual([c.args[0][1].name for c in self.plots.call_args_list],
                         ["plot_budget.py", "plot_sensitivity.py"])

    def test_check_only_stops_before_measurement(self):
        self.command("--check-only")
        self.assertEqual({c.args[1] for c in self.inputs.call_args_list}, set(DATASETS))
        self.prepare.assert_called_once_with(False)
        self.execute.assert_not_called()
        self.assertFalse(self.out.exists())

    def test_invalid_graph_prevents_build(self):
        self.inputs.side_effect = ValueError("Checksum mismatch")
        with self.assertRaises(SystemExit) as error:
            self.command()
        self.assertEqual(error.exception.code, 1)
        self.prepare.assert_not_called()
        self.assertFalse(self.out.exists())

    def test_protect_published_and_completed_files(self):
        (self.out / "figures").mkdir(parents=True)
        (self.out / "copy" / "budget").mkdir(parents=True)
        for path in (ROOT / "results", ROOT / "results" / "budget", self.out, self.out / "copy"):
            with self.subTest(path=path), self.assertRaises(SystemExit) as error:
                self.command("--out", str(path))
            self.assertEqual(error.exception.code, 1)
        self.inputs.assert_not_called()
        self.prepare.assert_not_called()

    def test_resume_across_studies(self):
        def interrupt(name, jobs, workers, solver, data, folder, resume):
            if name == "budget":
                folder.mkdir()
            else:
                path_for(folder).touch()
                raise KeyboardInterrupt

        self.execute.side_effect = interrupt
        with self.assertRaises(SystemExit) as error:
            self.command("--jobs", "2")
        self.assertEqual(error.exception.code, 130)
        self.execute.reset_mock(side_effect=True)
        with self.assertRaises(SystemExit) as error:
            self.command("--resume")
        self.assertEqual(error.exception.code, 1)
        self.execute.assert_not_called()
        self.command("--jobs", "2", "--resume")
        self.prepare.assert_called_with(True)
        self.assertEqual([(c.args[0], c.args[2], c.kwargs["resume"])
                          for c in self.execute.call_args_list],
                         [("table_ii", 2, True), ("sensitivity", 1, False)])
        self.verify.assert_called_once_with(self.out, ROOT / "data", STUDIES)


class ResumeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.folder = self.root / "budget"
        self.path = path_for(self.folder)
        self.binary = self.root / "solver"
        self.binary.write_bytes(b"fixture")
        self.jobs = list(islice(grid("budget"), 3))
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.dict(DATASETS["FilmTrust"], n=2))
        stack.enter_context(patch("runner.verify_input", return_value="graph"))
        stack.enter_context(redirect_stdout(io.StringIO()))

    def execute(self, *, resume=False, workers=1):
        runner.execute("budget", self.jobs, workers, self.binary, self.root, self.folder, resume)

    def interrupt(self):
        with patch("runner.solve", side_effect=[observation(self.jobs[0]), RuntimeError("stop")]):
            with self.assertRaisesRegex(RuntimeError, "Measurement 2"):
                self.execute()
        self.assertFalse(self.folder.exists())
        self.assertTrue(self.path.exists())

    def test_resume_skips_committed_rows_and_publishes_in_order(self):
        self.interrupt()
        with patch("runner.solve", side_effect=[observation(j) for j in self.jobs[1:]]) as solver:
            self.execute(resume=True)
            self.assertEqual([c.args[1] for c in solver.call_args_list], self.jobs[1:])
        self.assertEqual(list(read_solutions(self.folder)), [observation(j) for j in self.jobs])
        self.assertFalse(self.path.exists())
        with self.assertRaisesRegex(ValueError, "already exists"):
            self.execute(resume=True)

    def test_cli_resume_after_interruption(self):
        command = ["run_budget.py", "--out", str(self.root), "--binary", str(self.binary),
                   "--method", "PACE", "--percent", "25", "--limit", "3"]
        jobs = [j for j in grid("budget") if j.method == "PACE" and j.percent == 25][:3]
        row = solver_row(jobs[0])
        answer = io.StringIO()
        writer = csv.DictWriter(answer, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
        success = CompletedProcess([], 0, stdout=answer.getvalue())
        with patch.object(sys, "argv", command), redirect_stderr(io.StringIO()), \
             patch("runner.subprocess.run", side_effect=[success, KeyboardInterrupt()]):
            with self.assertRaises(SystemExit) as exit_status:
                runner.run("budget")
            self.assertEqual(exit_status.exception.code, 130)
        with patch.object(sys, "argv", command + ["--resume"]), \
             patch("runner.subprocess.run", return_value=success) as solver:
            runner.run("budget")
            self.assertEqual(solver.call_count, 2)
        self.assertEqual(list(read_solutions(self.folder)), [observation(j) for j in jobs])

    def test_mismatched_and_missing_checkpoints(self):
        with self.assertRaisesRegex(ValueError, "No checkpoint"):
            self.execute(resume=True)
        self.interrupt()
        with self.assertRaisesRegex(ValueError, "unfinished"):
            self.execute()
        with self.assertRaisesRegex(ValueError, "workers"):
            self.execute(resume=True, workers=2)
        with patch("runner.verify_input", return_value="different"):
            with self.assertRaisesRegex(ValueError, "graphs"):
                self.execute(resume=True)
        self.jobs.reverse()
        with self.assertRaisesRegex(ValueError, "design"):
            self.execute(resume=True)
        self.jobs.reverse()
        self.binary.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "solver"):
            self.execute(resume=True, workers=1)

    def test_corrupt_record_is_rejected_before_work_starts(self):
        self.interrupt()
        with closing(sqlite3.connect(self.path)) as db:
            db.execute("UPDATE completed SET payload = '[]'")
            db.commit()
        with patch("runner.solve") as solver:
            with self.assertRaisesRegex(ValueError, "Invalid checkpoint"):
                self.execute(resume=True)
            solver.assert_not_called()

    def test_incomplete_settings_are_rejected_before_work_starts(self):
        self.interrupt()
        with closing(sqlite3.connect(self.path)) as db:
            db.execute("UPDATE settings SET spec = ?", ('{}',))
            db.commit()
        with patch("runner.solve") as solver:
            with self.assertRaisesRegex(ValueError, "Checkpoint mismatch"):
                self.execute(resume=True)
            solver.assert_not_called()

    def test_parallel_completion_and_invalid_output(self):
        slower = Event()

        def simulated(study, job, binary, data_root):
            if job == self.jobs[0]:
                self.assertTrue(slower.wait(timeout=5))
                return observation(job, "0;0")  # Declared unit count disagrees.
            slower.set()
            return observation(job)

        with patch("runner.solve", side_effect=simulated):
            with self.assertRaisesRegex(RuntimeError, "Infeasible"):
                self.execute(workers=2)
        with closing(sqlite3.connect(self.path)) as db:
            completed = {r[0] for r in db.execute("SELECT position FROM completed")}
        self.assertIn(1, completed)
        self.assertNotIn(0, completed)
        with patch("runner.solve", side_effect=lambda _, job, *args: observation(job)) as solver:
            self.execute(resume=True, workers=2)
            self.assertEqual({c.args[1] for c in solver.call_args_list},
                             {j for i, j in enumerate(self.jobs) if i not in completed})
        self.assertEqual(list(read_solutions(self.folder)), [observation(j) for j in self.jobs])

    def test_export_interruption_does_not_repeat_solver_calls(self):
        with patch("runner.solve", side_effect=[observation(j) for j in self.jobs]), \
             patch("runner.save", side_effect=OSError("write failed")):
            with self.assertRaises(OSError):
                self.execute()
        with patch("runner.solve") as solver:
            self.execute(resume=True)
            solver.assert_not_called()
        self.assertEqual(len(list(read_solutions(self.folder))), 3)


if __name__ == "__main__":
    unittest.main()
