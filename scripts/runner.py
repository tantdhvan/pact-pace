"""Run the published design with durable per-measurement checkpoints."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import csv
import io
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile

from checkpoint import identity, open_checkpoint
from design import OUTPUT, RANKING, ROOT, STUDIES, grid
from records import SOLVER_FIELDS, measurement, save
from snapshot import require_writable

sys.path.insert(0, str(ROOT / "data"))
from sources import verify_input


def binary_path():
    name = "pact_pace.exe" if os.name == "nt" else "pact_pace"
    folder = ROOT / "build"
    return next((p for p in (folder / name, folder / "Release" / name) if p.is_file()),
                folder / name)


def solve(study, job, binary, data_root):
    cmd = job.command(binary, data_root)
    answer = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, text=True, encoding="utf-8")
    output = csv.DictReader(io.StringIO(answer.stdout))
    fields = output.fieldnames or []
    if fields != SOLVER_FIELDS:
        raise ValueError("Expected the binary64 solver CSV schema. Check the solver build.")
    row, = output
    if None in row or None in row.values():
        raise ValueError("Malformed solver output")
    if (row["dataset"] != job.dataset or row["algorithm"] != job.method
            or int(row["budget"]) != job.budget or int(row["capacity"]) != job.capacity
            or float(row["price"]) != job.price):
        raise ValueError(f"Solver returned a different configuration for {job}")
    return measurement(study, job, row), row["allocation"]


def collect(study, jobs, workers, binary, data_root, checkpoint):
    """Commit in completion order and preserve the design order for export."""
    done = {index for index, _ in checkpoint.items()}
    remaining = iter(i for i in range(len(jobs)) if i not in done)
    print(f"Validated {len(done)} saved measurements. {len(jobs) - len(done)} pending.", flush=True)
    active = {}
    error = None
    with ThreadPoolExecutor(max_workers=workers) as pool:
        while True:
            while error is None and len(active) < workers:
                index = next(remaining, None)
                if index is None:
                    break
                future = pool.submit(solve, study, jobs[index], binary, data_root)
                active[future] = index
            if not active:
                break
            # On solver failure, let only the existing workers finish. Their successful
            # results are still committed, even if an earlier job in the grid failed.
            ready, _ = wait(active, return_when=FIRST_COMPLETED)
            for future in ready:
                index = active.pop(future)
                try:
                    checkpoint.put(index, future.result())
                    done.add(index)
                    if len(done) == 1 or len(done) % 10 == 0 or len(done) == len(jobs):
                        job = jobs[index]
                        print(f"{study} | {len(done)}/{len(jobs)} saved | "
                              f"{job.dataset} {job.method} B={job.budget}", flush=True)
                except (ValueError, KeyError, subprocess.CalledProcessError, OSError, RuntimeError) as exc:
                    if error is None:
                        error = RuntimeError(f"Measurement {index + 1} failed for {jobs[index]}. {exc}")
    if error is not None:
        raise error


def execute(study, jobs, workers, binary, data_root, folder, resume):
    if study not in STUDIES or not jobs or any(j.ranking != RANKING for j in jobs):
        raise ValueError("Only binary64 budget, table_ii and sensitivity studies are supported")
    require_writable(folder)
    if folder.exists():
        raise ValueError(f"Output {folder} already exists. Use another --out directory.")
    if not binary.is_file():
        raise ValueError(f"Build the C++ solver or supply --binary (missing {binary})")
    inputs = {ds: verify_input(data_root, ds) for ds in sorted({j.dataset for j in jobs})}
    specification = identity(study, jobs, workers, binary, inputs)
    with open_checkpoint(folder, jobs, specification, resume) as checkpoint:
        collect(study, jobs, workers, binary, data_root, checkpoint)
        with tempfile.TemporaryDirectory(dir=folder.parent) as temp:
            save(Path(temp) / study, checkpoint.ordered())
            (Path(temp) / study).rename(folder)
    print(f"Measurements saved in {folder}")


def run(study):
    parser = argparse.ArgumentParser(description=f"Reproduce the {study} study")
    parser.add_argument("--binary", type=Path, default=binary_path())
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--out", type=Path, default=OUTPUT, help="Parent of study folders (default: outputs)")
    parser.add_argument("--dataset")
    parser.add_argument("--method")
    parser.add_argument("--percent", type=float)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true",
                        help="Show the number of measurements and the first solver command")
    parser.add_argument("--resume", action="store_true", help="Continue an interrupted study")
    args = parser.parse_args()
    if not 1 <= args.jobs <= 12 or (study == "sensitivity" and args.jobs != 1):
        parser.error("Use one job for sensitivity and 1 to 12 otherwise")
    if args.limit is not None and args.limit < 1:
        parser.error("Limit must be positive")
    jobs = [j for j in grid(study)
            if (args.dataset is None or args.dataset == j.dataset)
            and (args.method is None or args.method == j.method)
            and (args.percent is None or args.percent == j.percent)][:args.limit]
    if not jobs:
        parser.error("No configurations match the requested filters")
    binary = args.binary.resolve()
    print(f"{study} | {len(jobs)} measurements | workers: {args.jobs}", flush=True)
    if args.dry_run:
        print("First command", subprocess.list2cmdline(jobs[0].command(binary, args.data_root)))
        return
    try:
        execute(study, jobs, args.jobs, binary, args.data_root, args.out.resolve() / study, args.resume)
    except KeyboardInterrupt:
        parser.exit(130, "Interrupted. Continue with the same command and --resume.\n")
    except (OSError, RuntimeError, ValueError, sqlite3.Error) as exc:
        parser.exit(1, f"{exc}\n")
