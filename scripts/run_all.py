"""Build the solver, measure all three studies, verify the results and draw the figures."""
import argparse
import os
from pathlib import Path
import sqlite3
import subprocess
import sys

from aggregate import aggregate
from checkpoint import checkpoint_directory, fingerprint, identity, path_for
from design import DATASETS, OUTPUT, ROOT, STUDIES, grid
from runner import execute, verify_input
from snapshot import require_writable
from verify_solutions import verify

BUILD = ROOT / "build"
DATA = ROOT / "data"
EXPECTED = {"budget": 1980, "table_ii": 110, "sensitivity": 2070}


def executable(name):
    filename = name + (".exe" if os.name == "nt" else "")
    matches = [directory / filename for directory in (BUILD, BUILD / "Release")
               if (directory / filename).is_file()]
    if len(matches) != 1:
        raise ValueError(f"Expected a single Release build of {name} under {BUILD}")
    return matches[0]


def prepare(resume):
    """Keep the exact solver binary when continuing an interrupted experiment."""
    if not resume:
        subprocess.run(["cmake", "-S", ROOT, "-B", BUILD, "-DCMAKE_BUILD_TYPE=Release",
                        "-DBUILD_TESTING=ON"], check=True)
        subprocess.run(["cmake", "--build", BUILD, "--config", "Release", "--parallel"],
                       check=True)
        subprocess.run(["ctest", "-C", "Release", "--output-on-failure"], cwd=BUILD, check=True)
        subprocess.run([executable("verify_experiments"), DATA], check=True)
        subprocess.run([executable("verify_proposed"), DATA], check=True)
    return executable("pact_pace")


def run(args):
    out = args.out.resolve()
    require_writable(out)
    if out.exists() and not out.is_dir():
        raise ValueError(f"Expected a directory for --out, got {out}")
    marker = checkpoint_directory(out) / "studies.sha256"
    require_writable(marker)
    if args.resume:
        if not marker.is_file():
            raise ValueError(f"No interrupted full experiment in {out}.")
    elif not args.check_only:
        targets = [out / name for name in STUDIES]
        if (marker.exists() or (out / "figures").exists()
                or any(path.exists() or path_for(path).exists() for path in targets)):
            raise ValueError(f"Output {out} is in use. Use --resume or choose a fresh --out.")

    try:
        graphs = {ds: verify_input(DATA, ds) for ds in DATASETS}
    except FileNotFoundError as exc:
        raise ValueError(f"Missing {exc.filename}. Run data/download.py and data/preprocess.py first.") from exc
    studies = {name: list(grid(name)) for name in STUDIES}
    if {name: len(jobs) for name, jobs in studies.items()} != EXPECTED:
        raise ValueError("Unexpected study sizes. Check the three configuration files.")
    solver = prepare(args.resume)
    total = sum(EXPECTED.values())
    if args.check_only:
        print(f"Ready for {total} measurements. No study was started.")
        return

    # The shared digest protects completed studies while a later study is in progress.
    workers = {name: 1 if name == "sensitivity" else args.jobs for name in STUDIES}
    digest = fingerprint({name: identity(name, jobs, workers[name], solver, graphs)
                          for name, jobs in studies.items()})
    if args.resume:
        if marker.read_text(encoding="ascii").strip() != digest:
            raise ValueError("Experiment settings, inputs or solver changed. Choose a fresh --out.")
    else:
        marker.parent.mkdir(parents=True, exist_ok=True)
        with marker.open("x", encoding="ascii") as stream:
            stream.write(digest + "\n")

    for name, jobs in studies.items():
        folder = out / name
        print(f"{name} | {len(jobs)} measurements | workers: {workers[name]}", flush=True)
        if not (args.resume and folder.is_dir()):
            execute(name, jobs, workers[name], solver, DATA, folder,
                    resume=args.resume and path_for(folder).is_file())
        aggregate(name, out)
        aggregate(name, out, verify=True)
    verify(out, DATA, STUDIES)
    for script in ("plot_budget.py", "plot_sensitivity.py"):
        subprocess.run([sys.executable, ROOT / "plotting" / script, "--root", out], check=True)
    marker.unlink()
    print(f"Verified {total} measurements. Results and figures in {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUTPUT, help="Output directory (default: outputs)")
    parser.add_argument("--jobs", type=int, default=1, choices=range(1, 13),
                        help="Concurrent solves for budget and Table II (default: 1). "
                             "Sensitivity runs serially.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true", help="Continue using the same build and settings")
    mode.add_argument("--check-only", action="store_true",
                      help="Check inputs, build and run validation tests without collecting measurements")
    try:
        run(parser.parse_args())
    except KeyboardInterrupt:
        parser.exit(130, "Interrupted. If measurements have started, repeat with --resume.\n")
    except (OSError, ValueError, RuntimeError, sqlite3.Error, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
