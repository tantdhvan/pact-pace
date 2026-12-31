"""Portable per-solve measurements and deduplicated allocation vectors."""
import csv
import gzip
import hashlib
import io
import math
from pathlib import Path

from design import DATASETS, Job, RANKING, STUDIES, grid
from snapshot import is_snapshot, require_writable, verify_snapshot

QUERY = "Q_req Q_init Q_cal Q_high Q_ord Q_algorithm Q_out Q_hit Q_eval".split()
TIMES = ["solve_seconds", "oracle_seconds"]
VALUES = ["benefit", "cost", "profit"]
FIELDS = list(Job.__annotations__) + VALUES + ["used_units", *QUERY, *TIMES, "solution_id"]
SOLVER_FIELDS = ["dataset", "algorithm", "ranking", "budget", "capacity", "price",
                 "epsilon", "delta", "seed", *VALUES, *(field + "_check" for field in VALUES), "used_units",
                 *QUERY, *TIMES, "allocation"]
ABS_TOL = 5e-8


def solution_id(text):
    return hashlib.sha256(text.encode("ascii")).hexdigest()


def measurement(study, job, raw):
    """Report the from-scratch binary64 objectives for every study and method."""
    if study not in STUDIES or job.ranking != RANKING or raw.get("ranking") != RANKING:
        raise ValueError("Expected a binary64 solve")
    for key, expected, parse in (("epsilon", job.epsilon, float),
                                 ("delta", job.numeric_delta(), float), ("seed", job.seed, int)):
        if (parse(raw[key]) if raw[key] else None) != expected:
            raise ValueError(f"Solver returned a different {key} for {job}")
    row = job.record()
    for field in VALUES:
        check_value = raw[field + "_check"]
        if not math.isclose(float(raw[field]), float(check_value), rel_tol=0, abs_tol=ABS_TOL):
            raise ValueError(f"Solver and recomputed {field} disagree")
        row[field] = check_value
    row.update({field: raw[field] for field in ["used_units", *QUERY, *TIMES]})
    row["solution_id"] = solution_id(raw["allocation"])
    return row


def check(row, vector):
    if row["ranking"] != RANKING:
        raise ValueError("Unexpected ranking in a binary64 study")
    if row["dataset"] not in DATASETS:
        raise ValueError(f"Unknown dataset {row['dataset']}")
    if any(not math.isfinite(float(row[k])) for k in VALUES + TIMES):
        raise ValueError("Non-finite measurement")
    if not math.isclose(float(row["benefit"]) - float(row["cost"]), float(row["profit"]),
                        rel_tol=0, abs_tol=ABS_TOL):
        raise ValueError("Inconsistent profit")
    q = [int(row[k]) for k in QUERY]
    if min(q) < 0 or q[0] != sum(q[1:7]) or q[0] != sum(q[7:]):
        raise ValueError("Query accounting mismatch")
    if min(float(row[k]) for k in TIMES) < 0:
        raise ValueError("Negative duration")
    x = list(map(int, vector.split(";")))
    if (len(x) != DATASETS[row["dataset"]]["n"] or min(x) < 0 or max(x) > int(row["capacity"])
            or sum(x) != int(row["used_units"]) or sum(x) > int(row["budget"])):
        raise ValueError("Infeasible solution or incorrect unit count")


def save(folder, items):
    """Store measurements and their solutions without machine-specific metadata."""
    folder = Path(folder)
    require_writable(folder)
    folder.mkdir(parents=True, exist_ok=True)
    seen = set()
    with (folder / "measurements.csv").open("x", encoding="utf8", newline="") as stream, \
            (folder / "allocations.csv.gz").open("xb") as binary, \
            gzip.GzipFile(filename="", fileobj=binary, mode="wb", mtime=0) as compressed, \
            io.TextIOWrapper(compressed, encoding="ascii", newline="") as allocations:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        vectors = csv.writer(allocations, lineterminator="\n")
        vectors.writerow(["solution_id", "allocation"])
        for row, vector in items:
            check(row, vector)
            key = row["solution_id"]
            if key not in seen:
                vectors.writerow([key, vector])
                seen.add(key)
            writer.writerow(row)


def read_solutions(folder):
    """Yield validated measurements and their original coordinate vectors."""
    folder = Path(folder)
    if is_snapshot(folder.parent):
        verify_snapshot(folder)
    else:
        require_writable(folder)
    with gzip.open(folder / "allocations.csv.gz", "rt", encoding="ascii", newline="") as f:
        vectors = {}
        rows = csv.DictReader(f)
        if rows.fieldnames != ["solution_id", "allocation"]:
            raise ValueError(f"Unexpected allocation schema in {folder}")
        for record in rows:
            if None in record or None in record.values():
                raise ValueError(f"Malformed allocation at {folder.name} row {rows.line_num}")
            key = record["solution_id"]
            if key in vectors or key != solution_id(record["allocation"]):
                raise ValueError("Incorrect or duplicated solution identifier")
            vectors[key] = record["allocation"]
    with (folder / "measurements.csv").open(encoding="utf8", newline="") as f:
        rows = csv.DictReader(f)
        if rows.fieldnames != FIELDS:
            raise ValueError(f"Unexpected measurement schema in {folder}")
        referenced = set()
        for row in rows:
            if None in row or None in row.values():
                raise ValueError(f"Malformed measurement at {folder.name} row {rows.line_num}")
            key = row["solution_id"]
            if key not in vectors:
                raise ValueError(f"Missing allocation at {folder.name} row {rows.line_num}")
            check(row, vectors[key])
            referenced.add(key)
            yield row, vectors[key]
        if referenced != vectors.keys():
            raise ValueError(f"Unused allocation in {folder}")


def read(folder):
    for row, _ in read_solutions(folder):
        yield row


def study_solutions(folder, datasets=None):
    """Require one measurement per planned solve in the selected study or datasets."""
    study = folder.name
    planned = {tuple(job.record().values()) for job in grid(study)
               if datasets is None or job.dataset in datasets}
    if not planned:
        return
    for row, vector in read_solutions(folder):
        if datasets is not None and row["dataset"] not in datasets:
            continue
        key = tuple(row[k] for k in Job.__annotations__)
        if key not in planned:
            raise ValueError(f"Unexpected or duplicate measurement in {study} {key}")
        planned.remove(key)
        yield row, vector
    if planned:
        raise ValueError(f"{study} is incomplete ({len(planned)} missing measurements)")
