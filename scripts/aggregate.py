"""Validate the complete study grids and compute the paper's statistics."""
import argparse
from collections import defaultdict
import csv
import math
from pathlib import Path
import statistics as stats

from design import OUTPUT, STUDIES, Job, sensitivity_points
from records import TIMES, study_solutions
from snapshot import is_snapshot, require_writable

T_29 = 2.045229642  # 0.975 quantile, Student t with 29 degrees of freedom


def write(path, data, verify):
    if verify:
        with path.open(encoding="utf8", newline="") as stream:
            old = list(csv.DictReader(stream))
        if len(old) != len(data):
            raise ValueError(f"Row count mismatch in {path}")
        for i, (a, b) in enumerate(zip(old, data), start=2):
            if a.keys() != b.keys():
                raise ValueError(f"Fields changed in {path}")
            for k, v in b.items():
                if a[k] == str(v):
                    continue
                if isinstance(v, float) and math.isclose(float(a[k]), v, rel_tol=1e-12, abs_tol=1e-12):
                    continue
                raise ValueError(f"{path.name} row {i}, column {k} differs")
    else:
        require_writable(path)
        with path.open("w", encoding="utf8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=data[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)


def group_key(record):
    return tuple(record[k] for k in Job.__annotations__ if k not in ("repeat", "seed"))


def summarize(rows):
    first = rows[0]
    out = {k: first[k] for k in Job.__annotations__ if k not in ("repeat", "seed")}
    out["runs"] = len(rows)
    randomized = first["method"] == "LYG"
    if not randomized and len({(r["solution_id"], r["Q_req"], r["Q_eval"]) for r in rows}) != 1:
        raise ValueError(f"Deterministic results disagree in {out}")
    for field in ["profit", "Q_eval", *TIMES, "nonoracle_seconds", "benefit", "cost", "used_units"]:
        if field == "nonoracle_seconds":
            values = [max(0.0, float(r["solve_seconds"]) - float(r["oracle_seconds"])) for r in rows]
        else:
            values = [float(r[field]) for r in rows]
        # Center the observations so repeated values keep their binary64 value.
        origin = values[0]
        low = center = high = origin + sum(v - origin for v in values) / len(values)
        if randomized:
            if len(values) != 30:
                raise ValueError("The confidence interval requires all 30 seeds")
            variance = sum((v - center) * (v - center) for v in values) / 29
            margin = T_29 * math.sqrt(variance) / math.sqrt(30)
            low, high = center - margin, center + margin
        elif field.endswith("_seconds"):
            low, center, high = stats.quantiles(values, n=4, method="inclusive")
        out[field] = center
        if field in ("profit", "Q_eval", "solve_seconds"):
            out[field + "_lo"] = low
            out[field + "_hi"] = high
    return out


def table_rows(rows):
    table = []
    for row in rows:
        method = row["method"]
        seconds = row["solve_seconds"]
        table.append({"dataset": row["dataset"], "method": method,
                      "net_profit": f'{row["profit"]:,.2f}', "calls_to_f": f'{row["Q_eval"]:,.0f}',
                      "time_s": f"{seconds:,.3f}" if seconds < 1 else f"{seconds:,.2f}"})
    return table


def aggregate(study, base, verify=False):
    folder = base / study
    if not verify:
        require_writable(folder)
    groups = defaultdict(list)
    for row, _ in study_solutions(folder):
        groups[group_key(row)].append(row)
    summary = {k: summarize(v) for k, v in groups.items()}
    rows = list(summary.values())
    if study == "table_ii":
        write(folder / "table_ii.csv", table_rows(rows), verify)
    elif study == "sensitivity":
        rows = [dict(axis=axis, parameter=value, **summary[group_key(job.record())])
                for axis, value, job in sensitivity_points()]
    write(folder / "summary.csv", rows, verify)
    print(f"{study} | {sum(map(len, groups.values()))} measurements | "
          f"{len(groups)} configurations | {len(rows)} summary rows")
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", choices=STUDIES, action="append")
    p.add_argument("--root", type=Path, default=OUTPUT)
    p.add_argument("--check", action="store_true", help="Compare without writing")
    p.add_argument("--data-root", type=Path, help="Also recompute objectives from graph files with --check")
    args = p.parse_args()
    if args.data_root and not args.check:
        p.error("--data-root requires --check")
    if is_snapshot(args.root) and not args.check:
        p.error("The distributed results are read-only. Use --root results --check.")
    studies = args.study or STUDIES
    for study in studies:
        aggregate(study, args.root, args.check)
    if args.data_root:
        from verify_solutions import verify
        verify(args.root, args.data_root, studies)
    elif args.check:
        print("Summary checks passed. Add --data-root data to evaluate solutions on the graphs.")


if __name__ == "__main__":
    main()
