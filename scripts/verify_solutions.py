"""Independently evaluate the saved allocations on the four reference graphs."""
import argparse
from collections import defaultdict
import io
import math
from pathlib import Path
import sys

import numpy as np

from design import DATASETS, OUTPUT, ROOT, STUDIES
from records import ABS_TOL, VALUES, study_solutions

sys.path.insert(0, str(ROOT / "data"))
from sources import input_bytes


def rba_model(dataset, content):
    """Compute reach from independent edge probabilities, without solver caches."""
    if dataset == "FilmTrust":
        ratings = np.loadtxt(io.BytesIO(content), dtype=np.float64, ndmin=2)
        pairs, group = np.unique(ratings[:, :2].astype(np.int64), axis=0, return_inverse=True)
        probabilities = np.zeros(len(pairs), dtype=np.float64)
        np.maximum.at(probabilities, group.ravel(), ratings[:, 2])
        probabilities /= probabilities.max()
        channels, targets = pairs.T
    else:
        channels, targets, counts = np.loadtxt(
            io.BytesIO(content), dtype=np.int64, comments="%", ndmin=2
        ).T
        totals = np.bincount(channels, weights=counts)
        probabilities = counts / totals[channels]

    # Numeric source IDs are indexed in ascending order by both graph loaders.
    _, channel = np.unique(channels, return_inverse=True)
    channel = channel.ravel()
    singletons = np.bincount(channel, weights=probabilities)
    order = np.argsort(targets, kind="stable")
    starts = np.flatnonzero(np.r_[True, np.diff(targets[order]) != 0])
    sources = channel[order]
    miss = 1.0 - probabilities[order]

    def benefit(x):
        # A zero exposure count contributes a factor of one, including when p=1.
        missed = np.multiply.reduceat(np.power(miss, x[sources]), starts)
        return np.sum(1.0 - missed)

    return benefit, singletons


def rrm_model(content):
    """Sum the two directed contributions for every distinct undirected edge."""
    raw = np.loadtxt(io.BytesIO(content), dtype=np.int64, comments="#", ndmin=2)
    nodes, indices = np.unique(raw.ravel(), return_inverse=True)
    edges = np.sort(indices.reshape(-1, 2), axis=1)
    left, right = np.unique(edges[edges[:, 0] != edges[:, 1]], axis=0).T
    degree = np.bincount(left, minlength=len(nodes)) + np.bincount(right, minlength=len(nodes))
    singletons = -math.expm1(-0.1) * degree

    def benefit(x):
        # Physical level L remains ten even when the feasible cap decreases.
        active = -np.expm1(-x / 10.0)
        available = 1.0 - x / 10.0
        return np.sum(active[left] * available[right] + active[right] * available[left])

    return benefit, singletons


def evaluate(model, vector, price):
    benefit, singletons = model
    x = np.fromstring(vector, sep=";", dtype=np.int64)
    if x.shape != singletons.shape:
        raise ValueError("The graph and the allocation have different dimensions")
    f = float(benefit(x))
    c = float(price) * float(np.sum(singletons * x))
    return f, c, f - c


def verify(root, data_root, studies=None, datasets=None):
    """Require a full design for each selected study and graph."""
    selected = set(datasets or DATASETS)
    by_dataset = defaultdict(list)
    for study in dict.fromkeys(studies or STUDIES):
        for row, vector in study_solutions(root / study, selected):
            by_dataset[row["dataset"]].append((study, row, vector))
    if not by_dataset:
        raise ValueError("No study matches the requested graphs")
    if datasets and selected.difference(by_dataset):
        raise ValueError(f"No measurements for {sorted(selected.difference(by_dataset))}")

    count = 0
    maxima = {}
    for ds, rows in by_dataset.items():
        content = input_bytes(data_root, ds)
        model = rba_model(ds, content) if ds in ("FilmTrust", "NIPS") else rrm_model(content)
        cache = {}
        errors = dict.fromkeys(VALUES, 0.0)
        for study, row, vector in rows:
            key = row["solution_id"], row["price"]
            if key not in cache:
                cache[key] = evaluate(model, vector, row["price"])
            for field, expected in zip(VALUES, cache[key]):
                observed = float(row[field])
                if not math.isclose(expected, observed, rel_tol=0.0, abs_tol=ABS_TOL):
                    raise ValueError(
                        f"{study}/{ds}/{row['method']} B={row['budget']} u={row['capacity']} "
                        f"price={row['price']} epsilon={row['epsilon']} repeat={row['repeat']} "
                        f"{field} stored={observed:.17g} recomputed={expected:.17g}"
                    )
                errors[field] = max(errors[field], abs(expected - observed))
        count += len(rows)
        maxima[ds] = errors
        report = ", ".join(f"{key}={value:.3g}" for key, value in errors.items())
        print(f"{ds} | {len(rows)} measurements | maximum absolute errors | {report}")
    print(f"Verified {count} measurements against the graph inputs (absolute tolerance {ABS_TOL:g}).")
    return maxima


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", action="append", choices=STUDIES)
    parser.add_argument("--dataset", action="append", choices=DATASETS)
    parser.add_argument("--root", type=Path, default=OUTPUT)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    args = parser.parse_args()
    try:
        verify(args.root, args.data_root, args.study, args.dataset)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Verification failed. {error}\n")


if __name__ == "__main__":
    main()
