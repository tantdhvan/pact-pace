# Measurements and summary statistics

The three studies contain 4,160 individual measurements. [The study design](../scripts/design.py) specifies the complete collection of expected measurements. [The aggregation script](../scripts/aggregate.py) checks them and computes the reported summaries.

| Study | Per-solve measurements | Allocation vectors | Summary |
|---|---|---|---|
| Budget curves | [1,980 rows](budget/measurements.csv) | [CSV.gz](budget/allocations.csv.gz) | [216 points](budget/summary.csv) |
| Table II | [110 rows](table_ii/measurements.csv) | [CSV.gz](table_ii/allocations.csv.gz) | [12 rows](table_ii/summary.csv) |
| Sensitivity | [2,070 rows](sensitivity/measurements.csv) | [CSV.gz](sensitivity/allocations.csv.gz) | [486 summary rows](sensitivity/summary.csv) |

## Measurement fields

Each row is one completed solver invocation. Within a study, the dataset, method, budget, capacity, price multiplier, accuracy, solver configuration, and repetition identify the measurement. A blank parameter is inapplicable to that method.

| Fields | Interpretation |
|---|---|
| `dataset`, `method` | Graph and solver. DG, CSG and USG use full scans. LYG denotes Lu–Yang–Gao. |
| `percent`, `budget` | Percentage of reference capacity and the corresponding integer budget $B$ |
| `capacity`, `price` | Uniform coordinate cap $u$ and multiplier $\rho_c$ in $c_e=\rho_c f(\mathbf{1}_e)$ |
| `epsilon`, `delta` | Accuracy for PACE or PACT and the rational sampling parameter for LYG |
| `ranking` | Solver configuration identifier |
| `repeat`, `seed` | One-based repetition and the seed used by LYG |
| `benefit`, `cost`, `profit` | $f(\mathbf{x})$, $c(\mathbf{x})$, and $h(\mathbf{x})=f(\mathbf{x})-c(\mathbf{x})$ |
| `used_units` | Sum of the entries in the returned allocation |
| `Q_req` | Total requests to the benefit oracle |
| `Q_init`, `Q_cal`, `Q_high`, `Q_ord` | Requests for initialization, calibration, high-threshold selection, and ordinary sweeps |
| `Q_algorithm`, `Q_out` | Other algorithm requests and requests for final selection |
| `Q_hit` | Requests served from stored values |
| `Q_eval` | Evaluations of $f$ during the solve, including incremental evaluations |
| `solve_seconds`, `oracle_seconds` | Elapsed solve time and the portion spent in the oracle |
| `solution_id` | SHA-256 of the ASCII allocation field, excluding its line ending |

The query metric in all three studies is `Q_eval`. Each evaluation counts once, including evaluations of candidates later rejected. Cache hits cost no query. The final independent check of benefit, cost, and net profit is outside the solve timer and query count. Each row satisfies the following query accounting identities.

```text
Q_req = Q_init + Q_cal + Q_high + Q_ord + Q_algorithm + Q_out
Q_req = Q_hit + Q_eval
```

## Comparing methods

For the main comparison, pair PACE with DG on FilmTrust and NIPS, and PACT with USG on Facebook and AstroPh. Match by dataset and integer budget in `budget/summary.csv`. Divide the proposed method's net profit by its paired baseline's profit before rounding. Compare `Q_eval` and median `solve_seconds` directly. CSG and LYG provide additional comparisons. [The results tests](../tests/test_results.py) verify the counts across all 72 pairs.

## Allocations

`allocations.csv.gz` stores each distinct integer vector once per study. The second column contains semicolon-separated entries. Coordinate order follows the corresponding [graph loader](../src/applications.cpp). Join to `measurements.csv` on `solution_id` within the same study. Equal vectors may arise in different settings. For example, the following Python code checks the first Table II allocation.

```python
import csv
import gzip
from pathlib import Path

root = Path("results/table_ii")
with gzip.open(root / "allocations.csv.gz", "rt", newline="") as file:
    solutions = {r["solution_id"]: r["allocation"] for r in csv.DictReader(file)}
with (root / "measurements.csv").open(newline="") as file:
    run = next(csv.DictReader(file))
x = list(map(int, solutions[run["solution_id"]].split(";")))
assert 0 <= min(x) <= max(x) <= int(run["capacity"])
assert sum(x) == int(run["used_units"]) <= int(run["budget"])
```

## Summary statistics

* Deterministic methods have five measurements per configuration. Profit and `Q_eval` are invariant within each group. Summary times are medians. The lower and upper time limits are the inclusive first and third quartiles. `nonoracle_seconds` summarizes per-run differences between solve and oracle time.
* LYG summaries average 30 seeds. The interval for each plotted metric is the sample mean plus or minus $2.045229642\,s/\sqrt{30}$, where $s$ is the sample standard deviation. The intervals are pointwise.
* Fields ending in `_lo` and `_hi` indicate the bounds used by the plotting routine. They equal the center for deterministic profit and query counts. [Table II](table_ii/table_ii.csv) reports `Q_eval` rounded to the nearest integer in `calls_to_f`. The dataset column identifies the panel for each of its twelve rows.
* In [sensitivity](sensitivity/summary.csv), `axis` identifies the varied parameter and `parameter` its value. At each budget, all three series for a dataset share the same five measurements at the reference setting. The 414 distinct configurations yield 486 summary rows, with 270 for [Figure 3 (PACE on FilmTrust)](../figures/figure_3.pdf) and 216 for [Figure 4 (PACT on Facebook)](../figures/figure_4.pdf). Each row supplies both `profit` and `Q_eval` at the same budget. The two figures therefore display 972 values across 12 panels.

## Integrity checks

The [SHA-256 manifest](checksums.sha256) covers all ten data files in the three studies. Checksums use LF line endings for plain CSV files and the stored bytes for compressed allocations. Run the following command from the repository root to verify file integrity, allocation identifiers, feasibility, coverage of repetitions and seeds, and query accounting. The command also recomputes the summaries and Table II in memory and compares them with the published values.

```bash
python scripts/aggregate.py --root results --check
```

After [preparing the graph inputs](../data/README.md), the independent [NumPy evaluator](../scripts/verify_solutions.py) can recompute the benefit, cost and profit of each saved allocation without invoking a solver.

```bash
python scripts/aggregate.py --root results --check --data-root data
```

For a single study and dataset, use `python scripts/verify_solutions.py --root results --study table_ii --dataset NIPS`. For a locally generated collection, replace `results` with its output directory. The integrity manifest applies only to the published files. Timings depend on the machine and execution environment.
