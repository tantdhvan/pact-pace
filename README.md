# PACE and PACT

This repository accompanies *Regularized DR-Submodular Maximization on the Integer Lattice under a Size Constraint* by Uyen T.T. Tran and Tan D. Tran.

It contains the C++17 implementations of PACE, PACT and four comparison algorithms, the study configurations, and the measurements and integer allocations for every reported solve. The analysis scripts reproduce Figures 1–4 and Table II from the archived measurements without running the solvers.

## Published results

| Study | Measurements | Data | Paper output |
| --- | ---: | --- | --- |
| Budget comparisons | 1,980 | [216 summary rows](results/budget/summary.csv) | [Figure 1 · Budget allocation](figures/figure_1.pdf) and [Figure 2 · Revenue maximization](figures/figure_2.pdf) |
| Common budget at 25% of capacity | 110 | [12 summary rows](results/table_ii/summary.csv) | [Table II](results/table_ii/table_ii.csv) |
| Sensitivity to accuracy, unit prices and capacities | 2,070 | [486 summary rows](results/sensitivity/summary.csv) | [Figure 3 · PACE on FilmTrust](figures/figure_3.pdf) and [Figure 4 · PACT on Facebook](figures/figure_4.pdf) |

The [data dictionary](results/README.md) links to all 4,160 measurements, the allocation vectors, and their integrity checks. The analysis scripts treat `results/` as read-only. New measurements and generated panels go to `outputs/` by default.

The [budget study](results/budget/summary.csv) compares PACE with distorted greedy (DG) on FilmTrust and NIPS, and PACT with unit-step simultaneous greedy (USG) on Facebook and AstroPh. Across all 72 dataset–budget pairs, PACE and PACT used fewer value queries and had lower median solve times than their respective full-scan baselines. Net profit reached at least 99% of the corresponding baseline profit in 68 comparisons. All four exceptions occurred on NIPS.

On both revenue networks, PACT used substantially fewer value queries than Lu–Yang–Gao (LYG) at all 18 budgets, while LYG achieved higher mean net profit.

## Reproduce the tables and figures

Run the commands from the repository root with Python 3.10 or later. The [dependency ranges](requirements.txt) cover the analysis, validation, and plotting tools. [Pinned versions](requirements-tested.txt) are provided for the tested analysis environment.

```bash
python -m pip install -r requirements.txt
python scripts/aggregate.py --root results --check
python plotting/plot_budget.py --root results
python plotting/plot_sensitivity.py --root results
```

The aggregation check validates digests, configuration coverage, feasible allocations and query counts. It recomputes all summaries and [Table II](results/table_ii/table_ii.csv) in memory and checks them against the published files. The plotting commands generate the following vector PDFs under `outputs/published-figures/`. The [figures directory](figures/) contains the four assembled figures for direct viewing.

| Figure | Assembled PDF | Panel PDFs in the same subdirectory |
| --- | --- | --- |
| 1 | `figure_1/figure_1.pdf` | `FilmTrust.pdf`, `NIPS.pdf` |
| 2 | `figure_2/figure_2.pdf` | `Facebook.pdf`, `AstroPh.pdf` |
| 3 | `figure_3/figure_3.pdf` | `FilmTrust_sensitivity.pdf` |
| 4 | `figure_4/figure_4.pdf` | `Facebook_sensitivity.pdf` |

Figures 3 and 4 each show net profit (top row) and evaluations of $f$ (bottom row) at 18 budget fractions. The budget and query axes are logarithmic. From left to right, the columns vary the accuracy parameter $\varepsilon$, unit price multiplier $\rho_c$ and coordinate cap $u$. In Figure 4(b) and (e), the dashed curves marked with an asterisk show $\rho_c=0.6$ on Facebook. At this price, PACT returns the empty allocation after 4,039 singleton evaluations at every budget. Each nine-page sensitivity PDF contains the three legends on pages 1–3, profit panels (a)–(c) on pages 4–6 and query panels (d)–(f) on pages 7–9.

To verify the benefit, cost, and profit of each allocation from the underlying graphs, prepare the four datasets and run the independent [NumPy evaluator](scripts/verify_solutions.py) through the following commands.

```bash
python data/download.py
python data/preprocess.py
python scripts/aggregate.py --root results --check --data-root data
```

The [dataset guide](data/README.md) gives the source URLs, checksums, transformations, and instructions for using locally available downloads.

## Run the full experiment from source

The six algorithms share one C++17 executable, `pact_pace`. Python prepares the inputs, enumerates the configurations, invokes the compiled solver, and analyzes the results. Install CMake 3.16 or later and a C++17 toolchain with a compatible build system. After preparing the graphs as above, run

```bash
python scripts/run_all.py --jobs 1
```

This command builds the Release targets, runs the algorithm and input tests, collects all 4,160 measurements sequentially, verifies the allocations, and generates the tables and figures under `outputs/`. Use `--out DIR` for a separate output directory. For an interrupted experiment, use the same command with `--resume` and the same inputs and build. Use `--check-only` to validate the build and inputs without collecting measurements.

To inspect the study sizes without executing the solvers, run

```bash
python scripts/run_budget.py --dry-run
python scripts/run_table_ii.py --dry-run
python scripts/run_sensitivity.py --dry-run
```

Individual studies use the same [configuration files](configs/) and accept `--help` for dataset, method, budget, and output options. Run the Python tests with `python -m unittest discover -s tests -p "test_*.py"`. The [figure tests](tests/test_figures.py) regenerate the four figures in a temporary directory using only the archived results.

## Problem and algorithms

An allocation assigns an integer number of units to each of $n$ activities. Activity $e$ has capacity $u_e$ and unit price $c_e$. For a normalized, nonnegative benefit function $f$ with diminishing returns on the capacity box, the objective is

$$
\max_{\mathbf{x}\in\mathbb{Z}_{\ge 0}^{n}}\ h(\mathbf{x})=f(\mathbf{x})-c(\mathbf{x}),
\qquad c(\mathbf{x})=\sum_e c_e x_e,
\qquad \mathbf{x}\le\mathbf{u},\quad \sum_e x_e\le B.
$$

Let $\mathbf{x}^*$ maximize net profit. PACE and PACT each return a feasible allocation $\widehat{\mathbf{x}}$ with $h(\widehat{\mathbf{x}})\ge\alpha f(\mathbf{x}^*)-c(\mathbf{x}^*)$. For positive effective budget, let $U=\max_e\min\{u_e,B\}$ and $L=\log(n/\varepsilon)\log U$, with each logarithm bounded below by one.

| Algorithm | Benefit assumption | Coefficient $\alpha$ | Accuracy range | Benefit queries |
| --- | --- | --- | --- | --- |
| PACE | Monotone | $1-1/e-\varepsilon$ | $0<\varepsilon<1-1/e$ | $O(n\varepsilon^{-2}L)$ |
| PACT | Possibly nonmonotone | $1/4-\varepsilon$ | $0<\varepsilon<1/4$ | $O(n\varepsilon^{-1}L)$ |

[PACE and PACT](src/proposed.cpp) set the initial threshold and cutoff using the maximum total score of an eligible single-activity batch. PACE fixes the marginal benefit weight within a phase and recalibrates at each phase boundary. PACT calibrates once and constructs two allocations that share coordinate capacities. At the high threshold, it compares both qualifying prefixes on each activity before allocating either batch. The implementations reuse marginal bounds to omit unnecessary searches.

## Applications and baselines

| Dataset | Activities | Distinct edges | Capacity | Method | $\varepsilon$ |
| --- | ---: | ---: | ---: | --- | ---: |
| FilmTrust | 1,508 | 35,494 | 30 | PACE | 0.4 |
| NIPS | 1,500 | 746,316 | 30 | PACE | 0.4 |
| Facebook | 4,039 | 88,234 | 10 | PACT | 0.1 |
| AstroPh | 18,772 | 198,050 | 10 | PACT | 0.1 |

**Regularized budget allocation.** Channels independently reach targets with per-unit probabilities $p_{st}$. Expected distinct reach is $f(\mathbf{x})=\sum_t[1-\prod_s(1-p_{st})^{x_s}]$. The model builds on [Alon et al.](https://doi.org/10.1145/2187836.2187888). PACE is compared with [distorted greedy](https://proceedings.mlr.press/v97/harshaw19a.html) and [cost-scaled greedy](https://doi.org/10.1145/3447548.3467367) (CSG). Both use implicit unit copies. DG weights the marginal benefit by round. CSG doubles the unit cost in its selection score.

**Regularized revenue maximization.** Each undirected edge gives two directed arcs. Following [Soma and Yoshida](https://doi.org/10.1609/aaai.v31i1.10653), the benefit is $f(\mathbf{x})=\sum_{(i,j)}(1-\exp(-x_i/10))(1-x_j/10)$. PACT is compared with unit-step simultaneous greedy (USG) and [Lu, Yang, and Gao](https://doi.org/10.1080/02331934.2023.2173968) (LYG). USG maintains two allocations with shared capacities and selects one feasible unit of maximum positive marginal gain in $f-2c$ per step. It returns the allocation with the highest net profit among the two candidates and the empty allocation. LYG uses $\delta=2/9$ and the prescribed branch for each budget.

**Selection rules.** We use DG and USG as the primary unit-step baselines for PACE and PACT, respectively. DG and PACE weight marginal benefits, while USG and PACT double unit costs when scoring units. [DG, CSG and USG](src/baselines.cpp) scan all eligible coordinates at each selection step. Unused units of a coordinate have the same marginal benefit, so a scan needs only one candidate per eligible coordinate for each allocation. DG and USG reuse exact values when the corresponding allocation is unchanged. PACE and PACT use bounds and binary search to identify qualifying batches. The comparisons measure the complete implementations, including their different search strategies.

## Experimental protocol

The [budget design](configs/budget.yaml) specifies 18 fractions of reference capacity from 0.1% to 100%. For fraction $\rho_B$, the integer budget is $B=\lfloor\rho_B\sum_e u_e+1/2\rfloor$. Unit prices are $c_e=\rho_c f(\mathbf{1}_e)$ with $\rho_c=0.2$. All main-study budgets exceed the coordinate capacity, so $U$ stays fixed within each dataset. [Table II](configs/table_ii.yaml) uses separate measurements at 25% of total capacity. This is the smallest tested fraction at which all twelve profit curves reach at least 99% of their respective observed maxima. The table measurements are excluded from the 72 paired comparisons.

The [sensitivity study](configs/sensitivity.yaml) varies one parameter at a time and holds the others at the bold reference values below. All 18 absolute budgets stay fixed when capacity changes. On Facebook, the denominator in the revenue model remains 10 as the coordinate cap varies.

| Method and dataset | Accuracy $\varepsilon$ | Price multiplier $\rho_c$ | Capacity $u$ |
| --- | --- | --- | --- |
| PACE on FilmTrust | 0.1, 0.2, **0.4**, 0.6 | 0.05, 0.1, **0.2**, 0.4, 0.6 | 1, 2, 5, 10, 20, **30** |
| PACT on Facebook | 0.05, **0.1**, 0.2 | 0.05, 0.1, **0.2**, 0.4, 0.6 | 1, 2, 5, **10** |

The three parameter series share one reference configuration per dataset and budget. This gives 414 distinct configurations and 486 summary rows. For each sensitivity comparison, we compute the relative change between five-run medians at each matched budget, then report the median of the 18 changes unless otherwise indicated.

**Metrics.** Net profit is benefit minus total cost. For all six algorithms, each evaluation of $f$ during the solve counts as one oracle query (`Q_eval`). An evaluation counts even if the candidate is rejected. Reusing a cached value costs no query. Solve time runs from solver entry to return and excludes data loading, oracle setup, and independent evaluation of the output.

**Aggregation.** Each deterministic configuration has five measurements. Solve times use medians and interquartile ranges. LYG uses 30 seeds from 20261202 through 20261231, with means and pointwise 95% Student-$t$ confidence intervals. Relative differences use unrounded values.

**Environment.** Measurements used Windows 10, an AMD Ryzen 5 3600, and 16 GB of RAM. Each solver used one thread and only one solver ran at a time. PACE, DG, CSG and USG were built with GCC 14.2. The compiler version for PACT and LYG is undocumented. Timing comparisons describe the measured implementations and can vary with the compiler, hardware and system load.

## Citation and license

Please cite the [software and accompanying manuscript](CITATION.cff) when using these materials. The software is distributed under the [MIT License](LICENSE). The datasets remain subject to their providers' terms.
