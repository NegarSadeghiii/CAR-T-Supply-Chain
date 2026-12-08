# CAR-T scheduling: no holding cost, 90-day arrivals

The model assigns each patient one plan: facility, outbound and return transport mode, and manufacturing start day.
The holding cost is removed from every plan cost, so cost = manufacturing + transport. E_D is the expected number of
patients who become ineligible (patients lost); E_U is reported, never optimised.

## Models

| Model | What it solves |
|---|---|
| `ED_cap` | min E_D subject to capacity only (no cost term) |
| `Baseline-Earliest` | (a) min cost → C\*; (b) min total waiting days Σ W_p s.t. cost ≤ C\*(1 + 1e-6). No patient state or risk in either step. Its E_D is `ED_earliest` |
| `PatientAware` (no-holding run) | min cost s.t. E_D ≤ ε |
| `PatientAware` (trade-off run, base case, sensitivity) | (1) min cost s.t. E_D ≤ ε → C_ε; (2) min Σ W_p s.t. cost ≤ C_ε(1 + 1e-6) and E_D ≤ ε |

W_p = manufacturing start day − arrival day at the facility. Turnaround = delivery day − collection day (the
patient's arrival day; the vein-to-vein time TRT).

## Instances

Poisson arrivals on collection days 1–90 at 1,000 / 365 patients per day, none after day 90; ND 52; 30% urgent; the
transition probabilities of the workbook; horizon = last collection day + ND + 2. Replications 1–3 with seed
900,000 + 1,000 + replication (the same patients for every layout).

## Files

| File | Content |
|---|---|
| `model.py` | Compact model (binary X[p, plan]); `enumerate_plans(d, holding=False)` removes the holding cost; `solve` selects any objective `obj_<name>` with an optional cost cap and E_D ≤ ε; HiGHS / Gurobi wrapper; plan checks |
| `instances.py` | Network data (read from `CART_instance_30patients_cap4.xlsx`); Poisson arrivals; model data |
| `run_experiments.py` | `--base-case` and `--sensitivity` runs (the full experiments), tables and figures |
| `run_scan90.py` | `--no-holding` and `--tradeoffs` runs (earlier runs); also the shared job runner and checks |
| `run_maxrisk_test.py` | Quick test: Baseline-MinRisk and Baseline-MaxRisk with the holding cost in the objective |
| `run_tie_examples.py` | Concrete examples of equal-cost plans (Baseline min/max E_D; PatientAware k = 3 min/max E_D) |
| `requirements.txt` | Python packages |
| `results_tie_examples/` | Equal-cost examples: `summary.md` and CSV tables |
| `results_maxrisk_test/` | MaxRisk test (HiGHS) |
| `results_scan90/no_holding/` | No-holding run (HiGHS) |
| `results_scan90/tradeoffs/` | Trade-off run and figure (HiGHS; replication 1, k = 3 missing) |
| `results_experiments/` | Created by `run_experiments.py` (not in the repository until you run it) |

## Setup

See "Running on my machine with Gurobi" below for the full steps. In short: Python 3.11 or newer and

```bash
pip install -r requirements.txt
```

The default solver is HiGHS; add `--solver gurobi` to use Gurobi (it needs a full licence: the pip licence is
limited to 2,000 variables). `--time-limit` sets the limit per solve in seconds (default 3600); every solve records its
status, solve time and MIP gap. Each finished job is cached in `<results folder>/_cache/`; running the same command
again resumes where it stopped. `--tables-only` rebuilds the tables and figures from the cache.

## Full experiments (`run_experiments.py`)

Every model as in the table above, with the two-step PatientAware at ε = `ED_earliest` − k, k = 0, 1, 2, … while
ε ≥ `ED_cap`. Holding cost removed; 90-day arrivals; seed 900,000 + demand + replication, so the lines, ND and urgent
levels at 1,000 per year use the same patients. A replication whose `ED_cap` is infeasible is reported and gets no
PatientAware runs. Every point of a curve is the mean across the feasible replications, and a k is used only if every
feasible replication has it, so a curve ends at the last k that all its replications reach.

**(a) Base case** (`--base-case`): C3 (4, 4, 10), 1,000 per year, ND 52, 30% urgent.
- `fig_base_case`: (a) cost per therapy by component (manufacturing, outbound and return transport; mean across
  replications) vs patients saved; (b) extra cost vs Baseline-Earliest vs patients saved (mean ± SE); (c) lines in use
  at each facility as % of its lines, day by day, Baseline-Earliest, replication 1; (d) lines in use at all facilities,
  Baseline-Earliest and PatientAware at the largest k, replication 1, with the capacity line.
- `fig_tradeoffs`: (a) extra cost, (b) mean turnaround of urgent and regular patients, vs patients saved (mean ± SE).

**(b) One-factor sensitivity** (`--sensitivity`); the base case is one level of every factor and is solved once:

| Factor | Levels | Load (demand / 365 × T_MFE / lines) |
|---|---|---|
| Demand (system size) | 1,000 → (4, 4, 10), 18 lines; 1,500 → (10, 10, 10), 30; 2,000 → (10, 10, 20), 40; 3,000 → (20, 20, 20), 60 | 1.07; 0.96; 0.96; 0.96 |
| Capacity (1,000 per year) | 14 → (3, 3, 8); 18 → (4, 4, 10); 22 → (5, 5, 12); 26 → (6, 6, 14); 30 → (7, 7, 16) total lines (C3 scaled, largest remainder) | 1.37; 1.07; 0.87; 0.74; 0.64 |
| ND | 36, 41, 52, 63 days | 1.07 |
| Urgent share | 10%, 20%, 30% | 1.07 |

One figure per factor (`fig_sensitivity_<factor>`): extra cost vs Baseline-Earliest against patients saved, one
curve per level (mean across replications; the SE is in `curve_data.csv`). For every level there is also the
two-panel trade-off figure (extra cost; turnaround of urgent and regular patients), titled with the level, in
`sensitivity/figures/tradeoffs/` (e.g. `fig_tradeoffs_demand_1500`, `fig_tradeoffs_ND_36`). `levels.csv` lists for every level the
layout, load, feasible and infeasible replications, the last k plotted and any k left out.

Outputs: `results_experiments/base_case/` and `results_experiments/sensitivity/`, each with `baseline_earliest.csv`,
`patientaware_k.csv` (every solve: ε, E_D, cost, extra cost, cost by component, turnaround mean and SD by class,
status, solve time and MIP gap of each step), `checks.csv`, the figure data and `figures/` (PNG 300 dpi and PDF).
The solves are cached in `results_experiments/_cache/`, shared by both runs.

## Running on my machine with Gurobi

**1. Install** (once). Python 3.11 or newer; the packages are in `requirements.txt` (including `gurobipy`).

```bash
git clone https://github.com/NegarSadeghiii/CAR-T-Supply-Chain.git
```

```bash
cd CAR-T-Supply-Chain
```

```bash
git checkout DOE-main
```

(If you cloned it before: `cd CAR-T-Supply-Chain`, then `git checkout DOE-main` and `git pull`.)

```bash
conda create -n cart -c conda-forge python=3.11 -y
```

```bash
conda activate cart
```

```bash
pip install -r requirements.txt
```

**2. Gurobi academic licence.** `pip install gurobipy` comes with a size-limited licence (2,000 variables, 2,000
constraints); the base case has about 100,000 variables, so a full licence is needed. Register at gurobi.com with your
university e-mail and request a free academic licence in the User Portal, then follow its instructions to install it
(the Named-User licence is activated with `grbgetkey` from a university network; the Academic WLS licence is a
`gurobi.lic` file you download into your home folder). Check it with the command below: it must print no
"Restricted license" message.

```bash
python -c "import gurobipy as gp; m = gp.Model(); print(gp.gurobi.version())"
```

If it fails with "Version number is 14.0, license is for version 13.0", install the `gurobipy` that matches the
licence:

```bash
pip install "gurobipy>=13,<14"
```

**3. Quick test** (about 30 s; writes to a separate folder that you can delete afterwards):

```bash
python run_experiments.py --base-case --solver gurobi --reps 2 --arrival-days 20 --max-k 3 --workers 2 --out test_run
```

**4. (a) Base case**, 3 replications, 1 hour per solve, 4 solves in parallel with 1 thread each:

```bash
python run_experiments.py --base-case --solver gurobi --reps 3 --time-limit 3600 --workers 4 --threads 1
```

**5. (b) Sensitivity**, after the base case (it reuses the base-case solves). All four factors:

```bash
python run_experiments.py --sensitivity --solver gurobi --reps 3 --time-limit 3600 --workers 4 --threads 1
```

or one factor at a time, smallest first:

```bash
python run_experiments.py --sensitivity --factors urgent ND --solver gurobi --reps 3 --time-limit 3600 --workers 4 --threads 1
```

```bash
python run_experiments.py --sensitivity --factors capacity --solver gurobi --reps 3 --time-limit 3600 --workers 4 --threads 1
```

```bash
python run_experiments.py --sensitivity --factors demand --solver gurobi --reps 3 --time-limit 3600 --workers 2 --threads 2
```

Each command can be stopped (Ctrl+C) and run again: finished solves are kept in `results_experiments/_cache/`. The
tables and figures are rebuilt at the end of every run; to rebuild them only, add `--tables-only`. With `--sensitivity
--factors …` the tables cover the factors named. A solve that reaches the time limit is kept with status
"time limit, feasible" and its MIP gap; `checks.csv` lists it as LOGGED.

**6. Where the results are:** `results_experiments/base_case/` (tables, `figures/fig_base_case.*`,
`figures/fig_tradeoffs.*`) and `results_experiments/sensitivity/` (tables, `figures/fig_sensitivity_demand.*`,
`_capacity.*`, `_ND.*`, `_urgent.*`, and one trade-off figure per level in `figures/tradeoffs/`).

**7. How long.** Measured here (cloud machine, 4 cores, HiGHS):
- Tiny tests: base case (20-day arrivals, 2 replications, k ≤ 3) 23 s; sensitivity (13 configurations, same tiny
  setting) 4 min.
- Full base case, HiGHS: Baseline-Earliest about 45 s per replication; PatientAware 32 of 33 two-step solves took
  13,160 s in total (median 141 s, longest 81 min) and one (replication 1, k = 3) did not finish within 2 hours. With
  4 workers that is about 2–4 hours.
- Gurobi was only run on a 4-patient instance (the size the pip licence allows), so its full-size times are not
  measured; Gurobi is usually much faster than HiGHS on models like these, so expect the base case well under the
  HiGHS time.
- Sensitivity: 12 more configurations (36 replications). The 9 at 1,000 per year are about the size of the base case
  (roughly one base-case run each, fewer k for the smaller gaps); the demand levels have 1.5, 2 and 3 times as many
  patients and models, and their solve times will grow faster than that. With HiGHS this would take days; with Gurobi
  run the base case first and scale from its time (`seconds` columns in the tables).
- Memory: about 2 GB per solve at 1,000 per year (HiGHS); the 3,000-per-year models are about 3 times larger, so use
  fewer workers (2) for the demand factor on a 16 GB machine.

## MaxRisk test, holding cost in the objective (`run_maxrisk_test.py`)

Quick test of the top of the baseline range. Holding cost back in the cost (HC = 177.22 USD per waiting day); C3
(4, 4, 10), 1,000 per year, 90-day arrivals, ND 52, 30% urgent, replications 1–3 (same seeds). Per replication:
`ED_cap`; step 1 min cost → C\* (shared); Baseline-MinRisk step 2 min E_D s.t. cost ≤ C\*(1 + 1e-6); Baseline-MaxRisk
step 2 max E_D s.t. the same cost cap. Results in `results_maxrisk_test/` (`maxrisk.csv`, `checks.csv`).

```bash
python run_maxrisk_test.py --solver gurobi --workers 3 --time-limit 3600
```

**Results: HiGHS** (Gurobi could not be used here: the only licence in this environment is size-limited; on your
machine the command above uses Gurobi and writes the same files). 61 s wall time with 3 workers; all 12 solves optimal
(MIP gap 0 up to 1.5e-16); 81 checks PASS. `ED_cap` and `ED_minrisk` equal the earlier 90-day scan. Mean wait in days;
solve time `ED_cap` / step 1 / MinRisk step 2 / MaxRisk step 2.

| Rep | Patients | `ED_cap` | `ED_minrisk` | `ED_maxrisk` | MinRisk − cap | MaxRisk − cap | Wait urgent / regular, MinRisk | Wait urgent / regular, MaxRisk | Solve (s) |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 260 | 41.851 | 43.829 | 48.434 | 1.978 (4.5%) | 6.583 (13.6%) | 0.38 / 6.27 | 11.14 / 1.66 | 5.5 / 3.7 / 22.3 / 18.8 |
| 2 | 242 | 39.206 | 41.760 | 47.732 | 2.554 (6.1%) | 8.525 (17.9%) | 1.00 / 6.73 | 14.47 / 0.91 | 7.5 / 3.5 / 22.2 / 19.5 |
| 3 | 262 | 44.924 | 47.557 | 55.030 | 2.633 (5.5%) | 10.107 (18.4%) | 0.89 / 8.85 | 17.92 / 1.50 | 6.6 / 4.2 / 24.3 / 19.2 |

## Equal-cost examples (`run_tie_examples.py`)

Base case, replication 1, holding cost in the cost (177.22 USD per waiting day), HiGHS. Example 1: min cost → C\*, then
with cost ≤ C\*(1 + 1e-6) min E_D (plan A) and max E_D (plan B). Example 2: PatientAware at ε = E_D(B) − 3: min cost
s.t. E_D ≤ ε → C_ε, then with cost ≤ C_ε(1 + 1e-6) and E_D ≤ ε min E_D (plan C) and max E_D (plan D). Costs are
recomputed from the chosen plans. Results and tables in `results_tie_examples/summary.md`.

```bash
python run_tie_examples.py
```

## No-holding run (`--no-holding`)

- **Instances:** C3 (4, 4, 10) and (4, 2, 10), replications 1–3 (6 instances).
- **ED_cap:** min E_D subject to capacity only.
- **Baseline-Earliest:** (a) min cost → C\*; (b) min Σ W_p s.t. cost ≤ C\*(1 + 1e-6). Its E_D is `ED_earliest`.
- **PatientAware:** min cost s.t. E_D ≤ ε, ε = `ED_earliest` − f × (`ED_earliest` − `ED_cap`), f = 0, 25, 50, 75 and
  100% (0% = `ED_earliest`, 100% = `ED_cap`). The cost increase is over the cost of Baseline-Earliest.

```bash
python run_scan90.py --no-holding --workers 3
```

Outputs in `results_scan90/no_holding/`: `replications.csv` (per replication: `ED_cap`, `ED_earliest`, gap, cost,
total waiting days and mean wait by class of Baseline-Earliest, status, solve time and MIP gap of each solve),
`patientaware.csv` (per replication × ε level: ε, E_D, cost, cost increase, mean wait by class, total waiting days,
status, solve time, MIP gap) and `checks.csv`.

**Results** (HiGHS, 3 workers, cloud machine): 18 min 37 s wall time (3,158 s of instance time; slowest 1,065 s),
peak memory 1.49 GB. All 48 solves optimal (MIP gap 0 up to 5.4e-15); 360 checks PASS, 0 FAIL.

| Layout | Rep | Patients | `ED_cap` | `ED_earliest` | Gap (patients) | Gap (% of `ED_earliest`) | Cost, Earliest | Waiting days | Mean wait urgent / regular | Solve (s): `ED_cap` / (a) / (b) |
|---|---|---|---|---|---|---|---|---|---|---|
| C3 | 1 | 260 | 41.851 | 53.808 | 11.957 | 22.2% | 3,351,218 | 2,359 | 9.05 / 9.08 | 6.5 / 4.0 / 20.9 |
| | 2 | 242 | 39.206 | 50.997 | 11.791 | 23.1% | 3,107,488 | 2,250 | 10.12 / 8.94 | 5.9 / 23.3 / 17.5 |
| | 3 | 262 | 44.924 | 53.512 | 8.588 | 16.0% | 3,441,326 | 2,080 | 9.43 / 7.30 | 6.6 / 15.0 / 21.5 |
| (4, 2, 10) | 1 | 260 | 50.567 | 57.846 | 7.279 | 12.6% | 3,492,320 | 2,653 | 10.91 / 9.90 | 6.4 / 10.7 / 26.6 |
| | 2 | 242 | 46.691 | 53.339 | 6.647 | 12.5% | 3,235,122 | 2,449 | 10.37 / 10.01 | 5.3 / 8.7 / 14.5 |
| | 3 | 262 | 52.768 | 60.555 | 7.787 | 12.9% | 3,574,004 | 2,924 | 12.04 / 10.78 | 6.4 / 15.0 / 22.5 |

PatientAware:

| Layout | Rep | Level | ε | E_D | Cost | Increase | Increase (%) | Mean wait urgent / regular | Solve (s) |
|---|---|---|---|---|---|---|---|---|---|
| C3 | 1 | 0% | 53.808 | 53.724 | 3,351,218 | 0 | 0.00% | 4.27 / 12.71 | 14.5 |
| | | 25% | 50.819 | 50.819 | 3,354,156 | 2,938 | 0.09% | 2.26 / 11.68 | 62.2 |
| | | 50% | 47.830 | 47.830 | 3,371,836 | 20,618 | 0.62% | 0.60 / 10.11 | 616.1 |
| | | 75% | 44.840 | 44.840 | 3,399,838 | 48,620 | 1.45% | 0.33 / 7.35 | 323.8 |
| | | 100% | 41.851 | 41.851 | 3,834,064 | 482,846 | 14.41% | 0.32 / 4.99 | 7.7 |
| C3 | 2 | 0% | 50.997 | 50.996 | 3,107,488 | 0 | 0.00% | 6.67 / 11.66 | 21.9 |
| | | 25% | 48.049 | 48.049 | 3,109,594 | 2,106 | 0.07% | 3.04 / 11.66 | 98.6 |
| | | 50% | 45.102 | 45.102 | 3,129,614 | 22,126 | 0.71% | 1.00 / 10.21 | 361.1 |
| | | 75% | 42.154 | 42.152 | 3,179,222 | 71,734 | 2.31% | 0.66 / 7.53 | 8.9 |
| | | 100% | 39.206 | 39.206 | 3,576,749 | 469,261 | 15.10% | 0.36 / 4.99 | 6.4 |
| C3 | 3 | 0% | 53.512 | 53.507 | 3,441,326 | 0 | 0.00% | 4.78 / 11.13 | 27.7 |
| | | 25% | 51.365 | 51.356 | 3,441,326 | 0 | 0.00% | 2.56 / 10.97 | 27.5 |
| | | 50% | 49.218 | 49.218 | 3,447,644 | 6,318 | 0.18% | 0.78 / 10.60 | 460.3 |
| | | 75% | 47.071 | 47.071 | 3,491,576 | 50,250 | 1.46% | 0.52 / 8.85 | 393.4 |
| | | 100% | 44.924 | 44.924 | 3,873,402 | 432,076 | 12.56% | 0.19 / 7.55 | 8.5 |
| (4, 2, 10) | 1 | 0% | 57.846 | 57.698 | 3,492,320 | 0 | 0.00% | 6.86 / 13.02 | 45.2 |
| | | 25% | 56.026 | 55.962 | 3,492,320 | 0 | 0.00% | 5.35 / 12.95 | 23.8 |
| | | 50% | 54.207 | 54.197 | 3,492,320 | 0 | 0.00% | 2.22 / 14.03 | 15.3 |
| | | 75% | 52.387 | 52.387 | 3,503,818 | 11,498 | 0.33% | 0.49 / 14.07 | 69.1 |
| | | 100% | 50.567 | 50.567 | 3,878,496 | 386,176 | 11.06% | 0.49 / 13.04 | 9.7 |
| (4, 2, 10) | 2 | 0% | 53.339 | 53.339 | 3,235,122 | 0 | 0.00% | 6.15 / 13.56 | 20.8 |
| | | 25% | 51.677 | 51.669 | 3,235,122 | 0 | 0.00% | 4.93 / 13.11 | 18.1 |
| | | 50% | 50.015 | 50.013 | 3,235,122 | 0 | 0.00% | 2.89 / 13.42 | 15.0 |
| | | 75% | 48.353 | 48.348 | 3,266,218 | 31,096 | 0.96% | 1.01 / 13.27 | 123.0 |
| | | 100% | 46.691 | 46.691 | 3,579,641 | 344,519 | 10.65% | 0.60 / 12.46 | 8.8 |
| (4, 2, 10) | 3 | 0% | 60.555 | 60.552 | 3,574,004 | 0 | 0.00% | 5.92 / 15.66 | 20.4 |
| | | 25% | 58.608 | 58.585 | 3,574,004 | 0 | 0.00% | 4.34 / 15.31 | 19.6 |
| | | 50% | 56.661 | 56.648 | 3,574,004 | 0 | 0.00% | 1.44 / 15.96 | 21.6 |
| | | 75% | 54.715 | 54.711 | 3,583,096 | 9,092 | 0.25% | 0.77 / 15.16 | 23.1 |
| | | 100% | 52.768 | 52.768 | 3,939,052 | 365,048 | 10.21% | 0.33 / 14.76 | 9.4 |

Costs and increases in USD; waits in days. The MIP gap of every solve is in the CSV files (all 0 up to 5.4e-15).
At several levels E_D is below ε: the cheapest plan within the limit has a lower E_D than the limit.

## Trade-off run (`--tradeoffs`)

Layout C3 (4, 4, 10). Per replication: `ED_cap` and Baseline-Earliest; then PatientAware (two steps) at
ε = `ED_earliest` − k for k = 0, 1, 2, … while ε ≥ `ED_cap` (k up to 11, 11 and 8 in replications 1–3).

```bash
python run_scan90.py --tradeoffs --workers 4
```

Outputs in `results_scan90/tradeoffs/`: `baseline_earliest.csv` (per replication), `patientaware_k.csv` (per
replication × k: ε, E_D, C_ε, cost, cost increase, turnaround mean and SD for all, urgent and regular patients, total
waiting days, status, solve time and MIP gap of both steps), `figure_data.csv` (the plotted means and SEs, with the
replications used), `checks.csv`, and `figures/fig_tradeoffs_1000.png` (300 dpi) and `.pdf`.

**Figure.** x = k, patients saved vs Baseline-Earliest. (a) extra cost vs Baseline-Earliest (USD); (b) mean
turnaround of urgent and of regular patients (days). Mean ± SE across replications. Only k values present in every
replication are plotted, so every point averages over the same replications (1, 2 and 3). Left out: k = 3
(replication 1 has no result: its solve did not finish within the 2-hour job limit) and k = 9–11 (replication 3 stops
at k = 8).

| k | Replications | Extra cost (USD) | Turnaround urgent (days) | Turnaround regular (days) |
|---|---|---|---|---|
| 0 | 1, 2, 3 | 0 ± 0 | 26.87 ± 0.61 | 26.56 ± 0.59 |
| 1 | 1, 2, 3 | 0 ± 0 | 24.39 ± 0.29 | 27.63 ± 0.50 |
| 2 | 1, 2, 3 | 0 ± 0 | 22.15 ± 0.37 | 28.59 ± 0.60 |
| 4 | 1, 2, 3 | 6,379 ± 1,644 | 19.33 ± 0.38 | 28.94 ± 0.04 |
| 5 | 1, 2, 3 | 14,560 ± 469 | 18.87 ± 0.29 | 28.37 ± 0.25 |
| 6 | 1, 2, 3 | 26,370 ± 4,147 | 18.58 ± 0.34 | 27.73 ± 0.20 |
| 7 | 1, 2, 3 | 46,641 ± 15,273 | 18.26 ± 0.07 | 27.04 ± 0.18 |
| 8 | 1, 2, 3 | 83,820 ± 40,127 | 18.01 ± 0.11 | 26.36 ± 0.11 |

**Model size** (the same for every k; only the right-hand side of E_D ≤ ε changes):

| Rep | Patients (urgent) | Horizon NT (days) | Binary variables | Constraint rows | Nonzeros in C9 + C10 |
|---|---|---|---|---|---|
| 1 | 260 (78) | 144 | 105,732 | 655 | 845,856 |
| 2 | 242 (73) | 144 | 98,408 | 634 | 787,264 |
| 3 | 262 (79) | 144 | 106,492 | 655 | 851,936 |

**Results** (HiGHS, 1 thread per solve, 4 solves in parallel, cloud machine, 1-hour limit per step). All solves
optimal (MIP gap 0 up to 1.5e-16). Checks: 380 PASS, 15 FAIL. The 15 FAIL are the k = 0 comparison with
Baseline-Earliest: at k = 0, cost, total waiting days and the mean turnaround of all patients equal those of
Baseline-Earliest in every replication, but the mean and SD by class (and the SD of all patients) differ. Several
plans share the minimum cost and the minimum total waiting days; Baseline-Earliest and PatientAware return different
ones, and the PatientAware one has a lower E_D (k = 0 E_D 53.470 / 50.890 / 53.381 vs `ED_earliest` 53.808 / 50.997 /
53.512).

Baseline-Earliest (turnaround mean ± SD across patients; solve time `ED_cap` / (a) / (b)):

| Rep | Patients | `ED_cap` | `ED_earliest` | Cost (USD) | Waiting days | Turnaround urgent | Turnaround regular | Solve (s) |
|---|---|---|---|---|---|---|---|---|
| 1 | 260 | 41.851 | 53.808 | 3,351,218 | 2,359 | 26.77 ± 13.33 | 26.97 ± 12.51 | 6.3 / 3.9 / 19.2 |
| 2 | 242 | 39.206 | 50.997 | 3,107,488 | 2,250 | 27.81 ± 12.90 | 26.79 ± 12.56 | 7.0 / 22.0 / 18.4 |
| 3 | 262 | 44.924 | 53.512 | 3,441,326 | 2,080 | 27.49 ± 11.76 | 25.29 ± 10.67 | 6.5 / 15.6 / 21.0 |

PatientAware (turnaround mean ± SD across patients; solve time step 1 / step 2):

| Rep | k | ε | E_D | Cost (USD) | Extra cost (USD) | Turnaround urgent | Turnaround regular | Solve (s) | MIP gap |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 0 | 53.808 | 53.470 | 3,351,218 | 0 | 25.71 ± 12.29 | 27.43 ± 12.03 | 16.7 / 51.4 | 0 |
| 1 | 1 | 52.808 | 52.786 | 3,351,218 | 0 | 23.88 ± 11.03 | 28.21 ± 12.46 | 17.7 / 51.6 | 0 |
| 1 | 2 | 51.808 | 51.777 | 3,351,218 | 0 | 21.42 ± 9.05 | 29.26 ± 12.99 | 31.6 / 56.7 | 0 |
| 1 | 4 | 49.808 | 49.808 | 3,360,474 | 9,256 | 19.41 ± 5.03 | 28.93 ± 13.09 | 184.5 / 383.6 | 0 |
| 1 | 5 | 48.808 | 48.808 | 3,365,518 | 14,300 | 18.50 ± 3.43 | 28.82 ± 12.63 | 1781.1 / 223.4 | 0 |
| 1 | 6 | 47.808 | 47.808 | 3,372,564 | 21,346 | 18.23 ± 2.89 | 28.12 ± 12.13 | 2295.1 / 2553.5 | 0 |
| 1 | 7 | 46.808 | 46.808 | 3,379,428 | 28,210 | 18.23 ± 1.72 | 27.12 ± 11.58 | 90.0 / 77.5 | 0 |
| 1 | 8 | 45.808 | 45.791 | 3,387,852 | 36,634 | 18.06 ± 1.59 | 26.33 ± 10.87 | 27.9 / 49.0 | 0 |
| 1 | 9 | 44.808 | 44.808 | 3,400,488 | 49,270 | 18.06 ± 1.42 | 25.40 ± 10.06 | 107.4 / 450.7 | 0 |
| 1 | 10 | 43.808 | 43.808 | 3,427,566 | 76,348 | 17.99 ± 1.39 | 24.55 ± 8.67 | 42.7 / 253.2 | 0 |
| 1 | 11 | 42.808 | 42.806 | 3,479,207 | 127,989 | 17.87 ± 1.31 | 23.80 ± 6.04 | 12.6 / 50.6 | 1e-16 |
| 2 | 0 | 50.997 | 50.890 | 3,107,488 | 0 | 27.75 ± 13.27 | 26.82 ± 12.16 | 22.7 / 86.3 | 0 |
| 2 | 1 | 49.997 | 49.977 | 3,107,488 | 0 | 24.89 ± 11.32 | 28.05 ± 12.97 | 16.4 / 50.4 | 0 |
| 2 | 2 | 48.997 | 48.980 | 3,107,488 | 0 | 22.41 ± 10.03 | 29.12 ± 13.99 | 16.9 / 66.4 | 1e-16 |
| 2 | 3 | 47.997 | 47.987 | 3,109,594 | 2,106 | 20.93 ± 8.26 | 29.28 ± 14.23 | 42.7 / 54.9 | 0 |
| 2 | 4 | 46.997 | 46.997 | 3,113,806 | 6,318 | 19.95 ± 6.21 | 29.01 ± 14.15 | 27.3 / 53.1 | 0 |
| 2 | 5 | 45.997 | 45.901 | 3,121,398 | 13,910 | 19.44 ± 5.25 | 28.36 ± 13.06 | 95.3 / 52.1 | 0 |
| 2 | 6 | 44.997 | 44.997 | 3,130,654 | 23,166 | 19.26 ± 5.44 | 27.63 ± 12.66 | 98.8 / 54.6 | 0 |
| 2 | 7 | 43.997 | 43.966 | 3,142,250 | 34,762 | 18.38 ± 1.63 | 27.29 ± 11.98 | 73.3 / 73.1 | 0 |
| 2 | 8 | 42.997 | 42.989 | 3,158,682 | 51,194 | 18.16 ± 1.44 | 26.57 ± 10.57 | 14.8 / 66.9 | 0 |
| 2 | 9 | 41.997 | 41.994 | 3,184,162 | 76,674 | 18.08 ± 1.40 | 25.70 ± 8.60 | 150.2 / 209.2 | 0 |
| 2 | 10 | 40.997 | 40.997 | 3,219,288 | 111,800 | 17.92 ± 1.29 | 24.89 ± 6.47 | 125.2 / 274.5 | 0 |
| 2 | 11 | 39.997 | 39.996 | 3,279,296 | 171,808 | 17.74 ± 1.16 | 24.09 ± 4.23 | 201.5 / 842.1 | 0 |
| 3 | 0 | 53.512 | 53.381 | 3,441,326 | 0 | 27.16 ± 11.49 | 25.43 ± 9.88 | 27.8 / 52.5 | 0 |
| 3 | 1 | 52.512 | 52.419 | 3,441,326 | 0 | 24.41 ± 9.16 | 26.62 ± 11.12 | 86.1 / 58.7 | 0 |
| 3 | 2 | 51.512 | 51.481 | 3,441,326 | 0 | 22.62 ± 8.88 | 27.39 ± 11.46 | 33.8 / 54.9 | 0 |
| 3 | 3 | 50.512 | 50.503 | 3,441,326 | 0 | 20.19 ± 5.60 | 28.44 ± 12.58 | 20.2 / 52.3 | 0 |
| 3 | 4 | 49.512 | 49.512 | 3,444,888 | 3,562 | 18.63 ± 1.94 | 28.88 ± 12.60 | 202.0 / 295.7 | 0 |
| 3 | 5 | 48.512 | 48.512 | 3,456,796 | 15,470 | 18.67 ± 2.00 | 27.95 ± 11.35 | 43.3 / 101.8 | 0 |
| 3 | 6 | 47.512 | 47.512 | 3,475,924 | 34,598 | 18.25 ± 1.59 | 27.44 ± 10.75 | 61.3 / 76.4 | 0 |
| 3 | 7 | 46.512 | 46.512 | 3,518,277 | 76,951 | 18.15 ± 1.55 | 26.70 ± 8.01 | 123.5 / 191.8 | 0 |
| 3 | 8 | 45.512 | 45.512 | 3,604,958 | 163,632 | 17.81 ± 1.25 | 26.17 ± 5.52 | 26.7 / 74.0 | 0 |
