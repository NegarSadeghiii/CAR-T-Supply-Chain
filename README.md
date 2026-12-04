# CAR-T scheduling — ε-constraint study

Every model minimises total cost. Expected ineligible patients (E_D) is limited from above (E_D ≤ ε), and the model is
solved repeatedly from the cheapest solution to the safest one. E_U is reported for every solution, never optimised.

## Models per instance

| Model | What it solves |
|---|---|
| `Baseline-MinRisk` | (a) min cost → C\*; (b) min E_D s.t. cost ≤ C\*(1 + 1e-6). Its E_D is `ED_minrisk` |
| `ED_cap (diagnostic)` | min E_D subject to capacity only (no cost term) |
| `PatientAware (eps=…)` | min cost s.t. E_D ≤ ε, for 5 values of ε evenly spaced from `ED_minrisk` down to `ED_cap` |

Rows are labelled by the numeric ε (3 decimals). `eps_step` (1 = `ED_minrisk` … 5 = `ED_cap`) records the position of
a level, so that levels can be averaged across instances; in the figures the steps are shown as 0, 25, 50, 75 and
100% of the possible reduction. Baseline-MinRisk is the only baseline.

## Files

| File | Content |
|---|---|
| `model.py` | Compact model (plan variable X[p,k]), cost cap, E_D ≤ ε; HiGHS / Gurobi wrapper; plan checks; `solve_models` (Parts 2 and 3, scan) |
| `instances.py` | Network data (read from `CART_instance_30patients_cap4.xlsx`); Part 1 instances; Poisson arrivals with a day-by-day rate vector (Parts 2 and 3) |
| `run_doe.py` | Part 1: full factorial (ND × demand × layout × urgent share, 10 replications) |
| `run_part2.py` | Part 2: Latin hypercube sample over published ranges |
| `run_part3.py` | Part 3: scenarios around the base case |
| `run_scan.py` | Exploration scan: gap between `ED_minrisk` and `ED_cap` over demand × ND (C2, C3) |
| `figures.py` | All figures (PNG 300 dpi and PDF, in `figures/`) |
| `results_doe/` | Part 1 outputs (the 20 patient lists are in `results_doe/instances/`) |
| `results_part2_pilot/` | Part 2 pilot (`run_part2.py --pilot 20`) |
| `results_scan/` | Exploration scan (`scan.csv`, `summary.csv`, `checks.csv`, patient lists) |

## Setup

```bash
conda create -n cart-doe -c conda-forge python=3.11 pyomo pandas numpy scipy openpyxl matplotlib -y
```

```bash
conda activate cart-doe
```

```bash
pip install highspy gurobipy
```

The default solver is HiGHS; add `--solver gurobi` to use Gurobi (it needs your full license: the pip license is
limited to 2,000 variables). Every script caches each finished instance in `<results folder>/_cache/`. Running the
same command again resumes where it stopped.

## Part 1 (full factorial)

```bash
python run_doe.py --workers 4 --solver gurobi
```

Eight solves per instance: Baseline-MinRisk (2), `ED_cap` (1) and the 5 ε levels. Results made with an older
version that still had Baseline-FIFO keep working: `--tables-only` rebuilds the outputs from the cache and drops those
rows and checks.

Other options: `--smoke` (2 instances), `--tables-only` (rebuild outputs from the cache), `--time-limit`, `--threads`.

## Part 2 (Latin hypercube sample)

Seven LHS dimensions (fixed seed): ND 36–63, urgent share 0.10–0.30, demand 1,000–3,000 per year, arrival period
10–90 days, and the lines of each facility (one of 4, 10, 31; three equal bins per dimension). The design always has
500 points; `--n K` runs the first K.

Sizes only, no solving:

```bash
python run_part2.py --count-only --n 500
```

Pilot (first 20 instances; stops when one instance runs longer than 10 minutes):

```bash
python run_part2.py --pilot 20 --solver gurobi
```

Full run:

```bash
python run_part2.py --n 500 --workers 4 --solver gurobi
```

Per instance: `ED_cap` first (set aside if infeasible), then Baseline-MinRisk and the 5 ε levels.

Other options: `--time-limit` (default 3600 s), `--stop-after-min`, `--max-mem-gb` (Linux),
`--tables-only`.

Outputs:
- `all_runs.csv`: one row per instance × model.
- `instances.csv`: inputs, number of patients, loads, set aside, run time, peak memory, main outputs.
- `run_time_per_model.csv`, `design.csv`, `checks.csv`, `all_plans.csv.gz`.

**Instance size:** the number of patients is demand / 365 × arrival period, from about 30 to about 720 (median
about 250; `results_part2_pilot/sizes.csv` lists the first 20 design points.

**Pilot** (`run_part2.py --pilot 20`, HiGHS, cloud machine, 10-minute rule; results in
`results_part2_pilot/`):

| Instance | Patients | Time | Peak memory |
|---|---|---|---|
| LHS001 | 294 | 89 s | 0.78 GB |
| LHS002 | 492 | 259 s | 1.56 GB |
| LHS003 | 252 | 91 s | 0.65 GB |
| LHS004 | 287 | 107 s | 0.99 GB |
| LHS005 | 215 | stopped at 10 minutes | 1.13 GB so far |

- **LHS005** (lines 10, 10, 4; busiest-facility load 4.4): its fourth ε level was still solving at 10 minutes, after
  the first three took 6–81 s. Instances 6–20 were not run.
- **Run time per model:**
  - `ED_cap`: 4–14 s;
  - Baseline-MinRisk (both solves): 19–82 s;
  - each ε level: 5–58 s on the finished instances.
- **Largest finished instance:** LHS002, 492 patients, 211,772 plans.
- **Set aside:** 0 of 4.
- **Checks:** all 200 PASS.

`pilot_log.txt` is this run's log.

## Part 3 (scenarios)

Base case: ND 41, layout C3 (4, 4, 10), 30% urgent, 1,000 patients per year, Poisson arrivals on days 1–10;
10 replications, with the same patient seed for every scenario.

| Scenario | Change |
|---|---|
| Steady arrivals | the same yearly demand over 90 days instead of 10 |
| Transport delay | every directed route +0, +1 or +2 days, drawn per replication (time only, not price) |
| Line outage | Philadelphia has 2 of its 4 lines on days 11–20 |
| 30-day arrivals, no surge | reference for the surge: arrival period 30 days at the base rate every day |
| Demand surge | the same 30-day arrival period, with the rate ×2.5 on days 11–20 |

Each scenario is reported against its reference, so that only one thing changes. The demand surge is compared with
"30-day arrivals, no surge"; every other scenario is compared with the base case.

```bash
python run_part3.py --count-only
```

```bash
python run_part3.py --workers 4 --solver gurobi
```

Outputs in `results_part3/`:
- `all_runs.csv`, `instances.csv` and `checks.csv`.
- `scenario_replications.csv`: per scenario and replication.
- `scenario_summary.csv`: mean and SE per scenario.
- `scenario_effects.csv`: each scenario minus its reference.

Steady arrivals (about 220–260 patients) and the surge pair (about 80–145 patients) are the largest instances. A
surge replication whose `ED_cap` is infeasible (no schedule meets ND = 41) is set aside and left out of the means and
of Figure 6; `instances.csv` lists the set-aside replications.

## Exploration scan

Where is the gap between the two ends of the ε range, `ED_minrisk − ED_cap`, large? No ε levels are solved.

- **Fixed:** layouts C2 (4, 10, 10) and C3 (4, 4, 10); 30% urgent; collection days 1–10 (as in Part 1).
- **Demand:** 1,000, 1,500, 2,000, 2,500 and 3,000 per year, so 27, 41, 55, 68 and 82 patients (demand / 365 × 10,
  rounded).
- **ND:** 36, 41, 46, 52, 57 and 63 days.
- **Replications:** 3 per combination, generated as in Part 1 (seed 1000 · N + r). 180 instances in total.
- **Per instance:** `ED_cap` first (3,600 s limit). If it is infeasible, the instance is recorded as infeasible and
  the rest is skipped; otherwise Baseline-MinRisk (two solves).

```bash
python run_scan.py --workers 4
```

```bash
python figures.py --only S
```

Outputs in `results_scan/`:
- `scan.csv`: one row per instance — layout, demand, ND, replication, patients, status, `ED_minrisk`, `ED_cap`,
  gap (patients and % of `ED_minrisk`), `ED_cap` and `ED_minrisk` as % of patients, facility loads, solve times.
- `summary.csv`: mean gap per layout × demand × ND, and the number of infeasible replications.
- `checks.csv`.

**Results** (HiGHS, 4 workers, cloud machine): 4 min 5 s wall time (602 s of instance time). 177 of 180 instances
solved to optimality; 3 infeasible. All 2,124 checks PASS; the 3 LOGGED are the infeasible `ED_cap` solves.
Figure: `figures/figS_scan_gap_heatmap.png`.

Mean gap `ED_minrisk − ED_cap` (patients; × = all 3 replications infeasible):

| ND | C2 1,000 | 1,500 | 2,000 | 2,500 | 3,000 | C3 1,000 | 1,500 | 2,000 | 2,500 | 3,000 |
|---|---|---|---|---|---|---|---|---|---|---|
| 63 | 0.28 | 0.59 | 0.50 | 0.62 | 0.86 | 0.28 | 0.58 | 0.83 | 1.22 | 1.38 |
| 57 | 0.28 | 0.59 | 0.50 | 0.62 | 0.86 | 0.28 | 0.58 | 0.83 | 1.22 | 1.42 |
| 52 | 0.28 | 0.59 | 0.50 | 0.62 | 0.86 | 0.28 | 0.58 | 0.83 | 1.22 | 1.13 |
| 46 | 0.28 | 0.59 | 0.50 | 0.62 | 0.83 | 0.28 | 0.58 | 0.83 | 0.82 | 0.95 |
| 41 | 0.28 | 0.59 | 0.50 | 0.61 | 0.56 | 0.28 | 0.58 | 0.63 | 0.58 | 0.51 |
| 36 | 0.28 | 0.57 | 0.44 | 0.49 | 0.60 | 0.28 | 0.52 | 0.56 | 0.46 | × |

- **Feasibility:** every demand level is feasible for every ND in C2. In C3, 3,000 per year is infeasible at ND 36
  (all 3 replications); the largest feasible demand at ND 36 is 2,500.
- **Largest gap:** C3, 3,000 per year, ND 57 (mean 1.42 patients, 8.3% of `ED_minrisk`). The largest single
  instance is C3, 3,000 per year, ND 57, replication 1 (1.63 patients).
- **Gap as % of `ED_minrisk`:** 2.6–11.2% (median 7.1%).
- **Load of the busiest facility:** 2.8 (1,000 per year) to 8.6 (3,000 per year), the same in C2 and C3. By distance,
  Philadelphia, which has 4 lines in both layouts, is the nearest facility for every East patient.

### Capacity step

The same patients (30% urgent, 10-day arrivals), with ND 52 and 57, demand 2,000, 2,500 and 3,000 per year and
3 replications. Six layouts (lines at Philadelphia, Houston, Los Angeles): C3 (4, 4, 10), (4, 2, 10), (4, 4, 6),
(4, 2, 6), (3, 4, 10) and (3, 2, 10). 108 instances; again only `ED_cap` and Baseline-MinRisk.

```bash
python run_scan.py --step capacity --workers 4
```

Outputs in `results_scan/capacity/`: `scan.csv`, `summary.csv`, `checks.csv`. The patient lists are shared with the
first scan (`results_scan/instances/`), and C3 reproduces the first scan's values exactly.

**Results** (HiGHS, 4 workers): 3 min 14 s wall time (536 s of instance time). All 108 instances solved to
optimality, none infeasible; all 1,296 checks PASS.

Mean gap `ED_minrisk − ED_cap`, patients (% of `ED_minrisk`):

| Layout | ND | 2,000 | 2,500 | 3,000 |
|---|---|---|---|---|
| C3 (4, 4, 10) | 52 | 0.83 (8.5%) | 1.22 (9.3%) | 1.13 (6.8%) |
| | 57 | 0.83 (8.5%) | 1.22 (9.3%) | 1.42 (8.3%) |
| (4, 2, 10) | 52 | 0.94 (9.1%) | 1.22 (8.9%) | 1.15 (6.5%) |
| | 57 | 0.94 (9.1%) | 1.54 (10.9%) | 1.91 (10.3%) |
| (4, 4, 6) | 52 | 0.45 (4.4%) | 0.69 (5.0%) | 0.47 (2.6%) |
| | 57 | 0.45 (4.4%) | 0.69 (5.0%) | 0.98 (5.2%) |
| (4, 2, 6) | 52 | 0.61 (5.5%) | 0.53 (3.6%) | 0.38 (1.9%) |
| | 57 | 0.61 (5.5%) | 0.80 (5.3%) | 0.71 (3.5%) |
| (3, 4, 10) | 52 | 0.89 (8.8%) | 1.14 (8.6%) | 1.09 (6.4%) |
| | 57 | 0.89 (8.8%) | 1.26 (9.3%) | 1.63 (9.2%) |
| (3, 2, 10) | 52 | 1.18 (11.0%) | 1.10 (7.8%) | 0.98 (5.4%) |
| | 57 | 1.21 (11.1%) | 1.47 (10.3%) | 1.43 (7.7%) |

- **Feasibility:** every layout is feasible up to 3,000 per year at both ND values.
- **Largest mean gap:** (4, 2, 10), 3,000 per year, ND 57: 1.91 patients (10.3%).
- **Largest single instance:** (4, 2, 10), 2,500 per year, ND 57, replication 1: 2.11 patients (14.7%).
- **Largest mean gap as a %:** (3, 2, 10), 2,000 per year, ND 57: 11.1%.

## Gap test (transition probabilities)

What happens to the gap `ED_minrisk − ED_cap` when the risk difference between urgent and regular patients is
widened? Only the daily transition probabilities change.

- **Fixed:** layout (4, 2, 10), 3,000 per year (82 patients over 10 days), ND 57, 30% urgent, the scan's patients
  (3 replications), regular → urgent 1% per day.
- **Grid:** regular → ineligible 0.3% (current), 0.2%, 0.1% per day × urgent → ineligible 2% (current), 3%, 4%, 5% per
  day. 12 combinations × 3 replications = 36 instances.
- **Per instance:** `ED_cap` and Baseline-MinRisk only.

```bash
python run_gap_test.py --workers 4
```

Outputs in `results_gap_test/`:
- `gap_test.csv`: per instance.
- `summary.csv`: per combination — mean gap in patients and %, `ED_minrisk` and `ED_cap` as % of patients, and the
  probability that a regular or an urgent patient is ineligible after 41 days, straight from the Markov chain.
- `checks.csv` and `reference_check.csv`.
- `gap_test_heatmap_patients.png` and `gap_test_heatmap_percent.png` (and `.pdf`).

**Results** (HiGHS, 4 workers): 1 min 25 s wall time. All 36 instances solved to optimality; 432 checks PASS. The
current probabilities (0.3%, 2%) reproduce the capacity scan exactly: 1.907729 patients in both.

| Regular → ineligible | Urgent → ineligible | Mean gap (patients) | Gap (% of `ED_minrisk`) | `ED_minrisk` (% of patients) | `ED_cap` (% of patients) | P(ineligible after 41 days), regular | urgent |
|---|---|---|---|---|---|---|---|
| 0.3% | 2% | 1.91 | 10.3% | 22.5% | 20.2% | 0.204 | 0.563 |
| 0.3% | 3% | 2.17 | 9.3% | 28.3% | 25.6% | 0.240 | 0.713 |
| 0.3% | 4% | 2.21 | 8.2% | 32.8% | 30.1% | 0.268 | 0.812 |
| 0.3% | 5% | 2.04 | 6.8% | 36.3% | 33.8% | 0.290 | 0.878 |
| 0.2% | 2% | 1.89 | 11.1% | 20.7% | 18.4% | 0.174 | 0.563 |
| 0.2% | 3% | 2.15 | 9.9% | 26.5% | 23.9% | 0.211 | 0.713 |
| 0.2% | 4% | 2.20 | 8.6% | 31.1% | 28.5% | 0.240 | 0.812 |
| 0.2% | 5% | 2.06 | 7.2% | 34.7% | 32.2% | 0.262 | 0.878 |
| 0.1% | 2% | 1.86 | 12.0% | 18.9% | 16.6% | 0.144 | 0.563 |
| 0.1% | 3% | 2.13 | 10.5% | 24.8% | 22.2% | 0.181 | 0.713 |
| 0.1% | 4% | 2.19 | 9.1% | 29.4% | 26.7% | 0.210 | 0.812 |
| 0.1% | 5% | 2.07 | 7.7% | 33.0% | 30.5% | 0.233 | 0.878 |

The regular patient's probability depends on both rates, because a regular patient can first become urgent (1% per
day).

## Figures

After the runs:

```bash
python figures.py
```

| Figure | Data |
|---|---|
| 1 Trade-off curve, base case | Part 1 |
| 2 Extra cost by capacity layout | Part 1 |
| 3 E_D components by layout (ND 41, 30 patients) | Part 1 |
| 4 Mean wait by patient class, base case | Part 1 |
| 5 Benefit map | Part 2 |
| 6 Scenarios: reduction in E_D vs Baseline-MinRisk, PatientAware at the 50% level and at the strictest ε | Part 3 |
| A1 Main result vs number of instances | Part 2 |
| A2 Solve time vs number of patients | Part 2 |
| S Gap between the ends of the ε range (heatmap per layout) | Scan |

A figure whose results do not exist yet is skipped. `--only 1 2` makes some figures only; `--part1`, `--part2`,
`--part3`, `--scan` and `--out` choose the folders.
