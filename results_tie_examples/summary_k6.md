# Equal-cost solutions: concrete examples

Base case C3 (4, 4, 10), 1,000 per year, 90-day arrivals, ND 52, 30% urgent, replication 1 (260 patients, seed 901001); holding cost 177.22 USD per waiting day in the cost; HiGHS, all solves optimal (`solves.csv`). Costs are recomputed from the chosen plans (manufacturing CVM, transport TT × U on both legs, holding HC × waiting days).

Example 1 (Baseline, see `summary.md`) is re-solved only for its reference values: C* = 3,634,643.84 USD, E_D of plan A (min E_D) = 43.8286, E_D of plan B (max E_D) = 48.4337.

## Example 2: PatientAware k = 6, plan C (min E_D) vs plan D (max E_D), cost ≤ C_ε(1 + 1e-6), E_D ≤ ε

ε = E_D(B) − 6 = 42.4337; C_ε = 3,689,821.42 USD; C_ε − C* = 55,177.58 USD (1.518% of C*).

|  | plan C | plan D | D − C |
|---|---|---|---|
| manufacturing | 2,730,000.00 | 2,730,000.00 | 0.0000 |
| transport | 789,513.00 | 789,513.00 | 0.0000 |
| holding | 170,308.42 | 170,308.42 | 0.0000 |
| total cost | 3,689,821.42 | 3,689,821.42 | 0.0000 |
| E_D | 42.4318 | 42.4337 | 0.0019 |
| total waiting days | 961.00 | 961.00 | 0.0000 |

63 of 260 patients have a different plan in C and D (full table: CSV). Of these, 10 change facility, 2 change a transport mode, and the rest change only the start day.

Pairs that simply swap start days (same facility and modes; 16 such pairs in all, the 3 with the largest change in r^D shown). Arrival days are unchanged, so the pair's total waiting days, and with it the pair's cost, are the same before and after; r^D changes because the delivery days move between an urgent and a regular patient or between patients with different collection days.

| patient 1 | class 1 | patient 2 | class 2 | facility | start days (C) | start days (D) | waiting days (C) | waiting days (D) | pair cost (C) (USD) | pair cost (D) (USD) | pair r^D (C) | pair r^D (D) | pair cost difference (USD) | pair r^D difference |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| p233 | R | p256 | R | Los Angeles | 95, 97 | 97, 95 | 9, 4 | 11, 2 | 34,093.86 | 34,093.86 | 0.2333 | 0.2337 | 0.0000 | 0.0004 |
| p233 | R | p244 | R | Los Angeles | 95, 97 | 97, 95 | 9, 9 | 11, 7 | 29,701.96 | 29,701.96 | 0.2388 | 0.2391 | 0.0000 | 0.0003 |
| p171 | R | p175 | R | Los Angeles | 70, 69 | 69, 70 | 6, 1 | 5, 2 | 31,704.54 | 31,704.54 | 0.2059 | 0.2060 | 0.0000 | 0.0001 |

Files: `totals_k6.csv`, `solves_k6.csv`, `example2_patientaware_k6_diff.csv`, `example2_k6_swaps.csv`.
