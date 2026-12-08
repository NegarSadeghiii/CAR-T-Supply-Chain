# Equal-cost solutions: concrete examples

Base case C3 (4, 4, 10), 1,000 per year, 90-day arrivals, ND 52, 30% urgent, replication 1 (260 patients, seed 901001); holding cost 177.22 USD per waiting day in the cost; HiGHS, all solves optimal (`solves.csv`). Costs are recomputed from the chosen plans (manufacturing CVM, transport TT × U on both legs, holding HC × waiting days).

## Example 1: Baseline, plan A (min E_D) vs plan B (max E_D), cost ≤ C*(1 + 1e-6)

C* = 3,634,643.84 USD.

|  | plan A | plan B | B − A |
|---|---|---|---|
| manufacturing | 2,730,000.00 | 2,730,000.00 | 0.0000 |
| transport | 696,942.00 | 696,942.00 | 0.0000 |
| holding | 207,701.84 | 207,701.84 | -0.0000 |
| total cost | 3,634,643.84 | 3,634,643.84 | 0.0000 |
| E_D | 43.8286 | 48.4337 | 4.6051 |
| total waiting days | 1,172.00 | 1,172.00 | 0.0000 |

193 of 260 patients have a different plan in A and B (full table: CSV). Of these, 32 change facility, 4 change a transport mode, and the rest change only the start day.

Pairs that simply swap start days (same facility and modes; 17 such pairs in all, the 3 with the largest change in r^D shown). Arrival days are unchanged, so the pair's total waiting days, and with it the pair's cost, are the same before and after; r^D changes because the delivery days move between an urgent and a regular patient or between patients with different collection days.

| patient 1 | class 1 | patient 2 | class 2 | facility | start days (A) | start days (B) | waiting days (A) | waiting days (B) | pair cost (A) (USD) | pair cost (B) (USD) | pair r^D (A) | pair r^D (B) | pair cost difference (USD) | pair r^D difference |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| p237 | U | p245 | R | Philadelphia | 89, 117 | 117, 89 | 3, 29 | 31, 1 | 28,751.04 | 28,751.04 | 0.5662 | 0.6949 | 0.0000 | 0.1288 |
| p249 | U | p250 | R | Houston | 90, 106 | 106, 90 | 0, 16 | 16, 0 | 25,915.52 | 25,915.52 | 0.4472 | 0.5557 | 0.0000 | 0.1085 |
| p106 | R | p107 | U | Philadelphia | 47, 42 | 42, 47 | 6, 1 | 1, 6 | 24,320.54 | 24,320.54 | 0.4051 | 0.4458 | 0.0000 | 0.0407 |

## Example 2: PatientAware k = 3, plan C (min E_D) vs plan D (max E_D), cost ≤ C_ε(1 + 1e-6), E_D ≤ ε

ε = E_D(B) − 3 = 45.4337; C_ε = 3,634,643.84 USD.

|  | plan C | plan D | D − C |
|---|---|---|---|
| manufacturing | 2,730,000.00 | 2,730,000.00 | 0.0000 |
| transport | 696,942.00 | 696,942.00 | 0.0000 |
| holding | 207,701.84 | 207,701.84 | -0.0000 |
| total cost | 3,634,643.84 | 3,634,643.84 | 0.0000 |
| E_D | 43.8286 | 45.4337 | 1.6051 |
| total waiting days | 1,172.00 | 1,172.00 | 0.0000 |

165 of 260 patients have a different plan in C and D (full table: CSV). Of these, 26 change facility, 0 change a transport mode, and the rest change only the start day.

Pairs that simply swap start days (same facility and modes; 12 such pairs in all, the 3 with the largest change in r^D shown). Arrival days are unchanged, so the pair's total waiting days, and with it the pair's cost, are the same before and after; r^D changes because the delivery days move between an urgent and a regular patient or between patients with different collection days.

| patient 1 | class 1 | patient 2 | class 2 | facility | start days (C) | start days (D) | waiting days (C) | waiting days (D) | pair cost (C) (USD) | pair cost (D) (USD) | pair r^D (C) | pair r^D (D) | pair cost difference (USD) | pair r^D difference |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| p180 | U | p181 | R | Los Angeles | 67, 69 | 69, 67 | 0, 2 | 2, 0 | 24,266.44 | 24,266.44 | 0.3699 | 0.3879 | 0.0000 | 0.0180 |
| p246 | U | p247 | R | Los Angeles | 88, 89 | 89, 88 | 0, 1 | 1, 0 | 24,089.22 | 24,089.22 | 0.3648 | 0.3740 | 0.0000 | 0.0092 |
| p88 | R | p93 | U | Los Angeles | 37, 36 | 36, 37 | 1, 0 | 0, 1 | 26,793.22 | 26,793.22 | 0.3750 | 0.3841 | 0.0000 | 0.0090 |

Files: `totals.csv`, `solves.csv`, `example1_baseline_diff.csv`, `example2_patientaware_diff.csv`, `example1_swaps.csv`, `example2_swaps.csv`.
