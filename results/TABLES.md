# Manuscript tables

Transcribed from the final LaTeX tables at the reported precision. These are reference values for comparison with the analysis scripts. The ± symbol denotes one standard deviation. A dash marks an unavailable result.

## Table 1. Welfare loss and allocation structure

The first two loss columns average five instances per size. Structure columns use 100,000 bids. Ratios compare Model to Ignore. Starts count wins from naive/exclusion initializations across both sizes, with other runs in parentheses.

| κ | Loss %, 10k | Loss %, 100k | Overstatement % | Winners ratio | Nominal ratio | Bundle ratio | HHI | Unsold %, Ignore | Unsold %, Model | Starts |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.1 | 0.05 ± 0.03 | 0.10 ± 0.03 | 9.4 | 0.98 | 1.00 | 1.01 | 4.0 | 7.5 | 8.2 | 10/0 |
| 0.2 | 0.59 ± 0.12 | 0.64 ± 0.09 | 20.7 | 0.93 | 0.99 | 1.03 | 4.3 | 7.6 | 10.9 | 10/0 |
| 0.3 | 3.29 ± 0.25 | 3.21 ± 0.10 | 34.8 | 0.78 | 0.94 | 1.14 | 5.5 | 7.5 | 17.8 | 10/0 |
| 0.4 | 9.24 ± 0.27 | 8.79 ± 0.29 | 52.5 | 0.62 | 0.87 | 1.31 | 7.2 | 7.5 | 24.6 | 5/4 (1) |
| 0.5 | 17.85 ± 0.63 | 17.04 ± 0.27 | 75.3 | 0.52 | 0.81 | 1.47 | 8.8 | 7.6 | 29.2 | 3/5 (2) |
| 0.6 | 28.01 ± 0.60 | 27.31 ± 0.29 | 106.7 | 0.46 | 0.77 | 1.58 | 10.0 | 7.5 | 32.4 | 4/5 (1) |
| 0.8 | 52.19 ± 0.95 | 51.31 ± 0.49 | 221.3 | 0.41 | 0.71 | 1.68 | 11.5 | 7.4 | 36.7 | 3/7 |
| 1.0 | 77.96 ± 1.41 | 77.71 ± 0.28 | 618.9 | 0.38 | 0.67 | 1.73 | 12.3 | 7.5 | 39.6 | 0/10 |

## Table 2. Policy losses (%) at 100,000 bids

Columns give κ. Each entry averages five instances. The three matched instances used in the conclusion are in [paired.csv](../verification/paired.csv).

| Rule | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.8 | 1.0 |
|---|---|---|---|---|---|---|---|---|
| Ignore, Π | 0.10 | 0.64 | 3.21 | 8.79 | 17.04 | 27.31 | 51.31 | 77.71 |
| Exclude, Πₑₓ | 33.94 | 27.47 | 21.17 | 15.96 | 12.13 | 9.20 | 5.46 | 3.20 |
| Better of the two | 0.10 | 0.64 | 3.21 | 8.79 | 12.13 | 9.20 | 5.46 | 3.20 |

## Table 3. Turnover at 100,000 bids

The last three columns compare displaced and retained bids in that order. Five instances per row.

| κ | Displaced % | Run-to-run % | Unstable % | Bundle | Value/cell | Incident cost ratio |
|---|---|---|---|---|---|---|
| 0.1 | 28.5 ± 4.8 | 29.9 ± 4.1 | 0.4 | 4.70 / 4.55 | 73.3 / 78.1 | 4.65 / 2.03 |
| 0.2 | 38.6 ± 2.2 | 32.1 ± 2.0 | 1.7 | 4.60 / 4.61 | 71.4 / 80.1 | 5.33 / 1.94 |
| 0.3 | 66.2 ± 2.5 | 45.5 ± 3.8 | 5.4 | 4.59 / 4.62 | 72.9 / 84.2 | 3.33 / 1.84 |
| 0.5 | 88.3 ± 0.5 | 60.4 ± 2.0 | 39.9 | 4.63 / 4.35 | 75.2 / 88.6 | 2.94 / 1.76 |
| 0.8 | 93.7 ± 0.1 | — | 94.2 | 4.67 / 4.00 | 75.9 / 89.1 | 2.87 / 1.79 |
| 1.0 | 94.8 ± 0.2 | — | 99.0 | 4.65 / 3.96 | 76.2 / 88.4 | 3.32 / 1.81 |

## Table 4. Seller revenue and realized bidder surplus

I, E and M denote Ignore, Exclude and Model. Revenue and surplus use the nominal Ignore value as denominator, except the last two columns. Payments are exact up to 300 bids. Larger cases use local estimates with radius 3. The last row uses three instances, all others five.

| N | κ | Revenue I | Revenue E | Revenue M | Surplus I | Surplus E | Surplus M | Revenue M/I | Nominal M/I |
|---|---|---|---|---|---|---|---|---|---|
| 100 | 0.2 | 0.943 | 0.770 | 0.830 | -0.066 | 0.083 | 0.057 | 0.881 | 0.993 |
| 100 | 0.5 | 0.943 | 0.770 | 0.773 | -0.250 | 0.083 | 0.080 | 0.821 | 0.853 |
| 100 | 1.0 | 0.943 | 0.770 | 0.770 | -0.558 | 0.083 | 0.083 | 0.818 | 0.853 |
| 200 | 0.2 | 0.917 | 0.686 | 0.746 | -0.080 | 0.042 | 0.103 | 0.814 | 0.983 |
| 200 | 0.5 | 0.917 | 0.686 | 0.708 | -0.324 | 0.042 | 0.050 | 0.772 | 0.807 |
| 200 | 1.0 | 0.917 | 0.686 | 0.666 | -0.731 | 0.042 | 0.072 | 0.725 | 0.755 |
| 300 | 0.2 | 0.859 | 0.664 | 0.768 | -0.039 | 0.051 | 0.072 | 0.897 | 0.970 |
| 300 | 0.5 | 0.859 | 0.664 | 0.709 | -0.309 | 0.051 | 0.031 | 0.828 | 0.777 |
| 300 | 1.0 | 0.859 | 0.664 | 0.662 | -0.760 | 0.051 | 0.061 | 0.771 | 0.738 |
| 10000 | 0.2 | 0.667 | 0.444 | 0.652 | 0.161 | 0.170 | 0.181 | 0.978 | 0.988 |
| 10000 | 0.5 | 0.664 | 0.444 | 0.589 | -0.095 | 0.170 | 0.103 | 0.888 | 0.809 |
| 10000 | 1.0 | 0.665 | 0.444 | 0.516 | -0.526 | 0.170 | 0.118 | 0.776 | 0.681 |
| 100000 | 0.5 | 0.666 | 0.429 | 0.589 | -0.096 | 0.176 | 0.099 | 0.884 | 0.813 |

## Table 5. Welfare loss (%) under misspecified interference

Column headings give the ratio of assumed to true interference strength. Three instances per row. A ratio of 0 denotes Ignore.

| True κ | 0 | 0.5 | 0.75 | 1 | 1.25 | 1.5 |
|---|---|---|---|---|---|---|
| 0.3 | 3.25 ± 0.11 | 2.30 ± 0.05 | 1.06 ± 0.10 | 0.07 ± 0.07 | 0.69 ± 0.08 | 2.35 ± 0.05 |
| 0.5 | 17.15 ± 0.24 | 9.66 ± 0.30 | 1.70 ± 0.05 | 0.13 ± 0.11 | 1.03 ± 0.02 | 2.38 ± 0.19 |
| 0.8 | 51.44 ± 0.36 | 11.44 ± 0.62 | 1.49 ± 0.30 | 0.13 ± 0.03 | 0.81 ± 0.05 | 1.83 ± 0.16 |

## Table 6. Gaps (%) to optima or upper bounds

Each start receives 60 s. For uncertified problems the gap uses the tightest Gurobi upper bound. † The certified case had a 1.05% gap for the better start. For the other two cases the best known value averaged 4.4% below the bound.

| N | κ | Certified | Time (s) | Naive start | Exclusion start | Better | Best known | Naive |
|---|---|---|---|---|---|---|---|---|
| 100 | 0.2 | 5/5 | 0 | 0.00 | 0.01 | 0.00 | 0.00 | 1.12 |
| 100 | 0.5 | 5/5 | 0 | 0.00 | 0.00 | 0.00 | 0.00 | 19.69 |
| 100 | 1.0 | 5/5 | 0 | 0.00 | 0.00 | 0.00 | 0.00 | 57.37 |
| 200 | 0.2 | 5/5 | 1 | 0.00 | 1.58 | 0.00 | 0.00 | 1.36 |
| 200 | 0.5 | 5/5 | 3 | 0.10 | 0.10 | 0.10 | 0.00 | 21.74 |
| 200 | 1.0 | 5/5 | 2 | 0.12 | 0.00 | 0.00 | 0.00 | 74.68 |
| 300 | 0.2 | 5/5 | 54 | 0.67 | 0.61 | 0.38 | 0.00 | 2.42 |
| 300 | 0.5 | 5/5 | 17 | 0.00 | 0.00 | 0.00 | 0.00 | 25.66 |
| 300 | 1.0 | 5/5 | 26 | 0.08 | 0.00 | 0.00 | 0.00 | 86.29 |
| 500 | 0.2 | 3/3 | 164 | 0.16 | 0.98 | 0.16 | 0.00 | 1.07 |
| 500 | 0.5 | 1/3^† | 298 | 3.41 | 3.41 | 3.41 | 2.96 | 21.85 |
| 500 | 1.0 | 3/3 | 720 | 0.00 | 0.00 | 0.00 | 0.00 | 80.57 |
| 1000 | 0.2 | 0/3 | — | 6.96 | 7.13 | 6.96 | 6.46 | 8.20 |
| 1000 | 0.5 | 0/3 | — | 17.17 | 17.11 | 17.11 | 17.11 | 34.66 |
| 1000 | 1.0 | 0/3 | — | 20.40 | 20.40 | 20.40 | 20.40 | 82.35 |
| 2000 | 0.2 | 0/3 | — | 9.44 | 9.86 | 9.41 | 9.24 | 10.00 |
| 2000 | 0.5 | 0/3 | — | 21.52 | 21.33 | 21.17 | 21.17 | 36.30 |
| 2000 | 1.0 | 0/3 | — | 27.53 | 27.26 | 27.11 | 27.11 | 84.06 |

## Table 7. Local search gaps (%) by start and RLS

Columns are grouped by κ. Each start and RLS receive 60 s through 10,000 bids and 300 s thereafter. The reference excludes RLS. The 500,000-bid row uses one instance.

| N | Single 0.2 | Both 0.2 | RLS 0.2 | Single 0.5 | Both 0.5 | RLS 0.5 | Single 1 | Both 1 | RLS 1 |
|---|---|---|---|---|---|---|---|---|---|
| 100 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 200 | 0.00 | 0.00 | 0.00 | 0.10 | 0.10 | 0.00 | 0.12 | 0.00 | 0.00 |
| 300 | 0.67 | 0.38 | 0.00 | 0.00 | 0.00 | 0.00 | 0.08 | 0.00 | 0.00 |
| 500 | 0.16 | 0.16 | 0.00 | 0.45 | 0.45 | 0.00 | 0.00 | 0.00 | 0.00 |
| 1000 | 0.53 | 0.53 | 1.26 | 0.08 | 0.00 | 0.32 | 0.00 | 0.00 | -0.58 |
| 2000 | 0.22 | 0.19 | 2.82 | 0.44 | 0.00 | 2.67 | 0.58 | 0.00 | 1.29 |
| 10000 | 0.06 | 0.06 | 5.98 | 0.19 | 0.03 | 5.81 | 0.49 | 0.00 | 5.44 |
| 100000 | 0.01 | 0.01 | 8.20 | 0.11 | 0.06 | 7.05 | 0.24 | 0.00 | 7.61 |
| 500000 | 0.00 | — | 10.38 | 0.21 | — | 8.54 | — | — | — |

## Table 8. Search budget sensitivity at 100,000 bids

Ignore and the two-phase method each run separately at every budget. Gap uses a common reference for each instance and strength. Entries are mean percentages across three instances. [Run-level calculations](../verification/table8.csv).

| κ | Price 75 s | Price 150 s | Price 300 s | Price 1200 s | Gap 75 s | Gap 150 s | Gap 300 s | Gap 1200 s |
|---|---|---|---|---|---|---|---|---|
| 0.3 | 2.88 | 3.17 | 3.19 | 3.23 | 0.40 | 0.09 | 0.07 | 0.04 |
| 0.5 | 16.80 | 16.95 | 17.04 | 17.14 | 0.47 | 0.29 | 0.13 | 0.06 |
| 1.0 | 77.50 | 77.50 | 77.64 | 77.84 | 0.82 | 0.61 | 0.25 | 0.28 |

## Table 9. Perturbation performance relative to best run (%)

Three seeds per strength, 100,000 bids and 300 s per run.

| Perturbation | κ = 0.5 | κ = 0.8 | Mean |
|---|---|---|---|
| Random insertion, 1 bid | 99.90 ± 0.08 | 99.94 ± 0.05 | 99.92 |
| Local insertion, 3 bids | 98.80 ± 0.04 | 98.59 ± 0.06 | 98.70 |
| Local destruction, 3 bids | 99.00 ± 0.11 | 98.62 ± 0.18 | 98.81 |
| Local destruction, 6 bids | 99.12 ± 0.17 | 98.55 ± 0.02 | 98.84 |
| Mixed insertion/destruction, 3 bids | 99.22 ± 0.12 | 99.04 ± 0.09 | 99.13 |

## Table 10. Solver gaps (%) and GPU run times (s)

One instance per size. Stochastic results average three seeds. Parentheses give time for the best GPU configuration. The 300 s budget includes that configuration and local search. The other seven configurations are outside the budget. Gurobi and CP-SAT were scheduled for positive interference only up to 100,000 bids. CPU heuristics and polished GPU runs use 300 s, Gurobi 1800 s and CP-SAT 600 s.

| N | κ | dSB | SA | CP-SAT | Gurobi | dSB + ILS | SA + ILS | Ignore | Two-phase |
|---|---|---|---|---|---|---|---|---|---|
| 10000 | 0 | 18.4 (1.5) | 16.2 (1.8) | 2.85 | **0.00** | 1.62 | 2.20 | 0.08 | 0.07 |
| 10000 | 0.2 | 16.3 (2.0) | 14.1 (2.3) | 14.37 | 5.54 | 0.72 | 1.13 | 0.68 | **0.29** |
| 10000 | 0.5 | 22.1 (1.8) | 18.1 (2.3) | 10.80 | 29.97 | 0.55 | **0.23** | 17.36 | 0.43 |
| 100000 | 0 | 20.3 (3.8) | 17.7 (3.5) | 4.17 | 1.01 | 2.08 | 2.08 | **0.06** | 0.10 |
| 100000 | 0.2 | 18.2 (8.9) | 15.3 (8.6) | 27.93 | 27.26 | 0.64 | 0.74 | 0.65 | **0.04** |
| 100000 | 0.5 | 23.5 (9.0) | 19.0 (8.6) | 14.14 | 29.47 | 0.25 | 0.21 | 17.35 | **0.14** |
| 500000 | 0 | 20.7 (39) | 18.2 (38) | 12.82 | 6.63 | 2.47 | 2.36 | 0.20 | **0.04** |
| 500000 | 0.2 | 18.5 (70) | 15.8 (69) | — | — | 1.43 | 1.42 | 0.52 | **0.19** |
| 500000 | 0.5 | 23.0 (70) | 18.8 (69) | — | — | **0.14** | 0.19 | 16.27 | 0.22 |
