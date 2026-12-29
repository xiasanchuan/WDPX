# The Price of Ignoring Interference Externalities in Spatial Combinatorial Auctions

Yanan Wang, Sanchuan Xia, Yaocheng Chen, and Jiapei Zhuang

This repository contains the WDP-X implementation and the archived experiments. In a spatial package auction, two winning bids cannot overlap. If their territories share a border, the auctioneer can allow both bids to win and account for the resulting interference cost.

[All ten manuscript tables](results/TABLES.md) · [Seven original figures](results/figures/) · [Numerical checks](verification/README.md) · [Experiment instructions](EXPERIMENTS.md)

![Welfare under the three allocation rules](results/figures/fig1_price_v2.png)

## Check the reported numbers

From the repository root, run the following command with Python 3.11 or later. It uses the standard library, takes the inputs from `verification/`, and updates the derived CSVs there. No solver or GPU is required.

```sh
python verification/reproduce.py
```

Compare the output with [summary.txt](verification/summary.txt). The [crossover data](verification/crossings.csv) give a mean loss of 13.34% across five 100,000-bid markets. The [paired comparisons](verification/paired.csv) use three of those markets at κ = 0.5. Average losses are 12.17% for the better simple rule, 1.70% with costs set 25% too low, and 1.03% with costs set 25% too high.

Run `python verification/audit.py` to reproduce the [51 Proposition 4 checks](verification/prop4.csv), [nine separate search-error controls](verification/phi1_controls.csv), [36 budget comparisons](verification/table8.csv) and [Table 8 means](verification/table8_means.csv). See [definitions and data provenance](verification/README.md#proposition-4-and-table-8).

## Restore the experiment files and redraw the figures

Run these commands once in a fresh checkout. Allow about 2 GB of free space for extraction, in addition to the checkout and the Python environment. The input files are split into numbered parts. Keep all parts together in `data/`. The first command verifies the checksums and reconstructs the files in `code/wdpx/paper_out/`. It stops if that directory already exists.

```sh
python prepare.py
python -m pip install -r requirements-analysis.txt
python verification/check_results.py
python plot_paper.py
```

The new plots go to `recreated/figures/`. Original figures and tables stay in `results/`. The exact appearance of plots can vary with fonts and Matplotlib versions. Figure 4 uses archived run-to-run means and standard deviations. Figure 6 uses rounded means from the archived table.

## Where to find each result

| Manuscript | Evidence | Main scripts |
|---|---|---|
| Tables 1–2 and Figure 1 | [Welfare and allocation data](results/analysis_v2/econ_v2.csv), [losses by instance](verification/policies.csv) | run_paper.py, run_v2.py, analyze_v2.py |
| Figures 2–4 and Table 3 | [Allocation statistics](results/analysis_v2/tables_v2.md), [bid and bidder turnover](verification/xor_counts.csv) | analyze_v2.py, make_figs_v3.py, verification/reproduce.py |
| Table 4 | [Payments](verification/payments.csv), [window diagnostics](verification/windows.csv) | vcg.py, analyze_v2.py |
| Table 5 and Figure 5 | [Misspecification results](results/analysis/paper_tables.md), [matching instances](verification/paired.csv) | analyze_paper.py, verification/reproduce.py |
| Figure 6 | [Market structure means, section 6](results/analysis_v2/tables_v2.md) | run_v2.py, analyze_v2.py, plot_paper.py |
| Table 6 | [Certified cases](verification/certified.csv), [upper bounds, section 7](results/analysis_v2/tables_v2.md) | exact_baseline.py, analyze_v2.py |
| Table 7 | [RLS results](results/analysis_v2/rls_table.md), [per-instance gaps](verification/comparison.csv) | run_rls.py, analyze_rls.py |
| Tables 8–9 | [Time budgets and million-bid study](results/analysis_v2/tables_v2.md), [perturbations](results/analysis/paper_tables.md) | run_paper.py, run_v2.py |
| Table 10 and Figure 7 | [GPU benchmarks, sections 9–10](results/analysis_v2/tables_v2.md) | dsb_x.py, analyze_v2.py, make_figs_v3.py |

## Data coverage

The archive preserves 1,145 solver records, 327 payment records, 154 RLS records, 471 saved bid selections, 18 GPU state files, solver and driver logs, and 21 pairs of instance and interference files. The instances on disk range from 500 to 1,000,000 bids. For smaller instances the archive contains results and generator code. Machine-specific directory prefixes and license messages were removed from the public logs and records.

* **Objective values and allocations.** The best recorded objective is available for all 80 main comparisons. The matching winning set is unavailable for 13 of 40 comparisons at 10,000 bids and 24 of 40 at 100,000 bids. The numerical checks score the stored objectives. The plot script reads the original aggregate statistics for Figures 1, 2 and 4, including the run-to-run means and sample standard deviations in section 3b of the archived report. The second-seed winning sets are unavailable. The Figure 3 map uses saved winning sets. Figures 5 and 7 use solver records.
* **Other archived summaries.** Only aggregate results survive for the market structure sweep, the extended GPU step study and some payment-window comparisons. The original tables include these results. The full payment vectors are unavailable. The experiment drivers retain the corresponding job definitions.
* **Reanalysis.** Statistics requiring winning sets use the best available selection. The Proposition 4 diagnostic and Table 8 use all eligible objective records. Running those scripts on the partial set of vectors can produce different descriptive statistics and omit experiments without raw inputs. Use [the archived tables](results/TABLES.md) for the paper values and [the verification notes](verification/README.md) for the denominators and comparison sets.

The [MIT license](LICENSE) covers the project code. CHILS, RLS and commercial solvers are separate dependencies governed by their own licenses.
