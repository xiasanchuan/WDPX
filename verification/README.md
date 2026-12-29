# Numerical checks for The Price of Ignoring Interference Externalities in Spatial Combinatorial Auctions

## Reproducing the numerical comparisons

Open the verification directory. Run the following command there with Python 3.10 or later.

```sh
python reproduce.py
```

The default run uses only the Python standard library and the included records. It prints the numerical summary and regenerates the derived CSVs in place. A reference copy of the output is supplied in summary.txt. No optimization or network access is involved.

The input records.json contains selected numerical fields from 1,145 solver records, 327 payment records and 154 RLS records. File identifiers connect each row to the archived runs. xor_counts.csv contains counts from the original bid-level selections and windows.csv contains aggregated diagnostics from the window study. The compact data support the comparisons below. They do not include all selected bid vectors, payment vectors, or the large sparse instances.

After running prepare.py at the repository root, run python reproduce.py --extract ../code/wdpx/paper_out from this directory to rebuild the compact inputs with NumPy. This overwrites the derived records. The XOR counts use the stored bid selections. The window diagnostics come from the archived tables in results/analysis_v2, since the full set of window outputs is unavailable.

## Allocation rules and the crossover

For each instance and strength, policies.csv lists the highest feasible recorded reference objective from the study runs and the percentage shortfalls of Ignore and Exclude. The fixed Ignore column reuses the seed-0 allocation recorded at 0.1 at every strength. The first two columns of Table 1 and both simple rules in Table 2 use the run at each strength. These comparisons use 60 s per start at 10,000 bids and 300 s at 100,000 bids. Reference solutions can also come from other budgets or methods.

In crossings.csv, the two baselines are fixed at their seed-0 runs recorded at 0.1. Their welfare lines intersect at k_cross. For each solution stored at strength k, its slope is minus ext_loss / k. We evaluate both baselines and the 16 two-phase solutions at that intersection. The best feasible value is the reference. Averages and sample standard deviations are across five instance-specific comparisons at each size. This procedure requires no interpolation between different winning sets and no additional optimization. The crossover theorem applies to exact simple rules. The reported intersections and losses use heuristic solutions.

For threshold.csv we use the first three 100,000-bid instances in the misspecification study. A solution found at 0.225 is rescored at 0.23. To favor Ignore we select the highest realized welfare among the eight seed-0 Ignore runs at that same evaluation strength. The mean gap is 1.0225% relative to this one feasible solution. The product of exposed border share and strength ranges from 0.19689 to 0.19895. This local sensitivity check does not determine a universal cutoff.

## Choosing a rule with full information and pricing borders with imperfect information

The comparison in Sections VI-E and IX uses the same three 100,000-bid instances as the middle row of Table 5. The true interference strength is 0.5. In paired.csv, better_simple_pct is the smaller of the two realized losses in each instance. Exclusion wins in all three. The other two columns evaluate the allocations selected at 0.375 and 0.625 at the true strength of 0.5. All five losses use the same reference within an instance. We average the instance-level percentages.

| Allocation choice | Mean loss (%) |
|---|---:|
| Ignore | 17.15 |
| Exclude | 12.17 |
| Better simple rule in each instance | 12.17 |
| Model with costs 25% too low | 1.70 |
| Model with costs 25% too high | 1.03 |

Table 2 averages over five instances instead of the three matched instances here, which accounts for the small difference in the exclusion loss. These computations use the original recorded allocations and objective components.

## Packages and bidders

The keys in xor_counts.csv are instance and strength. The denominator is the number of initial winners under Ignore. The two numerators count original winning bids lost and original bidders no longer winning any package, respectively. For alternative packages we recover bidder identity from the XOR item, assigning distinct identifiers to singleton bids. Each comparison uses the paired 300 s seed-0 naive-start run. Table 3 uses the best-found allocation and counts bid identifiers. The two exercises have different comparators.

## Revenue, surplus and payment diagnostics

Table 4 uses payments.csv. Compute total surplus as realized welfare less receipts, with losses from interference evaluated at the true strength. Divide each rule's receipts and surplus by the same instance's nominal Ignore value before averaging. At 100,000 bids and strength 0.5 the mean changes from Ignore to Model, in percentage points of this baseline, are +19.52657 for bidder surplus and −7.72072 for receipts. Their sum is +11.80585 for welfare. Payments redistribute value and cancel in the sum. The allocation study in Table 2 instead normalizes the shortfall by the best-found welfare and uses five instances, compared with three in the large payment study.

On the five 300-bid instances at strength 0.5, using the same exact allocations, radius 3 understates revenue relative to exact pivot payments by 12.91% for Ignore, 5.38% for Exclude and 3.30% for Model on average. The default script computes these errors from the payment records.

For the 10,000-bid window study at strength 0.5, windows.csv transcribes the saved aggregate results (five instances per radius, 0.2 s per local search). The original wide-window per-winner vectors are not part of this archive.

| Radius | Ignore revenue / W0 | Model revenue / W0 | Mean Model / Ignore | Model payments above rule value |
|---:|---:|---:|---:|---:|
| 3 | 0.664 | 0.589 | 0.888 | 8 |
| 5 | 0.704 | 0.612 | 0.869 | 59 |
| 8 | 0.713 | 0.629 | 0.883 | 119 |
| 12 | 0.709 | 0.625 | 0.883 | 125 |

The last column sums over winners in five instances. A broader counterfactual search can find alternatives better than the original heuristic allocation. The revenue ratio is more stable than individual payments. Under Ignore, the rule value omits actual interference. Individual rationality under that rule differs from individual rationality at realized values.

## Algorithms and budgets

certified.csv compares the best of two 60 s starts with the solver-certified optimum on 52 instance–strength pairs. A match uses absolute relative error below 10⁻⁶. comparison.csv reports gaps in percent for a single naive start, the better of two starts where both were run, and RLS. Each start has a separate budget T. The common reference excludes RLS so a negative RLS gap is possible. The largest comparison at 500,000 bids has only a naive start.

For RLS, vertex values and edge penalties share an integer scale chosen per instance. The stored objective is the first-round integer objective divided by that scale. Agreement is assessed at rounding precision. The reported time to best and outer wrapper duration are distinct. At 100,000 and 500,000 bids the 42 archived jobs have first-round results with reported times to best no greater than 297.319 s. The outer processes were stopped after 450.03–451.13 s including later activity. We use the first-round result only. The time labels compare nominal search budgets and do not imply identical processor use or measured end-to-end wall time.
