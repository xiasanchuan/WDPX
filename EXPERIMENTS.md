# Running the experiments

Start in the repository root. The [README](README.md) gives the short route to checking the results and redrawing the paper figures. Commands below use Python 3.11 or later in an isolated environment. Use UTF-8 for scripts that read and write the tables.

## Reanalyze the stored runs

Run `python prepare.py` once, then install `requirements-analysis.txt`. The four original analyses below read the restored inputs and write working copies under `code/wdpx/paper_out/analysis/` and `analysis_v2/`. The archived versions remain in [results](results/). See the data coverage notes in the README before comparing the two sets.

```sh
python -X utf8 code/wdpx/analyze_paper.py --out code/wdpx/paper_out
python -X utf8 code/wdpx/analyze_v2.py --out code/wdpx/paper_out
python -X utf8 code/wdpx/analyze_rls.py --out code/wdpx/paper_out
python -X utf8 code/wdpx/make_figs_v3.py --out code/wdpx/paper_out
```

To rebuild the compact inputs, run the command below. It rewrites the compact records and derived CSVs. It reads the archived window summaries from section 11e of [tables_v2.md](results/analysis_v2/tables_v2.md).

```sh
python verification/reproduce.py --extract code/wdpx/paper_out
```

## Software for new optimization runs

The scheduling scripts target Linux with CPU affinity support. See the recorded [GH200](code/wdpx/versions_gh200.txt) and [Xeon](code/wdpx/versions_pu1.txt) environments. The original experiments used two machines with a shared filesystem. Single-host commands follow. Adjust the core and device numbers to the available hardware. A full run requires substantial memory, CPU time and CUDA capacity.

* Install the packages in `requirements.txt` with a CUDA-enabled PyTorch build for the GPU solvers. Gurobi requires an appropriate license for large models and exact VCG runs. OR-Tools supplies CP-SAT.
* Build [CHILS](https://github.com/KarlsruheMIS/CHILS) at the recorded revision. The CHILS build and [RLS](https://github.com/INFORMSJoC/2025.1203) require a Linux build toolchain. For RLS, install Boost headers and a C++17 compiler. The setup script checks out cd01daf on a fresh clone, exposes the time limit via RLS_TIME, and builds the architecture-specific executable.

```sh
python -m pip install -r requirements.txt
git clone https://github.com/KarlsruheMIS/CHILS.git code/wdp_pilot/CHILS
git -C code/wdp_pilot/CHILS checkout --detach 5159527
make -C code/wdp_pilot/CHILS -j 16
bash code/wdpx/setup_rls.sh
```

## Generate fresh instances and solve

Work from `code/wdpx/` for this block. The separate directory `new_runs` keeps the archived data intact. Run each stage after the preceding one has finished. The drivers skip jobs whose results already exist. Add `--dry_run` to a command to inspect its job plan. RLS needs the instances and graphs created by the first two stages.

```sh
cd code/wdpx
python run_paper.py --machine all --cores 160 --gpus 0 --exact_solver gurobi --out new_runs
python run_v2.py --machine all --cores 160 --gpus 0 --out new_runs
python run_rls.py --machine all --cores 160 --out new_runs
python analyze_paper.py --out new_runs
python analyze_v2.py --out new_runs
python analyze_rls.py --out new_runs
python make_figs_v3.py --out new_runs
```

The first driver uses the groups `ils, sb, exact, scale, robust, econ, misspec`. The second uses `policy, noise, budget, struct, exact2, miqp, seeds, scale2, steps, vcg, vcg_exact, vcg_d`. Use `--groups` to choose a subset once its inputs exist. In particular, `struct`, `steps`, and `vcg_d` cover the studies with incomplete original raw records. Parallel time-limited runs may select different allocations on different machines.

## Code map

* [Shared modules](code/wdp_pilot/) implement the spatial instance generator, incidence matrices, graph export, CHILS interface, GPU primitives and MIP helpers. Keep this directory beside [wdpx](code/wdpx/).
* [gen_externality.py](code/wdpx/gen_externality.py) builds the soft graph. [wdpx_common.py](code/wdpx/wdpx_common.py) and [wdpx_solve.py](code/wdpx/wdpx_solve.py) implement the welfare objective, local moves and allocation rules. [vcg.py](code/wdpx/vcg.py) implements counterfactual payments.
* [exact_baseline.py](code/wdpx/exact_baseline.py), [rls_baseline.py](code/wdpx/rls_baseline.py) and [dsb_x.py](code/wdpx/dsb_x.py) provide the comparison methods. [run_all.py](code/wdpx/run_all.py) supplies the shared scheduler. Its standalone pilot plan is separate from the manuscript experiments.
* [check_rls.py](code/wdpx/check_rls.py) and [verify_rls.py](code/wdpx/verify_rls.py) support the RLS checks. The optional memory guard is the original cluster utility and may stop matching processes for the current account. It does not run during analysis.
* From the repository root, `python optional_runs.py --study cross` prints commands for additional direct optimization at estimated crossovers. The other options are `weak` and `single`. These optional plans require restored inputs and run only with `--run`. The reported crossover values use rescoring of saved allocations.
