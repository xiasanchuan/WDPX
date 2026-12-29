"""Reconstruct the Proposition 4 diagnostic and Table 8 from stored scalar records.

Run python verification/audit.py from the repository root. No optimizer or
third-party library is needed. Original JSON basenames identify rows in runs.zip.
"""
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
import csv
import json
import math
import zipfile

here = Path(__file__).resolve().parent
root = here.parent
archive = root / "results/analysis_v2/tables_v2.md"
summary = archive.read_text(encoding="utf-8")
records = json.loads((here / "records.json").read_bytes())["res"]
runs = defaultdict(list)
for r in records:
    if (r["N"] == 100000 and r["ext_form"] == "border" and
            r["feasible_cpu_check"] and r["obj"] is not None):
        runs[r["inst"], r["kappa"]].append(r)


def pick(inst, k, method, seconds=300):
    r, = [x for x in runs[inst, k] if x["method"] == method
          and x["budget"] == seconds and x["seed"] == 0]
    return r


def reference(inst, k):
    return max(runs[inst, k], key=lambda x: x["obj"])


def exposure(r):
    # For Ignore, kappa is the evaluation strength in the file, even at phi=0.
    value = r["ext_loss"] / r["kappa"]
    assert abs(r["welfare_w"] - r["kappa"] * value - r["obj"]) < 1e-5
    return value


def write(name, rows):
    with (here / name).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def comparison(k, phi, j):
    inst = f"reg_100000_s{j}"
    b = reference(inst, k)
    kh = round(k * phi, 6)
    if phi == 0:
        r = pick(inst, k, "ignore")
        score = r["obj"]
    elif phi == 1:
        r = pick(inst, k, "ignore_qils")
        score = r["obj"]
    else:
        r = pick(inst, kh, f"misspec_t{k:g}")
        score = r["obj_eval"]
    lb, lr = exposure(b), exposure(r)
    assert abs(r["welfare_w"] - k * lr - score) < 1e-5
    # The original max(f_best, obj_eval) equals f_best in every comparison.
    assert b["obj"] >= score
    lhs, rhs = b["obj"] - score, abs(kh - k) * abs(lr - lb)
    factor = 100 / b["obj"]
    return dict(instance=inst, kappa=k, phi=phi, kappa_hat=kh,
                reference_file=b["file"], candidate_file=r["file"],
                reference_value=b["obj"], candidate_at_true_k=score,
                L_reference=lb, L_candidate=lr, lhs=lhs, rhs=rhs,
                lhs_pct=lhs*factor, rhs_pct=rhs*factor,
                slack_pp=(rhs-lhs)*factor, within_rhs=int(lhs*factor <= rhs*factor+1e-9))


def budget(k, T, j):
    inst = f"reg_100000_s{j}"
    b = reference(inst, k)
    r = pick(inst, k, "ignore", T)
    t = pick(inst, k, "ignore_qils", T)
    I, Q, B = r["obj"], t["obj"], b["obj"]
    assert B >= Q > I > 0
    P = 100*(max(I,Q)-I)/max(I,Q)
    G = 100*(B-Q)/B
    implied = P + G - P*G/100
    direct = 100*(B-I)/B
    err = implied - direct
    assert abs(err) < 1e-10
    return dict(instance=inst, kappa=k, seconds=T, ignore_file=r["file"],
                two_phase_file=t["file"], reference_file=b["file"],
                ignore_count=r["n_sel"], ignore_nominal=r["welfare_w"],
                ignore_exposure=exposure(r), I=I, Q=Q, B=B, P_pct=P, G_pct=G,
                implied_pct=implied, direct_pct=direct, residual_pp=err)


def main():
    tests, controls, budgets, cells = [], [], [], []
    old = summary.split("### 4b.",1)[1].split("### 4c.",1)[0]
    for k in (0.3,0.5,0.8):
        for phi in (0,0.5,0.75,1.25,1.5):
            rows = [comparison(k,phi,j) for j in range(1,6 if phi == 0 else 4)]
            tests.extend(rows)
            def stats(key):
                values = [r[key] for r in rows]
                return f"{mean(values):.3f} ± {stdev(values):.3f}"
            passes = sum(r["within_rhs"] for r in rows)
            check = f"| {k:g} | {phi:g} | {stats('lhs_pct')} | {stats('rhs_pct')} | {passes}/{len(rows)} |"
            assert check in old, check
        controls.extend(comparison(k,1,j) for j in range(1,4))
    assert len(tests)==51 and all(r["within_rhs"] for r in tests)
    printed = (root / "results/TABLES.md").read_text(encoding="utf-8").split("## Table 8.",1)[1].split("## Table 9.",1)[0]
    for k in (0.3,0.5,1.0):
        for T in (75,150,300,1200):
            rows = [budget(k,T,j) for j in range(1,4)]
            budgets.extend(rows)
            p, g, direct = (mean(r[q] for r in rows) for q in ("P_pct","G_pct","direct_pct"))
            pr, gr = round(p,2), round(g,2)
            cells.append(dict(kappa=k, seconds=T, mean_P_pct=p, mean_G_pct=g,
                              mean_instance_loss_pct=direct, from_means_pct=p+g-p*g/100,
                              printed_P=pr, printed_G=gr, from_printed_pct=pr+gr-pr*gr/100))
        target = [float(x) for line in printed.splitlines() if line.startswith(f"| {k:.1f} |")
                  for x in line.strip("|").split("|")[1:]]
        assert target == [r[q] for q in ("printed_P","printed_G") for r in cells[-4:]]
    assert len({x["ignore_file"] for x in budgets})==36
    assert len({x["reference_file"] for x in budgets})==9
    # Cross-check every cited record against the full run archive when present.
    raw = root/"data/runs.zip"
    if raw.exists():
        files = {v for r in tests+controls+budgets for key,v in r.items() if key.endswith("_file")}
        with zipfile.ZipFile(raw) as z:
            for r in records:
                if r["file"] in files:
                    a = json.loads(z.read("res/"+r["file"]))
                    assert all(a.get(key)==v for key,v in r.items() if key!="file")
                    files.remove(r["file"])
        assert not files
    write("prop4.csv", tests)
    write("phi1_controls.csv", controls)
    write("table8.csv", budgets)
    write("table8_means.csv", cells)
    print("51 checks, 15 archived groups matched. Smallest slack (pp):",
          min(r["slack_pp"] for r in tests))
    print("phi=1 controls with nonzero solver gap:",sum(r["lhs_pct"]>1e-9 for r in controls))
    print("36 budget rows, 24 printed means matched. Max identity residual (pp):",
          max(abs(r["residual_pp"]) for r in budgets))
    for row in cells[-4:]:
        print(row)


if __name__ == "__main__":
    main()
