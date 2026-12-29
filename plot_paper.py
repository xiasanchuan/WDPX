"""Redraw the seven manuscript plots using archived summaries and saved runs."""
import csv
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
WD = ROOT / "code" / "wdpx"
sys.path.insert(0, str(WD))
from analyze_v2 import D2, KAPPAS, fig_main, plot_struct
from analyze_paper import misspec
from make_figs_v3 import fig4, fig5
import matplotlib.pyplot as plt

def main():
    if not (WD/"paper_out"/"res").is_dir():
        raise SystemExit("Run python prepare.py first.")
    x = D2(str(WD / "paper_out"))
    archive = ROOT / "results" / "analysis_v2"
    output = ROOT / "recreated" / "figures"
    output.mkdir(parents=True, exist_ok=True)
    # An objective value does not determine the allocation. Use the original
    # aggregate measurements for statistics requiring unavailable selections.
    with (archive/"econ_v2.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = []
        for row in csv.DictReader(f):
            rows.append({k: (int(v) if k == "N" else float(v) if v else None)
                         for k,v in row.items() if k != "best_methods"})
    assert len(rows) == 16
    # The second-seed winning sets are absent. Plot the archived mean and
    # sample SD of the five paired runs at each tested strength (section 3b).
    section = (archive/"tables_v2.md").read_text(encoding="utf-8").split("### 3b.", 1)[1].split("## 4.", 1)[0]
    turnover = {}
    for line in section.splitlines():
        if line.startswith("| 0."):
            fields = line.split("|")
            turnover[float(fields[1])] = tuple(map(float, fields[3].split("±")))
    assert set(turnover) == {0.1, 0.2, 0.3, 0.5} and all(len(x) == 2 for x in turnover.values())
    fig_main({}, rows, turnover, output)
    # Figure 6 uses the printed means. These are rounded to three decimal
    # places for rho and two for the loss. Do not impute instance observations.
    text = (archive/"tables_v2.md").read_text(encoding="utf-8")
    lines = text.split("## 6. Market structure",1)[1].split("| variant | exclude",1)[0]
    curves = {}
    for line in lines.splitlines():
        if not line.startswith("| M0."):
            continue
        cells = [v.strip().split(" ± ")[0] for v in line.strip("|").split("|")]
        assert len(cells)==4+len(KAPPAS)
        curves[cells[0]] = [(k, float(cells[1])*k, float(v))
                            for k,v in zip(KAPPAS,cells[4:])]
    assert len(curves) == 5
    plot_struct(list(curves), curves, output)
    misspec(x.D, output, [])
    with plt.rc_context({"font.family":"DejaVu Sans", "font.size":8, "axes.grid":False}):
        for k in (0.5, 1.0):
            score, _, _ = x.best(10000,1,k)
            assert abs(score - x.D.best[(10000,1,"border",k)]) < 1e-6
        fig4(x, output)
        fig5(x, output)
    names = [p.name for p in (ROOT/"results"/"figures").glob("*.png")]
    assert len(names)==7 and all((output/n).is_file() for n in names)
    print("Redrew seven figures in",output)
    print("Figures 4 and 6 use rounded archived statistics. See README.md for provenance.")

if __name__ == "__main__":
    main()
