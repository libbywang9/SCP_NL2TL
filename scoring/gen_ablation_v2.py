#!/usr/bin/env python3
"""
Ablation table, new format: AUROC by scoring channel, grouped by information
source, with a within-block two-colour heatmap, a Delta (margin-over-best-single)
row under the fusion row, and group addlinespace. Requires the paper to define
LaTeX colours `stlcol` (blue) and `spacol` (teal).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cross_domain_ablation_report as X

ROOT = Path(X.ROOT)
SINGLE = [  # single channels (for the best-single Delta baseline), grouped
    ("Intrinsic", [(r"self-consistency $S_{\mathrm{sc}}$", ("chan", "S_sc"))]),
    ("Extrinsic", [
        (r"back-translation mean-4 $S_{\mathrm{bt}}$", ("chan", "backtrans_mean4")),
        (r"direct judge mean-4", ("chan", "directjudge_mean4")),
        (r"single-question", ("chan", "singleq")),
        (r"embedding cosine $S_{\mathrm{emb}}$", ("chan", "S_emb")),
    ]),
]
FUSION = [
    (r"3-judge mean", ("fus", X.CHANNELS, "mean")),
    (r"$\tfrac{1}{2}(S_{\mathrm{sc}}+S_{\mathrm{bt}})$", ("fus", ["S_sc", "backtrans_mean4"], "mean")),
]
COLS = [("STL", "D2"), ("STL", "D3"), ("STL", "D4"), ("STL", "All"),
        ("SpaTiaL", "D2"), ("SpaTiaL", "D3"), ("SpaTiaL", "D4"), ("SpaTiaL", "All")]
ANCHOR = 42   # block-best shade %


def main():
    data = {d: X.build_domain(d) for d in X.DOMAINS}
    X.augment_stl_extra(data["STL"])
    X.augment_spatial_extra(data["SpaTiaL"])

    def rows_for(dom, col):
        tiers = X.DOMAINS[dom]["tiers"]
        return ([r for _f, d in tiers for r in data[dom][d]] if col == "All"
                else data[dom][col])

    all_rows = [(g, lab, spec) for g, items in SINGLE for lab, spec in items] + \
               [("Fusion", lab, spec) for lab, spec in FUSION]
    mat = {lab: [X.auroc(X.ext_pairs(rows_for(dm, cl), spec)) for dm, cl in COLS]
           for _g, lab, spec in all_rows}

    # within-block min/max (STL cols 0-3, SpaTiaL cols 4-7)
    stl_v = [mat[l][c] for _g, l, _s in all_rows for c in range(4) if mat[l][c] == mat[l][c]]
    spa_v = [mat[l][c] for _g, l, _s in all_rows for c in range(4, 8) if mat[l][c] == mat[l][c]]
    lo = {"STL": min(stl_v), "SpaTiaL": max(spa_v)}  # placeholder, set below
    blk = {"STL": (min(stl_v), max(stl_v)), "SpaTiaL": (min(spa_v), max(spa_v))}

    def shade(v, ci):
        dom = "STL" if ci < 4 else "SpaTiaL"
        vmin, vmax = blk[dom]
        s = int(round(ANCHOR * (v - vmin) / (vmax - vmin))) if vmax > vmin else 0
        col = "stlcol" if ci < 4 else "spacol"
        return r"\cellcolor{%s!%d}" % (col, s)

    def fmt_cell(v, ci):
        return f"{shade(v, ci)}{X.fmt(v).strip()}"

    L = [r"\begin{table*}[t]", r"\centering", r"\small",
         r"\caption{Error-detection AUROC by scoring channel, grouped by "
         r"information source. Cell shading encodes AUROC normalised WITHIN each "
         r"domain block (STL in \textcolor{stlcol}{stlcol}, SpaTiaL in "
         r"\textcolor{spacol}{spacol}), the block-best anchored at "
         r"$" + str(ANCHOR) + r"\%$ intensity; shades are not comparable across "
         r"blocks. Reference coordinates: $0.500$ is chance, $1.000$ is perfect "
         r"separation. The $\Delta$ row is the fusion margin over the best single "
         r"channel in each column.}",
         r"\label{tab:scoring_ablation}",
         r"\begin{tabular}{ll cccc cccc}", r"\toprule",
         r" & & \multicolumn{8}{c}{AUROC~$\uparrow$} \\",
         r"\cmidrule(lr){3-10}",
         r" & & \multicolumn{4}{c}{STL (GPT-5.2 few-shot)} "
         r"& \multicolumn{4}{c}{SpaTiaL (fine-tuned LLaMA)} \\",
         r"\cmidrule(lr){3-6}\cmidrule(lr){7-10}",
         r"Source & Channel & D2 & D3 & D4 & All & D2$^\dagger$ & D3 & D4 & All \\",
         r"\midrule"]
    # single-channel groups
    for gi, (group, items) in enumerate(SINGLE):
        for li, (lab, spec) in enumerate(items):
            cells = " & ".join(fmt_cell(mat[lab][ci], ci) for ci in range(8))
            gcell = (r"\multirow{%d}{*}{%s}" % (len(items), group)) if li == 0 else ""
            L.append(f"{gcell} & {lab} & {cells} \\\\")
        L.append(r"\addlinespace")
    # fusion group
    for li, (lab, spec) in enumerate(FUSION):
        cells = " & ".join(fmt_cell(mat[lab][ci], ci) for ci in range(8))
        gcell = (r"\multirow{%d}{*}{Fusion}" % len(FUSION)) if li == 0 else ""
        L.append(f"{gcell} & {lab} & {cells} \\\\")
    # Delta row (fusion 1/2(S_sc+S_bt) over best single channel per column)
    half = mat[FUSION[-1][0]]
    singles = [lab for _g, items in SINGLE for lab, _s in items]
    dcells = []
    for ci in range(8):
        if COLS[ci] == ("SpaTiaL", "D2"):
            dcells.append(r"{\scriptsize --}")
            continue
        best = max(mat[l][ci] for l in singles if mat[l][ci] == mat[l][ci])
        d = half[ci] - best
        dcells.append(r"{\scriptsize $%+.3f$}" % d)
    L.append(r" & $\Delta$ over best single & " + " & ".join(dcells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}",
          r"\begin{flushleft}\footnotesize",
          r"$^\dagger$ SpaTiaL D2 has only 7 negatives, so its AUROC is "
          r"direction-only with an uninformative bootstrap CI -- e.g.\ "
          r"$S_{\mathrm{bt}}$ is $0.774$, 95\% CI $0.49$--$0.96$ -- so this column "
          r"is left unbolded and excluded from the $\Delta$ row.",
          r"\end{flushleft}", r"\end{table*}"]
    (ROOT / "paper/tables/table_scoring_ablation.tex").write_text("\n".join(L) + "\n")
    print("[ablation] wrote table_scoring_ablation.tex (heatmap + Delta row)")
    print(f"  STL block range {blk['STL'][0]:.3f}-{blk['STL'][1]:.3f}; "
          f"SpaTiaL {blk['SpaTiaL'][0]:.3f}-{blk['SpaTiaL'][1]:.3f}")


if __name__ == "__main__":
    main()
