#!/usr/bin/env python3
"""
H2 - table_compliance_matrix.tex, from the batch-F risk_curves CSVs (no hand
numbers). Two panels (STL / SpaTiaL). Rows = tier x alpha; columns =
Tier | No sel. | alpha | CRC (mean joint risk +/- SE) | Split CP (mean +/- SE),
100-split robustness. No sel. = raw error rate (accept-all joint risk), multirow
per tier.

Marking (per H1 confirmation):
  cross  \ding{55} : mean > alpha AND (mean - alpha) > SE
  dagger $^\dagger$ (gray shade): mean+SE > alpha but NOT a cross
     (i.e. mean<=alpha<mean+SE, OR mean>alpha with mean-alpha<=SE)
  abst.  $^\ddagger$ : CRC only, alpha < alpha_l (no valid threshold -> abstain)
  (no mark)          : mean+SE <= alpha (compliant)

Prints per-arm category counts first (verification), then the .tex. --write saves.
"""

import argparse
import csv
from pathlib import Path

ROOT = Path(".")
CURVE_DIR = ROOT / "scoring/results/risk_curves"
PANELS = [("STL", "STL (GPT-5.2 few-shot, $n_{\\mathrm{cal}}{=}200$)"),
          ("SpaTiaL", "SpaTiaL (fine-tuned LLaMA, $n_{\\mathrm{cal}}{=}50$)")]
TIERS = ["D2", "D3", "D4"]


def load(dom, tier):
    return [{k: float(v) for k, v in r.items()}
            for r in csv.DictReader(open(CURVE_DIR / f"{dom}_{tier}.csv"))]


def classify(jr, se, alpha, alpha_l, is_crc):
    if is_crc and alpha < alpha_l:
        return "abst"
    if jr + se <= alpha:
        return "ok"
    if jr > alpha and (jr - alpha) > se:
        return "cross"
    return "dagger"          # within 1 SE of alpha (either side)


def counts():
    tally = {arm: {"ok": 0, "dagger": 0, "cross": 0, "abst": 0}
             for arm in ("CRC", "Split CP")}
    for dom, _ in PANELS:
        for tier in TIERS:
            for r in load(dom, tier):
                for arm, jrk, sek, crc in [("CRC", "crc_rob_jr", "crc_rob_se", True),
                                           ("Split CP", "split_rob_jr", "split_rob_se", False)]:
                    m = classify(r[jrk], r[sek], r["alpha"], r["alpha_l"], crc)
                    tally[arm][m] += 1
    return tally


def cell(jr, se, mark):
    v = f"{jr:.3f}\\,{{\\scriptsize$\\pm${se:.3f}}}"
    if mark == "abst":
        return r"abst.$^\ddagger$"
    if mark == "cross":
        return v + r"\,\ding{55}"
    if mark == "dagger":
        return r"\cellcolor{gray!12}" + v + r"$^\dagger$"
    return v


def gen():
    L = [r"\begin{table*}[t]", r"\centering", r"\footnotesize",
         r"\caption{Selective-prediction compliance matrix (mean joint risk $\pm$ "
         r"standard error over 100 random calibration/test splits). \textbf{Both "
         r"arms use the same back-translation score, differing only in the "
         r"calibration target.} The guarantee is on joint risk, "
         r"$\mathbb{E}\!\left[\mathbf{1}\{\text{accept}\}\cdot\mathbf{1}\{\text{wrong}\}\right]\le\alpha$. "
         r"Individual runs exceeding $\alpha$ in roughly half of the splits is the "
         r"expected behaviour of an expectation-type guarantee, not a failure mode. "
         r"The \emph{No sel.}\ column shows the risk incurred by accepting every "
         r"translation, i.e.\ the patient's raw error rate. "
         r"$^\dagger$ (shaded): within one standard error of $\alpha$, consistent "
         r"with Monte-Carlo noise of the expectation estimate. "
         r"\ding{55}: mean exceeds $\alpha$ by more than one SE. "
         r"$^\ddagger$ abst.: at $\alpha<\alpha_\ell$ CRC has no valid threshold "
         r"(honest full abstention). SpaTiaL uses $n_{\mathrm{cal}}=50$: with the "
         r"fine-tuned patient's low error rate, $\alpha_\ell=0.0196$ for every "
         r"tier---well under the smallest evaluated $\alpha$ ($0.05$)---so no cell "
         r"is infeasible and calibration extension brings no feasibility gain.}",
         r"\label{tab:compliance_matrix}",
         r"\begin{tabular}{ll c c c}", r"\toprule",
         r"Tier & No sel. & $\alpha$ & CRC (calibrated on risk) & "
         r"Split CP (calibrated on coverage) \\", r"\midrule"]
    for pi, (dom, title) in enumerate(PANELS):
        L.append(r"\multicolumn{5}{c}{\textbf{%s}} \\" % title)
        L.append(r"\midrule")
        for ti, tier in enumerate(TIERS):
            rows = load(dom, tier)
            raw = rows[0]["raw_error_rate"]
            n = len(rows)
            for ai, r in enumerate(rows):
                cm = classify(r["crc_rob_jr"], r["crc_rob_se"], r["alpha"], r["alpha_l"], True)
                sm = classify(r["split_rob_jr"], r["split_rob_se"], r["alpha"], r["alpha_l"], False)
                tier_c = (r"\multirow{%d}{*}{%s}" % (n, tier)) if ai == 0 else ""
                nosel_c = (r"\multirow{%d}{*}{%.3f}" % (n, raw)) if ai == 0 else ""
                L.append(f"{tier_c} & {nosel_c} & {r['alpha']:.2f} & "
                         f"{cell(r['crc_rob_jr'], r['crc_rob_se'], cm)} & "
                         f"{cell(r['split_rob_jr'], r['split_rob_se'], sm)} \\\\")
            L.append(r"\cmidrule(lr){1-5}" if ti < len(TIERS) - 1 else "")
        if pi < len(PANELS) - 1:
            L.append(r"\midrule")
    L = [x for x in L if x != ""]
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    tally = counts()
    print("=== H2 category counts (verify before table) ===")
    for arm, t in tally.items():
        print(f"  {arm:<9}: ok={t['ok']}  dagger={t['dagger']}  "
              f"cross(\\ding55)={t['cross']}  abst={t['abst']}")
    print(f"  (CRC crosses should be 0; Split CP crosses = 17)\n")
    tex = gen()
    print("=" * 70 + "\n% table_compliance_matrix.tex\n" + "=" * 70)
    print(tex)
    if args.write:
        out = ROOT / "paper" / "tables" / "table_compliance_matrix.tex"
        out.write_text(tex + "\n")
        print(f"\n[written] {out}")


if __name__ == "__main__":
    main()
