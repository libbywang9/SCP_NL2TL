#!/usr/bin/env python3
"""
K2 - main-text (fusion) CP tables from the fusion_cp CSVs (0.5*(S_sc+S_bt),
n_cal=200 both domains). Emits:
  table_cp_vs_crc.tex                 (fusion; replaces the S_bt main version,
                                       which was preserved as *_bt_appendix.tex)
  table_compliance_matrix_STL.tex     (split per domain)
  table_compliance_matrix_SpaTiaL.tex
Three-level cell shading: compliant (none), borderline dagger (gray!12), breach
cross (gray!32). Marks re-judged under the same ex-ante rule as batch H.
"""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CURVE = ROOT / "scoring/results/fusion_cp"
TAB = ROOT / "paper/tables"
TIERS = [("D2_B4", "D2"), ("D3_B3", "D3"), ("D4_B3", "D4")]
LABEL = {"STL": "is_correct", "SpaTiaL": "is_correct_v2"}


def pooled_raw(dom, ftier):
    """Accept-all raw error rate over the SAME cal(reserve,200)+test(150) pool the
    100-resplit CP uses -- NOT the test-only P2 number. Same-pool is required so the
    No sel. column and the CRC joint-risk column are comparable (else e.g. SpaTiaL D2
    shows joint risk > a spuriously-low test-only accept-all)."""
    lbl = LABEL[dom]
    tot = w = 0
    for sp in ("reserve", "test"):
        for line in (CURVE / dom / f"{sp}_scored_v2_{ftier}.jsonl").read_text().splitlines():
            if line.strip():
                tot += 1
                w += (not json.loads(line)[lbl])
    return w / tot
ALPHAS_T1 = [0.10, 0.15, 0.20]
ALPHAS_CM = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
EXTRA_NOTE = {
    "STL": r" The sole CRC \ding{55} is D3 at $\alpha=0.20$ (mean joint risk "
           r"$0.205$, $1.02$ SE over $\alpha$).",
}


def rc(dom, disp):
    return {round(float(r["alpha"]), 2): {k: float(v) for k, v in r.items()}
            for r in csv.DictReader(open(CURVE / f"{dom}_{disp}.csv"))}


def pm(m, se):
    return f"{m:.3f}\\,{{\\scriptsize$\\pm${se:.3f}}}"


def classify(jr, se, a, al, is_crc):
    if is_crc and a < al:
        return "abst"
    if jr + se <= a:
        return "ok"
    if jr > a and (jr - a) > se:
        return "cross"
    return "dagger"


def cell(jr, se, mark):
    v = pm(jr, se)
    if mark == "abst":
        return r"abst.$^\ddagger$"
    if mark == "cross":
        return r"\cellcolor{gray!32}" + v + r"\,\ding{55}"
    if mark == "dagger":
        return r"\cellcolor{gray!12}" + v + r"$^\dagger$"
    return v


# ---- Table 1: fusion CP vs CRC ---------------------------------------------
def gen_table1():
    L = [r"\begin{table*}[t]", r"\centering", r"\small",
         r"\caption{Selective conformal prediction with the \textbf{fusion score} "
         r"$\tfrac{1}{2}(S_{\mathrm{sc}}+S_{\mathrm{bt}})$ (self-consistency + "
         r"back-translation). Both arms use the same fusion score, differing only "
         r"in the calibration target. Coverage and joint risk are the mean $\pm$ "
         r"standard error over 100 random calibration/test resplits "
         r"($n_{\mathrm{cal}}=200$ for both domains; test $=150$/tier). "
         r"Runs$>\!\alpha$ counts, over the same 100 resplits, how many have joint "
         r"risk exceeding $\alpha$.}",
         r"\label{tab:cp_vs_crc}",
         r"\begin{tabular}{lll ccc ccc}", r"\toprule",
         r" & & & \multicolumn{3}{c}{\textbf{Split CP} (calibrated on coverage)} "
         r"& \multicolumn{3}{c}{\textbf{CRC} (calibrated on risk)} \\",
         r"\cmidrule(lr){4-6}\cmidrule(lr){7-9}",
         r"Domain & Tier & $\alpha$ & Cov. & Joint risk & Runs$>\!\alpha$ "
         r"& Cov. & Joint risk & Runs$>\!\alpha$ \\", r"\midrule"]
    for di, dom in enumerate(["STL", "SpaTiaL"]):
        for ti, (ftier, disp) in enumerate(TIERS):
            d = rc(dom, disp)
            for ai, a in enumerate(ALPHAS_T1):
                r = d[round(a, 2)]
                dom_cell = (r"\multirow{9}{*}{%s}" % dom) if (ti == 0 and ai == 0) else ""
                tier_cell = (r"\multirow{3}{*}{%s}" % disp) if ai == 0 else ""
                row = (f"{dom_cell} & {tier_cell} & {a:.2f} & "
                       f"{pm(r['split_rob_cov'], r['split_rob_cov_se'])} & "
                       f"{pm(r['split_rob_jr'], r['split_rob_se'])} & {int(r['split_over'])}/100 & "
                       f"{pm(r['crc_rob_cov'], r['crc_rob_cov_se'])} & "
                       f"{pm(r['crc_rob_jr'], r['crc_rob_se'])} & {int(r['crc_over'])}/100 \\\\")
                L.append(row)
            L.append(r"\cmidrule(lr){2-9}" if disp != "D4" else "")
        if di == 0:
            L.append(r"\midrule")
    L = [x for x in L if x != ""]
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    return "\n".join(L)


# ---- compliance matrix per domain ------------------------------------------
def gen_compliance(dom, title):
    L = [r"\begin{table}[t]", r"\centering", r"\small",
         r"\caption{%s compliance matrix (fusion score $\tfrac{1}{2}(S_{\mathrm{sc}}"
         r"+S_{\mathrm{bt}})$; mean joint risk $\pm$ SE over 100 resplits, "
         r"$n_{\mathrm{cal}}=200$). Both arms share the fusion score, differing only "
         r"in the calibration target; the guarantee is on joint risk, "
         r"$\mathbb{E}[\mathbf{1}\{\text{accept}\}\mathbf{1}\{\text{wrong}\}]\le\alpha$. "
         r"Runs over $\alpha$ in about half the splits is expected for an "
         r"expectation-type guarantee. \emph{No sel.}: accept-all raw error rate over "
         r"the same cal$+$test pool the resplits draw from (so it is directly "
         r"comparable to the CRC joint-risk column). "
         r"Shading: \cellcolor{gray!12}$^\dagger$ within one SE of $\alpha$ "
         r"(Monte-Carlo noise); \cellcolor{gray!32}\ding{55} mean exceeds $\alpha$ "
         r"by more than one SE; abst.$^\ddagger$ $\alpha<\alpha_\ell$ (no valid "
         r"threshold).%s}" % (title, EXTRA_NOTE.get(dom, "")),
         r"\label{tab:compliance_%s}" % dom.lower(),
         r"\begin{tabular}{ll c c c}", r"\toprule",
         r"Tier & No sel. & $\alpha$ & CRC (risk) & Split CP (coverage) \\", r"\midrule"]
    for ti, (ftier, disp) in enumerate(TIERS):
        d = rc(dom, disp)
        raw = pooled_raw(dom, ftier)          # pooled (cal+test), not test-only
        n = len(ALPHAS_CM)
        for ai, a in enumerate(ALPHAS_CM):
            r = d[round(a, 2)]
            cm = classify(r["crc_rob_jr"], r["crc_rob_se"], a, r["alpha_l"], True)
            sm = classify(r["split_rob_jr"], r["split_rob_se"], a, r["alpha_l"], False)
            tc = (r"\multirow{%d}{*}{%s}" % (n, disp)) if ai == 0 else ""
            nc = (r"\multirow{%d}{*}{%.3f}" % (n, raw)) if ai == 0 else ""
            L.append(f"{tc} & {nc} & {a:.2f} & {cell(r['crc_rob_jr'], r['crc_rob_se'], cm)} & "
                     f"{cell(r['split_rob_jr'], r['split_rob_se'], sm)} \\\\")
        L.append(r"\cmidrule(lr){1-5}" if disp != "D4" else "")
    L = [x for x in L if x != ""]
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(L)


def main():
    (TAB / "table_cp_vs_crc.tex").write_text(gen_table1() + "\n")
    (TAB / "table_compliance_matrix_STL.tex").write_text(
        gen_compliance("STL", "STL (GPT-5.2, $n_{\\mathrm{cal}}{=}200$)") + "\n")
    (TAB / "table_compliance_matrix_SpaTiaL.tex").write_text(
        gen_compliance("SpaTiaL", "SpaTiaL (fine-tuned LLaMA, $n_{\\mathrm{cal}}{=}200$)") + "\n")
    print("[K2] wrote fusion main-text: table_cp_vs_crc.tex, "
          "table_compliance_matrix_{STL,SpaTiaL}.tex")
    print("[K2] No sel. accept-all error: test-only (P2) vs POOLED (cal+test):")
    for dom in ("STL", "SpaTiaL"):
        for ftier, disp in TIERS:
            d = rc(dom, disp)
            print(f"    {dom:8s} {disp}: test-only={d[0.10]['raw_error_rate']:.4f}  "
                  f"pooled={pooled_raw(dom, ftier):.4f}")


if __name__ == "__main__":
    main()
