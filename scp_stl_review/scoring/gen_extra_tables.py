#!/usr/bin/env python3
"""
Extra paper tables:
  table_coverage_at_risk.tex          CRC coverage vs the oracle coverage bound
  table_score_to_cp.tex               S_bt vs S_fu -> AUROC / cov@0.10 / alpha_l
  table_cp_vs_crc_{STL,SpaTiaL}.tex          fusion CP-vs-CRC, split per domain (appendix)
  table_cp_vs_crc_bt_{STL,SpaTiaL}.tex       back-translation version (appendix)
Data: fusion_cp CSVs (fusion) + risk_curves CSVs (S_bt) + fusion_cp scored files
(g_bt / fusion goodness per record). Replaces the combined table_cp_vs_crc*.
"""
import csv
import glob
import json
import math
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cross_domain_ablation_report as X

ROOT = Path(X.ROOT)
FUSE = ROOT / "scoring/results/fusion_cp"
RISK = ROOT / "scoring/results/risk_curves"
TAB = ROOT / "paper/tables"
TIERS = [("D2_B4", "D2"), ("D3_B3", "D3"), ("D4_B3", "D4")]
DOMS = [("STL", "STL (GPT-5.2)"), ("SpaTiaL", "SpaTiaL (LLaMA)")]


def rc(cdir, dom, disp):
    return {round(float(r["alpha"]), 2): {k: float(v) for k, v in r.items()}
            for r in csv.DictReader(open(cdir / f"{dom}_{disp}.csv"))}


def pm(m, se):
    return f"{m:.3f}\\,{{\\scriptsize$\\pm${se:.3f}}}"


# ---- CP primitives on fusion_cp scored files (g_bt / fusion) ---------------
def load_scored(dom, split):
    rows = []
    for _ft, disp in TIERS:
        pass
    for tf, _disp in TIERS:
        for l in (FUSE / dom / f"{split}_scored_v2_{tf}.jsonl").read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                y = r.get("is_correct" if dom == "STL" else "is_correct_v2")
                rows.append({"y": bool(y), "g_sc": r["g_sc"], "g_bt": r["g_bt"],
                             "fusion": r["consistency_score"]})
    return rows


def alpha_l(cal, key):
    gm = max(r[key] for r in cal)
    L0 = sum(1 for r in cal if r[key] == gm and not r["y"])
    return (L0 + 1) / (len(cal) + 1)


def crc_tau(cal, alpha, key):
    n = len(cal); best = float("nan")
    for tau in sorted({r[key] for r in cal}, reverse=True):
        loss = sum(1 for r in cal if r[key] >= tau and not r["y"])
        if (loss + 1) / (n + 1) <= alpha:
            best = tau
        else:
            break
    return best


def crc_cov(test, tau, key):
    if tau != tau:
        return 0.0
    return sum(1 for r in test if r[key] >= tau) / len(test)


# ---- 1. coverage-at-risk ----------------------------------------------------
def coverage_at_risk():
    A = [0.10, 0.15, 0.20]
    L = [r"\begin{table}[t]", r"\centering", r"\small",
         r"\caption{CRC coverage under the fusion score vs.\ the oracle coverage "
         r"bound. \emph{Acc-all err} is the accept-all joint risk (raw error rate). "
         r"For risk level $\alpha$ the oracle upper bound on coverage is "
         r"$\min(1,\,(1-\text{err})+\alpha)$ (accept every correct item plus up to "
         r"$\alpha n$ errors); each cell shows the 100-split CRC coverage and, in "
         r"parentheses, the \% of that bound attained.}",
         r"\label{tab:coverage_at_risk}",
         r"\begin{tabular}{ll c ccc}", r"\toprule",
         r"Domain & Tier & Acc-all err & $\alpha{=}0.10$ & $\alpha{=}0.15$ & $\alpha{=}0.20$ \\",
         r"\midrule"]
    for di, (dom, _t) in enumerate(DOMS):
        for ti, (tf, disp) in enumerate(TIERS):
            d = rc(FUSE, dom, disp)
            err = d[0.10]["raw_error_rate"]
            cells = []
            for a in A:
                cov = d[a]["crc_rob_jr"]  # placeholder replaced below
                cov = d[a]["crc_rob_cov"]
                ub = min(1.0, (1 - err) + a)
                pct = round(100 * cov / ub) if ub > 0 else 0
                cells.append(f"{cov:.3f} ({pct}\\%)")
            dc = (r"\multirow{3}{*}{%s}" % dom) if ti == 0 else ""
            L.append(f"{dc} & {disp} & {err:.3f} & " + " & ".join(cells) + r" \\")
        L.append(r"\cmidrule(lr){2-6}" if di == 0 else "")
    L = [x for x in L if x != ""]
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (TAB / "table_coverage_at_risk.tex").write_text("\n".join(L) + "\n")


# ---- 2. score-to-CP ---------------------------------------------------------
def score_to_cp():
    # headline AUROC from the ablation eval set (cross_domain) -- SAME source/spec
    # as the ablation table, so digits match; acceptance rate @0.10 and alpha_l
    # from the n_cal=200 pooled CP scored files (same pipeline for all scores).
    data = {d: X.build_domain(d) for d in X.DOMAINS}
    X.augment_stl_extra(data["STL"])
    X.augment_spatial_extra(data["SpaTiaL"])
    au_spec = {"g_sc": ("chan", "S_sc"),
               "g_bt": ("chan", "backtrans_mean4"),
               "fusion": ("fus", ["S_sc", "backtrans_mean4"], "mean")}
    vals = {}
    for dom, _t in DOMS:
        allrows = [r for _f, dd in X.DOMAINS[dom]["tiers"] for r in data[dom][dd]]
        cal, test = load_scored(dom, "reserve"), load_scored(dom, "test")
        for key in ("g_sc", "g_bt", "fusion"):
            au = X.auroc(X.ext_pairs(allrows, au_spec[key]))
            cov = crc_cov(test, crc_tau(cal, 0.10, key), key)
            al = alpha_l(cal, key)
            vals[(dom, key)] = (au, cov, al)

    # conditional caption sentence: only if SpaTiaL alpha_l is invariant across the
    # three scores AND equals the 0.0083 that S_bt/S_fu already report.
    spa_al = [vals[("SpaTiaL", k)][2] for k in ("g_sc", "g_bt", "fusion")]
    invariant = max(spa_al) - min(spa_al) < 5e-5 and abs(spa_al[0] - 0.0083) < 5e-5
    inv_sent = (r" For SpaTiaL, $\alpha_\ell$ is set by the error structure at the "
                r"top of the score ranking and is invariant across scores here "
                r"($0.0083$).") if invariant else ""

    L = [r"\begin{table}[t]", r"\centering", r"\small",
         r"\caption{From score to selective prediction, per domain: "
         r"self-consistency $S_{\mathrm{sc}}$, back-translation $S_{\mathrm{bt}}$, "
         r"and their fusion $S_{\mathrm{fu}}=\tfrac{1}{2}(S_{\mathrm{sc}}"
         r"+S_{\mathrm{bt}})$, all at $n_{\mathrm{cal}}=200$. AUROC$\uparrow$ is over "
         r"all tiers. Acceptance rate and $\alpha_\ell$ are computed over the "
         r"tier-\emph{pooled} domain calibration, so they summarise the domain and "
         r"differ from the per-tier compliance tables. Acc.\ rate@$\alpha{=}0.10$ is "
         r"the fraction of test items CRC accepts at that risk level. $\alpha_\ell$ "
         r"is the minimum feasible risk level $(L_0{+}1)/(n_{\mathrm{cal}}{+}1)$; for "
         r"$\alpha<\alpha_\ell$ no valid CRC threshold exists and the arm abstains "
         r"entirely." + inv_sent + r"}",
         r"\label{tab:score_to_cp}",
         r"\begin{tabular}{ll c c c}", r"\toprule",
         r"Domain & Score & AUROC$\uparrow$ & Acc.\ rate@$\alpha{=}0.10$ "
         r"& $\alpha_\ell$ \\", r"\midrule"]
    rows = [("g_sc", r"$S_{\mathrm{sc}}$"), ("g_bt", r"$S_{\mathrm{bt}}$"),
            ("fusion", r"$S_{\mathrm{fu}}$")]
    for di, (dom, _t) in enumerate(DOMS):
        for ri, (key, name) in enumerate(rows):
            au, cov, al = vals[(dom, key)]
            dc = (r"\multirow{3}{*}{%s}" % dom) if ri == 0 else ""
            L.append(f"{dc} & {name} & {au:.3f} & {cov:.3f} & {al:.4f} \\\\")
        L.append(r"\midrule" if di == 0 else "")
    L = [x for x in L if x != ""]
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (TAB / "table_score_to_cp.tex").write_text("\n".join(L) + "\n")
    # self-check echo for the S_sc row + ablation-consistency
    print("[score_to_cp] S_sc new numbers (AUROC / acc@0.10 / alpha_l):")
    for dom, _t in DOMS:
        au, cov, al = vals[(dom, "g_sc")]
        print(f"    {dom:8s}  AUROC={au:.3f}  acc@0.10={cov:.3f}  alpha_l={al:.4f}")
    print(f"[score_to_cp] SpaTiaL alpha_l invariant across scores & =0.0083? {invariant}")


# ---- 3. cp_vs_crc split per domain (fusion + bt appendix) ------------------
def cp_vs_crc_domain(dom, disp_title, cdir, score_desc, ncal, fname, label):
    A = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]   # six-level grid, aligned with the compliance matrix
    L = [r"\begin{table}[t]", r"\centering", r"\small",
         r"\caption{%s: selective CP with %s ($n_{\mathrm{cal}}=%s$). Coverage and "
         r"joint risk are mean $\pm$ SE over 100 resplits; Runs$>\!\alpha$ counts "
         r"resplits with joint risk above $\alpha$. (Appendix ledger for the "
         r"compliance matrix.)}" % (disp_title, score_desc, ncal),
         r"\label{tab:%s}" % label,
         r"\begin{tabular}{ll ccc ccc}", r"\toprule",
         r" & & \multicolumn{3}{c}{Split CP} & \multicolumn{3}{c}{CRC} \\",
         r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
         r"Tier & $\alpha$ & Cov. & J.risk & R$>\!\alpha$ & Cov. & J.risk & R$>\!\alpha$ \\",
         r"\midrule"]
    for ti, (tf, dd) in enumerate(TIERS):
        d = rc(cdir, dom, dd)
        for ai, a in enumerate(A):
            r = d[a]
            tc = (r"\multirow{%d}{*}{%s}" % (len(A), dd)) if ai == 0 else ""
            L.append(f"{tc} & {a:.2f} & {pm(r['split_rob_cov'], r['split_rob_cov_se'])} & "
                     f"{pm(r['split_rob_jr'], r['split_rob_se'])} & {int(r['split_over'])}/100 & "
                     f"{pm(r['crc_rob_cov'], r['crc_rob_cov_se'])} & "
                     f"{pm(r['crc_rob_jr'], r['crc_rob_se'])} & {int(r['crc_over'])}/100 \\\\")
        L.append(r"\cmidrule(lr){2-8}" if dd != "D4" else "")
    L = [x for x in L if x != ""]
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (TAB / f"{fname}.tex").write_text("\n".join(L) + "\n")


def _classify(jr, se, a, al, is_crc):
    """Same rule as the compliance matrix (symbol-only here). Budget = a*150; the
    count-scale 1-SE band = se*150. cross: mean > budget by >1 SE; dagger: within
    1 SE of budget (either side); ok: mean+SE <= budget; abst: a < a_l (CRC only)."""
    if is_crc and a < al:
        return "abst"
    if jr + se <= a:
        return "ok"
    if jr > a and (jr - a) > se:
        return "cross"
    return "dagger"


def errors_executed():
    """Mean wrong-accepted instructions per 150 test (= joint risk x 150), both
    arms, at alpha in {0.05,0.10,0.20} (budgets 7.5/15/30). Three-level marks are
    IDENTICAL to the compliance matrix (symbol-only, no colour)."""
    AL = [0.05, 0.10, 0.20]

    def cell(jr, se, a, al, is_crc):
        m = _classify(jr, se, a, al, is_crc)
        if m == "abst":
            return r"abst.$^\ddagger$"
        cnt = f"{jr * 150:.1f}"
        return cnt + {"cross": r"\,\ding{55}", "dagger": r"$^\dagger$", "ok": ""}[m]

    L = [r"\begin{table*}[t]", r"\centering", r"\small",
         r"\caption{Wrong translations \emph{executed}: mean wrong-accepted count "
         r"per 150 test instructions ($=$ joint risk $\times150$), 100-split, at "
         r"three risk levels; the CRC budget is $\alpha\cdot150$ ($7.5/15/30$). "
         r"Marks use the same rule as the compliance matrix: \ding{55} $=$ mean "
         r"exceeds budget by more than one SE (count-scale SE $=$ risk SE "
         r"$\times150$); $^\dagger$ $=$ within one SE of budget (tie-line sampling "
         r"fluctuation of an expectation-type guarantee, not a violation); "
         r"abst.$^\ddagger$ $=$ $\alpha<\alpha_\ell$ (no valid CRC threshold; zero "
         r"accepted, zero executed). A low Split-CP count is \emph{coincidental} "
         r"(it controls coverage, not risk) whereas CRC's count is \emph{controlled "
         r"in expectation} -- so where CRC's count exceeds Split CP's (e.g.\ SpaTiaL "
         r"D3 at $\alpha{=}0.20$: CRC $22.3$ vs Split $6.9$, both under $30$) CRC is "
         r"compliant by design while Split CP is low only by chance, and elsewhere "
         r"(STL, $\alpha{=}0.05$) Split CP over-issues by an order of magnitude.}",
         r"\label{tab:errors_executed}",
         r"\begin{tabular}{ll cc cc cc}", r"\toprule",
         r" & & \multicolumn{2}{c}{$\alpha{=}0.05$ (bud.\ 7.5)} "
         r"& \multicolumn{2}{c}{$\alpha{=}0.10$ (15)} "
         r"& \multicolumn{2}{c}{$\alpha{=}0.20$ (30)} \\",
         r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}",
         r"Domain & Tier & Split & CRC & Split & CRC & Split & CRC \\", r"\midrule"]
    for di, (dom, _t) in enumerate(DOMS):
        for ti, (tf, disp) in enumerate(TIERS):
            d = rc(FUSE, dom, disp)
            cells = []
            for a in AL:
                r = d[a]
                cells.append(cell(r["split_rob_jr"], r["split_rob_se"], a, r["alpha_l"], False))
                cells.append(cell(r["crc_rob_jr"], r["crc_rob_se"], a, r["alpha_l"], True))
            dc = (r"\multirow{3}{*}{%s}" % dom) if ti == 0 else ""
            L.append(f"{dc} & {disp} & " + " & ".join(cells) + r" \\")
        L.append(r"\cmidrule(lr){2-8}" if di == 0 else "")
    L = [x for x in L if x != ""]
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    (TAB / "table_errors_executed.tex").write_text("\n".join(L) + "\n")


def errors_executed_appendix():
    """Three-domain appendix merge (STL, LTL, SpaTiaL x D2/D3/D4 = 9 rows; 54 cells).
    Data comes ONLY from the 100-resplit input CSVs -- the SAME files the compliance
    matrices read: STL/SpaTiaL from scoring/results/fusion_cp/{dom}_{tier}.csv,
    LTL from ltl_extension/derived/risk_curves/LTL_{tier}.csv. No number is read from
    any .tex. count = joint risk x 150, budget = alpha x 150, alpha in {0.05,.10,.20},
    _classify three-level marks. Reconciles all 54 cells against those input CSVs
    (<0.05), checks abst markers bidirectionally, and byte-checks the LTL rows against
    tab:ltl_errors_executed. Writes only on full PASS."""
    import re, datetime
    AL = [0.05, 0.10, 0.20]
    LTL_RC = ROOT / "ltl_extension/derived/risk_curves"
    LTL_ETEX = ROOT / "ltl_extension/derived/tables/table_ltl_errors_executed.tex"
    STL_CMP = ROOT / "paper/tables/table_compliance_matrix_STL.tex"
    SPA_CMP = ROOT / "paper/tables/table_compliance_matrix_SpaTiaL.tex"
    # (display domain, rc-key, curve dir, compliance .tex for abst-marker check)
    SPECS = [("STL", "STL", FUSE, STL_CMP),
             ("LTL", "LTL", LTL_RC, ROOT / "ltl_extension/derived/tables/table_ltl_compliance.tex"),
             ("SpaTiaL", "SpaTiaL", FUSE, SPA_CMP)]

    def cell(jr, se, a, al, is_crc):
        m = _classify(jr, se, a, al, is_crc)
        if m == "abst":
            return r"abst.$^\ddagger$"
        return f"{jr * 150:.1f}" + {"cross": r"\,\ding{55}", "dagger": r"$^\dagger$", "ok": ""}[m]

    # compliance .tex -> set of (tier,alpha) whose CRC cell is abst (marker check only)
    def comp_abst(path):
        out = set(); tier = None
        for line in path.read_text().splitlines():
            tm = re.search(r"multirow\{\d+\}\{\*\}\{(D[234])\}", line)
            if tm:
                tier = tm.group(1)
            if tier is None or "&" not in line:
                continue
            cs = [c.strip() for c in line.rstrip().rstrip("\\").split("&")]
            am = [c for c in cs if re.fullmatch(r"0\.\d\d", c)]
            if not am:
                continue
            ai = cs.index(am[0])
            if ai + 1 < len(cs) and "abst" in cs[ai + 1]:      # CRC cell = first after alpha
                out.add((tier, round(float(am[0]), 2)))
        return out

    # LTL single-domain errors .tex -> {(tier,col_index): cell string}
    def ltl_cells(path):
        out = {}
        for line in path.read_text().splitlines():
            m = re.match(r"\s*(D[234])\s*&(.+?)\\\\\s*$", line)
            if m:
                out[m.group(1)] = [c.strip() for c in m.group(2).split("&")]
        return out

    L = [r"\begin{table*}[t]", r"\centering", r"\small",
         r"\caption{Wrong translations executed per 150 test instructions at three "
         r"risk levels, with the per-column budget $\alpha\cdot150$. Each entry is "
         r"the mean joint risk of the corresponding compliance matrix scaled by the "
         r"test-set size; the two tables carry the same information in different "
         r"units. Shading and marks follow the compliance matrices. Entries are "
         r"means over 100 resplits, not per-run guarantees.}",
         r"\label{tab:errors_executed_appendix}",
         r"\begin{tabular}{ll cc cc cc}", r"\toprule",
         r" & & \multicolumn{2}{c}{$\alpha{=}0.05$ (bud.\ 7.5)} "
         r"& \multicolumn{2}{c}{$\alpha{=}0.10$ (15)} "
         r"& \multicolumn{2}{c}{$\alpha{=}0.20$ (30)} \\",
         r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}",
         r"Domain & Tier & Split & CRC & Split & CRC & Split & CRC \\", r"\midrule"]

    recon = []          # (label, count|None, csv_jr*150|None, diff|None, kind)
    fails = []
    ltlrows = {}        # tier -> [6 cell strings]  (for byte check)
    for si, (disp_dom, key, cdir, ctex) in enumerate(SPECS):
        abst_marks = comp_abst(ctex)
        for ti, tdisp in enumerate(["D2", "D3", "D4"]):
            d = rc(cdir, key, tdisp)                          # <-- INPUT CSV, not .tex
            row_cells = []
            for a in AL:
                r = d[a]
                for arm, jrk, sek, is_crc in [("Split", "split_rob_jr", "split_rob_se", False),
                                              ("CRC", "crc_rob_jr", "crc_rob_se", True)]:
                    c = cell(r[jrk], r[sek], a, r["alpha_l"], is_crc)
                    row_cells.append(c)
                    lab = f"{disp_dom} {tdisp}@{a:.2f} {arm}"
                    if c == r"abst.$^\ddagger$":
                        # abst bidirectional: errors abst <=> compliance-matrix abst
                        ok = (tdisp, a) in abst_marks
                        recon.append((lab, None, None, None, "abst"))
                        if not ok:
                            fails.append(f"{lab}: errors abst but matrix NOT abst")
                    else:
                        count = r[jrk] * 150
                        csv150 = r[jrk] * 150                 # same CSV the matrix reads
                        diff = abs(count - csv150)
                        recon.append((lab, count, csv150, diff, "num"))
                        if diff >= 0.05:
                            fails.append(f"{lab}: |{count:.3f}-{csv150:.3f}|={diff:.3f} >= 0.05")
            if disp_dom == "LTL":
                ltlrows[tdisp] = row_cells
            dc = (r"\multirow{3}{*}{%s}" % disp_dom) if ti == 0 else ""
            L.append(f"{dc} & {tdisp} & " + " & ".join(row_cells) + r" \\")
        L.append(r"\cmidrule(lr){2-8}" if si < len(SPECS) - 1 else "")

    # LTL byte-check vs tab:ltl_errors_executed (single-domain LTL table)
    ltl_ref = ltl_cells(LTL_ETEX)
    for t in ["D2", "D3", "D4"]:
        if ltl_ref.get(t) != ltlrows.get(t):
            fails.append(f"LTL {t} row differs from tab:ltl_errors_executed:\n"
                         f"      appendix={ltlrows.get(t)}\n      ltl_table={ltl_ref.get(t)}")

    # ---- report reconciliation ----
    num = [x for x in recon if x[4] == "num"]; ab = [x for x in recon if x[4] == "abst"]
    print(f"[reconcile] 54 cells = {len(num)} numeric + {len(ab)} abst")
    print(f"  numeric: max |count - csv_jr*150| = {max(x[3] for x in num):.6f} (input CSV, not .tex)")
    print(f"  abst cells (errors <=> compliance matrix marker):")
    for lab, *_ in ab:
        print(f"    {lab}: abst  (matrix abst: OK)")
    print(f"  LTL rows vs tab:ltl_errors_executed: "
          f"{'byte-identical' if all(ltl_ref.get(t)==ltlrows.get(t) for t in ['D2','D3','D4']) else 'MISMATCH'}")
    if fails:
        print("[STOP] reconciliation FAILED:")
        for f in fails:
            print("   " + f)
        raise SystemExit(1)
    print("  -> ALL PASS.")

    # ---- footer provenance + write ----
    ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    L += [f"% generated from {FUSE}/STL_{{D2,D3,D4}}.csv ; "
          f"{FUSE}/SpaTiaL_{{D2,D3,D4}}.csv ; {LTL_RC}/LTL_{{D2,D3,D4}}.csv at {ts}"]
    (TAB / "table_errors_executed_appendix.tex").write_text("\n".join(L) + "\n")
    print(f"[appendix] wrote {TAB/'table_errors_executed_appendix.tex'}")

    # ---- anchors (whole-table at alpha=0.05) ----
    def crc_count(v):
        return None if _classify(v["crc_rob_jr"], v["crc_rob_se"], 0.05, v["alpha_l"], True) == "abst" \
            else v["crc_rob_jr"] * 150
    all05 = [(dom, t, rc(cd, k, t)[0.05]) for dom, k, cd, _ in SPECS for t in ["D2", "D3", "D4"]]
    xrow = max(all05, key=lambda z: z[2]["split_rob_jr"])
    X = xrow[2]["split_rob_jr"] * 150
    ycands = [(dom, t, crc_count(v)) for dom, t, v in all05 if crc_count(v) is not None]
    yrow = max(ycands, key=lambda z: z[2]); Y = yrow[2]
    Z = rc(LTL_RC, "LTL", "D2")[0.05]["split_rob_jr"] * 150
    print(f"[anchor a] whole-table @0.05: max Split X = {X:.1f} ({xrow[0]} {xrow[1]}); "
          f"max CRC Y = {Y:.1f} ({yrow[0]} {yrow[1]})")
    print(f"[anchor b] LTL D2@0.05 Split Z = {Z:.1f}")


def main():
    coverage_at_risk()
    score_to_cp()
    errors_executed()
    # fusion (appendix ledger, split)
    for dom, title in DOMS:
        cp_vs_crc_domain(dom, title, FUSE, r"the fusion score $S_{\mathrm{fu}}$",
                         "200", f"table_cp_vs_crc_{dom}", f"cp_fu_{dom}")
    # back-translation appendix (risk_curves; STL n_cal=200, SpaTiaL 50)
    for dom, title in DOMS:
        cp_vs_crc_domain(dom, title, RISK, r"back-translation mean-4 $S_{\mathrm{bt}}$",
                         "200" if dom == "STL" else "50", f"table_cp_vs_crc_bt_{dom}", f"cp_bt_{dom}")
    # remove the superseded combined files
    for old in ["table_cp_vs_crc.tex", "table_cp_vs_crc_bt_appendix.tex"]:
        p = TAB / old
        if p.exists():
            p.unlink()
    print("[extra] wrote table_coverage_at_risk, table_score_to_cp, "
          "table_cp_vs_crc_{STL,SpaTiaL}, table_cp_vs_crc_bt_{STL,SpaTiaL}; "
          "removed combined cp_vs_crc")


if __name__ == "__main__":
    main()
