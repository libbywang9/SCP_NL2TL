#!/usr/bin/env python3
"""
alpha_l_table.py (batch E) - minimum manageable risk alpha_l per domain x tier x n_cal.

SConU / CRC minimum manageable risk: the CRC alpha-mode threshold accepts a
non-empty set only when (loss_sum(A)+1)/(n_cal+1) <= alpha for some tau. The most
restrictive non-empty acceptance is the top-consistency cal group A0 (all cal at
the maximum consistency value); with L0 wrong in A0,
    alpha_l = (L0 + 1) / (n_cal + 1)
is the smallest alpha at which CRC can output anything. For alpha < alpha_l the
CRC set is degenerate (accept nothing). Theoretical floor (top cal point correct):
1/(n_cal+1).

Also verifies the SpaTiaL D3 main-experiment choice of alpha=0.20: is D3@0.10
actually manageable (alpha_l <= 0.10)? If so the 0.10 grid cell is valid.
"""

import json
from pathlib import Path

ROOT = Path(".")
ALPHAS = [0.10, 0.15, 0.20]

# (domain, tier_disp) -> list of (n_cal, cal_path, cscale, label)
SOURCES = {
    ("STL", "D2"): [(50, "scoring/results/stl_gpt52/backtrans_scored/reserve_D2.jsonl", 100, "is_correct"),
                    (200, "scoring/results/stl_gpt52_calext/merged_cal200/reserve_scored_v2_D2_B4.jsonl", 100, "is_correct")],
    ("STL", "D3"): [(50, "scoring/results/stl_gpt52/backtrans_scored/reserve_D3.jsonl", 100, "is_correct"),
                    (200, "scoring/results/stl_gpt52_calext/merged_cal200/reserve_scored_v2_D3_B3.jsonl", 100, "is_correct")],
    ("STL", "D4"): [(50, "scoring/results/stl_gpt52/backtrans_scored/reserve_D4.jsonl", 100, "is_correct"),
                    (200, "scoring/results/stl_gpt52_calext/merged_cal200/reserve_scored_v2_D4_B3.jsonl", 100, "is_correct")],
    ("SpaTiaL", "D2"): [(50, "scoring/results/v2/backtrans_scored/reserve_scored_v2_D2_B4.jsonl", 1, "is_correct_v2")],
    ("SpaTiaL", "D3"): [(50, "scoring/results/v2/backtrans_scored/reserve_scored_v2_D3_B3.jsonl", 1, "is_correct_v2")],
    ("SpaTiaL", "D4"): [(50, "scoring/results/v2/backtrans_scored/reserve_scored_v2_D4_B3.jsonl", 1, "is_correct_v2")],
}


def load_cal(path, cscale, label):
    out = []
    for l in (ROOT / path).read_text().splitlines():
        if not l.strip():
            continue
        r = json.loads(l)
        c = r.get("consistency_score")
        if c is None or r.get(label) is None:
            continue
        out.append((float(c) / cscale, bool(r[label])))
    return out


def alpha_l(cal):
    """(L0+1)/(n+1), L0 = #wrong at max consistency."""
    n = len(cal)
    if n == 0:
        return float("nan"), 0, 0
    gmax = max(g for g, _ in cal)
    top = [y for g, y in cal if g == gmax]
    L0 = sum(1 for y in top if not y)
    return (L0 + 1) / (n + 1), L0, len(top)


def main():
    lines = []

    def emit(s=""):
        print(s)
        lines.append(s)

    emit("## Minimum manageable risk alpha_l (batch E, SConU/CRC)")
    emit("alpha_l = (L0+1)/(n_cal+1), L0 = #wrong in the top-consistency cal group. "
         "For alpha < alpha_l the CRC set is degenerate (accepts nothing). "
         "floor = 1/(n_cal+1) (top cal point correct).")
    hdr = f"{'domain':<8}{'tier':<5}{'n_cal':>6}{'floor':>9}{'alpha_l':>9}{'L0':>4}{'top_tie':>8}   manageable at alpha>="
    emit(hdr)
    emit("-" * len(hdr))
    d3_spatial_50 = None
    for (dom, tier), srcs in SOURCES.items():
        for n_cal, path, cscale, label in srcs:
            cal = load_cal(path, cscale, label)
            al, L0, ntop = alpha_l(cal)
            floor = 1.0 / (len(cal) + 1)
            manage = ", ".join(f"{a}" for a in ALPHAS if a >= al) or "(none of 0.10/0.15/0.20)"
            emit(f"{dom:<8}{tier:<5}{n_cal:>6}{floor:>9.4f}{al:>9.4f}{L0:>4}{ntop:>8}   {manage}")
            if dom == "SpaTiaL" and tier == "D3" and n_cal == 50:
                d3_spatial_50 = al

    emit("\n### Verification: SpaTiaL D3 main-experiment alpha=0.20 basis")
    if d3_spatial_50 is not None:
        ok = d3_spatial_50 <= 0.10
        emit(f"SpaTiaL D3 (n_cal=50): alpha_l = {d3_spatial_50:.4f}. "
             f"alpha=0.10 is {'MANAGEABLE (alpha_l <= 0.10)' if ok else 'NOT manageable (alpha_l > 0.10)'}.")
        if ok:
            emit("=> D3@0.10 is a VALID grid cell (the CRC set is non-degenerate). "
                 "If the LaTeX table reports only alpha=0.20 for SpaTiaL D3 on the "
                 "grounds that 0.10 is unmanageable, that basis does NOT hold - the "
                 "0.10 cell exists. See cp_standard_vs_crc.py output for the D3@0.10 "
                 "std-vs-CRC numbers (CRC single-split cov=0.973, jr=0.133). NOTIFY: "
                 "consider adding/updating the D3@0.10 cell in the LaTeX table.")
        else:
            emit("=> D3@0.10 is degenerate; reporting alpha=0.20 is justified.")

    md = ROOT / "scoring/ABLATION_SCORING_CHANNELS.md"
    with open(md, "a", encoding="utf-8") as fh:
        fh.write("\n\n# Minimum manageable risk alpha_l (batch E)\n\n")
        fh.write("```\n" + "\n".join(lines).strip() + "\n```\n")
    emit(f"\n[appended] {md}")


if __name__ == "__main__":
    main()
