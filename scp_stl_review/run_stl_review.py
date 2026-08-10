#!/usr/bin/env python3
"""STL review reproduction: already-scored files -> CP (100-resplit) + alpha_l,
reconciled digit-for-digit against the shipped fusion CP curves. Pure stdlib, no
network/API. Run from the package root: python run_stl_review.py"""
import csv, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scoring"))
sys.path.insert(0, str(ROOT))
from cp_standard_vs_crc import _load, tau_crc, eval_crc, tau_standard, eval_standard
from cp_alpha_densify import robustness, alpha_l

FUS = ROOT / "scoring/results/fusion_cp"
TIERS = [("D2_B4", "D2"), ("D3_B3", "D3"), ("D4_B3", "D4")]
ALPHAS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]

def shipped(disp):
    return {round(float(r["alpha"]), 2): r
            for r in csv.DictReader(open(FUS / f"STL_{disp}.csv"))}

def main():
    print("== STL selective-CP reproduction (fusion score, n_cal=200, 100 resplits) ==")
    bad = 0
    for tf, disp in TIERS:
        cal = _load(FUS / "STL" / f"reserve_scored_v2_{tf}.jsonl", "is_correct", 1.0)
        test = _load(FUS / "STL" / f"test_scored_v2_{tf}.jsonl", "is_correct", 1.0)
        pool = cal + test
        al = alpha_l(cal)
        ship = shipped(disp)
        print(f"\n{disp}: n_cal={len(cal)} n_test={len(test)}  alpha_l={al:.4f} "
              f"(shipped {float(ship[0.05]['alpha_l']):.4f})")
        for a in ALPHAS:
            _, _, crjr, _, _ = robustness(pool, 200, a, tau_crc, eval_crc)
            _, _, srjr, _, _ = robustness(pool, 200, a, tau_standard, eval_standard)
            scj, ssj = float(ship[a]["crc_rob_jr"]), float(ship[a]["split_rob_jr"])
            dc, ds = abs(crjr - scj), abs(srjr - ssj)
            bad += (dc >= 5e-4) + (ds >= 5e-4)
            print(f"  a={a:.2f}  CRC jr={crjr:.4f} (ship {scj:.4f}, d={dc:.4f})  "
                  f"Split jr={srjr:.4f} (ship {ssj:.4f}, d={ds:.4f})"
                  + ("   MISMATCH" if dc >= 5e-4 or ds >= 5e-4 else ""))
    print(f"\n== reconciliation vs shipped CP curves: {'ALL PASS' if bad == 0 else str(bad)+' MISMATCH'} ==")
    if bad:
        sys.exit(1)
    # STL compliance table (STL-only path in the generator)
    import gen_k2_fusion as g
    tex = g.gen_compliance("STL", "STL")
    Path(ROOT / "table_compliance_STL.tex").write_text(tex + "\n")
    print("wrote table_compliance_STL.tex")

if __name__ == "__main__":
    main()
