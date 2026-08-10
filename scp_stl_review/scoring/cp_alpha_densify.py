#!/usr/bin/env python3
"""
cp_alpha_densify.py (batch F, enriched for H) - main-scorer (backtrans mean4) CP
on a dense alpha grid, BOTH arms (CRC + Split CP), 100-split robustness, plus the
accept-all baseline (raw error rate) and alpha_l. Pure compute. n_cal=200 for STL
(calext), 50 for SpaTiaL.

Writes scoring/results/risk_curves/{domain}_{tier}.csv with columns:
  alpha, alpha_l, raw_error_rate,
  crc_single_cov, crc_single_jr, crc_rob_cov, crc_rob_jr, crc_rob_se, crc_over,
  split_single_cov, split_single_jr, split_rob_cov, split_rob_jr, split_rob_se, split_over
raw_error_rate = accept-all joint risk = n_wrong/n_test (constant per tier). These
CSVs are the authoritative data source for batch H (compliance matrix + plot).
"""

import csv
import statistics
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cp_standard_vs_crc import (_load, tau_crc, eval_crc, tau_standard,
                                eval_standard)

ROOT = Path(".")
ALPHAS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
N_SEEDS = 100
CURVE_DIR = ROOT / "scoring/results/risk_curves"

DOMAINS = {
    "STL": {"dir": ROOT / "scoring/results/stl_gpt52_calext/merged_cal200",
            "cal": "reserve_scored_v2_{t}.jsonl", "test": "test_scored_v2_{t}.jsonl",
            "tiers": [("D2_B4", "D2"), ("D3_B3", "D3"), ("D4_B3", "D4")],
            "label": "is_correct", "cscale": 100.0, "n_cal": 200},
    "SpaTiaL": {"dir": ROOT / "scoring/results/v2/backtrans_scored",
                "cal": "reserve_scored_v2_{t}.jsonl", "test": "test_scored_v2_{t}.jsonl",
                "tiers": [("D2_B4", "D2"), ("D3_B3", "D3"), ("D4_B3", "D4")],
                "label": "is_correct_v2", "cscale": 1.0, "n_cal": 50},
}


def alpha_l(cal):
    """(L0+1)/(n+1), L0 = #wrong at the max-consistency cal group (CRC feasibility)."""
    if not cal:
        return float("nan")
    gmax = max(r["g"] for r in cal)
    L0 = sum(1 for r in cal if r["g"] == gmax and not r["y"])
    return (L0 + 1) / (len(cal) + 1)


def robustness(pool, n_cal, alpha, tau_fn, eval_fn):
    covs, jrs = [], []
    for seed in range(N_SEEDS):
        if len(pool) <= n_cal:
            continue
        rng = random.Random(seed)
        cal = rng.sample(pool, n_cal)
        ids = {id(r) for r in cal}
        test = [r for r in pool if id(r) not in ids]
        cov, jr = eval_fn(test, tau_fn(cal, alpha))
        covs.append(cov)
        jrs.append(jr)
    jm = statistics.mean(jrs) if jrs else float("nan")
    jse = (statistics.pstdev(jrs) / len(jrs) ** 0.5) if len(jrs) > 1 else float("nan")
    cm = statistics.mean(covs) if covs else float("nan")
    cse = (statistics.pstdev(covs) / len(covs) ** 0.5) if len(covs) > 1 else float("nan")
    over = sum(1 for v in jrs if v == v and v > alpha)
    return cm, cse, jm, jse, over


def main():
    CURVE_DIR.mkdir(parents=True, exist_ok=True)
    lines = []

    def emit(s=""):
        print(s)
        lines.append(s)

    emit("## Alpha densification + 100-split robustness (batch F; both arms, "
         "main scorer backtrans mean4)")
    for dom, cfg in DOMAINS.items():
        emit(f"\n### {dom}  (n_cal={cfg['n_cal']}, N={N_SEEDS})  [CRC arm shown; "
             f"Split CP in CSV]")
        hdr = (f"{'tier':<5}{'raw':>6}{'alpha':>6}{'a_l':>7}{'cov':>7}{'jr':>7} | "
               f"{'Rjr':>7}{'SE':>7}{'>a':>6}")
        emit(hdr)
        emit("-" * len(hdr))
        for ftier, disp in cfg["tiers"]:
            cal = _load(cfg["dir"] / cfg["cal"].format(t=ftier), cfg["label"], cfg["cscale"])
            test = _load(cfg["dir"] / cfg["test"].format(t=ftier), cfg["label"], cfg["cscale"])
            pool = cal + test
            al = alpha_l(cal)
            raw = sum(1 for r in test if not r["y"]) / len(test)   # accept-all joint risk
            curve = []
            for alpha in ALPHAS:
                cc, cj = eval_crc(test, tau_crc(cal, alpha))
                crcov, crcse, crjr, crse, crov = robustness(pool, cfg["n_cal"], alpha, tau_crc, eval_crc)
                sc, sj = eval_standard(test, tau_standard(cal, alpha))
                srcov, srcse, srjr, srse, srov = robustness(pool, cfg["n_cal"], alpha, tau_standard, eval_standard)
                emit(f"{disp:<5}{raw:>6.3f}{alpha:>6.2f}{al:>7.3f}{cc:>7.3f}{cj:>7.3f} | "
                     f"{crjr:>7.3f}{crse:>7.4f}{crov:>4}/{N_SEEDS}")
                curve.append([alpha, round(al, 4), round(raw, 4),
                              cc, cj, crcov, crcse, crjr, crse, crov,
                              sc, sj, srcov, srcse, srjr, srse, srov])
            with open(CURVE_DIR / f"{dom}_{disp}.csv", "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["alpha", "alpha_l", "raw_error_rate",
                            "crc_single_cov", "crc_single_jr",
                            "crc_rob_cov", "crc_rob_cov_se", "crc_rob_jr", "crc_rob_se", "crc_over",
                            "split_single_cov", "split_single_jr",
                            "split_rob_cov", "split_rob_cov_se", "split_rob_jr", "split_rob_se", "split_over"])
                w.writerows(curve)
            emit("")
    emit(f"[risk-curve data] both-arm {N_SEEDS}-split CSVs (+alpha_l, +raw_error_rate) "
         f"-> {CURVE_DIR}")

    md = ROOT / "scoring/ABLATION_SCORING_CHANNELS.md"
    with open(md, "a", encoding="utf-8") as fh:
        fh.write("\n\n# Alpha densification + 100-split robustness (batch F)\n\n")
        fh.write("```\n" + "\n".join(lines).strip() + "\n```\n")
    emit(f"[appended] {md}")


if __name__ == "__main__":
    main()
