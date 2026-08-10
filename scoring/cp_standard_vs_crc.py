#!/usr/bin/env python3
"""
cp_standard_vs_crc.py - vanilla split-CP baseline arm vs CRC, both domains.

Two selective-prediction calibrations on the SAME main scorer (backtrans mean4),
compared head to head:

  STANDARD split-CP (this baseline)
    Nonconformity = S = 1 - goodness (higher = more likely wrong).
    tau_std = the (1-alpha) quantile of S over the CORRECT calibration samples,
    with the finite-sample correction rank k = ceil((n_correct+1)(1-alpha)); if
    k > n_correct, tau_std = +inf (accept all). Accept a test point iff S<=tau_std.
    GUARANTEE: P(accept | truly correct) >= 1 - alpha (coverage OF THE CORRECT
    class). It does NOT bound the error rate of the accepted set.

  CRC (Thm 1, the method used elsewhere)
    tau = max tau with (loss_sum(cal, consistency>=tau)+1)/(n_cal+1) <= alpha.
    Accept iff consistency >= tau. GUARANTEE: E[joint_risk] <= alpha, where
    joint_risk = n_wrong_accepted / n_test (bounds the accept-set error mass).

Config: main scorer = backtrans mean4; alpha in {0.10,0.15,0.20};
  STL     n_cal=200 (calext merged_cal200), test=150/tier, label is_correct
  SpaTiaL n_cal=50  (reserve, current setup),  test~150/tier, label is_correct_v2
Single split (cal vs test) + 100-split robustness (pool=cal+test, resample n_cal).

Reports coverage / joint_risk / jr>alpha (超线) side by side, and appends a
"standard split-CP vs CRC" section to ABLATION_SCORING_CHANNELS.md.
"""

import json
import math
import random
import statistics
from pathlib import Path

ROOT = Path(".")
ALPHAS = [0.10, 0.15, 0.20]
N_SEEDS = 100
TIERS = [("D2_B4", "D2"), ("D3_B3", "D3"), ("D4_B3", "D4")]

DOMAINS = {
    "STL": {
        "cal_dir": ROOT / "scoring/results/stl_gpt52_calext/merged_cal200",
        "test_dir": ROOT / "scoring/results/stl_gpt52_calext/merged_cal200",
        "cal_fmt": "reserve_scored_v2_{tier}.jsonl",
        "test_fmt": "test_scored_v2_{tier}.jsonl",
        "label": "is_correct", "cscale": 100.0, "n_cal": 200,
    },
    "SpaTiaL": {
        "cal_dir": ROOT / "scoring/results/v2/backtrans_scored",
        "test_dir": ROOT / "scoring/results/v2/backtrans_scored",
        "cal_fmt": "reserve_scored_v2_{tier}.jsonl",
        "test_fmt": "test_scored_v2_{tier}.jsonl",
        "label": "is_correct_v2", "cscale": 1.0, "n_cal": 50,
    },
}


def _load(path, label, cscale):
    out = []
    for l in path.read_text().splitlines():
        if not l.strip():
            continue
        r = json.loads(l)
        c = r.get("consistency_score")
        if c is None or r.get(label) is None:
            continue
        g = float(c) / cscale                 # goodness in [0,1]
        out.append({"g": g, "S": 1.0 - g, "y": bool(r[label])})
    return out


# ---------- standard split-CP ------------------------------------------------
def tau_standard(cal, alpha):
    """(1-alpha) quantile of S over CORRECT cal samples, rank ceil((m+1)(1-alpha))."""
    cs = sorted(r["S"] for r in cal if r["y"])
    m = len(cs)
    if m == 0:
        return float("-inf")                  # no correct cal -> accept nothing
    k = math.ceil((m + 1) * (1 - alpha))
    if k > m:
        return float("inf")                   # unbounded -> accept all
    return cs[k - 1]                          # k-th smallest (1-indexed)


def eval_standard(test, tau):
    acc = [r for r in test if r["S"] <= tau]
    nt, na = len(test), len(acc)
    nw = sum(1 for r in acc if not r["y"])
    cov = na / nt if nt else float("nan")
    jr = nw / nt if nt else float("nan")
    return cov, jr


# ---------- CRC Thm 1 --------------------------------------------------------
def tau_crc(cal, alpha):
    n = len(cal)
    if n == 0:
        return float("nan")
    denom, best = n + 1, float("nan")
    for tau in sorted({r["g"] for r in cal}, reverse=True):
        A = [r for r in cal if r["g"] >= tau]
        loss = sum(1 for r in A if not r["y"])
        if (loss + 1) / denom <= alpha:
            best = tau
        else:
            break
    return best


def eval_crc(test, tau):
    if tau != tau:
        return 0.0, 0.0
    acc = [r for r in test if r["g"] >= tau]
    nt, na = len(test), len(acc)
    nw = sum(1 for r in acc if not r["y"])
    cov = na / nt if nt else float("nan")
    jr = nw / nt if nt else float("nan")
    return cov, jr


def robustness(pool, n_cal, alpha, tau_fn, eval_fn):
    covs, jrs = [], []
    for seed in range(N_SEEDS):
        if len(pool) <= n_cal:
            continue
        rng = random.Random(seed)
        cal = rng.sample(pool, n_cal)
        cal_ids = {id(r) for r in cal}
        test = [r for r in pool if id(r) not in cal_ids]
        cov, jr = eval_fn(test, tau_fn(cal, alpha))
        covs.append(cov)
        jrs.append(jr)
    cm = statistics.mean(covs) if covs else float("nan")
    jm = statistics.mean(jrs) if jrs else float("nan")
    over = sum(1 for v in jrs if v == v and v > alpha)
    return cm, jm, over


def main():
    lines = []

    def emit(s=""):
        print(s)
        lines.append(s)

    emit("standard split-CP (accept S<=tau_std; tau_std = (1-alpha) quantile of S "
         "over CORRECT cal, rank ceil((n_cor+1)(1-alpha)))  vs  CRC Thm 1 "
         "(accept goodness>=tau; budget (loss+1)/(n_cal+1)<=alpha).")
    emit("std guarantees P(accept | correct) >= 1-alpha (coverage of the correct "
         "class); it does NOT bound the accepted-set error rate. CRC bounds "
         "E[joint_risk] <= alpha. Expect: std accepts MORE (higher coverage) but "
         "breaches the joint_risk<=alpha line often (high 超线); CRC holds the line.")

    for dom, cfg in DOMAINS.items():
        emit(f"\n## standard split-CP vs CRC - {dom}  (scorer=backtrans mean4, "
             f"n_cal={cfg['n_cal']})")
        hdr = (f"{'tier':<5}{'alpha':>6} | {'std.cov':>8}{'std.jr':>8}{'std.>a':>7}"
               f" | {'crc.cov':>8}{'crc.jr':>8}{'crc.>a':>7}")
        emit(hdr)
        emit("-" * len(hdr))
        for ftier, disp in TIERS:
            cal = _load(cfg["cal_dir"] / cfg["cal_fmt"].format(tier=ftier),
                        cfg["label"], cfg["cscale"])
            test = _load(cfg["test_dir"] / cfg["test_fmt"].format(tier=ftier),
                         cfg["label"], cfg["cscale"])
            pool = cal + test
            for alpha in ALPHAS:
                sc, sj = eval_standard(test, tau_standard(cal, alpha))
                cc, cj = eval_crc(test, tau_crc(cal, alpha))
                _rsc, _rsj, so = robustness(pool, cfg["n_cal"], alpha,
                                            tau_standard, eval_standard)
                _rcc, _rcj, co = robustness(pool, cfg["n_cal"], alpha,
                                            tau_crc, eval_crc)
                emit(f"{disp:<5}{alpha:>6.2f} | {sc:>8.3f}{sj:>8.3f}{so:>4}/{N_SEEDS}"
                     f" | {cc:>8.3f}{cj:>8.3f}{co:>4}/{N_SEEDS}")
        emit("")

    emit(f"[table note] Coverage/joint_risk are single-split (cal vs test); >a is "
         f"the count of {N_SEEDS} robustness splits with joint_risk>alpha. STANDARD "
         "split-CP controls accept|correct coverage (>=1-alpha), NOT the accepted-"
         "set error rate, so its joint_risk routinely exceeds alpha (high >a) - "
         "that is expected, not a failure. CRC trades coverage for a bounded "
         "joint_risk (low >a). They target DIFFERENT guarantees; the table shows "
         "the coverage-vs-risk-control trade, not a winner.")

    md = ROOT / "scoring/ABLATION_SCORING_CHANNELS.md"
    with open(md, "a", encoding="utf-8") as fh:
        fh.write("\n\n# Standard split-CP vs CRC (baseline arm)\n\n")
        fh.write("```\n" + "\n".join(lines).strip() + "\n```\n")
    emit(f"[appended] {md}")


if __name__ == "__main__":
    main()
