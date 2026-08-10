#!/usr/bin/env python3
"""
K1 - assemble the fusion score 0.5*(S_sc + S_bt) on cal(n=200)+test(n=150) for
BOTH domains (STL calext-200, SpaTiaL now also 200 via K0b), rerun the full CP
chain, and report new-vs-old alpha_l and the SpaTiaL D3@0.10 old/new Runs>alpha.

Goodness convention (all in [0,1]): g_bt = consistency/cscale, g_sc = 1 - S_sc,
fusion = 0.5*(g_bt + g_sc). Writes fusion scored files (consistency_score = fusion
goodness in [0,1]) to scoring/results/fusion_cp/{domain}/ for K2's table/figure
regeneration.
"""
import csv
import glob
import json
import math
import random
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CAL200 = ROOT / "scoring/results/stl_gpt52_calext/merged_cal200"
STL_SSC = [ROOT / "stl_extension/inference/gpt52_selfconsistency",
           ROOT / "stl_extension/inference/gpt52_selfconsistency_calext"]
V2 = ROOT / "scoring/results/v2/backtrans_scored"
SPA_SSC = ROOT / "scoring/results/spatial_selfconsistency"
SPA_NEW = ROOT / "scoring/results/spatial_calext"
OUT = ROOT / "scoring/results/fusion_cp"
TIERS = [("D2_B4", "D2"), ("D3_B3", "D3"), ("D4_B3", "D4")]
ALPHAS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
N_SEEDS = 100


def _jl(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


# ---- S_sc lookups -----------------------------------------------------------
def stl_ssc_by_id():
    m = {}
    for d in STL_SSC:
        for f in glob.glob(str(d / "*_sc.jsonl")):
            for r in _jl(f):
                m[r["id"]] = r["S_sc"]
    return m


def spa_ssc_by_natural():
    m = {}
    for f in glob.glob(str(SPA_SSC / "*_sc.jsonl")):
        for r in _jl(f):
            m[r["natural"]] = r["S_sc"]
    return m


# ---- assemble fusion records ------------------------------------------------
def assemble_stl(tier_f):
    ssc = stl_ssc_by_id()
    def mk(recs):
        out = []
        for r in recs:
            if r.get("consistency_score") is None or r["id"] not in ssc or r.get("is_correct") is None:
                continue
            g_bt = float(r["consistency_score"]) / 100.0
            g_sc = 1.0 - float(ssc[r["id"]])
            out.append({"id": r["id"], "y": bool(r["is_correct"]),
                        "formula": r.get("gold_stl"), "g_bt": g_bt, "g_sc": g_sc,
                        "fusion": 0.5 * (g_bt + g_sc)})
        return out
    cal = mk(_jl(CAL200 / f"reserve_scored_v2_{tier_f}.jsonl"))
    test = mk(_jl(CAL200 / f"test_scored_v2_{tier_f}.jsonl"))
    return cal, test


def assemble_spatial(tier_f):
    ssc = spa_ssc_by_natural()
    def mk_from_v2(recs):
        out = []
        for r in recs:
            nat = r.get("natural")
            if r.get("consistency_score") is None or nat not in ssc or r.get("is_correct_v2") is None:
                continue
            g_bt = float(r["consistency_score"]); g_sc = 1.0 - float(ssc[nat])
            out.append({"id": nat, "y": bool(r["is_correct_v2"]), "formula": r.get("formula"),
                        "g_bt": g_bt, "g_sc": g_sc, "fusion": 0.5 * (g_bt + g_sc)})
        return out
    cal = mk_from_v2(_jl(V2 / f"reserve_scored_v2_{tier_f}.jsonl"))   # 50 orig
    for r in _jl(SPA_NEW / f"{tier_f}_new150_scored.jsonl"):           # 150 new
        if r.get("consistency_score") is None or r.get("S_sc") is None:
            continue
        g_bt = float(r["consistency_score"]); g_sc = 1.0 - float(r["S_sc"])
        cal.append({"id": r["natural"], "y": bool(r["is_correct_v2"]), "formula": r.get("formula"),
                    "g_bt": g_bt, "g_sc": g_sc, "fusion": 0.5 * (g_bt + g_sc)})
    test = mk_from_v2(_jl(V2 / f"test_scored_v2_{tier_f}.jsonl"))
    return cal, test


# ---- CP primitives (goodness accessor selectable) ---------------------------
def alpha_l(cal, key):
    if not cal:
        return float("nan")
    gmax = max(r[key] for r in cal)
    L0 = sum(1 for r in cal if r[key] == gmax and not r["y"])
    return (L0 + 1) / (len(cal) + 1)


def tau_crc(cal, alpha, key):
    n = len(cal); denom, best = n + 1, float("nan")
    for tau in sorted({r[key] for r in cal}, reverse=True):
        loss = sum(1 for r in cal if r[key] >= tau and not r["y"])
        if (loss + 1) / denom <= alpha:
            best = tau
        else:
            break
    return best


def eval_crc(test, tau, key):
    if tau != tau:
        return 0.0, 0.0
    acc = [r for r in test if r[key] >= tau]
    nt = len(test); nw = sum(1 for r in acc if not r["y"])
    return (len(acc) / nt if nt else float("nan")), (nw / nt if nt else float("nan"))


def tau_std(cal, alpha, key):
    cs = sorted(1 - r[key] for r in cal if r["y"])   # S = 1 - goodness over correct
    m = len(cs)
    if m == 0:
        return float("-inf")
    k = math.ceil((m + 1) * (1 - alpha))
    return float("inf") if k > m else cs[k - 1]


def eval_std(test, tau_s, key):
    acc = [r for r in test if (1 - r[key]) <= tau_s]
    nt = len(test); nw = sum(1 for r in acc if not r["y"])
    return (len(acc) / nt if nt else float("nan")), (nw / nt if nt else float("nan"))


def robustness(pool, n_cal, alpha, key, arm):
    covs, jrs = [], []
    for seed in range(N_SEEDS):
        if len(pool) <= n_cal:
            continue
        rng = random.Random(seed)
        cal = rng.sample(pool, n_cal); ids = {id(r) for r in cal}
        test = [r for r in pool if id(r) not in ids]
        if arm == "crc":
            cov, jr = eval_crc(test, tau_crc(cal, alpha, key), key)
        else:
            cov, jr = eval_std(test, tau_std(cal, alpha, key), key)
        covs.append(cov); jrs.append(jr)
    jm = statistics.mean(jrs) if jrs else float("nan")
    jse = (statistics.pstdev(jrs) / len(jrs) ** 0.5) if len(jrs) > 1 else float("nan")
    cm = statistics.mean(covs) if covs else float("nan")
    cse = (statistics.pstdev(covs) / len(covs) ** 0.5) if len(covs) > 1 else float("nan")
    over = sum(1 for v in jrs if v == v and v > alpha)
    return cm, cse, jm, jse, over


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    print("=== K1: fusion 0.5*(S_sc+S_bt) CP chain, n_cal=200 both domains ===\n")
    print("--- alpha_l: OLD (S_bt only) vs NEW (fusion), per domain x tier ---")
    print(f"{'domain':<8}{'tier':<5}{'alpha_l(S_bt)':>14}{'alpha_l(fusion)':>16}")
    curves = {}
    for domain, assemble, cscale_lbl in [("STL", assemble_stl, "is_correct"),
                                         ("SpaTiaL", assemble_spatial, "is_correct_v2")]:
        (OUT / domain).mkdir(exist_ok=True)
        for tier_f, disp in TIERS:
            cal, test = assemble(tier_f)
            al_bt = alpha_l(cal, "g_bt")
            al_fu = alpha_l(cal, "fusion")
            print(f"{domain:<8}{disp:<5}{al_bt:>14.4f}{al_fu:>16.4f}")
            # write fusion scored files (consistency_score = fusion goodness in [0,1])
            for name, recs in [("reserve", cal), ("test", test)]:
                with open(OUT / domain / f"{name}_scored_v2_{tier_f}.jsonl", "w") as fh:
                    for r in recs:
                        fh.write(json.dumps({"id": r["id"], cscale_lbl: r["y"],
                                             "formula": r["formula"],
                                             "consistency_score": r["fusion"],
                                             "g_bt": r["g_bt"], "g_sc": r["g_sc"]}) + "\n")
            # CP curve on fusion (100-split), for K2
            pool = cal + test
            raw = sum(1 for r in test if not r["y"]) / len(test)
            rows = []
            for a in ALPHAS:
                cc, cj = eval_crc(test, tau_crc(cal, a, "fusion"), "fusion")
                crcov, crcse, crjr, crse, crov = robustness(pool, 200, a, "fusion", "crc")
                sc, sj = eval_std(test, tau_std(cal, a, "fusion"), "fusion")
                srcov, srcse, srjr, srse, srov = robustness(pool, 200, a, "fusion", "std")
                rows.append([a, round(al_fu, 4), round(raw, 4),
                             cc, cj, crcov, crcse, crjr, crse, crov,
                             sc, sj, srcov, srcse, srjr, srse, srov])
            with open(OUT / f"{domain}_{disp}.csv", "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["alpha", "alpha_l", "raw_error_rate",
                            "crc_single_cov", "crc_single_jr", "crc_rob_cov", "crc_rob_cov_se",
                            "crc_rob_jr", "crc_rob_se", "crc_over",
                            "split_single_cov", "split_single_jr", "split_rob_cov", "split_rob_cov_se",
                            "split_rob_jr", "split_rob_se", "split_over"])
                w.writerows(rows)
            curves[(domain, disp)] = rows

    # SpaTiaL D3@0.10 old vs new
    print("\n--- SpaTiaL D3 @ alpha=0.10: OLD (S_bt, n_cal=50) vs NEW (fusion, n_cal=200) ---")
    old = _jl_csv_row(ROOT / "scoring/results/risk_curves/SpaTiaL_D3.csv", 0.10)
    d3 = [r for r in curves[("SpaTiaL", "D3")] if abs(r[0] - 0.10) < 1e-9][0]
    print(f"  OLD  CRC: Runs>a={int(old['crc_over'])}/100  jr_mean={float(old['crc_rob_jr']):.3f}  SE={float(old['crc_rob_se']):.4f}")
    print(f"  NEW  CRC: Runs>a={d3[9]}/100  jr_mean={d3[7]:.3f}  SE={d3[8]:.4f}  cov={d3[5]:.3f}")
    print(f"[K1] fusion scored files + curves -> {OUT}")


def _jl_csv_row(path, alpha):
    for r in csv.DictReader(open(path)):
        if abs(float(r["alpha"]) - alpha) < 1e-9:
            return r
    return {}


if __name__ == "__main__":
    main()
