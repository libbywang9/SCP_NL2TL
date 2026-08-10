#!/usr/bin/env python3
"""
J0 - OOD pre-gate infrastructure + ID smoke (STL).

Input-side gate on NL instructions (reuses the S_emb model all-mpnet-base-v2,
unit-normalised embeddings). kNN nonconformity: D(x) = mean distance (cosine) to
the k=10 nearest CALIBRATION points; calibration D uses leave-one-out (other 199
same-tier cal points), test D uses all 200. Conformal p-value:
    p(x) = (1 + #{ D_i >= D(x) }) / (n+1),  n = 200 (same-tier cal)
Gate at delta=0.05: reject (flag OOD) iff p < delta.

Smoke: STL D2/D3/D4 ID test sets -> p-value decile histograms (expected ~uniform;
a strong deviation is reported, not smoothed over).

Cal/test NL from scoring/results/stl_gpt52_calext/merged_cal200/ (n_cal=200).
Artifacts (for J1): scoring/results/ood/{tier}_{cal,test}.npz  (D and p arrays).
Usage: python ood_gate.py --smoke
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

ROOT = Path(".")
CAL200 = ROOT / "scoring/results/stl_gpt52_calext/merged_cal200"
OUT = ROOT / "scoring/results/ood"
MODEL_NAME = "sentence-transformers/all-mpnet-base-v2"
TIERS = [("D2_B4", "D2"), ("D3_B3", "D3"), ("D4_B3", "D4")]
K = 10
DELTA = 0.05


def load_nl(split, tf):
    return [json.loads(l)["eval_nl"] for l in
            (CAL200 / f"{split}_scored_v2_{tf}.jsonl").read_text().splitlines() if l.strip()]


def knn_mean_dist(query, ref, k, drop_self=False):
    """cosine distance (1 - cos) from each query row to its k nearest ref rows.
    Vectors are unit-normalised so cos = dot. drop_self excludes the identical
    index (LOO when query is ref)."""
    sim = query @ ref.T                      # (nq, nr)
    dist = 1.0 - sim
    if drop_self:
        np.fill_diagonal(dist, np.inf)
    part = np.partition(dist, k, axis=1)[:, :k]
    # Hardening (not a numerical fix): at n=200,k=10 a single LOO inf cannot reach
    # the top-k, so this never fires today; it guards a future k-increase or
    # cal-set shrinkage where a self-distance inf could leak into the mean.
    assert not np.isinf(part).any(), "inf leaked into top-k"
    return part.mean(axis=1)


def p_values(cal_D, test_D):
    n = len(cal_D)
    # p(x) = (1 + #{cal_D_i >= D(x)}) / (n+1)
    return (1 + (cal_D[None, :] >= test_D[:, None]).sum(axis=1)) / (n + 1)


def run(smoke=True):
    OUT.mkdir(parents=True, exist_ok=True)
    model = SentenceTransformer(MODEL_NAME)
    print(f"[ood] model={MODEL_NAME} device={model.device}")
    hist_all = {}
    for tf, disp in TIERS:
        cal_nl, test_nl = load_nl("reserve", tf), load_nl("test", tf)
        emb = model.encode(cal_nl + test_nl, convert_to_numpy=True,
                           normalize_embeddings=True, show_progress_bar=False)
        cal, test = emb[:len(cal_nl)], emb[len(cal_nl):]
        cal_D = knn_mean_dist(cal, cal, K, drop_self=True)
        test_D = knn_mean_dist(test, cal, K)
        test_p = p_values(cal_D, test_D)
        np.savez(OUT / f"{disp}_id.npz", cal_D=cal_D, test_D=test_D, test_p=test_p)
        # decile histogram of test p-values
        h, _ = np.histogram(test_p, bins=np.linspace(0, 1, 11))
        hist_all[disp] = (h, test_p)
        rej = (test_p < DELTA).mean()
        print(f"\n[{disp}] n_cal={len(cal_nl)} n_test={len(test_nl)}  "
              f"ID reject rate P(p<{DELTA})={rej:.3f} (target ~{DELTA})")
        print(f"  decile histogram of ID test p-values (expected ~uniform "
              f"{len(test_nl)/10:.0f}/bin):")
        bars = "  ".join(f"{lo/10:.1f}-{(lo+1)/10:.1f}:{c}" for lo, c in enumerate(h))
        print("   " + bars)
    # simple uniformity read: chi-square vs uniform
    print("\n[uniformity check] chi-square of decile counts vs uniform:")
    for disp, (h, _p) in hist_all.items():
        exp = h.sum() / 10.0
        chi = float(((h - exp) ** 2 / exp).sum())
        # 9 dof, 0.05 crit ~ 16.9
        flag = "  <-- DEVIATES (chi2>16.9, p<0.05)" if chi > 16.9 else "  ok (~uniform)"
        print(f"  {disp}: chi2={chi:.1f} (9 dof){flag}")
    print(f"\n[smoke] artifacts -> {OUT}. Review histograms before J1.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true",
                    help="alias for --stage smoke (ID-only p-value calibration)")
    ap.add_argument("--stage", choices=["smoke", "contamination"], default=None,
                    help="smoke = ID calibration (J0); contamination = J1 (reuses "
                         "this skeleton, not yet implemented)")
    args = ap.parse_args()
    stage = args.stage or ("smoke" if args.smoke else "smoke")
    if stage == "contamination":
        raise SystemExit("[ood] --stage contamination (J1) not implemented yet; "
                         "J0 smoke must be interpreted first.")
    run(smoke=True)


if __name__ == "__main__":
    main()
