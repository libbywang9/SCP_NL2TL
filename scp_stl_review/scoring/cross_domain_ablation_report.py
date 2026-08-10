#!/usr/bin/env python3
"""
cross_domain_ablation_report.py - final cross-domain scoring-channel ablation.

Rank-based AUROC (Mann-Whitney, average ranks; positive class = correct-label,
goodness = per-record consistency, higher => more likely correct). Two domains,
three channels each, plus two fusion rows:

  STL     (label is_correct):     backtrans_mean4 / directjudge_mean4 / singleq
  SpaTiaL (label is_correct_v2):  backtrans_mean4 / directjudge_mean4 / singleq
  fusion_mean : goodness = mean of the 3 channel goodnesses
  fusion_max  : fusion by max-S = min goodness (any channel's alarm dominates)

goodness(rec) = consistency_score if present else (1 - S)  [directjudge skips ->
1 - 1.0 = 0.0, correctly flagged]. AUROC is invariant to the STL[0,100] vs
SpaTiaL[0,1] scale difference, but the SpaTiaL categorical labels quantize
consistency to 0.125 steps -> ties, so SpaTiaL AUROC is NOT directly comparable
to STL's near-continuous scores (footnoted).

Emits deliverables 1-4 and writes scoring/ABLATION_SCORING_CHANNELS.md.
"""

import json
import os
import random
import statistics
from collections import Counter

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def R(*p):
    return os.path.join(ROOT, *p)


# domain -> channel -> (dir, filename_fmt), label field, tier list (file, display)
DOMAINS = {
    "STL": {
        "label": "is_correct",
        "tiers": [("D2", "D2"), ("D3", "D3"), ("D4", "D4")],
        "file_fmt": "{split}_{tier}.jsonl",
        "channels": {
            "backtrans_mean4": R("scoring/results/stl_gpt52/backtrans_scored"),
            "directjudge_mean4": R("scoring/results/stl_gpt52_directjudge"),
            "singleq": R("scoring/results/stl_gpt52_singleq"),
        },
        "join": "id",
    },
    "SpaTiaL": {
        "label": "is_correct_v2",
        "tiers": [("D2_B4", "D2"), ("D3_B3", "D3"), ("D4_B3", "D4")],
        "file_fmt": "{split}_scored_v2_{tier}.jsonl",
        "channels": {
            "backtrans_mean4": R("scoring/results/v2/backtrans_scored"),
            "directjudge_mean4": R("scoring/results/spatial_directjudge"),
            "singleq": R("scoring/results/spatial_singleq"),
        },
        "join": "index",
    },
}
CHANNELS = ["backtrans_mean4", "directjudge_mean4", "singleq"]
SPLITS = ["test", "reserve"]

# STL-only extra signal channels (patient = stl_gpt52), joined by id to the STL
# rows. S_emb: embedding cosine (goodness = cosine). S_sc: self-consistency
# (goodness = 1 - S_sc). S_conf (logprob) intentionally omitted (not captured).
STL_EXTRA = {
    "S_emb": (R("scoring/results/stl_gpt52_emb"), "{split}_{tier}.jsonl", "cosine"),
    "S_sc": (R("stl_extension/inference/gpt52_selfconsistency"), "{split}_{tier}_sc.jsonl", "S_sc"),
}
# SpaTiaL extra channels, joined by `natural`. S_emb: cosine. S_sc: 1 - S_sc.
SPATIAL_EXTRA = {
    "S_emb": (R("scoring/results/spatial_emb"), "{split}_scored_v2_{tier}.jsonl", "cosine"),
    "S_sc": (R("scoring/results/spatial_selfconsistency"), "{split}_{tier}_sc.jsonl", "S_sc"),
}


def _load(dir_path, fmt, split, tier):
    path = os.path.join(dir_path, fmt.format(split=split, tier=tier))
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def goodness(rec, cscale):
    """Normalize every channel to goodness in [0,1] (higher = more likely correct).
    cscale divides `consistency_score` (100 for STL's 0-100 mean, 1 for SpaTiaL's
    0-1). The singleq channel's own `singleq_consistency_score` (0-100) is
    preferred when present - STL singleq records also carry a stale backtrans
    `consistency_score` (copied from the source), which must NOT be used."""
    if rec is None:
        return None
    sq = rec.get("singleq_consistency_score")
    if sq is not None:
        return float(sq) / 100.0
    g = rec.get("consistency_score")
    if g is not None:
        return float(g) / cscale
    s = rec.get("S")           # directjudge skips: consistency None, S=1.0 -> 0.0
    if s is not None:
        return 1.0 - float(s)
    return None


def auroc(pairs):
    """pairs: (goodness, is_correct_bool). Rank-based, average ranks."""
    pos = [s for s, y in pairs if y]
    neg = [s for s, y in pairs if not y]
    if not pos or not neg:
        return float("nan")
    vals = sorted(s for s, _ in pairs)
    n = len(vals)
    rank = {}
    i = 0
    while i < n:
        j = i
        while j < n and vals[j] == vals[i]:
            j += 1
        rank[vals[i]] = (i + 1 + j) / 2.0
        i = j
    Rsum = sum(rank[s] for s, y in pairs if y)
    npos, nneg = len(pos), len(neg)
    U = Rsum - npos * (npos + 1) / 2.0
    return U / (npos * nneg)


def bootstrap_ci(pairs, B=2000, seed=42):
    if not pairs:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    n = len(pairs)
    aus = []
    for _ in range(B):
        sample = [pairs[rng.randrange(n)] for _ in range(n)]
        a = auroc(sample)
        if a == a:  # not nan
            aus.append(a)
    if not aus:
        return (float("nan"), float("nan"))
    aus.sort()
    lo = aus[int(0.025 * len(aus))]
    hi = aus[int(0.975 * len(aus)) - 1] if int(0.975 * len(aus)) > 0 else aus[-1]
    return (lo, hi)


def build_domain(domain):
    """Return {display_tier: [ {label, g:{channel:goodness}, rec:{channel:rec}} ]}."""
    spec = DOMAINS[domain]
    cscale = 100.0 if domain == "STL" else 1.0   # STL consistency is 0-100
    out = {disp: [] for _f, disp in spec["tiers"]}
    for file_tier, disp in spec["tiers"]:
        # gather per channel across splits, aligned
        per_channel = {}
        for ch in CHANNELS:
            recs = []
            for split in SPLITS:
                recs.extend(_load(spec["channels"][ch], spec["file_fmt"], split, file_tier))
            per_channel[ch] = recs
        base = per_channel["backtrans_mean4"]
        if spec["join"] == "id":
            index = {ch: {r["id"]: r for r in per_channel[ch]} for ch in CHANNELS}
            for r in base:
                key = r["id"]
                triple = {ch: index[ch].get(key) for ch in CHANNELS}
                lbl = bool(r.get(spec["label"]))
                out[disp].append({
                    "label": lbl,
                    "g": {ch: goodness(triple[ch], cscale) for ch in CHANNELS},
                    "rec": triple,
                })
        else:  # index alignment; assert same 'natural'
            n = len(base)
            for ch in CHANNELS:
                assert len(per_channel[ch]) == n, f"{domain}/{file_tier}/{ch} len mismatch"
            for i in range(n):
                triple = {ch: per_channel[ch][i] for ch in CHANNELS}
                nats = {triple[ch].get("natural") for ch in CHANNELS}
                assert len(nats) == 1, f"{domain}/{file_tier} idx {i} natural misalignment"
                lbl = bool(base[i].get(spec["label"]))
                out[disp].append({
                    "label": lbl,
                    "g": {ch: goodness(triple[ch], cscale) for ch in CHANNELS},
                    "rec": triple,
                })
    return out


def augment_stl_extra(stl_rows_by_tier):
    """Attach S_emb and S_sc goodness to each STL row, joined by id. S_emb goodness
    = cosine; S_sc goodness = 1 - S_sc. Missing id -> None (dropped from that row's
    channel pairs)."""
    for _ft, disp in DOMAINS["STL"]["tiers"]:
        # build id -> goodness maps per extra channel
        maps = {}
        for name, (dir_path, fmt, field) in STL_EXTRA.items():
            m = {}
            for split in SPLITS:
                for r in _load(dir_path, fmt, split, disp):
                    v = r.get(field)
                    if v is None:
                        g = None
                    elif name == "S_sc":
                        g = 1.0 - float(v)
                    else:                       # S_emb: goodness = cosine
                        g = float(v)
                    m[r["id"]] = g
            maps[name] = m
        for row in stl_rows_by_tier[disp]:
            rid = row["rec"]["backtrans_mean4"]["id"]
            for name in STL_EXTRA:
                row["g"][name] = maps[name].get(rid)


def augment_spatial_extra(rows_by_tier):
    """Attach SpaTiaL S_emb (cosine) and S_sc (1 - S_sc) goodness to each row,
    joined by `natural`."""
    for file_tier, disp in DOMAINS["SpaTiaL"]["tiers"]:
        maps = {}
        for name, (dir_path, fmt, field) in SPATIAL_EXTRA.items():
            m = {}
            for split in SPLITS:
                for r in _load(dir_path, fmt, split, file_tier):
                    v = r.get(field)
                    if v is None:
                        g = None
                    elif name == "S_sc":
                        g = 1.0 - float(v)
                    else:
                        g = float(v)
                    m[r.get("natural")] = g
            maps[name] = m
        for row in rows_by_tier[disp]:
            nat = row["rec"]["backtrans_mean4"].get("natural")
            for name in SPATIAL_EXTRA:
                row["g"][name] = maps[name].get(nat)


def fused_goodness(row, mode, channels=None):
    chs = channels if channels is not None else CHANNELS
    gs = [row["g"][ch] for ch in chs if row["g"].get(ch) is not None]
    if not gs:
        return None
    if mode == "mean":
        return sum(gs) / len(gs)
    if mode == "max":       # fusion by max-S = min goodness
        return min(gs)
    raise ValueError(mode)


def channel_pairs(rows, ch):
    return [(row["g"][ch], row["label"]) for row in rows if row["g"][ch] is not None]


def fusion_pairs(rows, mode):
    return [(fused_goodness(row, mode), row["label"]) for row in rows
            if fused_goodness(row, mode) is not None]


def ext_pairs(rows, spec):
    """spec = ('chan', name) or ('fus', [channels], mode)."""
    if spec[0] == "chan":
        ch = spec[1]
        return [(row["g"].get(ch), row["label"]) for row in rows
                if row["g"].get(ch) is not None]
    _, chans, mode = spec
    out = []
    for row in rows:
        g = fused_goodness(row, mode, chans)
        if g is not None:
            out.append((g, row["label"]))
    return out


# STL extended table: original judge channels + fusions + the two new signals +
# the orthogonal self-consistency x back-translation fusion.
EXT_ROWS = [
    ("backtrans_mean4 (S_bt)", ("chan", "backtrans_mean4")),
    ("directjudge_mean4", ("chan", "directjudge_mean4")),
    ("singleq", ("chan", "singleq")),
    ("fusion_mean [3 judge]", ("fus", CHANNELS, "mean")),
    ("fusion_max [3 judge]", ("fus", CHANNELS, "max")),
    ("S_emb (embedding)", ("chan", "S_emb")),
    ("S_sc (self-consist.)", ("chan", "S_sc")),
    ("½(S_sc+S_bt)", ("fus", ["S_sc", "backtrans_mean4"], "mean")),
]


ROW_ORDER = CHANNELS + ["fusion_mean", "fusion_max"]


def auroc_row(rows_by_tier, tiers, key):
    cells = {}
    allrows = [r for _t, d in tiers for r in rows_by_tier[d]]
    for _ft, disp in tiers:
        rows = rows_by_tier[disp]
        if key in CHANNELS:
            p = channel_pairs(rows, key)
        else:
            p = fusion_pairs(rows, key.split("_")[1])
        cells[disp] = auroc(p)
    if key in CHANNELS:
        pall = channel_pairs(allrows, key)
    else:
        pall = fusion_pairs(allrows, key.split("_")[1])
    cells["all"] = auroc(pall)
    return cells


def fmt(x):
    return f"{x:.3f}" if x == x else "  nan"


def main():
    data = {d: build_domain(d) for d in DOMAINS}
    lines = []  # markdown accumulator

    def emit(s=""):
        print(s)
        lines.append(s)

    # ============================================================= 1 + 4 tables
    for domain in ["STL", "SpaTiaL"]:
        tiers = DOMAINS[domain]["tiers"]
        rows_by_tier = data[domain]
        emit(f"\n## {domain} three-way + fusion AUROC (rank-based)")
        hdr = f"{'channel':<20}" + "".join(f"{d:>8}" for _f, d in tiers) + f"{'all':>8}"
        emit(hdr)
        emit("-" * len(hdr))
        for key in ROW_ORDER:
            c = auroc_row(rows_by_tier, tiers, key)
            emit(f"{key:<20}" + "".join(fmt(c[d]) .rjust(8) for _f, d in tiers)
                 + fmt(c["all"]).rjust(8))
        # D2 bootstrap CI per channel + fusion
        emit(f"\n{domain} D2 bootstrap 95% CI (2000 resamples, seed 42):")
        d2 = tiers[0][1]
        n_neg = sum(1 for r in rows_by_tier[d2] if not r["label"])
        n_pos = sum(1 for r in rows_by_tier[d2] if r["label"])
        emit(f"  D2 composition: {n_pos} correct / {n_neg} error")
        for key in ROW_ORDER:
            if key in CHANNELS:
                p = channel_pairs(rows_by_tier[d2], key)
            else:
                p = fusion_pairs(rows_by_tier[d2], key.split("_")[1])
            lo, hi = bootstrap_ci(p)
            emit(f"  {key:<20} AUROC={fmt(auroc(p))}  95% CI [{fmt(lo)}, {fmt(hi)}]")

    emit("\n[footnote] SpaTiaL uses 4 categorical dims x {0,0.5,1} -> consistency "
         "quantized to 0.125 steps (heavy ties); STL uses mean of 4 x [0,100] "
         "(near-continuous). SpaTiaL and STL AUROC are therefore NOT directly "
         "comparable in magnitude - compare channel-RANKING within a domain.")

    # -------- STL extended signal channels (S_emb, S_sc + orthogonal fusion) ---
    augment_stl_extra(data["STL"])
    tiers = DOMAINS["STL"]["tiers"]
    rbt = data["STL"]
    allrows = [r for _t, d in tiers for r in rbt[d]]
    emit("\n## STL extended signal channels (patient=stl_gpt52; +S_emb, +S_sc)")
    hdr = f"{'channel':<24}" + "".join(f"{d:>8}" for _f, d in tiers) + f"{'all':>8}"
    emit(hdr)
    emit("-" * len(hdr))
    for name, spec in EXT_ROWS:
        cells = [auroc(ext_pairs(rbt[d], spec)) for _f, d in tiers]
        allc = auroc(ext_pairs(allrows, spec))
        emit(f"{name:<24}" + "".join(fmt(c).rjust(8) for c in cells) + fmt(allc).rjust(8))
    emit("\n[S_sc definition revision] S_sc now uses the shared sc_common "
         "definition (mode over non-None canonical keys only; each parse-fail an "
         "independent outcome; all-fail -> S_sc=1.0), identical across STL and "
         "SpaTiaL. Re-verified no-op for STL: 0/600 records changed vs the prior "
         "value (S_sc_v1 kept on disk for audit), so these rows are unchanged.")
    emit("\n[note] S_conf (token-logprob confidence) omitted: gpt-5.2 supports "
         "logprobs but they were not captured in the landed inference, and a "
         "re-run was declined. S_sc (self-consistency, k=5 @ temp=1.0) and S_emb "
         "(all-mpnet-base-v2 cosine) are the intrinsic/embedding signals. "
         "½(S_sc+S_bt) tests whether an intrinsic (sampling) signal and "
         "an extrinsic (judge) signal, being orthogonal, fuse to beat either.")

    # -------- SpaTiaL extended signal channels (S_emb, S_sc + orthogonal fusion) --
    augment_spatial_extra(data["SpaTiaL"])
    sp_tiers = DOMAINS["SpaTiaL"]["tiers"]
    sp = data["SpaTiaL"]
    sp_all = [r for _t, d in sp_tiers for r in sp[d]]
    emit("\n## SpaTiaL extended signal channels (patient=finetuned LLaMA; +S_emb, +S_sc)")
    hdr = f"{'channel':<24}" + "".join(f"{d:>8}" for _f, d in sp_tiers) + f"{'all':>8}"
    emit(hdr)
    emit("-" * len(hdr))
    for name, spec in EXT_ROWS:
        cells = [auroc(ext_pairs(sp[d], spec)) for _f, d in sp_tiers]
        allc = auroc(ext_pairs(sp_all, spec))
        emit(f"{name:<24}" + "".join(fmt(c).rjust(8) for c in cells) + fmt(allc).rjust(8))
    # D2 bootstrap CI for the fusion vs best single, on the low-negative D2
    emit("\nSpaTiaL D2 bootstrap 95% CI (2000, seed 42) for the key rows:")
    for name, spec in EXT_ROWS:
        if name in ("backtrans_mean4 (S_bt)", "S_sc (self-consist.)",
                    "½(S_sc+S_bt)"):
            p = ext_pairs(sp["D2"], spec)
            lo, hi = bootstrap_ci(p)
            emit(f"  {name:<24} AUROC={fmt(auroc(p))}  95% CI [{fmt(lo)}, {fmt(hi)}]")
    emit("\n[cross-domain fusion verdict] ½(S_sc+S_bt) vs the best single "
         "channel, in BOTH domains, tests whether the orthogonal intrinsic+extrinsic "
         "gain reproduces across domains (see the 'all' column of each extended table).")

    # ============================================================= 2 correct-S by tier
    emit("\n## 2. correct-group mean S by tier: directjudge vs backtrans "
         "(mirror hypothesis: bt hurt on deep, direct clean on deep)")
    for domain in ["STL", "SpaTiaL"]:
        tiers = DOMAINS[domain]["tiers"]
        emit(f"\n{domain}:")
        emit(f"{'tier':<6}{'S.correct direct':>18}{'S.correct bt':>16}{'delta(dir-bt)':>16}{'n_correct':>11}")
        for _ft, disp in tiers:
            rows = [r for r in data[domain][disp] if r["label"]]
            sd = [1 - r["g"]["directjudge_mean4"] for r in rows if r["g"]["directjudge_mean4"] is not None]
            sb = [1 - r["g"]["backtrans_mean4"] for r in rows if r["g"]["backtrans_mean4"] is not None]
            md = statistics.mean(sd) if sd else float("nan")
            mb = statistics.mean(sb) if sb else float("nan")
            emit(f"{disp:<6}{md:>18.4f}{mb:>16.4f}{md-mb:>+16.4f}{len(rows):>11}")

    # ============================================================= 3 both-blind errors
    emit("\n## 3. both-channels-blind errors (directjudge S < 0.1 AND backtrans S < 0.1)")
    for domain in ["STL", "SpaTiaL"]:
        tiers = DOMAINS[domain]["tiers"]
        emit(f"\n{domain}:")
        blind = []
        n_err = 0
        for _ft, disp in tiers:
            for r in data[domain][disp]:
                if r["label"]:
                    continue
                n_err += 1
                gd = r["g"]["directjudge_mean4"]
                gb = r["g"]["backtrans_mean4"]
                if gd is None or gb is None:
                    continue
                if (1 - gd) < 0.1 and (1 - gb) < 0.1:
                    blind.append((disp, r))
        emit(f"  both-blind: {len(blind)} / {n_err} errors "
             f"({100*len(blind)/n_err:.1f}%)" if n_err else "  no errors")
        # error type distribution (SpaTiaL: error_categories; STL: none -> tier)
        if domain == "SpaTiaL":
            c = Counter()
            for _disp, r in blind:
                ec = r["rec"]["backtrans_mean4"].get("error_categories")
                sig = ",".join(ec) if isinstance(ec, list) else str(ec)
                c[sig] += 1
            for sig, k in c.most_common():
                emit(f"    {k:>3}  {sig}")
        else:
            c = Counter(disp for disp, _r in blind)
            for disp, k in sorted(c.items()):
                emit(f"    {k:>3}  tier {disp}")

    # ============================================================= write .md
    md_path = R("scoring", "ABLATION_SCORING_CHANNELS.md")
    with open(md_path, "w", encoding="utf-8") as fh:
        fh.write("# Scoring-channel ablation: back-translation vs direct-judge vs single-question\n\n")
        fh.write("Cross-domain (STL, SpaTiaL). Rank-based AUROC, positive class = "
                 "correct label, goodness = per-record consistency (higher = more "
                 "likely correct). Generated by `cross_domain_ablation_report.py`.\n\n")
        fh.write("```\n" + "\n".join(lines).strip() + "\n```\n")
    emit(f"\n[wrote] {md_path}")


if __name__ == "__main__":
    main()
