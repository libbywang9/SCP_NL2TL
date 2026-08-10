#!/usr/bin/env python3
"""
run_gpt_inference.py - GPT few-shot NL -> STL inference (second verified model).

Model: gpt-5.2-2025-12-11 (pinned, dated version; no floating alias).

Role separation (recorded in meta.json): gpt-5.2 serves TWO roles in this
project -- (a) here it does NL -> STL inference; (b) in scoring it does STL -> NL
back-translation. The two directions are opposite, so this is NOT a
self-evaluation loop. The consistency judge is fixed at gpt-5.4-2026-03-05, so
the scoring roles stay separated.

Output schema is identical to run_t5_inference.py:
    inference/gpt52/{split}_{tier}_pred.jsonl
    fields: id / tier / split / eval_nl / gold_stl / pred_stl_raw  (+ meta.json)

Usage (nntli env):
    python run_gpt_inference.py --build-fewshot
    python run_gpt_inference.py --smoke        # 50 stratified test records, scored
    python run_gpt_inference.py --full-run     # all test+reserve (not used yet)
"""

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, ".")
import config  # noqa: E402
import sc_common  # noqa: E402  (shared unified S_sc definition)
import stl_parser  # noqa: E402
from pred_cleanup import strip_formatting  # noqa: E402  (shared cleanup)
# reuse the scoring script's API retry + temperature-rejection detector
from run_backtranslation_scoring_stl import call_with_retry, _is_temperature_rejection  # noqa: E402

from openai import OpenAI  # noqa: E402

MODEL = "gpt-5.2-2025-12-11"
PROMPT_VERSION = "stl_nl2stl_fewshot_v2"

HERE = Path(__file__).resolve().parent
SPLITS_DIR = HERE / "splits"
FEWSHOT_PATH = HERE / "inference_fewshot.json"
OUT_DIR = HERE / "inference" / "gpt52"
META_PATH = OUT_DIR / "meta.json"

SMOKE_SEED = 20260718
SMOKE_PLAN = [("D2", 15), ("D3", 15), ("D4", 20)]   # test split, 50 total

# --- self-consistency ablation (S_sc) --------------------------------------- #
# For each test+reserve record, sample k predictions at temperature=1.0 (all else
# unchanged), canonicalize each, and set S_sc = 1 - (mode canonical proportion).
# Parse failures form their own bucket (a consistently-unparseable output is low
# dispersion, not high). The label for AUROC stays the temperature=0 is_correct;
# S_sc is an alternative confidence signal for that same deterministic prediction.
SC_K = 5
SC_TEMP = 1.0
SC_OUT_DIR = HERE / "inference" / "gpt52_selfconsistency"
SC_META_PATH = SC_OUT_DIR / "meta.json"
SC_SMOKE_SEED = 20260721
SC_SMOKE_PLAN = [("D2", 7), ("D3", 7), ("D4", 6)]   # test split, 20 total

SYSTEM = (
    "You translate English instructions into Signal Temporal Logic (STL). "
    "Operators: until / finally / globally (each may carry a time interval "
    '[a,b] where b can be "infinite"), and / or / imply / equal / negation. '
    "Atomic propositions appear as placeholders prop_1, prop_2, ... Output ONLY "
    "the STL formula in fully parenthesized in-order word-operator form, exactly "
    "like the examples. No explanation, no extra text."
)


# --------------------------------------------------------------------------- #
# Few-shot construction
# --------------------------------------------------------------------------- #
def _has(r, tok):
    return tok in r["stl_tokens"]


# 20 deterministic slots. Each: AP bucket + optional feature requirement.
# Operator coverage is pinned on feasible AP buckets (all 8 operators); interval
# on the common AP=3/4 buckets (>=4); one infinite. v2 adds 3 slots for the
# high-frequency "top-level globally wrapping a conditional" convention
# (globally ( ... imply ... )) at AP=2/3/4, since v1 taught it to no demo and
# the model systematically dropped the wrapper. To keep 20: -1 AP=3 no-feature,
# -1 AP>=5, -1 AP=4 no-feature. Resulting distribution:
# AP=1 x2, AP=2 x5, AP=3 x6, AP=4 x4, AP>=5 x3.
def _ap_pred(bucket):
    if bucket == ">=5":
        return lambda r: r["n_ap"] >= 5
    n = int(bucket)
    return lambda r: r["n_ap"] == n


SLOT_SPECS = [
    ("1", "op:globally"), ("1", "op:finally"),
    ("2", "op:until"), ("2", "op:or"), ("2", "op:negation"), ("2", "op:equal"),
    ("2", "ggimply"),                                          # v2 new
    ("3", "op:and"), ("3", "op:imply"), ("3", "interval"), ("3", "interval"),
    ("3", "infinite"), ("3", "ggimply"),                       # v2 new (replaces None)
    ("4", "interval"), ("4", None), ("4", None), ("4", "ggimply"),  # v2 new (replaces a None)
    (">=5", None), (">=5", None), (">=5", None),               # v2: was x4, now x3
]


def _feature_pred(feature):
    if feature is None:
        return lambda r: True
    if feature == "interval":
        return lambda r: r["has_interval"]
    if feature == "infinite":
        return lambda r: r["has_infinite"]
    if feature == "ggimply":
        # top-level globally wrapping a conditional: tokens start with globally
        # and contain imply (the NL2TL "if/then/whenever -> globally(...)" convention)
        return lambda r: (r["stl_tokens"] and r["stl_tokens"][0] == "globally"
                          and "imply" in r["stl_tokens"])
    if feature.startswith("op:"):
        op = feature.split(":", 1)[1]
        return lambda r: _has(r, op)
    raise ValueError(feature)


def build_fewshot():
    records = []
    for path in sorted(SPLITS_DIR.glob("train_*_STL.jsonl")):
        for line in path.read_text().splitlines():
            if line.strip():
                records.append(json.loads(line))
    records.sort(key=lambda r: r["id"])

    demos = []
    used = set()
    for bucket, feature in SLOT_SPECS:
        ap_ok = _ap_pred(bucket)
        feat_ok = _feature_pred(feature)
        chosen = None
        relaxed = False
        # strict: AP + feature
        for r in records:
            if r["id"] not in used and ap_ok(r) and feat_ok(r):
                chosen = r
                break
        # relax: AP only (report)
        if chosen is None:
            relaxed = True
            for r in records:
                if r["id"] not in used and ap_ok(r):
                    chosen = r
                    break
        if chosen is None:
            raise SystemExit(f"no train record for slot AP={bucket} feature={feature}")
        used.add(chosen["id"])
        if relaxed:
            print(f"  [RELAXED] slot AP={bucket} feature={feature}: "
                  f"feature dropped (no strict match)")
        canon = stl_parser.ast_to_string(stl_parser.parse(chosen["stl_tokens"]))
        demos.append({
            "id": chosen["id"], "tier": chosen["tier"],
            "ap_bucket": bucket, "feature": feature,
            "selection_predicate": (f"n_ap {'>=5' if bucket=='>=5' else '=='+bucket}"
                                    + (f" AND {feature}" if feature else "")
                                    + (" [RELAXED to AP-only]" if relaxed else "")),
            "n_ap": chosen["n_ap"], "has_interval": chosen["has_interval"],
            "has_infinite": chosen["has_infinite"],
            "stl": canon, "nl": chosen["paraphrases"][0],
        })

    # aggregate coverage check
    ops = {"until", "finally", "globally", "and", "or", "imply", "equal", "negation"}
    covered = set()
    n_interval = n_infinite = 0
    ap_hist = {}
    for d in demos:
        toks = stl_parser.tokenize(d["stl"])
        covered |= (ops & set(toks))
        n_interval += int(d["has_interval"])
        n_infinite += int(d["has_infinite"])
        b = ">=5" if d["n_ap"] >= 5 else str(d["n_ap"])
        ap_hist[b] = ap_hist.get(b, 0) + 1
    missing = ops - covered

    payload = {
        "seed_note": "deterministic first-by-id per slot; not RNG-seeded",
        "stl_form_note": "each demo's STL is the canonical fully-parenthesized "
                         "in-order word-operator form (normalized via "
                         "stl_parser.ast_to_string), matching the model output "
                         "format requested in the system prompt",
        "prompt_version": PROMPT_VERSION,
        "n_demos": len(demos),
        "ap_distribution": ap_hist,
        "operators_covered": sorted(covered),
        "operators_missing": sorted(missing),
        "n_with_interval": n_interval,
        "n_with_infinite": n_infinite,
        "demos": demos,
    }
    FEWSHOT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2))

    print(f"[fewshot] wrote {FEWSHOT_PATH}  ({len(demos)} demos)")
    print(f"  AP distribution: {ap_hist}")
    print(f"  operators covered: {sorted(covered)}  missing: {sorted(missing)}")
    print(f"  with interval: {n_interval}   with infinite: {n_infinite}")
    print("  --- 20 demos (id | STL) ---")
    for i, d in enumerate(demos, 1):
        print(f"  {i:>2}. [{d['id']} AP={d['n_ap']} {d['feature'] or '-'}] {d['stl']}")
    if missing:
        print(f"  WARNING: operators not covered: {sorted(missing)}")
    return demos


def load_fewshot():
    if not FEWSHOT_PATH.exists():
        raise SystemExit("inference_fewshot.json missing; run --build-fewshot first")
    return json.loads(FEWSHOT_PATH.read_text())["demos"]


# --------------------------------------------------------------------------- #
# Inference (temperature=0 with graceful fallback)
# --------------------------------------------------------------------------- #
_INFER_TEMP = 0.0
INFER_TEMP_EFFECTIVE = "0.0 (requested; not yet probed)"


def probe_temperature(client):
    """Send one dummy request (outside the few-shot) to decide whether
    temperature=0 is accepted. Fixes _INFER_TEMP / INFER_TEMP_EFFECTIVE for the
    WHOLE run, so no mid-run switching happens (mod 2)."""
    global _INFER_TEMP, INFER_TEMP_EFFECTIVE
    dummy = [{"role": "system", "content": SYSTEM},
             {"role": "user", "content": "prop_1 happens."}]
    try:
        client.chat.completions.create(model=MODEL, timeout=90,
                                       temperature=0.0, messages=dummy)
        _INFER_TEMP = 0.0
        INFER_TEMP_EFFECTIVE = "0.0"
    except Exception as exc:
        if _is_temperature_rejection(exc):
            _INFER_TEMP = None
            INFER_TEMP_EFFECTIVE = "default/unset (temperature=0 rejected by model)"
        else:
            raise
    print(f"[probe] temp_effective = {INFER_TEMP_EFFECTIVE}")
    return INFER_TEMP_EFFECTIVE


def _infer_create(client, messages):
    # temperature is fixed by probe_temperature(); no mid-run switching
    kwargs = dict(model=MODEL, timeout=90, messages=messages)
    if _INFER_TEMP is not None:
        kwargs["temperature"] = _INFER_TEMP
    return client.chat.completions.create(**kwargs)


def _messages(demos, nl):
    msgs = [{"role": "system", "content": SYSTEM}]
    for d in demos:
        msgs.append({"role": "user", "content": d["nl"]})
        msgs.append({"role": "assistant", "content": d["stl"]})
    msgs.append({"role": "user", "content": nl})
    return msgs


def infer_one(client, demos, nl):
    resp = call_with_retry(_infer_create, client, _messages(demos, nl))
    return resp.choices[0].message.content.strip()


# --------------------------------------------------------------------------- #
# Self-consistency sampling (temperature=1.0)
# --------------------------------------------------------------------------- #
from collections import Counter  # noqa: E402

_SC_TEMP = SC_TEMP
SC_TEMP_EFFECTIVE = "1.0 (requested; not yet probed)"


def _sc_create(client, messages):
    """Single sample at temperature=1.0; if the model rejects temperature, fall
    back to default (and SC_TEMP_EFFECTIVE records it - the smoke will reveal if
    that collapses sampling diversity to zero)."""
    global _SC_TEMP, SC_TEMP_EFFECTIVE
    kwargs = dict(model=MODEL, timeout=90, messages=messages)
    if _SC_TEMP is not None:
        kwargs["temperature"] = _SC_TEMP
    try:
        resp = client.chat.completions.create(**kwargs)
        if _SC_TEMP is not None:
            SC_TEMP_EFFECTIVE = "1.0"
        return resp
    except Exception as exc:
        if _SC_TEMP is not None and _is_temperature_rejection(exc):
            _SC_TEMP = None
            SC_TEMP_EFFECTIVE = "default/unset (temperature=1.0 rejected by model)"
            print("  [sc] temperature=1.0 rejected; retrying with model default")
            kwargs.pop("temperature", None)
            return client.chat.completions.create(**kwargs)
        raise


def sc_sample(client, demos, nl, k):
    """k independent samples at temperature=1.0. Returns list of raw strings."""
    outs = []
    msgs = _messages(demos, nl)
    for _ in range(k):
        resp = call_with_retry(_sc_create, client, msgs)
        outs.append(resp.choices[0].message.content.strip())
    return outs


def _sc_canon(s):
    """Commutativity/De-Morgan-canonical key for S_sc clustering (NOT the
    correctness canonicalizer canon_or_none, which stays exact)."""
    try:
        return repr(stl_parser.canonical_key(strip_formatting(s)))
    except stl_parser.ParseError:
        return None


def compute_sc(samples_raw):
    """Canonicalize each raw sample with the STL commutative canonical key, then
    apply the shared unified S_sc definition (sc_common.sc_from_keys). Returns
    (canons, mode_canon, mode_count, S_sc, n_parse_fail, n_distinct)."""
    canons = [_sc_canon(s) for s in samples_raw]
    r = sc_common.sc_from_keys(canons)
    return (canons, r["mode_key"], r["mode_count"], r["S_sc"],
            r["n_parse_fail"], r["n_distinct"])


def sc_probe_temperature(client):
    """One dummy sample to fix temperature acceptance for the whole SC run."""
    global _SC_TEMP, SC_TEMP_EFFECTIVE
    dummy = [{"role": "system", "content": SYSTEM},
             {"role": "user", "content": "prop_1 happens."}]
    try:
        kwargs = dict(model=MODEL, timeout=90, messages=dummy, temperature=SC_TEMP)
        client.chat.completions.create(**kwargs)
        _SC_TEMP = SC_TEMP
        SC_TEMP_EFFECTIVE = "1.0"
    except Exception as exc:
        if _is_temperature_rejection(exc):
            _SC_TEMP = None
            SC_TEMP_EFFECTIVE = "default/unset (temperature=1.0 rejected by model)"
        else:
            raise
    print(f"[sc probe] temp_effective = {SC_TEMP_EFFECTIVE}")
    return SC_TEMP_EFFECTIVE


def _sc_record(client, demos, rec, split):
    samples_raw = sc_sample(client, demos, rec["eval_nl"], SC_K)
    canons, mode_canon, mode_count, S_sc, n_pf, n_distinct = compute_sc(samples_raw)
    return {
        "id": rec["id"], "tier": rec["tier"], "split": split,
        "eval_nl": rec["eval_nl"], "gold_stl": " ".join(rec["stl_tokens"]),
        "k": SC_K, "sc_temp_effective": SC_TEMP_EFFECTIVE,
        "samples_raw": samples_raw, "samples_canon": canons,
        "mode_canonical": mode_canon, "mode_count": mode_count,
        "n_distinct": n_distinct, "n_parse_fail": n_pf, "S_sc": S_sc,
    }


def run_sc_smoke(client, demos):
    print("=== SELF-CONSISTENCY SMOKE (k=5, temp=1.0) ===")
    sc_probe_temperature(client)
    samples = []
    for tier, k in SC_SMOKE_PLAN:
        rng = random.Random(f"{SC_SMOKE_SEED}:{tier}")
        samples.extend(rng.sample(load_test(tier), k))
    print(f"{len(samples)} test records (D2={SC_SMOKE_PLAN[0][1]}, "
          f"D3={SC_SMOKE_PLAN[1][1]}, D4={SC_SMOKE_PLAN[2][1]})\n")

    SC_OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = SC_OUT_DIR / "_smoke.jsonl"
    distinct_hist = Counter()
    rows = []
    with open(out_path, "w", encoding="utf-8") as fh:
        for i, rec in enumerate(samples, 1):
            r = _sc_record(client, demos, rec, "test")
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            fh.flush()
            rows.append(r)
            distinct_hist[r["n_distinct"]] += 1
            print(f"[{i}/{len(samples)}] {rec['id']} n_distinct={r['n_distinct']} "
                  f"mode_count={r['mode_count']}/{SC_K} S_sc={r['S_sc']} "
                  f"parse_fail={r['n_parse_fail']}")

    n_diverse = sum(1 for r in rows if r["n_distinct"] > 1)
    mean_distinct = sum(r["n_distinct"] for r in rows) / len(rows)
    mean_ssc = sum(r["S_sc"] for r in rows) / len(rows)
    print(f"\n=== diversity check ===")
    print(f"  n_distinct histogram (distinct canonicals over k=5): {dict(sorted(distinct_hist.items()))}")
    print(f"  records with >1 distinct: {n_diverse}/{len(rows)}")
    print(f"  mean n_distinct: {mean_distinct:.2f}   mean S_sc: {mean_ssc:.3f}")
    print(f"  sc_temp_effective: {SC_TEMP_EFFECTIVE}")
    if n_diverse == 0:
        print("  [WARN] ZERO sampling diversity - temperature not honored; "
              "S_sc would be uninformative. Do NOT run full.")
    else:
        print("  [OK] sampling diversity is non-zero - safe to run --self-consistency full.")
    print(f"[sc smoke] wrote {out_path}")


def run_sc_full(client, demos):
    print("=== SELF-CONSISTENCY FULL (k=5, temp=1.0, test+reserve 600) ===")
    sc_probe_temperature(client)
    SC_OUT_DIR.mkdir(parents=True, exist_ok=True)
    counts = {}
    total = 0
    for split in ("test", "reserve"):
        for tier in ("D2", "D3", "D4"):
            path = SPLITS_DIR / f"{split}_{tier}_STL.jsonl"
            recs = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
            out_path = SC_OUT_DIR / f"{split}_{tier}_sc.jsonl"
            done = set()
            if out_path.exists():
                for l in out_path.read_text().splitlines():
                    if not l.strip():
                        continue
                    prev = json.loads(l)
                    done.add(prev["id"])
                    # resume consistency: refuse to mix two sampling temperatures
                    prev_te = prev.get("sc_temp_effective")
                    if prev_te is not None and prev_te != SC_TEMP_EFFECTIVE:
                        sys.exit(
                            f"FATAL: {out_path} has records with sc_temp_effective="
                            f"{prev_te!r} but this run probed {SC_TEMP_EFFECTIVE!r}. "
                            f"Resolve manually before resuming (do not mix temperatures).")
                print(f"[{split}/{tier}] resume: {len(done)} done")
            n_done = len(done)
            with open(out_path, "a", encoding="utf-8") as fh:
                for rec in recs:
                    if rec["id"] in done:
                        continue
                    n_done += 1
                    r = _sc_record(client, demos, rec, split)
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                    fh.flush()
                    print(f"[{split}/{tier} {n_done}/{len(recs)}] {rec['id']} "
                          f"n_distinct={r['n_distinct']} S_sc={r['S_sc']}")
            counts[f"{split}_{tier}"] = len(recs)
            total += len(recs)
            print(f"[sc full] {out_path} ({len(recs)})")
    counts["total"] = total
    SC_META_PATH.write_text(json.dumps({
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": MODEL, "prompt_version": PROMPT_VERSION,
        "ablation": "self-consistency confidence S_sc",
        "k": SC_K, "sc_temperature_requested": "1.0",
        "sc_temperature_effective": SC_TEMP_EFFECTIVE,
        "score_formula": "S_sc = 1 - (mode canonical count / k); parse failures "
                         "(None) form their own bucket",
        "label_note": "AUROC uses the temperature=0 is_correct label (from "
                      "scored_input_gpt52); S_sc is an alt confidence signal for "
                      "that same deterministic prediction",
        "output_counts": counts,
    }, indent=2))
    print(f"[sc full] {total} records; meta -> {SC_META_PATH}")


# --------------------------------------------------------------------------- #
# IO
# --------------------------------------------------------------------------- #
def load_test(tier):
    path = SPLITS_DIR / f"test_{tier}_STL.jsonl"
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def canon_or_none(stl_string):
    try:
        return stl_parser.ast_to_string(stl_parser.parse(stl_string))
    except stl_parser.ParseError:
        return None


def write_meta(counts):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    meta = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": MODEL,
        "prompt_version": PROMPT_VERSION,
        "fewshot_source": FEWSHOT_PATH.name,
        "n_fewshot": len(load_fewshot()),
        "decoding": {"temperature_requested": "0.0",
                     "temperature_effective": INFER_TEMP_EFFECTIVE,
                     "timeout": 90},
        "role_separation_note":
            "gpt-5.2-2025-12-11 does NL->STL inference here and STL->NL "
            "back-translation in scoring; opposite directions, so not a "
            "self-evaluation loop. Judge is fixed at gpt-5.4-2026-03-05.",
        "output_schema": ["id", "tier", "split", "eval_nl", "gold_stl", "pred_stl_raw"],
        "output_counts": counts,
    }
    META_PATH.write_text(json.dumps(meta, indent=2))
    return meta


# --------------------------------------------------------------------------- #
# Smoke: stratified sample, infer, score on the spot
# --------------------------------------------------------------------------- #
def run_smoke(client, demos):
    probe_temperature(client)   # fix temperature for the whole run (mod 2)

    # per-tier independent seeding (mod 3): changing one tier's count does not
    # perturb another tier's sample.
    samples = []
    for tier, k in SMOKE_PLAN:
        rng = random.Random(f"{SMOKE_SEED}:{tier}")
        samples.extend(rng.sample(load_test(tier), k))
    print(f"=== SMOKE: {len(samples)} test records "
          f"(D2={SMOKE_PLAN[0][1]}, D3={SMOKE_PLAN[1][1]}, D4={SMOKE_PLAN[2][1]}), "
          f"per-tier seed={SMOKE_SEED}:<tier> ===\n")

    per_tier = {t: {"n": 0, "correct": 0, "wrong": 0, "parse_failed": 0}
                for t, _ in SMOKE_PLAN}
    errors = []
    parse_fails = []
    for i, rec in enumerate(samples, 1):
        tier_short = rec["tier"].split("_")[0]   # D2_STL -> D2
        gold = " ".join(rec["stl_tokens"])
        nl = rec["eval_nl"]
        pred_raw = infer_one(client, demos, nl)
        pred_clean = strip_formatting(pred_raw)          # mod 1: parse the clean form
        gold_canon = canon_or_none(gold)
        pred_canon = canon_or_none(pred_clean)
        pf = pred_canon is None
        correct = (not pf) and (pred_canon == gold_canon)
        st = per_tier[tier_short]
        st["n"] += 1
        if pf:
            st["parse_failed"] += 1
            parse_fails.append((rec["id"], nl, gold, pred_raw, pred_clean))
        elif correct:
            st["correct"] += 1
        else:
            st["wrong"] += 1
            errors.append((rec["id"], tier_short, nl, gold, pred_clean))
        flag = "OK" if correct else ("PARSE_FAIL" if pf else "WRONG")
        print(f"[{i}/{len(samples)}] {rec['id']} {tier_short} {flag}")

    # ---- per-tier table ----
    print("\n=== per-tier error rate ===")
    print(f"{'tier':<6}{'n':>5}{'correct':>9}{'wrong':>7}{'parse_failed':>14}{'error_rate':>12}")
    tot = {"n": 0, "correct": 0, "wrong": 0, "parse_failed": 0}
    for t, _ in SMOKE_PLAN:
        st = per_tier[t]
        for k in tot:
            tot[k] += st[k]
        err_rate = (st["wrong"] + st["parse_failed"]) / st["n"] if st["n"] else 0.0
        print(f"{t:<6}{st['n']:>5}{st['correct']:>9}{st['wrong']:>7}"
              f"{st['parse_failed']:>14}{err_rate:>11.1%}")
    tot_err = (tot["wrong"] + tot["parse_failed"]) / tot["n"] if tot["n"] else 0.0
    print(f"{'all':<6}{tot['n']:>5}{tot['correct']:>9}{tot['wrong']:>7}"
          f"{tot['parse_failed']:>14}{tot_err:>11.1%}")

    # ---- error samples ----
    print(f"\n=== error samples ({len(errors)}) NL / gold / pred ===")
    for _id, t, nl, gold, pred in errors:
        print(f"[{_id} {t}]")
        print(f"  NL  : {nl}")
        print(f"  gold: {gold}")
        print(f"  pred: {pred}")
        print()
    print(f"=== parse_failed outputs ({len(parse_fails)}) raw + clean ===")
    for _id, nl, gold, raw, clean in parse_fails:
        print(f"[{_id}]")
        print(f"  NL   : {nl}")
        print(f"  gold : {gold}")
        print(f"  raw  : {raw!r}")
        print(f"  clean: {clean!r}")
        print()
    print(f"[smoke] temp_effective: {INFER_TEMP_EFFECTIVE}")
    print("[smoke] done - not running full set; awaiting decision")


def run_full(client, demos):
    print("=== FULL RUN ===")
    probe_temperature(client)   # fix temperature for the whole run (mod 2)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    counts = {}
    total = 0
    for split in ("test", "reserve"):
        for tier in ("D2", "D3", "D4"):
            path = SPLITS_DIR / f"{split}_{tier}_STL.jsonl"
            recs = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
            out_path = OUT_DIR / f"{split}_{tier}_pred.jsonl"
            done = set()
            if out_path.exists():
                for l in out_path.read_text().splitlines():
                    if not l.strip():
                        continue
                    prev = json.loads(l)
                    done.add(prev["id"])
                    # resume consistency: refuse to mix two temperature settings
                    prev_te = prev.get("temp_effective")
                    if prev_te is not None and prev_te != INFER_TEMP_EFFECTIVE:
                        sys.exit(
                            f"FATAL: {out_path} has records with temp_effective="
                            f"{prev_te!r} but this run probed {INFER_TEMP_EFFECTIVE!r}. "
                            f"Resolve manually before resuming (do not mix temperatures).")
            with open(out_path, "a", encoding="utf-8") as fh:
                for rec in recs:
                    if rec["id"] in done:
                        continue
                    pred_raw = infer_one(client, demos, rec["eval_nl"])
                    fh.write(json.dumps({
                        "id": rec["id"], "tier": rec["tier"], "split": split,
                        "eval_nl": rec["eval_nl"],
                        "gold_stl": " ".join(rec["stl_tokens"]),
                        "pred_stl_raw": pred_raw,
                        "temp_effective": INFER_TEMP_EFFECTIVE,
                    }, ensure_ascii=False) + "\n")
                    fh.flush()
            counts[f"{split}_{tier}"] = len(recs)
            total += len(recs)
            print(f"[full] {out_path} ({len(recs)})")
    counts["total"] = total
    write_meta(counts)
    print(f"[full] {total} predictions; meta -> {META_PATH}")


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--build-fewshot", action="store_true")
    g.add_argument("--smoke", action="store_true")
    g.add_argument("--full-run", action="store_true")
    g.add_argument("--sc-smoke", action="store_true",
                   help="self-consistency smoke: 20 test records, k=5, temp=1.0")
    g.add_argument("--self-consistency", action="store_true",
                   help="self-consistency full: test+reserve 600, k=5, temp=1.0")
    args = ap.parse_args()

    if args.build_fewshot:
        build_fewshot()
        return
    demos = load_fewshot()
    client = OpenAI(api_key=config.OPENAI_API_KEY)
    if args.smoke:
        run_smoke(client, demos)
    elif args.sc_smoke:
        run_sc_smoke(client, demos)
    elif args.self_consistency:
        run_sc_full(client, demos)
    else:
        run_full(client, demos)


if __name__ == "__main__":
    main()
