#!/usr/bin/env python3
"""
run_backtranslation_scoring_stl.py - back-translation scoring for T5 STL preds.

Mirrors the SpaTiaL scoring pipeline (scoring/run_backtranslation_scoring.py):
two-stage (back-translate then judge), two models, per-record persistence,
per-(split,tier) resume. Four STL-specific changes vs the SpaTiaL version:

  1. Few-shot: 3 (STL, NL) pairs picked from splits/train_*_STL.jsonl (one with
     a time interval, one with negation, one with nesting depth >= 2), archived
     to scoring_fewshot.json and read from there every run (reproducible).
  2. Back-translation (gpt-5.2) input is pred_stl (canonical form); STL-specific
     system prompt; few-shot demos drawn from scoring_fewshot.json.
  3. Judge (gpt-5.4) compares original eval_nl vs back-translated NL (NO formula
     shown), 4-dim rubric each 0-100 int -> mean = consistency_score (0-100),
     S = 1 - consistency/100. On JSON parse failure: retry once, then record
     parse_error and persist, never abort.
  4. Numeric side-channel (local, no API): multiset of integers + infinite/
     infinity words from pred_stl vs back-translation; unequal -> numeric_mismatch
     (recorded only, does not change the score).

Skip logic: an input record with parse_failed==true is scored S=1.0,
skip_reason="parse_failed", with no API calls (this run has 0 such records).

Inputs : stl_extension/scored_input/{split}_{tier}.jsonl
Outputs: scoring/results/stl_t5/backtrans_scored/{split}_{tier}.jsonl (+ meta.json)

Runs in the nntli env (openai). Usage:
    python run_backtranslation_scoring_stl.py --build-fewshot
    python run_backtranslation_scoring_stl.py --smoke
    python run_backtranslation_scoring_stl.py --full-run
"""

import argparse
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, ".")
import config  # noqa: E402
import stl_parser  # noqa: E402  (same dir; pure stdlib)

from openai import OpenAI  # noqa: E402

# --------------------------------------------------------------------------- #
BACKTRANS_MODEL = "gpt-5.2-2025-12-11"
JUDGE_MODEL = "gpt-5.4-2026-03-05"
PROMPT_VERSION = "stl_bt_v2"

HERE = Path(__file__).resolve().parent
SPLITS_DIR = HERE / "splits"
SCORED_INPUT_DIR = HERE / "scored_input"
FEWSHOT_PATH = HERE / "scoring_fewshot.json"
OUTPUT_DIR = Path("./scoring/results/stl_t5/backtrans_scored")
META_PATH = OUTPUT_DIR / "meta.json"

SPLITS = ["test", "reserve"]
TIERS = ["D2", "D3", "D4"]

JUDGE_DIMS = ["logical_structure", "temporal_operators",
              "time_constraints", "overall_meaning"]

MAX_RETRIES = 3          # API-level retry (network / rate limit)
RETRY_BASE_SEC = 2.0
JUDGE_PARSE_RETRIES = 1  # extra judge call on JSON parse failure (change 3)
FEWSHOT_SEED = 20260718


# --------------------------------------------------------------------------- #
# Change 1: few-shot selection / archive
# --------------------------------------------------------------------------- #
def _max_paren_depth(tokens):
    d = mx = 0
    for t in tokens:
        if t == "(":
            d += 1
            mx = max(mx, d)
        elif t == ")":
            d -= 1
    return mx


def _has(r, tok):
    return tok in r["stl_tokens"]


# Mutually-exclusive, cross-tier demo specs (each a category the few-shot must
# teach). Each spec has ordered selection levels: the first level is strict; if
# no train record in the spec's tier matches, later (relaxed) levels are tried
# and the relaxation is reported + archived.
DEMO_SPECS = [
    {
        "tag": "interval",
        "tier": "D3",
        "criteria": ("has a time interval; NO negation; prefer finally/until "
                     "(not globally); from train_D3"),
        "levels": [
            ("strict",
             lambda r: r["has_interval"] and not _has(r, "negation")
             and (_has(r, "finally") or _has(r, "until"))),
            ("relaxed: dropped finally/until preference (globally allowed)",
             lambda r: r["has_interval"] and not _has(r, "negation")),
            ("relaxed: negation no longer excluded",
             lambda r: r["has_interval"]),
        ],
    },
    {
        "tag": "negation",
        "tier": "D2",
        "criteria": "has negation; NO time interval; from train_D2",
        "levels": [
            ("strict",
             lambda r: _has(r, "negation") and not r["has_interval"]),
            ("relaxed: interval no longer excluded",
             lambda r: _has(r, "negation")),
        ],
    },
    {
        "tag": "nested_depth_ge_3",
        "tier": "D4",
        "criteria": ("contains imply or until; nesting depth >= 3; NO negation; "
                     "from train_D4"),
        "levels": [
            ("strict",
             lambda r: (_has(r, "imply") or _has(r, "until"))
             and _max_paren_depth(r["stl_tokens"]) >= 3 and not _has(r, "negation")),
            ("relaxed: depth >= 2",
             lambda r: (_has(r, "imply") or _has(r, "until"))
             and _max_paren_depth(r["stl_tokens"]) >= 2 and not _has(r, "negation")),
            ("relaxed: depth >= 2, negation no longer excluded",
             lambda r: (_has(r, "imply") or _has(r, "until"))
             and _max_paren_depth(r["stl_tokens"]) >= 2),
        ],
    },
]


def _load_train_tier(short):
    path = SPLITS_DIR / f"train_{short}_STL.jsonl"
    recs = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    recs.sort(key=lambda r: r["id"])
    return recs


def build_fewshot():
    """Pick 3 mutually-exclusive, cross-tier train (STL, NL) demos per DEMO_SPECS.
    Deterministic (first-by-id within each spec's tier). Canonical STL, NL = first
    paraphrase. Relaxations are reported and archived. Writes scoring_fewshot.json."""
    demos = []
    used = set()
    for spec in DEMO_SPECS:
        recs = _load_train_tier(spec["tier"])
        chosen = None
        level_used = None
        for level_name, pred in spec["levels"]:
            for r in recs:
                if r["id"] in used:
                    continue
                if pred(r):
                    chosen, level_used = r, level_name
                    break
            if chosen:
                break
        if not chosen:
            raise SystemExit(f"no train record for demo '{spec['tag']}' even relaxed")
        used.add(chosen["id"])
        if level_used != "strict":
            print(f"  [RELAXED] {spec['tag']}: {level_used}")
        canon = stl_parser.ast_to_string(stl_parser.parse(chosen["stl_tokens"]))
        demos.append({
            "id": chosen["id"], "tier": chosen["tier"], "tag": spec["tag"],
            "selection_criteria": spec["criteria"],
            "selection_level": level_used,
            "max_depth": _max_paren_depth(chosen["stl_tokens"]),
            "stl": canon, "nl": chosen["paraphrases"][0],
        })

    payload = {"seed": FEWSHOT_SEED, "prompt_version": PROMPT_VERSION,
               "selection_note": "mutually-exclusive cross-tier predicates; "
                                 "first-by-id within each spec's tier; see each "
                                 "demo's selection_criteria / selection_level",
               "demos": demos}
    FEWSHOT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2))
    print(f"[fewshot] wrote {FEWSHOT_PATH}")
    for d in demos:
        print(f"  [{d['tag']}] {d['id']} (tier={d['tier']}, depth={d['max_depth']}, "
              f"level={d['selection_level']})")
        print(f"    criteria: {d['selection_criteria']}")
        print(f"    STL: {d['stl']}")
        print(f"    NL : {d['nl']}")
    return demos


def load_fewshot():
    if not FEWSHOT_PATH.exists():
        raise SystemExit("scoring_fewshot.json missing; run --build-fewshot first")
    return json.loads(FEWSHOT_PATH.read_text())["demos"]


# --------------------------------------------------------------------------- #
# API helpers
# --------------------------------------------------------------------------- #
def call_with_retry(fn, *args, **kwargs):
    last = None
    for attempt in range(MAX_RETRIES):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            last = exc
            if attempt < MAX_RETRIES - 1:
                wait = RETRY_BASE_SEC ** (attempt + 1)
                print(f"    [retry {attempt+1}/{MAX_RETRIES-1}] {exc} - waiting {wait:.0f}s")
                time.sleep(wait)
    raise last


# --------------------------------------------------------------------------- #
# Change 2: back-translation (gpt-5.2), few-shot from scoring_fewshot.json
# --------------------------------------------------------------------------- #
BACKTRANS_SYSTEM = (
    "You translate Signal Temporal Logic (STL) formulas into precise English. "
    "Operators: globally/finally/until (may carry a time interval [a,b], b can "
    'be "infinite"), and/or/imply/equal/negation. Atomic propositions are '
    "placeholders prop_1, prop_2, ... Rules: keep every prop_i symbol exactly "
    "as-is (never merge, never pronominalize); state every time interval with "
    "its exact numbers; do not add or drop conditions; output one English "
    "sentence, nothing else. "
    "Write plain English only: never include formula notation, brackets, "
    "operator words as symbols, or interval syntax like [a,b] -- always express "
    "intervals as English phrases such as 'between a and b time units from now'."
)

BACKTRANS_USER = "Translate this STL formula into one English sentence:\n\n{formula}"


def backtrans_messages(demos, formula):
    """System + few-shot (user=formula, assistant=NL) turns + target formula."""
    msgs = [{"role": "system", "content": BACKTRANS_SYSTEM}]
    for d in demos:
        msgs.append({"role": "user", "content": BACKTRANS_USER.format(formula=d["stl"])})
        msgs.append({"role": "assistant", "content": d["nl"]})
    msgs.append({"role": "user", "content": BACKTRANS_USER.format(formula=formula)})
    return msgs


def back_translate(client, demos, formula):
    resp = call_with_retry(
        client.chat.completions.create,
        model=BACKTRANS_MODEL,
        timeout=90,
        messages=backtrans_messages(demos, formula),
    )
    return resp.choices[0].message.content.strip()


# --------------------------------------------------------------------------- #
# Change 3: judge (gpt-5.4), original NL vs back-translation, 4-dim 0-100
# --------------------------------------------------------------------------- #
JUDGE_SYSTEM = (
    "You are a semantic-equivalence judge. You will receive two English "
    "sentences describing a temporal-logic specification:\n"
    "  A - an original human instruction\n"
    "  B - a machine paraphrase\n\n"
    "Rate how well B matches A on four dimensions, each an INTEGER 0-100:\n"
    "  logical_structure  - are the boolean connectives and nesting relations "
    "the same (and/or/imply/equal/negation, grouping)?\n"
    "  temporal_operators - are the temporal semantics the same "
    "(always/globally, eventually/finally, until)?\n"
    "  time_constraints   - are the time-interval numbers and bounds the same? "
    "If BOTH sentences state no time constraint, score 100.\n"
    "  overall_meaning    - overall semantic equivalence.\n\n"
    "Return ONLY valid JSON, no markdown, no prose:\n"
    "{\n"
    '  "logical_structure": <int 0-100>,\n'
    '  "temporal_operators": <int 0-100>,\n'
    '  "time_constraints": <int 0-100>,\n'
    '  "overall_meaning": <int 0-100>\n'
    "}"
)

JUDGE_USER = "A (original): {natural}\n\nB (paraphrase): {nl_back}"

# Judge decoding determinism (mod 3): request temperature=0; if the model's API
# rejects the parameter, fall back to the default and record what took effect.
_JUDGE_TEMP = 0.0
JUDGE_TEMP_EFFECTIVE = "0.0 (requested; not yet confirmed)"


def _is_temperature_rejection(exc):
    s = str(exc).lower()
    return "temperature" in s and any(
        p in s for p in ("unsupported", "not support", "does not support",
                         "only the default", "invalid", "unexpected"))


def _judge_create(client, messages):
    global _JUDGE_TEMP, JUDGE_TEMP_EFFECTIVE
    kwargs = dict(model=JUDGE_MODEL, timeout=90,
                  response_format={"type": "json_object"}, messages=messages)
    if _JUDGE_TEMP is not None:
        kwargs["temperature"] = _JUDGE_TEMP
    try:
        resp = client.chat.completions.create(**kwargs)
        if _JUDGE_TEMP is not None:
            JUDGE_TEMP_EFFECTIVE = "0.0"
        return resp
    except Exception as exc:
        if _JUDGE_TEMP is not None and _is_temperature_rejection(exc):
            _JUDGE_TEMP = None
            JUDGE_TEMP_EFFECTIVE = "default/unset (temperature=0 rejected by model)"
            print("  [judge] temperature=0 rejected; retrying with model default")
            kwargs.pop("temperature", None)
            return client.chat.completions.create(**kwargs)
        raise


def _judge_once(client, natural, nl_back):
    messages = [
        {"role": "system", "content": JUDGE_SYSTEM},
        {"role": "user", "content": JUDGE_USER.format(natural=natural, nl_back=nl_back)},
    ]
    resp = call_with_retry(_judge_create, client, messages)
    return resp.choices[0].message.content.strip()


def judge_consistency(client, natural, nl_back):
    """Return (parsed|None, raw, parse_error). Retries the judge call once on a
    JSON parse failure (change 3)."""
    raw = ""
    for attempt in range(1 + JUDGE_PARSE_RETRIES):
        raw = _judge_once(client, natural, nl_back)
        try:
            parsed = json.loads(raw)
            if all(k in parsed for k in JUDGE_DIMS):
                return parsed, raw, False
        except json.JSONDecodeError:
            pass
        if attempt < JUDGE_PARSE_RETRIES:
            print("    [judge parse retry]")
    return None, raw, True


def aggregate(parsed):
    """4-dim mean -> consistency_score (0-100). Raises on a missing/non-numeric
    dimension; judge_consistency already guarantees all four keys are present,
    so this path is unreachable for well-formed output. A raise here is handled
    upstream exactly like a JSON parse failure (parse_error), so a malformed
    value can never masquerade as a genuine low-consistency score."""
    vals = [float(parsed[d]) for d in JUDGE_DIMS]   # KeyError/ValueError -> caller
    return round(sum(vals) / len(vals), 2)


# --------------------------------------------------------------------------- #
# Change 4: numeric side-channel (local)
# --------------------------------------------------------------------------- #
def numeric_multiset(text):
    """Multiset of integers + infinite/infinity words. prop_i placeholders are
    stripped FIRST so their indices are not mistaken for time-interval numbers
    (e.g. `until [1,2] prop_1` must not double-count 1)."""
    text = re.sub(r"prop_\d+", " ", text or "")
    c = Counter(re.findall(r"\d+", text))
    n_inf = len(re.findall(r"infinit(?:e|y)", text, re.IGNORECASE))
    if n_inf:
        c["INF"] += n_inf
    return c


def _test_numeric():
    """Local unit test for the numeric side-channel (no API)."""
    f = "( prop_1 until [1,2] prop_2 )"
    good = ("prop_1 continues to hold until at some point between 1 and 2 time "
            "units prop_2 becomes true")
    bad = "prop_1 continues to hold until at 1 time unit prop_2 becomes true"
    finf = "finally [5,infinite] prop_1"
    good_inf = "eventually within 5 to infinite time units prop_1 holds"
    bad_inf = "eventually within 5 time units prop_1 holds"
    checks = [
        ("interval match", numeric_multiset(f) == numeric_multiset(good), True),
        ("interval drop 2", numeric_multiset(f) != numeric_multiset(bad), True),
        ("prop_i not counted", numeric_multiset(f) == Counter({"1": 1, "2": 1}), True),
        ("infinite match", numeric_multiset(finf) == numeric_multiset(good_inf), True),
        ("infinite dropped", numeric_multiset(finf) != numeric_multiset(bad_inf), True),
    ]
    ok = all(res == exp for _n, res, exp in checks)
    for name, res, exp in checks:
        print(f"  [numeric test] {name}: {'PASS' if res == exp else 'FAIL'}")
    if not ok:
        raise SystemExit("numeric side-channel unit test FAILED")
    return ok


# --------------------------------------------------------------------------- #
# Score one record
# --------------------------------------------------------------------------- #
def score_record(client, demos, rec, idx, total, verbose=False):
    tier = rec.get("tier", "?")
    pred_stl = rec.get("pred_stl")
    natural = rec.get("eval_nl", "")

    out = dict(rec)
    out["backtrans_model"] = BACKTRANS_MODEL
    out["judge_model"] = JUDGE_MODEL
    out["prompt_version"] = PROMPT_VERSION

    # skip parse_failed inputs: S=1.0, no API
    if rec.get("parse_failed") or pred_stl is None:
        out.update({
            "back_translation": None, "dimensions": None,
            "consistency_score": None, "S": 1.0,
            "numeric_mismatch": None, "parse_error": False,
            "api_error": False, "skip_reason": "parse_failed",
        })
        print(f"[{idx}/{total}] {rec.get('id')} tier={tier} SKIP parse_failed -> S=1.0")
        return out, 0, 0

    print(f"[{idx}/{total}] {rec.get('id')} tier={tier} is_correct={rec.get('is_correct')}")
    api_error = 0

    # stage 1: back-translation
    nl_back = None
    try:
        nl_back = back_translate(client, demos, pred_stl)
    except Exception as exc:
        print(f"  back-translation FAILED: {exc}")
        api_error = 1

    # stage 2: judge
    parsed = None
    parse_error = False
    consistency = None
    S = None
    if nl_back is not None:
        try:
            parsed, raw, parse_error = judge_consistency(client, natural, nl_back)
        except Exception as exc:
            print(f"  judge FAILED: {exc}")
            api_error = 1
            parse_error = True
        if parsed is not None and not parse_error:
            try:
                consistency = aggregate(parsed)
                S = round(1 - consistency / 100.0, 4)
            except (KeyError, TypeError, ValueError) as exc:
                # malformed dimension value -> treat as parse_error (mod 4)
                print(f"  aggregate FAILED (malformed dims): {exc}")
                parsed = None
                parse_error = True

    numeric_mismatch = None
    if nl_back is not None:
        numeric_mismatch = numeric_multiset(pred_stl) != numeric_multiset(nl_back)

    dims = ({d: parsed.get(d) for d in JUDGE_DIMS} if parsed else None)
    out.update({
        "back_translation": nl_back,
        "dimensions": dims,
        "consistency_score": consistency,
        "S": S,
        "numeric_mismatch": numeric_mismatch,
        "parse_error": parse_error,
        "api_error": bool(api_error),
        "skip_reason": None,
    })

    if verbose:
        print(f"  pred_stl : {pred_stl}")
        print(f"  nl_back  : {nl_back}")
        print(f"  orig NL  : {natural}")
        print(f"  dims     : {dims}")
        print(f"  consistency={consistency}  S={S}  numeric_mismatch={numeric_mismatch}")
    else:
        print(f"  consistency={consistency}  S={S}  numeric_mismatch={numeric_mismatch}"
              + ("  PARSE_ERROR" if parse_error else ""))
    return out, int(parse_error), api_error


# --------------------------------------------------------------------------- #
def load_scored_input(split, tier):
    path = SCORED_INPUT_DIR / f"{split}_{tier}.jsonl"
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def write_meta():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    meta = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "backtrans_model": BACKTRANS_MODEL,
        "judge_model": JUDGE_MODEL,
        "prompt_version": PROMPT_VERSION,
        "fewshot_source": str(FEWSHOT_PATH.name),
        "judge_dimensions": JUDGE_DIMS,
        "score_formula": "consistency_score = mean(4 dims, 0-100); S = 1 - consistency/100",
        "skip_rule": "input parse_failed -> S=1.0, skip_reason=parse_failed, no API",
        "decoding": {
            "backtrans_temperature": "model default (unset)",
            "judge_temperature_requested": "0.0",
            "judge_temperature_effective": JUDGE_TEMP_EFFECTIVE,
        },
        "smoke_sample_composition":
            "12 records = 9 control (test split, 3 is_correct==true per tier "
            "D2/D3/D4) + 3 errors (errors_D2.jsonl x2, errors_D4.jsonl x1), "
            "deduped by id",
        "numeric_side_channel":
            "multiset of integers + infinite/infinity words compared between "
            "pred_stl and back_translation; prop_i placeholders are stripped "
            "(regex prop_\\d+ -> space) BEFORE extraction so proposition indices "
            "are not mistaken for time-interval numbers; recorded only, does not "
            "affect the score",
    }
    META_PATH.write_text(json.dumps(meta, indent=2))
    return meta


# --------------------------------------------------------------------------- #
def _err_as_input(e):
    """Map an errors_{tier}.jsonl record to the scored-input shape."""
    return {
        "id": e["id"], "tier": e["tier"], "split": e["split"],
        "eval_nl": e["eval_nl"], "gold_stl": e["gold_stl"],
        "pred_stl": e.get("pred_canon"),
        "is_correct": False,
        "parse_failed": e.get("reason") == "parse_failed",
    }


def _lookup_scored(record_id):
    """Find a record by id across all {split}_{tier}.jsonl in SCORED_INPUT_DIR."""
    for split in SPLITS:
        for tier in TIERS:
            for r in load_scored_input(split, tier):
                if r["id"] == record_id:
                    return r
    raise SystemExit(f"smoke error id not found in scored-input: {record_id}")


def run_smoke(client, demos, error_specs=None):
    print("=== SMOKE ===")
    print("[numeric side-channel self-test]")
    _test_numeric()
    print()

    samples = []
    smoke_types = {}   # id -> annotated error type (for display)
    # control group: 3 is_correct==true records per tier from the test split (9)
    for tier in TIERS:
        correct = [r for r in load_scored_input("test", tier) if r.get("is_correct")]
        samples.extend(correct[:3])
    # error group
    if error_specs:
        # explicit typed ids, looked up in the scored-input dir
        for rid, etype in error_specs:
            r = _lookup_scored(rid)
            smoke_types[rid] = etype
            samples.append(r)
    else:
        # default: 2 from errors_D2 + 1 from errors_D4
        for fname, k in (("errors_D2.jsonl", 2), ("errors_D4.jsonl", 1)):
            errs = [json.loads(l) for l in (HERE / fname).read_text().splitlines()
                    if l.strip()][:k]
            samples.extend(_err_as_input(e) for e in errs)

    # dedup by id + assert no collision, expect 12
    seen = set()
    deduped = []
    for r in samples:
        if r["id"] in seen:
            continue
        seen.add(r["id"])
        deduped.append(r)
    assert len(deduped) == len(samples), (
        f"duplicate id in smoke set: {len(samples)} -> {len(deduped)}")
    samples = deduped
    assert len(samples) == 12, f"expected 12 smoke records, got {len(samples)}"
    print(f"{len(samples)} smoke records: 9 correct (test, 3/tier) + "
          f"3 errors (D2 x2, D4 x1)\n")

    out_path = OUTPUT_DIR / "_smoke.jsonl"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        for i, rec in enumerate(samples):
            out, _pf, _ae = score_record(client, demos, rec, i + 1, len(samples),
                                         verbose=True)
            fh.write(json.dumps(out, ensure_ascii=False) + "\n")
            fh.flush()
            print()
    # quick correct-vs-error S summary
    rows = [json.loads(l) for l in out_path.read_text().splitlines() if l.strip()]
    cor = [r["S"] for r in rows if r.get("is_correct") and r["S"] is not None]
    inc = [r["S"] for r in rows if not r.get("is_correct") and r["S"] is not None]
    if smoke_types:
        print("[smoke] typed error samples (S should be relatively high):")
        for r in rows:
            if r["id"] in smoke_types and r["S"] is not None:
                print(f"  [{r['id']}] type={smoke_types[r['id']]}  S={r['S']:.3f}"
                      f"  consistency={r['consistency_score']}")
    if cor:
        print(f"[smoke] mean S correct={sum(cor)/len(cor):.3f} (n={len(cor)})")
    if inc:
        print(f"[smoke] mean S error  ={sum(inc)/len(inc):.3f} (n={len(inc)})")
    print(f"[smoke] wrote {out_path} - review, then --full-run")


def run_full(client, demos):
    print("=== FULL RUN ===")
    write_meta()          # ensure meta exists for resume; rewritten at end
    stats = {}
    for split in SPLITS:
        for tier in TIERS:
            records = load_scored_input(split, tier)
            out_path = OUTPUT_DIR / f"{split}_{tier}.jsonl"
            done = set()
            if out_path.exists():
                for line in out_path.read_text().splitlines():
                    if line.strip():
                        done.add(json.loads(line)["id"])
                print(f"[{split}/{tier}] resume: {len(done)} done")
            pending = [r for r in records if r["id"] not in done]
            total = len(records)
            n_done = len(done)
            print(f"[{split}/{tier}] {len(pending)} pending / {total} total")
            n_pf = n_ae = 0
            with open(out_path, "a", encoding="utf-8") as fh:
                for rec in pending:
                    n_done += 1
                    out, pf, ae = score_record(client, demos, rec, n_done, total)
                    fh.write(json.dumps(out, ensure_ascii=False) + "\n")
                    fh.flush()
                    n_pf += pf
                    n_ae += ae
            rows = [json.loads(l) for l in out_path.read_text().splitlines() if l.strip()]
            stats[(split, tier)] = {
                "n": len(rows),
                "parse_error": sum(1 for r in rows if r.get("parse_error")),
                "api_error_this_run": n_ae,
                "S": sorted(r["S"] for r in rows if r.get("S") is not None),
            }
            print(f"[{split}/{tier}] done\n")

    write_meta()          # rewrite with the confirmed effective judge temperature
    print("=== FULL RUN COMPLETE ===")
    print(f"  judge temperature effective: {JUDGE_TEMP_EFFECTIVE}")
    for (split, tier), st in stats.items():
        S = st["S"]
        if S:
            mn, md, mx = S[0], S[len(S) // 2], S[-1]
            srange = f"min={mn:.3f} median={md:.3f} max={mx:.3f}"
        else:
            srange = "no S"
        print(f"  {split}/{tier}: n={st['n']} parse_error={st['parse_error']} "
              f"api_error={st['api_error_this_run']} | S {srange}")


# --------------------------------------------------------------------------- #
def main():
    global SCORED_INPUT_DIR, OUTPUT_DIR, META_PATH
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--build-fewshot", action="store_true")
    g.add_argument("--smoke", action="store_true")
    g.add_argument("--full-run", action="store_true")
    # patient selection: only I/O dirs change; scoring logic is untouched.
    ap.add_argument("--scored-input-dir", default=None,
                    help="Input dir with {split}_{tier}.jsonl (default: scored_input/)")
    ap.add_argument("--output-dir", default=None,
                    help="Output dir for scored jsonl + meta.json")
    ap.add_argument("--smoke-error-ids", default=None,
                    help="Comma-separated id:type pairs for the 3 smoke error "
                         "samples (looked up in the scored-input dir)")
    args = ap.parse_args()

    if args.scored_input_dir:
        SCORED_INPUT_DIR = Path(args.scored_input_dir).resolve()
    if args.output_dir:
        OUTPUT_DIR = Path(args.output_dir).resolve()
        META_PATH = OUTPUT_DIR / "meta.json"
    print(f"[io] input={SCORED_INPUT_DIR}  output={OUTPUT_DIR}")

    if args.build_fewshot:
        build_fewshot()
        return

    error_specs = None
    if args.smoke_error_ids:
        error_specs = [tuple(p.split(":", 1)) for p in args.smoke_error_ids.split(",")]

    demos = load_fewshot()
    client = OpenAI(api_key=config.OPENAI_API_KEY)
    if args.smoke:
        run_smoke(client, demos, error_specs)
    else:
        run_full(client, demos)


if __name__ == "__main__":
    main()
