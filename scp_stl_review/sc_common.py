"""
sc_common.py - shared self-consistency scoring, used verbatim by both SC channels
(stl_extension/run_gpt_inference.py and scoring/run_sc_spatial.py).

Each domain canonicalizes its own way (STL: canon_or_none(strip_formatting(.));
SpaTiaL: canonical_v2 AST key) and then calls sc_from_keys() on the resulting
list of canonical keys, so the S_sc DEFINITION is word-for-word identical across
domains.

Unified S_sc definition
-----------------------
Given k canonical keys (None = parse failure):
  - every sample is clustered by canonical-key equality; each parse failure
    (None) is a DISTINCT singleton cluster (equal only to itself);
  - S_sc = 1 - (largest cluster size) / k, denominator always k.
There is NO all-parse-fail special case: all-fail yields k singletons, so the
largest cluster is 1 and S_sc = 1 - 1/k (e.g. 0.8 at k=5) - i.e. maximal
dispersion falls out of the same formula.
"""

from collections import Counter

_PF = "\x00parse_fail"   # sentinel prefix so a None never clusters with another None


def sc_from_keys(keys):
    """keys: list of canonical keys, None for a parse failure. Returns a dict:
    {S_sc, mode_key, mode_count, n_parse_fail, n_distinct}. Parse-fails are
    singleton clusters; S_sc = 1 - largest_cluster / k (no special case)."""
    k = len(keys)
    n_pf = sum(1 for x in keys if x is None)
    clustered = [x if x is not None else (_PF, i) for i, x in enumerate(keys)]
    mode_key, mode_count = Counter(clustered).most_common(1)[0]
    if isinstance(mode_key, tuple) and mode_key[:1] == (_PF,):
        mode_key = None
    S_sc = round(1 - mode_count / k, 4)
    n_distinct = len(set(clustered))
    return {"S_sc": S_sc, "mode_key": mode_key, "mode_count": mode_count,
            "n_parse_fail": n_pf, "n_distinct": n_distinct}
