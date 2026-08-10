#!/usr/bin/env python3
"""
stl_parser.py - Tokenizer + recursive-descent parser for NL2TL word-operator STL.

Grammar (in-order word-operator form, as in the main lifted file / splits
stl_tokens field):

    operators (binary, infix) : until and or imply equal
    operators (unary, prefix) : negation globally finally
    time interval             : [a,b]  with a,b integers, or b == "infinite"
                                (may attach to until / globally / finally only)
    leaves                    : prop_<int>

Parenthesization convention observed in the data (and reproduced by
ast_to_string):
  - a binary node is always wrapped:            ( L op R )
  - a unary node's operand is wrapped only when it is NOT an atom:
        globally prop_1                (operand is atom -> bare)
        finally ( globally prop_1 )    (operand is unary -> wrapped)
        globally ( prop_2 and prop_3 ) (operand is binary -> wrapped)

Lenient-acceptance policy (deliberate):
  The parser accepts input slightly broader than the main-file convention --
  in particular a unary operator chain may omit parentheses (e.g.
  "negation negation prop_1"), which the main-file generator would have written
  parenthesized. The canonical, parenthesized rendering is produced uniformly by
  ast_to_string. This tolerance is intentional: it is meant to absorb harmless
  formatting jitter on the MODEL-PREDICTION (pred) side, so that the downstream
  parse_failed rate reflects genuine structural errors rather than
  parenthesization-style differences. The gold side is unaffected -- the
  round-trip acceptance over splits/ guarantees gold STL parse identically
  before and after canonicalization. A chain of the same associative operator
  (`A and B and C`, `A or B or C`) is accepted and folded left-associatively
  into binary nodes; any other unparenthesized chain -- mixed operators, or a
  repeated non-associative operator (imply / equal / until) -- is rejected as
  ambiguous.

Public API:
    tokenize(s)          -> list[str]
    parse(tokens_or_str) -> AST            (raises ParseError on illegal input)
    validate(ast)        -> (bool, str)    (semantic checks; "" msg when ok)
    ast_to_string(ast)   -> str            (canonical parenthesized form)

AST node shapes (plain tuples, hashable, comparable):
    ("atom", "prop_2")
    ("un",  op, interval, child)          op in {negation, globally, finally}
    ("bin", op, interval, left, right)    op in {until, and, or, imply, equal}
  where interval is None or (a, b) with a:int, b:int|"infinite".
  (negation and and/or/imply/equal always carry interval == None.)

Run `python3 stl_parser.py` to execute the unit tests and the round-trip
acceptance over splits/, writing stl_parser_selfcheck.md (ASCII).
"""

import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SPLITS_DIR = os.path.join(HERE, "splits")
SELFCHECK_PATH = os.path.join(HERE, "stl_parser_selfcheck.md")

# --------------------------------------------------------------------------- #
# Grammar constants
# --------------------------------------------------------------------------- #
UNARY_OPS = {"negation", "globally", "finally"}
BINARY_OPS = {"until", "and", "or", "imply", "equal"}
INTERVAL_OPS = {"until", "globally", "finally"}   # ops allowed to carry [a,b]

PROP_RE = re.compile(r"^prop_\d+$")
INTERVAL_RE = re.compile(r"^\[(\d+),(\d+|infinite)\]$")


class ParseError(Exception):
    """Raised for any illegal token stream (bad token, unbalanced parens,
    malformed or misplaced interval, trailing/again missing tokens)."""


# --------------------------------------------------------------------------- #
# Tokenizer
# --------------------------------------------------------------------------- #
def tokenize(s):
    """Whitespace tokenizer. Interval tokens contain no spaces, so a simple
    split preserves them; a malformed interval written with a space (e.g.
    '[0, 120]') splits into pieces that the parser then rejects."""
    if isinstance(s, (list, tuple)):
        return list(s)
    return s.split()


def _parse_interval_token(tok):
    """'[176,415]' -> (176, 415); '[5,infinite]' -> (5, 'infinite')."""
    m = INTERVAL_RE.match(tok)
    if not m:
        raise ParseError(f"malformed interval token: {tok!r}")
    a = int(m.group(1))
    b = m.group(2)
    b = "infinite" if b == "infinite" else int(b)
    return (a, b)


# --------------------------------------------------------------------------- #
# Recursive-descent parser
# --------------------------------------------------------------------------- #
class _Parser:
    def __init__(self, tokens):
        self.toks = tokens
        self.i = 0

    def peek(self):
        return self.toks[self.i] if self.i < len(self.toks) else None

    def next(self):
        t = self.peek()
        self.i += 1
        return t

    def expect(self, tok):
        if self.peek() != tok:
            raise ParseError(f"expected {tok!r}, got {self.peek()!r}")
        return self.next()

    def at_end(self):
        return self.i >= len(self.toks)

    # interval optionally following an interval-capable operator
    def _interval_after(self, op):
        t = self.peek()
        if t is not None and t.startswith("["):
            if not INTERVAL_RE.match(t):
                raise ParseError(f"malformed interval: {t!r}")
            if op not in INTERVAL_OPS:
                raise ParseError(f"operator {op!r} cannot carry a time interval")
            self.next()
            return _parse_interval_token(t)
        return None

    def parse_expr(self):
        """A unit, optionally followed by infix binary operator(s) + units.

        A chain of the SAME associative operator (`and` / `or`) is accepted and
        folded left-associatively into nested binary nodes -- e.g.
        `A and B and C` -> ("bin","and", and(A,B), C) -- so the AST stays binary
        (no n-ary node). Any OTHER chaining -- a different second operator
        (mixed, ambiguous) or a repeated non-associative operator
        (imply / equal / until) -- is rejected, because the intended grouping is
        not recoverable without explicit parentheses."""
        left = self.parse_unit()
        t = self.peek()
        if t not in BINARY_OPS:
            return left
        op = self.next()
        interval = self._interval_after(op)
        right = self.parse_unit()
        node = ("bin", op, interval, left, right)
        # chain continuation
        while self.peek() in BINARY_OPS:
            nxt = self.peek()
            if nxt == op and op in ("and", "or"):
                self.next()                       # consume the repeated op
                right = self.parse_unit()         # and/or never carry intervals
                node = ("bin", op, None, node, right)   # left-assoc fold
            else:
                raise ParseError(
                    "chained binary operators require explicit parentheses")
        return node

    def parse_unit(self):
        t = self.peek()
        if t is None:
            raise ParseError("unexpected end of input (expected a term)")
        if PROP_RE.match(t):
            self.next()
            return ("atom", t)
        if t in UNARY_OPS:
            op = self.next()
            interval = self._interval_after(op)
            child = self.parse_unit()
            return ("un", op, interval, child)
        if t == "(":
            self.next()
            node = self.parse_expr()
            self.expect(")")
            return node
        if t == ")":
            raise ParseError("unexpected ')' (unbalanced parentheses)")
        if t.startswith("["):
            raise ParseError(f"unexpected/misplaced interval token: {t!r}")
        raise ParseError(f"unexpected token: {t!r}")


def parse(tokens_or_str):
    """Parse a token list or a whitespace string into an AST.
    Raises ParseError on any illegal input."""
    toks = tokenize(tokens_or_str)
    if not toks:
        raise ParseError("empty input")
    p = _Parser(toks)
    node = p.parse_expr()
    if not p.at_end():
        raise ParseError(f"trailing tokens starting at {p.peek()!r}")
    return node


# --------------------------------------------------------------------------- #
# Validation (semantic checks on a parsed / constructed AST)
# --------------------------------------------------------------------------- #
def _check_interval(interval, op):
    if interval is None:
        return None
    a, b = interval
    if not isinstance(a, int) or a < 0:
        return f"interval lower bound must be a non-negative int, got {a!r}"
    if b != "infinite":
        if not isinstance(b, int) or b < a:
            return f"interval upper bound {b!r} must be int >= lower bound {a}"
    if op not in INTERVAL_OPS:
        return f"operator {op!r} must not carry an interval"
    return None


def validate(ast):
    """Return (ok, message). message == '' when ok."""
    try:
        kind = ast[0]
    except (TypeError, IndexError):
        return False, f"not an AST node: {ast!r}"

    if kind == "atom":
        name = ast[1]
        if not (isinstance(name, str) and PROP_RE.match(name)):
            return False, f"illegal atom: {name!r}"
        return True, ""

    if kind == "un":
        _, op, interval, child = ast
        if op not in UNARY_OPS:
            return False, f"illegal unary operator: {op!r}"
        # interval legality (incl. "negation must not carry an interval",
        # since negation is not in INTERVAL_OPS) is handled once, here.
        err = _check_interval(interval, op)
        if err:
            return False, err
        return validate(child)

    if kind == "bin":
        _, op, interval, left, right = ast
        if op not in BINARY_OPS:
            return False, f"illegal binary operator: {op!r}"
        # interval legality (incl. "only until may carry an interval") is
        # handled once, here, via _check_interval's INTERVAL_OPS membership test.
        err = _check_interval(interval, op)
        if err:
            return False, err
        ok, msg = validate(left)
        if not ok:
            return False, msg
        return validate(right)

    return False, f"unknown node kind: {kind!r}"


# --------------------------------------------------------------------------- #
# AST -> canonical string
# --------------------------------------------------------------------------- #
def _interval_str(interval):
    if interval is None:
        return ""
    a, b = interval
    return f" [{a},{b}]"


def ast_to_string(ast):
    """Canonical parenthesized string (round-trip stable under parse)."""
    kind = ast[0]
    if kind == "atom":
        return ast[1]
    if kind == "un":
        _, op, interval, child = ast
        child_str = ast_to_string(child)
        # A binary child already renders with its own outer parens, and an atom
        # needs none; only a (bare-rendering) unary child must be wrapped by its
        # unary parent -- matching the main-file convention, e.g.
        #   finally ( globally prop_1 )   but   globally ( prop_2 and prop_3 ).
        if child[0] == "un":
            child_str = f"( {child_str} )"
        return f"{op}{_interval_str(interval)} {child_str}"
    if kind == "bin":
        _, op, interval, left, right = ast
        return (f"( {ast_to_string(left)} {op}{_interval_str(interval)} "
                f"{ast_to_string(right)} )")
    raise ValueError(f"cannot stringify node: {ast!r}")


# --------------------------------------------------------------------------- #
# Canonical equivalence key (STL, per-language)
# --------------------------------------------------------------------------- #
# stl_parser's ast_to_string does NOT normalise commutativity, so semantically
# equal samples (e.g. "A and B" vs "B and A") would be counted as distinct when
# clustering self-consistency samples. This builds a canonical hashable key that
# normalises, mirroring canonical_v2._canon (the SpaTiaL analogue):
#   - commutative operators (and/or/equal): operands sorted
#   - De Morgan pushdown:  !(A and B) -> !A or !B ,  !(A or B) -> !A and !B
#   - double-negation elimination:  !!A -> A
# Intervals, imply/until operand order are compared exactly. (On the current
# data the De Morgan / double-neg branches are never triggered - commutativity
# alone accounts for every change - but they are included for correctness.)
_COMMUTATIVE = {"and", "or", "equal"}


def _canon_ast(a):
    kind = a[0]
    if kind == "atom":
        return ("atom", a[1])
    if kind == "un":
        op, interval, child = a[1], a[2], a[3]
        if op == "negation":
            if child[0] == "un" and child[1] == "negation":        # !!A -> A
                return _canon_ast(child[3])
            if child[0] == "bin" and child[1] in ("and", "or"):     # De Morgan
                dual = "or" if child[1] == "and" else "and"
                nl = ("un", "negation", None, child[3])
                nr = ("un", "negation", None, child[4])
                return _canon_ast(("bin", dual, child[2], nl, nr))
        return ("un", op, interval, _canon_ast(child))
    if kind == "bin":
        op, interval = a[1], a[2]
        left, right = _canon_ast(a[3]), _canon_ast(a[4])
        if op in _COMMUTATIVE:
            left, right = sorted([left, right], key=repr)
        return ("bin", op, interval, left, right)
    raise ValueError(f"cannot canonicalise node: {a!r}")


def canonical_key(tokens_or_str):
    """Commutativity/De-Morgan/double-neg canonical key for an STL formula.
    Returns a hashable key; raises ParseError on illegal input."""
    return _canon_ast(parse(tokens_or_str))


# =========================================================================== #
# Unit tests
# =========================================================================== #
def _run_unit_tests():
    """Return (passed, failed, details[])."""
    results = []

    def ok(name, cond, extra=""):
        results.append((name, bool(cond), extra))

    def parses_to(name, s, expected_canonical):
        try:
            ast = parse(s)
            got = ast_to_string(ast)
            ok(name, got == expected_canonical, f"got {got!r}")
        except Exception as e:
            ok(name, False, f"raised {e!r}")

    def roundtrips(name, s):
        try:
            ast = parse(s)
            s1 = ast_to_string(ast)
            ast2 = parse(s1)
            ok(name, ast == ast2 and ast_to_string(ast2) == s1, f"canon {s1!r}")
        except Exception as e:
            ok(name, False, f"raised {e!r}")

    def raises(name, s, must_contain=None):
        try:
            parse(s)
            ok(name, False, "did NOT raise")
        except ParseError as e:
            if must_contain is not None and must_contain not in str(e):
                ok(name, False, f"msg {str(e)!r} missing {must_contain!r}")
            else:
                ok(name, True)
        except Exception as e:
            ok(name, False, f"raised non-ParseError {e!r}")

    def valid_ast(name, ast):
        v, msg = validate(ast)
        ok(name, v, f"validate rejected valid AST: {msg}")

    def invalid_ast(name, ast):
        v, msg = validate(ast)
        ok(name, (not v) and bool(msg), f"validate accepted invalid AST (msg={msg!r})")

    # ---- valid: every operator ----
    parses_to("atom", "prop_1", "prop_1")
    parses_to("and", "( prop_1 and prop_2 )", "( prop_1 and prop_2 )")
    parses_to("or", "( prop_1 or prop_2 )", "( prop_1 or prop_2 )")
    parses_to("imply", "( prop_1 imply prop_2 )", "( prop_1 imply prop_2 )")
    parses_to("equal", "( prop_1 equal prop_2 )", "( prop_1 equal prop_2 )")
    parses_to("negation", "negation prop_1", "negation prop_1")
    parses_to("globally_noiv", "globally prop_1", "globally prop_1")
    parses_to("finally_noiv", "finally prop_1", "finally prop_1")
    parses_to("until_noiv", "( prop_1 until prop_2 )", "( prop_1 until prop_2 )")

    # ---- valid: intervals (with / without) ----
    parses_to("globally_iv", "globally [0,5] prop_1", "globally [0,5] prop_1")
    parses_to("finally_iv", "finally [12,100] prop_1", "finally [12,100] prop_1")
    parses_to("until_iv", "( prop_1 until [176,415] prop_2 )",
              "( prop_1 until [176,415] prop_2 )")
    parses_to("infinite_iv", "finally [5,infinite] prop_1",
              "finally [5,infinite] prop_1")

    # ---- valid: nesting / structure ----
    parses_to("nested_imply",
              "globally ( ( prop_2 and prop_1 ) imply prop_3 )",
              "globally ( ( prop_2 and prop_1 ) imply prop_3 )")
    parses_to("unary_over_unary", "finally ( globally prop_1 )",
              "finally ( globally prop_1 )")
    parses_to("neg_over_binary", "negation ( prop_1 and prop_2 )",
              "negation ( prop_1 and prop_2 )")
    parses_to("readme_deep",
              "( ( ( prop_2 until [176,415] prop_1 ) and prop_3 ) equal prop_4 )",
              "( ( ( prop_2 until [176,415] prop_1 ) and prop_3 ) equal prop_4 )")
    parses_to("double_neg_bare", "negation negation prop_1",
              "negation ( negation prop_1 )")

    # ---- valid: same-operator associative chains (left-assoc fold) ----
    parses_to("and_3chain", "( prop_1 and prop_2 and prop_3 )",
              "( ( prop_1 and prop_2 ) and prop_3 )")
    parses_to("or_3chain", "( prop_1 or prop_2 or prop_3 )",
              "( ( prop_1 or prop_2 ) or prop_3 )")
    parses_to("or_4chain_units",
              "( ( prop_1 until prop_2 ) or ( prop_3 until prop_4 ) or prop_5 )",
              "( ( ( prop_1 until prop_2 ) or ( prop_3 until prop_4 ) ) or prop_5 )")
    roundtrips("rt_and3chain", "( prop_1 and prop_2 and prop_3 and prop_4 )")
    parses_to("list_input_ok",
              ["globally", "(", "finally", "prop_1", "and", "finally",
               "prop_2", ")"],
              "globally ( finally prop_1 and finally prop_2 )")

    # ---- round-trip stability ----
    roundtrips("rt_1", "globally ( ( prop_3 or prop_1 ) imply negation ( finally prop_2 ) )")
    roundtrips("rt_2", "( finally [5,infinite] prop_1 imply globally [0,9] prop_2 )")
    roundtrips("rt_3", "finally ( globally ( prop_1 until [2,7] prop_2 ) )")

    # ---- illegal inputs must raise ----
    raises("unbalanced_open", "( prop_1")
    raises("unbalanced_close", "prop_1 )")
    raises("extra_close", "( prop_1 ) )")
    raises("bad_token", "globally foo")
    raises("bad_atom", "prop_x")
    raises("malformed_interval", "finally [0,] prop_1")
    raises("interval_space_split", "globally [0, 120] prop_1")
    raises("interval_on_negation", "negation [0,5] prop_1")
    raises("interval_on_and", "( prop_1 and [0,5] prop_2 )")
    raises("empty_input", "")
    raises("dangling_binop", "( prop_1 and )")
    raises("chained_mixed_and_or", "( prop_1 and prop_2 or prop_3 )",
           must_contain="chained")
    raises("chained_imply_3", "( prop_1 imply prop_2 imply prop_3 )",
           must_contain="chained")
    raises("chained_equal_3", "( prop_1 equal prop_2 equal prop_3 )",
           must_contain="chained")
    raises("chained_until_3", "( prop_1 until prop_2 until prop_3 )",
           must_contain="chained")
    raises("chained_mixed_imply_until",
           "( prop_2 imply ( prop_4 and prop_5 ) until ( prop_3 and prop_1 ) )",
           must_contain="chained")

    # ---- validate() direct tests (AST built by hand; unreachable via parse) ----
    _atom = ("atom", "prop_1")
    _atom2 = ("atom", "prop_2")
    # valid side
    valid_ast("val_until_iv",
              ("bin", "until", (2, 7), _atom, _atom2))
    valid_ast("val_globally_iv",
              ("un", "globally", (0, 5), _atom))
    valid_ast("val_nested_ok",
              ("un", "globally", None,
               ("bin", "imply", None,
                ("bin", "and", None, _atom, _atom2),
                ("un", "finally", (1, 3), ("atom", "prop_3")))))
    # invalid side (a-e from the review)
    invalid_ast("inv_negation_interval",
                ("un", "negation", (0, 5), ("atom", "prop_1")))
    invalid_ast("inv_and_interval",
                ("bin", "and", (0, 5), _atom, _atom2))
    invalid_ast("inv_bad_atom", ("atom", "prop_x"))
    invalid_ast("inv_interval_upper_lt_lower",
                ("un", "globally", (5, 2), _atom))
    invalid_ast("inv_unknown_node", ("foo", "bar", None))

    passed = sum(1 for _, c, _ in results if c)
    failed = [r for r in results if not r[1]]
    return passed, failed, results


# =========================================================================== #
# Round-trip acceptance over splits/
# =========================================================================== #
def _iter_split_stls():
    """Yield (id, stl_tokens) for every record across all split files."""
    if not os.path.isdir(SPLITS_DIR):
        return
    for fname in sorted(os.listdir(SPLITS_DIR)):
        if not fname.endswith(".jsonl"):
            continue
        with open(os.path.join(SPLITS_DIR, fname), encoding="utf-8") as fh:
            for raw in fh:
                raw = raw.strip()
                if not raw:
                    continue
                d = json.loads(raw)
                yield d.get("id", "?"), d["stl_tokens"], fname


def _roundtrip_acceptance():
    """parse -> ast_to_string -> re-parse; AST must be identical.

    Defensive de-duplication: the same STL string is checked only once, even if
    it recurs across records/files. The splits are STL-disjoint by construction
    so raw and unique counts should match here; the guard prevents a future
    change to the split structure from silently inflating the checked count.

    Returns (raw_total, unique_total, ok_count, mismatches[], parse_fail[])."""
    raw_total = 0
    ok = 0
    mismatches = []
    parse_fail = []
    seen = set()
    for _id, tokens, fname in _iter_split_stls():
        raw_total += 1
        key = " ".join(tokens)
        if key in seen:
            continue
        seen.add(key)
        try:
            ast1 = parse(tokens)
            s1 = ast_to_string(ast1)
            ast2 = parse(s1)
            if ast1 == ast2 and ast_to_string(ast2) == s1:
                ok += 1
            else:
                mismatches.append((_id, fname, key, s1))
        except ParseError as e:
            parse_fail.append((_id, fname, key, str(e)))
    return raw_total, len(seen), ok, mismatches, parse_fail


# =========================================================================== #
# Main / self-check report
# =========================================================================== #
def main():
    passed, failed, all_results = _run_unit_tests()
    total_tests = len(all_results)

    raw_total, uniq_total, ok, mismatches, parse_fail = _roundtrip_acceptance()

    W = []
    a = W.append
    a("# stl_parser.py - self-check report\n")
    a("## Unit tests\n")
    a(f"- total: {total_tests}")
    a(f"- passed: {passed}")
    a(f"- failed: {len(failed)}\n")
    if failed:
        a("Failed cases:\n")
        for name, _c, extra in failed:
            a(f"- {name}: {extra}")
        a("")
    else:
        a("All unit tests passed.\n")

    a("## Round-trip acceptance over splits/\n")
    a("parse -> ast_to_string -> re-parse; ASTs must be identical.\n")
    if raw_total == 0:
        a("No split files found under splits/ (run build_splits.py first).\n")
    else:
        rate = 100.0 * ok / uniq_total
        a(f"- raw records across split files: {raw_total}")
        a(f"- unique STL checked (deduped): {uniq_total}")
        if raw_total != uniq_total:
            a(f"- NOTE: raw != unique ({raw_total} vs {uniq_total}); "
              f"{raw_total - uniq_total} duplicate STL string(s) collapsed.")
        else:
            a("- raw == unique (splits are STL-disjoint, as expected).")
        a(f"- round-trip consistent: {ok}")
        a(f"- parse failures: {len(parse_fail)}")
        a(f"- round-trip mismatches: {len(mismatches)}")
        a(f"- consistency rate: {rate:.4f}%\n")
        if parse_fail:
            a("Parse failures (up to 20):\n")
            for _id, fname, s, err in parse_fail[:20]:
                a(f"- [{fname} {_id}] {err}")
                a(f"  `{s[:200]}`")
            a("")
        if mismatches:
            a("Round-trip mismatches (up to 20):\n")
            for _id, fname, s, s1 in mismatches[:20]:
                a(f"- [{fname} {_id}] in : `{s[:180]}`")
                a(f"                 out: `{s1[:180]}`")
            a("")
        if not parse_fail and not mismatches:
            a("Result: PASS - 100% round-trip consistency, no parse failures.\n")

    with open(SELFCHECK_PATH, "w", encoding="utf-8") as fh:
        fh.write("\n".join(W) + "\n")

    # console
    print(f"[unit] {passed}/{total_tests} passed, {len(failed)} failed")
    if uniq_total:
        print(f"[roundtrip] raw={raw_total} unique={uniq_total} "
              f"consistent={ok} ({100.0*ok/uniq_total:.4f}%), "
              f"parse_fail={len(parse_fail)}, mismatch={len(mismatches)}")
    print(f"[out] {SELFCHECK_PATH}")

    # non-zero exit if anything failed (useful for CI / gating module 2/3)
    if failed or parse_fail or mismatches:
        sys.exit(1)


if __name__ == "__main__":
    main()
