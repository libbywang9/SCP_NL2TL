"""
NL2SpaTiaL shared configuration.
Single source of truth for predicates, objects, regions, constants, and templates.
All modules import from here.
"""

import os
import time

# --------------------------------------------------------------------------- #
# External dataset roots
# --------------------------------------------------------------------------- #
# Absolute path to the NL2TL dataset directory (read-only for the STL-extension
# pipeline). NL2TL is a sibling of the scp_stl repo. Resolved from this
# file's location so it is independent of the caller's cwd. Override via the
# NL2TL_DATA_ROOT env var if the checkout lives elsewhere.
NL2TL_DATA_ROOT = os.environ.get(
    "NL2TL_DATA_ROOT",
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "NL2TL", "dataset")),
)

# Full paths to the specific NL2TL files used by the STL-extension pipeline.
# NOTE: these point at a LOCAL download copy of the NL2TL Google-Drive dataset;
# the directory names embed the Drive export timestamp. On a new machine, only
# these lines need to change -- scripts reference the constants, never rebuild
# timestamped paths themselves.
NL2TL_MAIN_LIFTED = os.path.join(
    NL2TL_DATA_ROOT,
    "Data_lifted_total39378_05_19-20260718T222941Z-1-001",
    "Data_lifted_total39378_05_19",
    "lifted_data.jsonl",
)
# Domain-specific transfer files, in source-priority order
# (Circuit > Navigation > GLTL > CW). Each value is a list of file paths.
_DTD = os.path.join(
    NL2TL_DATA_ROOT,
    "Data_transfer_domain-20260718T222942Z-1-001",
    "Data_transfer_domain",
)
NL2TL_DOMAIN_FILES = {
    "Circuit": [os.path.join(_DTD, "circuit_total_refined.jsonl")],
    "Navigation": [os.path.join(_DTD, "navi_total_refined.jsonl")],
    "GLTL": [
        os.path.join(_DTD, "GLTL_train_8923_for_transfer_word_midfix.jsonl"),
        os.path.join(_DTD, "GLTL_test_2232_for_transfer_word_midfix.jsonl"),
    ],
    "CW": [os.path.join(_DTD, "CW_total_3382_for_transfer_word_midfix.jsonl")],
}

OBJECTS = ["obj_r", "obj_b", "obj_g", "obj_y"]
REGIONS = ["reg_sort", "reg_shelf", "reg_table"]
UNIVERSE = OBJECTS + REGIONS

CONSTANTS = {
    "epsilon_c": 0.05,                      
    "epsilon_f": 0.2,                       
    "epsilon":   0.01,                            
    "kappa":     0.1,                                    
    "rho":       0.05,                           
    "tau":       0.05,                   
}

PREDICATES = {
    "Touch": {
        "args": "oo",
        "template": "{i} is in contact with {j}",
        "formula_fmt": "Touch({i}, {j})",
    },
    "closeTo": {
        "args": "oo",
        "template": "the distance between {i} and {j} is at most {epsilon_c}",
        "formula_fmt": "closeTo({i}, {j})",
    },
    "farFrom": {
        "args": "oo",
        "template": "the distance between {i} and {j} is at least {epsilon_f}",
        "formula_fmt": "farFrom({i}, {j})",
    },
    "ovlp": {
        "args": "oo",
        "template": "{i} overlaps {j}",
        "formula_fmt": "ovlp({i}, {j})",
    },
    "partOvlp": {
        "args": "oo",
        "template": "{i} partially overlaps {j}",
        "formula_fmt": "partOvlp({i}, {j})",
    },
    "enclIn": {
        "args": "or",
        "template": "{i} lies strictly inside {j}",
        "formula_fmt": "enclIn({i}, {j})",
    },
    "LeftOf": {
        "args": "oo",
        "template": "{i} is strictly to the left of {j} (margin {kappa})",
        "formula_fmt": "LeftOf({i}, {j})",
    },
    "RightOf": {
        "args": "oo",
        "template": "{i} is strictly to the right of {j} (margin {kappa})",
        "formula_fmt": "RightOf({i}, {j})",
    },
    "Above": {
        "args": "oo",
        "template": "{i} is strictly above {j} (margin {kappa})",
        "formula_fmt": "Above({i}, {j})",
    },
    "Below": {
        "args": "oo",
        "template": "{i} is strictly below {j} (margin {kappa})",
        "formula_fmt": "Below({i}, {j})",
    },
    "Betweenpx": {
        "args": "ooo",
        "template": "along the x-axis, {b} lies strictly between {a} and {c}",
        "formula_fmt": "Betweenpx({a}, {b}, {c})",
    },
    "Betweenpy": {
        "args": "ooo",
        "template": "along the y-axis, {b} lies strictly between {a} and {c}",
        "formula_fmt": "Betweenpy({a}, {b}, {c})",
    },
    "oriented": {
        "args": "oo",
        "template": "the heading of {i} is aligned with that of {j} (within {kappa})",
        "formula_fmt": "oriented({i}, {j})",
    },
}

OPERATOR_TEMPLATES = {
                        
    "G":       "throughout [{a},{b}], ({phi}) holds",
    "F":       "sometime within [{a},{b}], ({phi}) holds",
    "U":       "within [{a},{b}], ({phi2}) becomes true; until then, ({phi1}) holds",
                       
    "Not":     "it is not the case that ({phi})",
    "And_2":   "({phi1}) and ({phi2}) both hold",
    "Or_2":    "either ({phi1}) or ({phi2}) holds",
    "Implies": "if ({phi1}) holds, then ({phi2}) must hold",
}

AND_JOINER = " and "
OR_JOINER = " or "

TEMPORAL_UNARY = ["G", "F"]                                                  
TEMPORAL_BINARY = ["U"]                                            
BOOLEAN_UNARY = ["Not"]                                            
BOOLEAN_NARY = ["And", "Or"]                                                      
BOOLEAN_BINARY = ["Implies"]                                             

ALL_OPERATORS = TEMPORAL_UNARY + TEMPORAL_BINARY + BOOLEAN_UNARY + BOOLEAN_NARY + BOOLEAN_BINARY

DEFAULT_D_MAX = 2                                                      
DEFAULT_B_MAX = 2                                                          
DEFAULT_NUM_SAMPLES = 30
DEFAULT_TIME_RANGE = (0, 30)                                                   
DEFAULT_TIME_MIN_SPAN = 5                                     
DEFAULT_TIME_MAX_SPAN = 15                                    

# Prefer the OPENAI_API_KEY env var; the hardcoded value is a fallback so scripts
# run without env setup. Set the env var (see below) to override / retire it.
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY") or "REDACTED"
DEFAULT_MODEL = "gpt-5.2"
DEFAULT_TEMPERATURE = 0.0
PARAPHRASE_TEMPERATURE = 0.7
PARAPHRASES_PER_SAMPLE = 5

_REASONING_PREFIXES = ("o1", "o3", "o4", "gpt-5")

def is_reasoning_model(model_name: str) -> bool:
    """Check if a model is a reasoning model (o1/o3/o4/GPT-5 series)."""
    name = model_name.lower().strip()
    return any(name.startswith(p) for p in _REASONING_PREFIXES)

_MAX_RETRIES = 8
_INITIAL_WAIT = 5.0            

def create_chat_completion(client, model: str, messages: list,
                           temperature: float = 0.0,
                           max_tokens: int = 1024, **kwargs):
    """
    Compatibility wrapper for client.chat.completions.create().

    Automatically adapts parameters based on model type:
      - GPT-4o/4.1: uses max_tokens, temperature, system role (standard)
      - o1/o3/o4/GPT-5/5.2: uses max_completion_tokens, skips temperature,
        converts system→developer role

    Includes automatic retry with exponential backoff for rate-limit (429) errors.
    """
    reasoning = is_reasoning_model(model)

    adapted_messages = []
    for msg in messages:
        if msg["role"] == "system" and reasoning:
            adapted_messages.append({"role": "developer", "content": msg["content"]})
        else:
            adapted_messages.append(msg)

    api_kwargs = {
        "model": model,
        "messages": adapted_messages,
    }

    if reasoning:
                                                                    
        api_kwargs["max_completion_tokens"] = max_tokens * 4
    else:
        api_kwargs["max_tokens"] = max_tokens

    if not reasoning:
        api_kwargs["temperature"] = temperature

    api_kwargs.update(kwargs)

    for attempt in range(_MAX_RETRIES):
        try:
            return client.chat.completions.create(**api_kwargs)
        except Exception as e:
            err_str = str(e)
            is_rate_limit = "429" in err_str or "rate_limit" in err_str.lower()
            if is_rate_limit and attempt < _MAX_RETRIES - 1:
                wait = _INITIAL_WAIT * (2 ** attempt)
                print(f"[Rate limit] Waiting {wait:.1f}s before retry {attempt + 2}/{_MAX_RETRIES}...")
                time.sleep(wait)
            else:
                raise
