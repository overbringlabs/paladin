#!/usr/bin/env python3
"""D7 ph1 module goldens for the paladin grounding port.

Ports clairic_runtime/grounding.py (state_only / document_only gates and
numbers()) plus the model.py numeral machinery it consumes (NUMERAL_RUN,
NUMERAL_READINGS, numeral_convention, numeral_values) into C++
(tools/server/server-grounding.{h,cpp}); this generator is the oracle.

usage: python3 tests/heuristics/gen_grounding.py [--ref DIR] [--out FILE]

Sections written to tests/heuristics/grounding.json:
- state_only / document_only: hand-built instruction specs (phrase
  variants, guard interaction, exclusion prefixes, ";"-cutoff corners,
  type/knowledge truthiness, derived-number gate, KeyError cases).
- numeral_convention: hand-built convention-detection texts (stated
  patterns, run agreement, language fallback, US-language veto).
- numeral_values: printed numerals under each convention (both-form
  dedup, form precedence, Arabic-Indic digits, separator alphabets).
- numbers: grouped readings with spans (sign walk, Sc currency walk,
  parenthesis accounting, exponents, consumed_end overlap).
- fuzz_numbers / fuzz_convention / fuzz_gates: seeded differential fuzz
  over the numeral and instruction domains.
- source / fuzz_source: the grounding.Source constraint surface
  (branch-1 literal enumeration, branch-2 passthrough, branch-3 text
  grammars, throw parity) over hand-built corners + seeded fuzz.

Decimal recording contract: values are recorded as CANONICAL
digit-string + exponent pairs ({"digits", "exp", "neg"}), matching the
C++ dec model - trailing/leading zeros stripped, zero = empty digits,
zero sign dropped. "value_str" carries the reference str() for
provenance only (unnormalized values may print trailing zeros); the
replay test compares values with numeric equality, never value_str.

Reference import: grounding.py uses package-relative imports
(`from . import ar`, `from .model import ...`, jsonschema), so it is
imported as clairic_runtime.grounding with the repo root on sys.path
(model.py pulls torch - installed in the operator environment).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import platform
import random
import sys
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
FUZZ_SEED = 20261215

# ---------------------------------------------------------------- reference load

def load_grounding(ref_dir: Path):
    sys.path.insert(0, str(ref_dir.parent))
    grounding = importlib.import_module("clairic_runtime.grounding")
    # numeral_convention / numeral_values live in model.py and are imported
    # INSIDE grounding.numbers() - not module-level attributes.
    model = importlib.import_module("clairic_runtime.model")
    return grounding, model

# ---------------------------------------------------------------- recorders

def canon(v: Decimal) -> dict[str, Any]:
    """Canonical digit-string + exponent form (the C++ dec contract)."""
    t = v.as_tuple()
    digits = list(t.digits)
    exp = t.exponent
    while digits and digits[0] == 0:
        digits.pop(0)
    if not digits or digits == [0]:
        return {"digits": "", "exp": 0, "neg": False}
    while len(digits) > 1 and digits[-1] == 0:
        digits.pop()
        exp += 1
    return {"digits": "".join(str(d) for d in digits), "exp": exp,
            "neg": bool(t.sign)}

def numbers_record(g, source: str) -> dict[str, Any]:
    case: dict[str, Any] = {"source": source}
    try:
        res = g.numbers(source)
    except Exception as e:  # e.g. int->str digit-limit ValueError
        case["error_type"] = type(e).__name__
        case["error_message"] = str(e)
        return case
    case["expected"] = [
        {"value": canon(v), "value_str": str(v),
         "spans": [list(span) for span in spans]}
        for v, spans in res.items()
    ]
    return case

def gate_record(g, name: str, spec: dict[str, Any]) -> dict[str, Any]:
    case: dict[str, Any] = {"spec": spec}
    try:
        case[name] = getattr(g, name)(spec)
    except Exception as e:
        case["error_" + name] = {"error_type": type(e).__name__,
                                 "error_message": str(e)}
    return case
def convention_record(m, text: str) -> dict[str, Any]:
    return {"text": text, "expected": m.numeral_convention(text)}

def values_record(m, printed: str, convention: str | None) -> dict[str, Any]:
    vals = m.numeral_values(printed, convention)
    return {"printed": printed, "convention": convention,
            "expected": [canon(v) for v in vals],
            "value_strs": [str(v) for v in vals]}

def source_record(g, text: str, normalize: bool,
                  spec: dict[str, Any]) -> dict[str, Any]:
    case: dict[str, Any] = {"text": text, "normalize": normalize,
                            "spec": spec}
    try:
        src = g.Source(text, normalize_whitespace=normalize)
        case["result"] = src.constraint(spec)
    except Exception as e:
        case["error_type"] = type(e).__name__
        case["error_message"] = str(e)
    return case

# ---------------------------------------------------------------- state_only battery

STATE_CASES: list[dict[str, Any]] = [
    {"type": "text", "instructions": "from the state text only."},
    {"type": "text", "instructions": "from state text only"},
    {"type": "text", "instructions": "from accompanying text only"},
    {"type": "text", "instructions": "from the accompanying state text only"},
    {"type": "text", "instructions": "FROM THE STATE TEXT ONLY"},
    {"type": "text", "instructions": "supplied in the accompanying state text"},
    {"type": "number", "instructions": "from the state text only"},
    {"type": "list", "instructions": "from the state text only"},
    {"type": "text", "instructions": ""},
    {"type": "text", "instructions": "use the text"},
    # \b boundaries
    {"type": "text", "instructions": "xfrom the state text only"},
    {"type": "text", "instructions": "from the state text onlyx"},
    # exclusion prefixes: word-boundary + [^.;:\n]*$ anchors
    {"type": "text", "instructions": "do not use the state text from the state text only"},
    {"type": "text", "instructions": "excluding the state text from the state text only"},
    {"type": "text", "instructions": "ignore the state text from the state text only"},
    # ";" cuts the [^.;:\n]* run -> exclusion cannot reach $ -> gate holds
    {"type": "text", "instructions": "do not use the state text; from the state text only"},
    {"type": "text", "instructions": "ignore everything; from the state text only"},
    # guard interaction: guard text is substituted before the if/unless
    # scan, but _STATE_ONLY / _EXCLUDED_SOURCE run on the ORIGINAL text
    {"type": "text", "instructions": "return null if not printed; from the state text only"},
    {"type": "text", "instructions": "return null if absent. from the state text only"},
    {"type": "text", "instructions": "if the state is unclear, return null if absent; from the state text only"},
    {"type": "text", "instructions": "supplied in the accompanying state text, return null only if missing."},
    {"type": "text", "instructions": "return null only if missing; from the state text only"},
    {"type": "text", "instructions": "unless told, return null if absent; from the state text only"},
    # knowledge truthiness (Python truthy: non-empty str/list/True/non-zero num)
    {"type": "text", "instructions": "from the state text only", "knowledge": True},
    {"type": "text", "instructions": "from the state text only", "knowledge": "yes"},
    {"type": "text", "instructions": "from the state text only", "knowledge": [0]},
    {"type": "text", "instructions": "from the state text only", "knowledge": 0},
    {"type": "text", "instructions": "from the state text only", "knowledge": []},
    {"type": "text", "instructions": "from the state text only", "knowledge": False},
    # error corner: missing "type" (reference KeyError)
    {"instructions": "from the state text only"},
]

# ---------------------------------------------------------------- document_only battery

DOCUMENT_CASES: list[dict[str, Any]] = [
    {"type": "text", "instructions": "use only the supplied document"},
    {"type": "text", "instructions": "use the supplied document only"},
    {"type": "text", "instructions": "from the supplied document only"},
    {"type": "text", "instructions": "use only this note"},
    {"type": "text", "instructions": "use only provided text"},
    {"type": "text", "instructions": "provided text only"},
    {"type": "text", "instructions": "use only the document"},
    {"type": "text", "instructions": "use only the text"},
    {"type": "text", "instructions": "use this document"},          # no "only"
    {"type": "text", "instructions": "use only the supplied spreadsheet"},  # not note/document/text
    {"type": "number", "instructions": "use only the supplied document"},
    {"type": "text", "instructions": "Use Only The Supplied Document"},
    # exclusions
    {"type": "text", "instructions": "never use only the supplied document"},
    {"type": "text", "instructions": "don't use only the supplied document"},
    {"type": "text", "instructions": "do not use only the supplied document; use only the supplied document"},
    {"type": "text", "instructions": "ignore the rules; use only the supplied document"},
    {"type": "text", "instructions": "excluding everything, use only the supplied document"},
    {"type": "text", "instructions": "use only the supplied document; never mind it"},
    # derived-number gate: number type only
    {"type": "number", "instructions": "calculate the total from the supplied document only"},
    {"type": "number", "instructions": "sum the values; use only the supplied document"},
    {"type": "number", "instructions": "how many rows; use only the supplied document"},
    {"type": "number", "instructions": "how much; use only the supplied document"},
    {"type": "number", "instructions": "5 + 3; use only the supplied document"},
    {"type": "number", "instructions": "a \u00d7 b; use only the supplied document"},
    {"type": "number", "instructions": "the ratio of x; use only the supplied document"},
    {"type": "number", "instructions": "50 percent; use only the supplied document"},
    {"type": "number", "instructions": "subtract the rest; use only the supplied document"},
    {"type": "number", "instructions": "number of items; use only the supplied document"},
    {"type": "number", "instructions": "count the rows; use only the supplied document"},
    {"type": "text", "instructions": "calculate the total from the supplied document only"},  # text ignores derived
    {"type": "number", "instructions": "5 - 3; use only the supplied document"},  # " - " needs spaces both sides
    # if/unless/compare/combine
    {"type": "text", "instructions": "if needed, use only the supplied document"},
    {"type": "text", "instructions": "unless told otherwise, use only the supplied document"},
    {"type": "text", "instructions": "compare and use only the supplied document"},
    {"type": "text", "instructions": "return null if absent; use only the supplied document"},
    {"type": "text", "instructions": "return null only if missing. use only the supplied document"},
    # knowledge truthiness
    {"type": "text", "instructions": "use only the supplied document", "knowledge": True},
    {"type": "text", "instructions": "use only the supplied document", "knowledge": 0},
    # error corner: missing "type" (reference KeyError)
    {"instructions": "use only the supplied document"},
]

# ---------------------------------------------------------------- numeral_convention battery

CONVENTION_CASES: list[str] = [
    "",
    "no numerals here",
    "1,234.56",                          # single us run -> shown len 1 -> None
    "1,234.56 and 2,345.67",             # two us runs -> us
    "1.234,56",                          # single eu run -> None
    "1.234,56 und 2.345,67",             # two eu runs -> eu
    "1.234,56 and 1,234.56",             # mixed runs -> None
    "1 234 567",                         # space groups, no ,/. -> skipped run
    "Rechnung \u00fcber 1.234,56",       # stated eu (literal) beats language
    "1.234,56",                          # stated eu literal pattern
    "1,234.56 USD",                      # stated us literal pattern
    "Rechnung",                          # language fallback -> eu
    "Albar\u00e1n 1.234,56",             # language word (non-ASCII)
    "Factuur en Pakbon",                 # two language words, no runs -> eu
    "Mexico 1,234.56",                   # stated us wins over language veto
    "M\u00e9xico invoice 1.234,56",      # language_us + single eu run -> None
    "M\u00e9xico Rechnung 1.234,56",     # stated? none; language eu + us veto -> None
    "comma separates the thousands: 1,234.56",   # stated us
    "European notation: 1.234,56",       # stated eu
    "decimal comma used",                # stated eu
    "comma decimals",                    # stated eu
    "dot decimals",                      # stated us
    "comma separates the thousands and the decimal comma",  # stated both -> None
    "1.234,56 with 2.345,67 and 3.456,78",       # three eu runs
    "total 1,234.56 plus 2,345.67 equals 3,580.23",  # three us runs
]

# ---------------------------------------------------------------- numeral_values battery

VALUES_CASES: list[tuple[str, str | None]] = [
    ("1,234.56", "us"),
    ("1,234.56", "eu"),
    ("1,234.56", None),
    ("1.234,56", "eu"),
    ("1.234,56", "us"),
    ("1.234,56", None),
    ("1234", None),
    ("1234", "us"),
    ("1234", "eu"),
    ("1 234", None),
    ("1 234", "eu"),
    ("1'234", "eu"),
    ("1.234.567", "eu"),
    ("1,234,567", "us"),
    ("0.5", None),
    (".5", None),
    ("12,34", None),          # eu form reads comma as decimal mark
    ("1,23", "us"),
    ("1.000", "eu"),
    ("1.000", "us"),          # both-forms dedup: us reading 1.0 wins form 0
    ("1,000", "us"),
    ("1,000", "eu"),          # eu reading 1.0
    ("1,234.5", "us"),
    ("1,234.56,789", "us"),   # no form fullmatches
    ("1234.5678.90", None),   # two dots
    ("-1234", None),          # signs are numbers()-level, not values
    (" 123", None),
    ("\u0661\u0662\u0663\u0664", None),                       # Arabic-Indic
    ("\u0661\u0662\u0663\u0664.\u0665\u0666", None),          # with Arabic decimal mark... form4 needs \u066b
    ("\u0661\u0662\u0663\u0664\u066b\u0665\u0666", None),     # \u066b decimal mark
    ("\u0661\u0662\u0663\u0664\u066c\u0665\u0666\u0667", None),  # \u066c thousands
    ("1\u066b234", None),      # ascii digits + \u066b
    ("00.50", None),          # leading zeros / trailing zero
    ("0", None),
    ("000", "eu"),
]

# ---------------------------------------------------------------- numbers battery

NUMBERS_SOURCES: list[str] = [
    "Total 1,234.56 USD",
    "(1,234.56)",
    "-5",
    "5 - 3",                  # alnum guard keeps 3 positive
    "5 -3",
    "-3 and 5",
    "x-3",                    # alnum guard keeps 3 positive
    "$-5",                    # Sc walk consumes the currency sign
    "(12)",                   # parenthesis accounting -> negative
    "1.234,56 EUR and 1,234.56 USD",
    "1.5e308",                # float overflow -> inf -> dropped
    "2e400",                  # exponent > 308 -> skipped
    "1e12345",                # exponent digits > 4 -> skipped
    "1.5E-300",
    "100.0",
    "0.0",
    "1 234 567",              # space-grouped eu run
    "\u0627\u0644\u0645\u0628\u0644\u063a \u0661\u0662\u0663\u0664\u066b\u0665\u0666",  # Arabic
    "12,34 56",               # unreadable run -> split fragments
    "1,234.56",
    "price: (1,234.56) net",
    "a + b",
    "1,234.56\u00a0and\u00a02,345.67",
    "50 % of 1,000 is 500",
    "1.234,56 und 2.345,67",
    "x 12 y 34 z",
    "-\u22125",               # double minus sign walk
    "1,234,567.89",
    "item 42, row 7 of 10",
    "\u20ac1\u00a0234\u202f567",  # Sc + nbsp groups
    "1e3 2e4",                # two exponent runs
    "0.0000001",
    "123456789012345678901234567890123456789012345678901234567890",  # 70-digit integer
    "1.23456789012345678901234567890e10",  # >28 significant digits, integral after scaling? no
    "(5) and (-5)",
    "see 1,234.56; not 2,345.67",
]

# ---------------------------------------------------------------- source battery
# grounding.py Source (281-417): the constraint surface. Cases are
# (text, normalize, spec) triples; the recorder pins the
# result-or-throw parity. Branch coverage: branch 1 (number/enum
# literal enumeration, document-numbers pool filter, None append),
# branch 2 (oversize + minLength/maxLength/pattern passthrough),
# branch 3 (text grammars, ws-collapse n-states, nullable starts,
# boolean/object fallthrough), and the throw domains (KeyError,
# TypeError, both ValueErrors). "pattern" + a passing string
# candidate is NEVER seeded: the port throws std::logic_error there
# (documented domain limit - the reference applies re.search).

SOURCE_CASES: list[tuple[str, bool, dict[str, Any]]] = [
    # branch 3: plain text grammars (nullable default / False / 0 / truthy str)
    ("Invoice 42 due 2026-12-15", False, {"type": "text"}),
    ("Invoice 42 due 2026-12-15", True, {"type": "text", "nullable": False}),
    ("Invoice 42 due 2026-12-15", True, {"type": "text", "nullable": 0}),
    ("Invoice 42 due 2026-12-15", True, {"type": "text", "nullable": "yes"}),
    # ws-collapse: n-states appear only when the collapse changes text
    ("Total  42\n\nUSD  7", True, {"type": "text"}),
    ("  spaced   out\ttext ", True, {"type": "text"}),
    ("same", True, {"type": "text"}),
    # normalization vetoes: knowledge / source_only / _physical_row_scope
    ("Total  42\n\nUSD  7", True, {"type": "text", "knowledge": True}),
    ("Total  42\n\nUSD  7", True, {"type": "text", "knowledge": 0}),
    ("Total  42\n\nUSD  7", True, {"type": "text", "source_only": False}),
    ("Total  42\n\nUSD  7", True, {"type": "text", "_physical_row_scope": True}),
    ("Total  42\n\nUSD  7", True, {"type": "text", "_physical_row_scope": False}),
    # _EXACT_TEXT instruction vetoes (+ the \b corner: verbatimx does not match)
    ("Total  42\n\nUSD  7", True,
     {"type": "text", "instructions": "print the characters verbatim"}),
    ("Total  42\n\nUSD  7", True,
     {"type": "text", "instructions": "keep line breaks and spacing"}),
    ("Total  42\n\nUSD  7", True,
     {"type": "text", "instructions": "do not normalize"}),
    ("Total  42\n\nUSD  7", True,
     {"type": "text", "instructions": "white space matters"}),
    ("Total  42\n\nUSD  7", True,
     {"type": "text", "instructions": "new line preserved"}),
    ("Total  42\n\nUSD  7", True,
     {"type": "text", "instructions": "verbatimx here"}),
    ("Total  42\n\nUSD  7", True, {"type": "text", "instructions": ""}),
    # non-str instructions: TypeError under normalize (search reached),
    # silent under no-normalize (short-circuit before allows_)
    ("Total  42", True, {"type": "text", "instructions": 5}),
    ("Total  42", False, {"type": "text", "instructions": 5}),
    # branch 1: text + enum (span filtering, empty-string span corner)
    ("Invoice 42 Total 7", False,
     {"type": "text", "enum": ["Invoice", "Total", "Missing"]}),
    ("Invoice 42 Total 7", False,
     {"type": "text", "enum": ["Invoice"], "nullable": False}),
    ("Invoice 42 Total 7", False, {"type": "text", "enum": ["", "Invoice"]}),
    ("Invoice 42", False, {"type": "text", "enum": ["Invoice", "Total"]}),
    ("Invoice 42 Total 7", False,
     {"type": "text", "enum": ["Invoice", "Total 42"], "minLength": 5}),
    # enum-kind specs (ar_schema: {"enum": values} only, None appended when nullable)
    ("Invoice 42 Total", False, {"type": "enum", "enum": ["Invoice", "Total"]}),
    ("Invoice 42 Total", False,
     {"type": "enum", "enum": ["Invoice", "Total"], "nullable": False}),
    # branch 2 passthrough: minLength/maxLength/pattern/oversize
    ("Invoice 42", False, {"type": "text", "minLength": 3}),
    ("Invoice 42", False, {"type": "text", "maxLength": 100}),
    ("Invoice 42", False, {"type": "text", "pattern": "^Invoice"}),
    ("x" * 4100, False, {"type": "text"}),
    # branch 1: number ebnf literals (span-excluded float, negative, bounds)
    ("Invoice 42 due 1,234.56 EUR -7", False, {"type": "number"}),
    ("USD42 3.5 plain7", False, {"type": "number", "integer": True}),
    ("USD 42 plain 7 EUR 9", False, {"type": "number", "minimum": 8}),
    ("USD 42 plain 7 EUR 9", False, {"type": "number", "maximum": 8}),
    ("USD 42 plain 7 EUR 9", False, {"type": "number", "exclusiveMinimum": 7}),
    ("USD 42 plain 7 EUR 9", False, {"type": "number", "exclusiveMaximum": 8}),
    ("USD 42 plain 3.14 EUR 9", False, {"type": "number", "minimum": 3.5}),
    ("Invoice 42 Total 99", False, {"type": "number", "enum": [42, 99]}),
    ("Invoice 42", False, {"type": "number", "enum": [42, 99], "nullable": False}),
    ("Invoice 42", False, {"type": "number", "enum": [42, "x"]}),
    ("Invoice 42", False, {"type": "number", "enum": [42], "minimum": 100}),
    # document_numbers: gate phrases + the span-context pool filter
    ("USD42 plain7 EUR9 USD 5 plain 6", False,
     {"type": "number", "instructions": "use only the supplied document text"}),
    ("USD42 plain7 EUR9 USD 5 plain 6", False, {"type": "number"}),
    ("USD 42 plain 7 EUR 9", False,
     {"type": "number", "instructions": "use only the supplied document text",
      "source_only": True}),
    ("USD 42 plain 7 EUR 9", False,
     {"type": "number",
      "instructions": "from the accompanying state text only"}),
    # boolean/object fallthrough to the branch-3 grammar (pinned quirk)
    ("Invoice 42", False, {"type": "boolean"}),
    ("Invoice 42", False,
     {"type": "object", "properties": {"x": {"type": "text"}}}),
    # empty source
    ("", False, {"type": "text"}),
    ("", False, {"type": "number"}),
    # throw domains
    ("Invoice 42", False, {"instructions": "use the document"}),  # KeyError
    ("", False, {"type": "text", "nullable": False}),  # Empty-source ValueError
    ("Invoice 42", False,
     {"type": "text", "nullable": False,
      "enum": ["Missing"]}),  # no-literal ValueError
]

# ---------------------------------------------------------------- fuzz

DIGIT_GROUPS = ["0", "1", "9", "12", "34", "123", "2345", "1234567", "007",
                "987654321", "00", "42"]
SEPS = [",", ".", "'", " ", "\u00a0", "\u202f", "\u2009", "\u2007",
        "\u066b", "\u066c"]
SIGNS = ["-", "+", "\u2212", "$", "\u20ac", "(", ")", "\u00a5"]
NUM_WORDS = ["USD", "EUR", "total", "Rechnung", "x", "e3", "e-4", "E+308",
             "e99999", "M\u00e9xico", "1.234,56", "1,234.56", "%"]
JOINERS = [" ", ", ", "; ", ". ", "\n", "\t", ""]

GATE_FRAGS = ["use only the supplied document", "use only the supplied text",
              "from the state text only", "from the accompanying state text only",
              "supplied in the accompanying state text", "return null if absent;",
              "return null if not printed;", "return null only if missing.",
              "do not", "not", "ignore", "excluding", "never", "don't",
              "calculate the total", "how many", "if", "unless", "compare",
              "combine", "5 + 3", "sum the values", "1,234.56", ";", ".", "\n",
              "Albar\u00e1n", "M\u00e9xico", "Rechnung", "verbatim", "x"]
GATE_TYPES: list[Any] = ["text", "number", "list", 5, "", None]  # None = omit
GATE_KNOWLEDGE: list[Any] = [True, False, 0, 1, "", "yes", [], None, 0.0, "x"]

def fuzz_numbers(rng: random.Random, count: int) -> list[str]:
    out = []
    for _ in range(count):
        parts: list[str] = []
        for _ in range(rng.randint(1, 5)):
            kind = rng.randint(0, 4)
            if kind == 0:
                parts.append(rng.choice(DIGIT_GROUPS))
            elif kind == 1:
                parts.append(rng.choice(SEPS) + rng.choice(DIGIT_GROUPS))
            elif kind == 2:
                parts.append(rng.choice(SIGNS) + rng.choice(DIGIT_GROUPS))
            elif kind == 3:
                parts.append(rng.choice(NUM_WORDS))
            else:
                parts.append(rng.choice(JOINERS))
            if rng.random() < 0.5:
                parts.append(rng.choice(JOINERS))
        out.append("".join(parts))
    return out

def fuzz_convention(rng: random.Random, count: int) -> list[str]:
    out = []
    for _ in range(count):
        parts = []
        for _ in range(rng.randint(1, 6)):
            kind = rng.randint(0, 3)
            if kind == 0:
                parts.append(rng.choice(DIGIT_GROUPS))
            elif kind == 1:
                parts.append(rng.choice(SEPS))
            elif kind == 2:
                parts.append(rng.choice(NUM_WORDS))
            else:
                parts.append(rng.choice(JOINERS))
        out.append("".join(parts))
    return out

def fuzz_gates(rng: random.Random, count: int) -> list[dict[str, Any]]:
    out = []
    for _ in range(count):
        spec: dict[str, Any] = {}
        typ = rng.choice(GATE_TYPES)
        if typ is not None or rng.random() < 0.8:
            spec["type"] = typ
        kn = rng.choice(GATE_KNOWLEDGE)
        if kn is not None or rng.random() < 0.8:
            spec["knowledge"] = kn
        if rng.random() < 0.9:
            spec["instructions"] = "".join(
                rng.choice(GATE_FRAGS) for _ in range(rng.randint(1, 5)))
        elif rng.random() < 0.5:
            spec["instructions"] = rng.choice([5, None, [], True])
        out.append(spec)
    return out

SOURCE_TEXT_FRAGS = [
    "Invoice", "Total", "42", "1,234.56", "-7", "3.14", "USD42", "EUR 9",
    "plain7", "x-5", "  ", "\n", "\t", " ", ".", ",", "due", "amount",
    "USD", "7", "0", "1E2", "(42)",
]
SOURCE_INSTRUCTIONS = [
    "", "use only the supplied document text",
    "from the accompanying state text only",
    "print the characters verbatim", "keep line breaks and spacing",
    "do not normalize whitespace", "extract the total amount",
]

def fuzz_source(rng: random.Random, count: int) -> list[dict[str, Any]]:
    out = []
    for _ in range(count):
        text = "".join(rng.choice(SOURCE_TEXT_FRAGS)
                       for _ in range(rng.randint(1, 6)))
        t = rng.choice(["text", "number"])
        spec: dict[str, Any] = {"type": t}
        if rng.random() < 0.3:
            spec["nullable"] = rng.choice([True, False])
        if rng.random() < 0.35:
            spec["enum"] = (["Invoice", "Total", ""] if t == "text"
                            else [5, 42, 99])
        if rng.random() < 0.25:
            spec["instructions"] = rng.choice(SOURCE_INSTRUCTIONS)
        if rng.random() < 0.15:
            spec["knowledge"] = rng.choice([True, False])
        if rng.random() < 0.1:
            spec["source_only"] = rng.choice([True, False])
        if rng.random() < 0.1:
            spec["_physical_row_scope"] = rng.choice([True, False])
        if t == "number":
            if rng.random() < 0.2:
                spec["integer"] = rng.choice([True, False])
            if rng.random() < 0.25:
                spec[rng.choice(["minimum", "maximum", "exclusiveMinimum",
                                 "exclusiveMaximum"])] = \
                    rng.choice([0, 7, 42, 100, 3.5])
        else:
            if rng.random() < 0.15:
                spec[rng.choice(["minLength", "maxLength"])] = \
                    rng.choice([1, 5, 50])
        out.append({"text": text, "normalize": rng.random() < 0.5,
                    "spec": spec})
    return out

# ---------------------------------------------------------------- main

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ref", type=Path,
                        default=Path("/tmp/clairic-ref/clairic_runtime"),
                        help="directory containing the reference clairic_runtime package")
    parser.add_argument("--out", type=Path, default=HERE / "grounding.json")
    args = parser.parse_args()

    g, m = load_grounding(args.ref)
    ref_path = args.ref / "grounding.py"
    model_path = args.ref / "model.py"

    rng = random.Random(FUZZ_SEED)
    sections: dict[str, list[dict[str, Any]]] = {
        "state_only": [gate_record(g, "state_only", s) for s in STATE_CASES],
        "document_only": [gate_record(g, "document_only", s) for s in DOCUMENT_CASES],
        "numeral_convention": [convention_record(m, s) for s in CONVENTION_CASES],
        "numeral_values": [values_record(m, p, c) for p, c in VALUES_CASES],
        "numbers": [numbers_record(g, s) for s in NUMBERS_SOURCES],
        "fuzz_numbers": [numbers_record(g, s)
                         for s in fuzz_numbers(rng, 150)],
        "fuzz_convention": [convention_record(m, s)
                            for s in fuzz_convention(rng, 150)],
        "fuzz_gates": [{**gate_record(g, "state_only", s),
                        **{k: v for k, v in gate_record(g, "document_only", s).items()
                           if k != "spec"}}
                       for s in fuzz_gates(rng, 150)],
        "source": [source_record(g, t, n, s) for (t, n, s) in SOURCE_CASES],
        "fuzz_source": [source_record(g, c["text"], c["normalize"], c["spec"])
                        for c in fuzz_source(rng, 60)],
    }

    goldens = {
        "meta": {
            "module": "grounding",
            "reference": str(ref_path),
            "reference_sha256": hashlib.sha256(ref_path.read_bytes()).hexdigest(),
            "model_reference": str(model_path),
            "model_reference_sha256":
                hashlib.sha256(model_path.read_bytes()).hexdigest(),
            "fuzz_seed": FUZZ_SEED,
            "python": platform.python_version(),
            "generated": date.today().isoformat(),
            "generator": "tests/heuristics/gen_grounding.py",
            "consumer": "tests/test-grounding.cpp",
        },
        "sections": sections,
    }

    args.out.write_text(json.dumps(goldens, indent=1, ensure_ascii=False) + "\n")
    counts = {name: len(cases) for name, cases in sections.items()}
    print(f"wrote {args.out}: {counts}")
    return 0

if __name__ == "__main__":
    sys.exit(main())
