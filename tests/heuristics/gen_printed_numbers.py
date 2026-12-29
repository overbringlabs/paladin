#!/usr/bin/env python3
"""D7 ph1 module goldens for the paladin printed_numbers port.

The reference modules (clairic_runtime/printed_numbers.py + its ar.py
dependency) are the golden oracle: this generator loads them from the real
package and records their outputs for a fixed battery.
tests/test-printed-numbers.cpp replays the same battery in C++ against the
ported tools/server/server-printed-numbers.{h,cpp} and deep-compares,
including the reference exception class and message for error cases
(jsonschema ValidationError records the type alone - its message text is
implementation detail and failure_reason only compares
str(error) == "not_in_source").

Regenerate after any reference change (the reference tree is ephemeral; the
golden file is the committed artifact and records its provenance in meta):

    python3 tests/heuristics/gen_printed_numbers.py \
        --ref /path/to/clairic_runtime [--out tests/heuristics/printed-numbers.json]

Battery composition:
  - literal: the instruction-screening matrix (transform stems, negation
    removal incl. don't/do-not/never and \\s+ runs, Unicode-apostrophe trap,
    knowledge truthiness, non-str instructions, word-boundary cases like
    "recalculate");
  - payment_property: the row-shape gate matrix (2 properties, one text +
    one number, literal parent and children, non-dict children, insertion
    order of the returned number name);
  - payment_lists: the "[.\\n]|\\bExclude\\b" split triggers (period,
    newline, case-insensitive Exclude), payments?/received word order,
    negation words, NBSP boundaries, Arabic-Indic digits in instructions,
    non-selectable shapes;
  - normalize: the _NUMBER gate matrix (parens XOR/sign-both/paren+sign,
    currency symbols + codes icase, comma grouping incl. the bad-grouping
    and 4-digit-group rejects, exponents, the int64 exponent-overflow
    boundary, Nonfinite, unit stripping incl. case sensitivity and NBSP
    rstrip, full-isspace stripping, Arabic-Indic digits via the port's
    normalization map, superscript/fraction rejects, type/None/bool
    TypeErrors, ValidationError constraints (minimum/maximum/exclusive/
    enum), HALF_UP quantize ties both directions, the integer flag);
  - normalize_number (ar.py): passthrough kinds, bool TypeError, missing
    type KeyError vs the None short-circuit ordering, the repr->Decimal
    path (2.675 -> 2.68), decimals True/False/-2/0, the str/list/dict
    decimals TypeErrors (prec arithmetic + float->Decimal conversion
    messages, pinned by probe), -0.0 preservation, int64 boundary;
  - prepare: payment injection (parent PPI append, first-occurrence child
    injection vs append, duplicate-row dedup, the isdigit child gate incl.
    the hand-crafted U+00B2 suffix, no-children skip, already-present
    skip), the contract pass (scalar/list/row branches, key orders,
    nullable defaults, row-in-payment_rows independent of payment_lists);
  - normalize_row: the number-vs-text current-type dispatch, source check
    + media bypass, KeyError on missing property/input, row validation
    (additionalProperties/required/pattern/min constraints on UNPROCESSED
    properties too), null rows against nullable row specs;
  - predictions: valid gating, success stamping (printed_value/
    normalization_method), the not_in_source vs invalid_printed_number
    failure mapping, update() key-order pinning (expected_keys), media
    bypass, KeyError propagation for a missing prediction name;
  - seeded differential fuzz: random field specs/instructions/value soups
    through the full prepare -> record -> normalize_predictions chain
    (fixed seed 20261215).

Known port approximations (documented in the module header, not gated):
Python \\s/\\w/\\d are Unicode; the port normalizes subjects before its
regexes (whitespace->' ', Nd->ASCII, digit-property/letters->'a',
currency->'$', else '#') and hand-scans the split triggers on original
bytes. Scripts outside the letter table and homoglyph completions of ASCII
keywords are recorded divergence classes; the battery stays inside the
covered space. int64-overflow integer results and >10^10 decimal
materializations are domain limits (unreachable behind the finiteness
pre-checks); the fuzz stays in domain.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import random
import sys
from datetime import date
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
FUZZ_SEED = 20261215

TEXT = {"type": "text"}
NUM = {"type": "number"}


def row_props(props: dict, **kw) -> dict:
    spec = {"type": "object", "properties": props}
    spec.update(kw)
    return spec


def plist(a: Any, b: Any = None) -> dict:
    """One arg = instructions (row items default); two args = (items, instructions)."""
    if b is None:
        return {"type": "list", "items": ROW_ITEMS, "instructions": a}
    return {"type": "list", "items": a, "instructions": b}


ROW_ITEMS = {"type": "object", "properties": {"desc": TEXT, "amount": NUM}}


# ---------------------------------------------------------------- reference load

def load_refs(ref_dir: Path):
    sys.path.insert(0, str(ref_dir.parent))
    import clairic_runtime.ar as ar  # noqa: PLC0415
    import clairic_runtime.printed_numbers as pn  # noqa: PLC0415
    return pn, ar


def record_call(fn, *args) -> dict[str, Any]:
    try:
        return {"expected": fn(*args)}
    except Exception as e:  # noqa: BLE001 - the battery stays in-domain; the
        # broad catch exists so a domain leak fails loudly here instead of
        # aborting the generator mid-battery.
        from jsonschema import ValidationError  # noqa: PLC0415
        if isinstance(e, ValidationError):
            return {"error_type": "ValidationError"}
        if isinstance(e, (ValueError, TypeError, KeyError, OverflowError)):
            return {"error_type": type(e).__name__, "error_message": str(e)}
        raise


def kind_sig(v: Any) -> Any:
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "bool"
    if isinstance(v, int):
        return "int"
    if isinstance(v, float):
        return "float"
    if isinstance(v, str):
        return "str"
    if isinstance(v, dict):
        return {k: kind_sig(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [kind_sig(x) for x in v]
    return type(v).__name__


def rec_scalar(fn, *args) -> dict[str, Any]:
    case = record_call(fn, *args)
    if "expected" in case:
        case["expected_kinds"] = kind_sig(case["expected"])
    return case


# ------------------------------------------------------------------- literal

def lit(instr: Any = None, **kw) -> dict[str, Any]:
    spec: dict[str, Any] = {}
    if instr is not None:
        spec["instructions"] = instr
    spec.update(kw)
    return spec


LITERAL_CASES: list[dict[str, Any]] = [
    {"spec": lit("Copy the total")},
    {"spec": lit("Calculate the total")},
    {"spec": lit("Do not calculate the total")},
    {"spec": lit("Don't compute the total")},
    {"spec": lit("never derive the total")},
    {"spec": lit("DO NOT CONVERT anything")},
    {"spec": lit("do\n\tnot normalize the value")},
    {"spec": lit("do not  calculate")},
    {"spec": lit("normalization required")},
    {"spec": lit("summarize please")},
    {"spec": lit("recalculate the sum")},
    {"spec": lit("The calculator is broken")},
    {"spec": lit("group the rows")},
    {"spec": lit("deduplicate entries")},
    {"spec": lit("combine sections")},
    {"spec": lit("aggregate totals")},
    {"spec": lit("convert units")},
    {"spec": lit("Deriving values")},
    {"spec": lit("  compute   totals  ")},
    {"spec": lit("Calculating...")},
    {"spec": lit("do not guess")},
    {"spec": lit("never ever calculate")},
    {"spec": lit("Copy. Do not calculate.")},
    {"spec": lit("Copy. Don\u2019t calculate.")},
    {"spec": lit("exclude the tips")},
    {"spec": {}},
    {"spec": lit("")},
    {"spec": {"instructions": 5}},
    {"spec": {"instructions": ["calculate"]}},
    {"spec": {"instructions": None}},
    {"spec": lit("copy", knowledge=True)},
    {"spec": lit("copy", knowledge=False)},
    {"spec": lit("copy", knowledge=0)},
    {"spec": lit("copy", knowledge="x")},
    {"spec": lit("copy", knowledge=None)},
]

# --------------------------------------------------------- payment_property

PAYMENT_PROPERTY_CASES: list[dict[str, Any]] = [
    {"spec": row_props({"desc": TEXT, "amount": NUM})},
    {"spec": row_props({"amount": NUM, "desc": TEXT})},
    {"spec": row_props({"desc": TEXT, "amount": NUM, "x": TEXT})},
    {"spec": row_props({"desc": TEXT})},
    {"spec": row_props({})},
    {"spec": {"type": "text", "properties": {"desc": TEXT, "amount": NUM}}},
    {"spec": {"type": "object"}},
    {"spec": row_props({"desc": TEXT, "amount": NUM},
                       instructions="calculate the amount")},
    {"spec": row_props({"desc": {"type": "text", "instructions": "calculate"},
                        "amount": NUM})},
    {"spec": row_props({"desc": "text", "amount": NUM})},
    {"spec": row_props({"desc": TEXT, "a": TEXT})},
    {"spec": row_props({"d": NUM, "a": NUM})},
    {"spec": row_props({"desc": TEXT, "amount": NUM}, knowledge=True)},
    {"spec": row_props({"desc": {"type": "text", "knowledge": True},
                        "amount": NUM})},
    {"spec": row_props({"desc": TEXT, "amount": {"type": "number", "integer": True}})},
    {"spec": row_props({"desc": TEXT, "amount": NUM},
                       instructions="Copy the payment. Exclude tips.")},
    {"spec": row_props({"desc": {"type": "text", "minLength": 3}, "amount": NUM})},
    {"spec": row_props({"desc": {"type": "text", "nullable": False}, "amount": NUM})},
]

# ------------------------------------------------------------- payment_lists

PAYMENT_LISTS_CASES: list[dict[str, Any]] = [
    {"fields": {"payments": plist(ROW_ITEMS, "Copy every payment received. Exclude tips.")}},
    {"fields": {"receipts": plist(ROW_ITEMS, "List the receipts. Do not exclude anything.")}},
    {"fields": {"p": plist(ROW_ITEMS, "Copy all received payments")}},
    {"fields": {"p": plist(ROW_ITEMS, "Copy payments received without tips")}},
    {"fields": {"p": plist(ROW_ITEMS, "Never list payments received")}},
    {"fields": {"p": plist(ROW_ITEMS, "Copy payments Exclude received")}},
    {"fields": {"p": plist(ROW_ITEMS, "Copy payments\nreceived amounts")}},
    {"fields": {"p": plist(ROW_ITEMS, "Copy payments received\nExclude tips")}},
    {"fields": {"p": plist(ROW_ITEMS, "copy payments received")}},
    {"fields": {"p": plist(ROW_ITEMS, "COPY PAYMENTS RECEIVED")}},
    {"fields": {"p": plist(ROW_ITEMS, "Exclude payments received")}},
    {"fields": {"p": plist(ROW_ITEMS, "Copy payment received")}},
    {"fields": {"p": plist(ROW_ITEMS, "Copy payments\u00a0received")}},
    {"fields": {"p": plist(ROW_ITEMS, "Copy \u0661\u0662\u0663 payments received")}},
    {"fields": {"p": plist(ROW_ITEMS, "Payments received: ignore the rest")}},
    {"fields": {"p": plist("number", "Copy payments received")}},
    {"fields": {"p": plist({"type": "text"}, "Copy payments received")}},
    {"fields": {"p": {"type": "list", "instructions": "Copy payments received"}}},
    {"fields": {"p": {"type": "text", "items": ROW_ITEMS,
                      "instructions": "Copy payments received"}}},
    {"fields": {"p": plist({"desc": TEXT, "amount": NUM, "x": TEXT},
                           "Copy payments received")}},
    {"fields": {"p": plist(ROW_ITEMS, "calculate payments received")}},
    {"fields": {"p": plist(ROW_ITEMS, "")}},
    {"fields": {"p": plist(ROW_ITEMS, "Copy payments. received")}},
    {"fields": {"p": plist(ROW_ITEMS, "payments received and exclude nothing")}},
    {"fields": {"p": plist(ROW_ITEMS, "Ignoring payments received")}},
    {"fields": {"p": plist(ROW_ITEMS, "Do not exclude payments received")}},
    {"fields": {"p": plist(ROW_ITEMS, "Received payments. Do not exclude tips.")}},
    {"fields": {"p": plist(ROW_ITEMS, "Copy payments received. Exclude tips.")}},
    {"fields": {"payments": plist(ROW_ITEMS, "Copy payments received"),
                "receipts": plist(ROW_ITEMS, "List receipts")}},
    {"fields": {"p": plist(ROW_ITEMS, "payments\u2003received")}},
]

# ----------------------------------------------------------------- normalize

NORMALIZE_CASES: list[dict[str, Any]] = [
    {"value": "42", "spec": NUM},
    {"value": "42.5", "spec": NUM},
    {"value": "0", "spec": NUM},
    {"value": "0.0", "spec": NUM},
    {"value": "0.000", "spec": NUM},
    {"value": "(12.50)", "spec": NUM},
    {"value": "(42)", "spec": NUM},
    {"value": "(0)", "spec": NUM},
    {"value": "$1,234.56", "spec": NUM},
    {"value": "\u20ac50", "spec": NUM},
    {"value": "\u00a35", "spec": NUM},
    {"value": "\u00a5100", "spec": NUM},
    {"value": "USD 25", "spec": NUM},
    {"value": "usd25", "spec": NUM},
    {"value": "EUR\u00a010", "spec": NUM},
    {"value": "+5", "spec": NUM},
    {"value": "-5", "spec": NUM},
    {"value": "5+", "spec": NUM},
    {"value": "-$5", "spec": NUM},
    {"value": "$-5", "spec": NUM},
    {"value": "(5", "spec": NUM},
    {"value": "5)", "spec": NUM},
    {"value": "(5+", "spec": NUM},
    {"value": "+5-", "spec": NUM},
    {"value": "5-", "spec": NUM},
    {"value": "1e3", "spec": NUM},
    {"value": "1.5E+2", "spec": NUM},
    {"value": "2e-2", "spec": NUM},
    {"value": "1e1000000", "spec": NUM},
    {"value": "1e400", "spec": NUM},
    {"value": "1e99999999999999999999", "spec": NUM},
    {"value": "1e-99999999999999999999", "spec": NUM},
    {"value": "9223372036854775807", "spec": {"type": "number", "integer": True}},
    {"value": "12,34", "spec": NUM},
    {"value": "1,234", "spec": NUM},
    {"value": "1,234,567.89", "spec": NUM},
    {"value": "1234,567", "spec": NUM},
    {"value": "  42  ", "spec": NUM},
    {"value": "\u00a042\u3000", "spec": NUM},
    {"value": "\u200042\u205f", "spec": NUM},
    {"value": "42 kg", "spec": {"type": "number", "unit": "kg"}},
    {"value": "42kg", "spec": {"type": "number", "unit": "kg"}},
    {"value": "42 KG", "spec": {"type": "number", "unit": "kg"}},
    {"value": "42\u00a0kg", "spec": {"type": "number", "unit": "kg"}},
    {"value": "42 kg", "spec": NUM},
    {"value": "5 kg", "spec": {"type": "number", "unit": "kg", "decimals": 2}},
    {"value": None, "spec": NUM},
    {"value": 5, "spec": NUM},
    {"value": True, "spec": NUM},
    {"value": 5.5, "spec": NUM},
    {"value": [], "spec": NUM},
    {"value": "abc", "spec": NUM},
    {"value": "", "spec": NUM},
    {"value": "  ", "spec": NUM},
    {"value": "\u0661\u0662\u0663", "spec": NUM},
    {"value": "\u0663.\u06f5", "spec": NUM},
    {"value": "\u00b23", "spec": NUM},
    {"value": "\u00bd", "spec": NUM},
    {"value": "\u0661\u066c\u0662\u0663\u0664", "spec": NUM},
    {"value": "42", "spec": {"type": "text"}},
    {"value": "42", "spec": {"type": "number", "minimum": 50}},
    {"value": "42", "spec": {"type": "number", "maximum": 50}},
    {"value": "42", "spec": {"type": "number", "enum": [42]}},
    {"value": "42", "spec": {"type": "number", "enum": [43]}},
    {"value": "-5", "spec": {"type": "number", "minimum": 0}},
    {"value": "42.5", "spec": {"type": "number", "minimum": 42.5}},
    {"value": "42.5", "spec": {"type": "number", "exclusiveMinimum": 42.5}},
    {"value": "42.5", "spec": {"type": "number", "exclusiveMaximum": 43}},
    {"value": "42.5", "spec": {"type": "number", "integer": True}},
    {"value": "42.4", "spec": {"type": "number", "integer": True}},
    {"value": "43.5", "spec": {"type": "number", "integer": True}},
    {"value": "-42.5", "spec": {"type": "number", "integer": True}},
    {"value": "2.675", "spec": {"type": "number", "decimals": 2}},
    {"value": "2.674", "spec": {"type": "number", "decimals": 2}},
    {"value": "2.665", "spec": {"type": "number", "decimals": 2}},
    {"value": "-2.675", "spec": {"type": "number", "decimals": 2}},
    {"value": "1234.5678", "spec": {"type": "number", "decimals": 2}},
    {"value": "0.5", "spec": {"type": "number", "decimals": 0}},
    {"value": "-0.5", "spec": {"type": "number", "decimals": 0}},
    {"value": "1.5", "spec": {"type": "number", "decimals": 0}},
    {"value": "2.5", "spec": {"type": "number", "decimals": 0}},
    {"value": "42", "spec": {"type": "number", "decimals": 0}},
    {"value": "42", "spec": {"type": "number", "nullable": False}},
    {"value": "42", "spec": {"type": "number", "unit": ""}},
]

# -------------------------------------------------------- normalize_number

NORMALIZE_NUMBER_CASES: list[dict[str, Any]] = [
    {"value": None, "spec": NUM},
    {"value": None, "spec": {}},
    {"value": 5, "spec": NUM},
    {"value": 5.5, "spec": NUM},
    {"value": -0.0, "spec": NUM},
    {"value": 0.1 + 0.2, "spec": NUM},
    {"value": 1e16, "spec": NUM},
    {"value": 1e15, "spec": NUM},
    {"value": True, "spec": NUM},
    {"value": False, "spec": NUM},
    {"value": 5, "spec": {"type": "text"}},
    {"value": 5, "spec": {}},
    {"value": "1.5", "spec": NUM},
    {"value": "abc", "spec": NUM},
    {"value": 5.5, "spec": {"type": "number", "decimals": 2}},
    {"value": 2.675, "spec": {"type": "number", "decimals": 2}},
    {"value": 2.665, "spec": {"type": "number", "decimals": 2}},
    {"value": 1234, "spec": {"type": "number", "decimals": 2}},
    {"value": 5, "spec": {"type": "number", "decimals": 0}},
    {"value": 5, "spec": {"type": "number", "decimals": True}},
    {"value": 5, "spec": {"type": "number", "decimals": False}},
    {"value": 5, "spec": {"type": "number", "decimals": -2}},
    {"value": 1234, "spec": {"type": "number", "decimals": -2}},
    {"value": 5, "spec": {"type": "number", "decimals": "2"}},
    {"value": 5, "spec": {"type": "number", "decimals": 2.5}},
    {"value": 5, "spec": {"type": "number", "decimals": 2.0}},
    {"value": 5, "spec": {"type": "number", "decimals": [1]}},
    {"value": 5, "spec": {"type": "number", "decimals": {}}},
    {"value": None, "spec": {"type": "number", "decimals": "2"}},
    {"value": "1.5", "spec": {"type": "number", "decimals": 2}},
    {"value": 5.0, "spec": {"type": "number", "integer": True}},
    {"value": 5, "spec": {"type": "number", "integer": True}},
    {"value": 2.5, "spec": {"type": "number", "integer": True}},
]

# ------------------------------------------------------------------ prepare

def prepare_rec(fields: dict, rows: list) -> dict[str, Any]:
    f, c = PN.prepare(fields, payment_rows=rows)
    return {"fields": fields, "payment_rows": rows,
            "expected_fields": f, "expected_contracts": c,
            "expected_fields_kinds": kind_sig(f),
            "expected_contracts_kinds": kind_sig(c)}


def build_prepare_cases() -> list[dict[str, Any]]:
    return [
    # parent-only injection; children absent from fields
    prepare_rec({"payments": plist("Copy every payment received"),
                 "notes": {"type": "text", "instructions": "Copy notes"}},
                ["payments.item0", "payments.item1"]),
    # children: append (no instructions), first-occurrence replace
    prepare_rec({"payments": plist("Copy payments received"),
                 "payments.item0": row_props({"desc": TEXT, "amount": NUM}),
                 "payments.item1": row_props(
                     {"desc": TEXT, "amount": NUM},
                     instructions="Copy payments received amount")},
                ["payments.item0", "payments.item1"]),
    # parent already carries the PPI -> skip
    prepare_rec({"payments": plist(
        "Copy payments received" + PN.PAYMENT_PRESENCE_INSTRUCTION),
        "payments.item0": row_props({"desc": TEXT, "amount": NUM})},
        ["payments.item0"]),
    # no digit-suffixed children -> parent untouched
    prepare_rec({"payments": plist("Copy payments received"),
                 "other.item0": row_props({"desc": TEXT, "amount": NUM})},
                ["other.item0"]),
    # the isdigit child gate: 0 and U+00B2 pass, X and empty suffix fail
    prepare_rec({"payments": plist("Copy payments received"),
                 "payments.item0": row_props({"desc": TEXT, "amount": NUM}),
                 "payments.item\u00b2": row_props({"desc": TEXT, "amount": NUM}),
                 "payments.itemX": row_props({"desc": TEXT, "amount": NUM}),
                 "payments.item": row_props({"desc": TEXT, "amount": NUM})},
                ["payments.item0", "payments.item\u00b2", "payments.itemX",
                 "payments.item"]),
    # duplicate rows dedup (set semantics): single injection
    prepare_rec({"payments": plist("Copy payments received"),
                 "payments.item0": row_props({"desc": TEXT, "amount": NUM})},
                ["payments.item0", "payments.item0"]),
    # scalar source_only -> contract + text swap
    prepare_rec({"total": {"type": "number", "source_only": True,
                           "instructions": "Copy the total"}}, []),
    # scalar source_only falsy -> untouched
    prepare_rec({"total": {"type": "number", "source_only": False,
                           "instructions": "Copy the total"}}, []),
    # scalar source_only, instructions missing, nullable False
    prepare_rec({"total": {"type": "number", "source_only": True,
                           "nullable": False}}, []),
    # list number source_only -> items text + COPY, no contract
    prepare_rec({"amounts": {"type": "list", "source_only": True,
                             "items": "number", "instructions": "Copy amounts"}},
                []),
    # list source_only with dict items -> neither branch
    prepare_rec({"payments": {
        "type": "list", "source_only": True, "items": ROW_ITEMS,
        "instructions": "Copy payments received"}}, []),
    # row in payment_rows independent of payment_lists selection
    prepare_rec({"misc": row_props({"desc": TEXT, "amount": NUM})}, ["misc"]),
    # row-shaped spec NOT in payment_rows -> untouched
    prepare_rec({"misc": row_props({"desc": TEXT, "amount": NUM})}, []),
    # row child with 3 properties: parent still injected, child skipped
    prepare_rec({"payments": plist("Copy payments received"),
                 "payments.item0": row_props(
                     {"desc": TEXT, "amount": NUM, "x": TEXT})},
                ["payments.item0"]),
    # first-occurrence replace: second copy of the parent instructions stays
    prepare_rec({"payments": plist("Copy payments received"),
                 "payments.item0": row_props(
                     {"desc": TEXT, "amount": NUM},
                     instructions="Copy payments received. "
                                  "Copy payments received. done")},
                ["payments.item0"]),
    # two selected parents
    prepare_rec({"payments": plist("Copy payments received"),
                 "receipts": plist("Copy all received payments"),
                 "payments.item0": row_props({"desc": TEXT, "amount": NUM}),
                 "receipts.item0": row_props({"desc": TEXT, "amount": NUM})},
                ["payments.item0", "receipts.item0"]),
    # row child without instructions -> plain append
    prepare_rec({"payments": plist("Copy payments received"),
                 "payments.item0": row_props({"desc": TEXT, "amount": NUM},
                                             instructions="")},
                ["payments.item0"]),
    # child instructions without the parent's -> plain append
    prepare_rec({"payments": plist("Copy payments received"),
                 "payments.item0": row_props({"desc": TEXT, "amount": NUM},
                                             instructions="Copy the row")},
                ["payments.item0"]),
]

# ------------------------------------------------------------ normalize_row

ROW_CONTRACT = {
    "row": row_props({"desc": TEXT, "amount": NUM}),
    "properties": {"amount": NUM},
}
ROW_RECORD = {
    "input": "Invoice total 42.50 EUR paid",
    "fields": {"payments": row_props({"desc": TEXT, "amount": NUM})},
}

NORMALIZE_ROW_CASES: list[dict[str, Any]] = [
    {"raw": {"desc": "Invoice total", "amount": "42.50"},
     "contract": ROW_CONTRACT, "record": ROW_RECORD, "name": "payments"},
    {"raw": None, "contract": ROW_CONTRACT, "record": ROW_RECORD,
     "name": "payments"},
    {"raw": {"desc": "Invoice total", "amount": 42.5},
     "contract": ROW_CONTRACT, "record": ROW_RECORD, "name": "payments"},
    {"raw": {"desc": "Invoice total", "amount": True},
     "contract": ROW_CONTRACT, "record": ROW_RECORD, "name": "payments"},
    {"raw": {"desc": "Invoice total", "amount": "42.50"},
     "contract": ROW_CONTRACT,
     "record": {"input": "Invoice total 42.50 EUR",
                "fields": {"payments": row_props(
                    {"desc": TEXT, "amount": {"type": "text"}})}},
     "name": "payments"},
    {"raw": {"desc": "Invoice total", "amount": "99.99"},
     "contract": ROW_CONTRACT,
     "record": {"input": "Invoice total 42.50 EUR",
                "fields": {"payments": row_props(
                    {"desc": TEXT, "amount": {"type": "text"}})}},
     "name": "payments"},
    {"raw": {"desc": "Invoice total", "amount": "42.50"},
     "contract": ROW_CONTRACT,
     "record": {"input": "Invoice total 42.50 EUR",
                "fields": {"payments": row_props(
                    {"desc": TEXT, "amount": {"type": "text"}})},
                "_media_payload": {"p": 1}},
     "name": "payments"},
    {"raw": {"desc": "Invoice"}, "contract": ROW_CONTRACT,
     "record": ROW_RECORD, "name": "payments"},
    {"raw": {"desc": "Invoice total", "amount": "42.50", "extra": 1},
     "contract": ROW_CONTRACT, "record": ROW_RECORD, "name": "payments"},
    {"raw": "notobject", "contract": ROW_CONTRACT, "record": ROW_RECORD,
     "name": "payments"},
    {"raw": 5, "contract": ROW_CONTRACT, "record": ROW_RECORD, "name": "payments"},
    {"raw": {"desc": "Invoice total", "amount": "42.50"},
     "contract": ROW_CONTRACT,
     "record": {"input": "Invoice total 42.50 EUR"}, "name": "payments"},
    {"raw": {"desc": "Invoice total", "amount": "42.50"},
     "contract": {"row": row_props({"desc": TEXT, "amount": NUM},
                                   nullable=False),
                  "properties": {"amount": NUM}},
     "record": ROW_RECORD, "name": "payments"},
    {"raw": None, "contract": {"row": row_props({"desc": TEXT, "amount": NUM},
                                                 nullable=False),
                               "properties": {"amount": NUM}},
     "record": ROW_RECORD, "name": "payments"},
    {"raw": {"desc": "Invoice total", "amount": "42.50"},
     "contract": {"row": row_props({"desc": {"type": "text", "minLength": 30},
                                    "amount": NUM}),
                  "properties": {"amount": NUM}},
     "record": ROW_RECORD, "name": "payments"},
    {"raw": {"desc": "invoice total", "amount": "42.50"},
     "contract": {"row": row_props({"desc": {"type": "text", "pattern": "^[A-Z]"},
                                    "amount": NUM}),
                  "properties": {"amount": NUM}},
     "record": ROW_RECORD, "name": "payments"},
    {"raw": {"desc": "Invoice total", "amount": "42.50"},
     "contract": {"row": row_props({"desc": TEXT,
                                    "amount": {"type": "number", "minimum": 50}}),
                  "properties": {"amount": NUM}},
     "record": ROW_RECORD, "name": "payments"},
    {"raw": {"desc": "Invoice total", "amount": "42.50"},
     "contract": ROW_CONTRACT,
     "record": {"input": "Invoice total 42.50 EUR",
                "fields": {"payments": row_props({"desc": TEXT})}},
     "name": "payments"},
]

# -------------------------------------------------------------- predictions

SCALAR_CONTRACT = {"scalar": NUM}


def rec(contracts: dict, input_text: Any = "Invoice total 42.50 EUR",
        media: Any = None, fields: Any = None) -> dict:
    # input_text=None omits the key entirely (the missing-input KeyError case)
    r: dict[str, Any] = {"_meta": {"printed_numbers": contracts}}
    if input_text is not None:
        r["input"] = input_text
    if media is not None:
        r["_media_payload"] = media
    if fields is not None:
        r["fields"] = fields
    return r


def pred_rec(contracts: dict, predictions: dict, **kw) -> dict[str, Any]:
    r = rec(contracts, **kw)
    out = PN.normalize_predictions(r, predictions)
    case = {"record": r, "predictions": predictions, "expected": out,
            "expected_kinds": kind_sig(out)}
    case["expected_keys"] = list(out.keys())
    return case


def build_predictions_cases() -> list[dict[str, Any]]:
    return [
    # scalar success: stamping + preservation
    pred_rec({"total": SCALAR_CONTRACT},
             {"total": {"value": "42.50", "valid": True, "confidence": 0.9,
                        "span": [1, 2]}}),
    # not_in_source: failure mapping + update order
    pred_rec({"total": SCALAR_CONTRACT},
             {"total": {"value": "99.99", "valid": True, "confidence": 0.9,
                        "span": [1, 2]}}),
    # invalid printed number
    pred_rec({"total": SCALAR_CONTRACT},
             {"total": {"value": "abc", "valid": True, "confidence": 0.9,
                        "span": [1, 2]}},
             input_text="abc and 42.50"),
    # media payload bypasses the source check
    pred_rec({"total": SCALAR_CONTRACT},
             {"total": {"value": "99.99", "valid": True, "confidence": 0.9,
                        "span": [1, 2]}},
             media={"p": 1}),
    # raw None -> normalize(None) -> null success
    pred_rec({"total": SCALAR_CONTRACT},
             {"total": {"value": None, "valid": True, "confidence": 0.5,
                        "span": None}}),
    # non-str raw -> not_in_source
    pred_rec({"total": SCALAR_CONTRACT},
             {"total": {"value": 5, "valid": True, "confidence": 0.5,
                        "span": None}}),
    # valid False -> untouched
    pred_rec({"total": SCALAR_CONTRACT},
             {"total": {"value": "42.50", "valid": False, "confidence": 0.0}}),
    # valid missing -> untouched
    pred_rec({"total": SCALAR_CONTRACT}, {"total": {"value": "42.50"}}),
    # truthy non-bool valid -> processed
    pred_rec({"total": SCALAR_CONTRACT},
             {"total": {"value": "42.50", "valid": 1, "confidence": 0.9,
                        "span": [0, 5]}}),
    # missing confidence/span -> update appends them in kwarg order
    pred_rec({"total": SCALAR_CONTRACT},
             {"total": {"value": "99.99", "valid": True}}),
    # missing scalar -> KeyError inside the try -> invalid_printed_number
    pred_rec({"total": {}},
             {"total": {"value": "42.50", "valid": True, "confidence": 0.9,
                        "span": None}}),
    # missing input -> KeyError inside the try -> invalid_printed_number
    pred_rec({"total": SCALAR_CONTRACT},
             {"total": {"value": "42.50", "valid": True, "confidence": 0.9,
                        "span": None}},
             input_text=None),
    # row contract success (current type text -> source check + normalize)
    pred_rec({"payments": {"row": row_props({"desc": TEXT, "amount": NUM}),
                           "properties": {"amount": NUM}}},
             {"payments": {"value": {"desc": "Invoice total",
                                     "amount": "42.50"},
                           "valid": True, "confidence": 0.9, "span": [1, 2]}},
             fields={"payments": row_props({"desc": TEXT,
                                            "amount": {"type": "text"}})}),
    # current type number + str amount: the passthrough returns the string
    # and the row schema rejects it -> invalid_printed_number (pinned quirk)
    pred_rec({"payments": {"row": row_props({"desc": TEXT, "amount": NUM}),
                           "properties": {"amount": NUM}}},
             {"payments": {"value": {"desc": "Invoice total",
                                     "amount": "42.50"},
                           "valid": True, "confidence": 0.9, "span": [1, 2]}},
             fields={"payments": row_props({"desc": TEXT, "amount": NUM})}),
    # current type number + numeric amount: passthrough success
    pred_rec({"payments": {"row": row_props({"desc": TEXT, "amount": NUM}),
                           "properties": {"amount": NUM}}},
             {"payments": {"value": {"desc": "Invoice total",
                                     "amount": 42.5},
                           "valid": True, "confidence": 0.9, "span": [1, 2]}},
             fields={"payments": row_props({"desc": TEXT, "amount": NUM})}),
    # row contract not_in_source (current type text, value absent from input)
    pred_rec({"payments": {"row": row_props({"desc": TEXT, "amount": NUM}),
                           "properties": {"amount": NUM}}},
             {"payments": {"value": {"desc": "Invoice total",
                                     "amount": "99.99"},
                           "valid": True, "confidence": 0.9, "span": None}},
             fields={"payments": row_props({"desc": TEXT,
                                            "amount": {"type": "text"}})}),
    # row raw None
    pred_rec({"payments": {"row": row_props({"desc": TEXT, "amount": NUM}),
                           "properties": {"amount": NUM}}},
             {"payments": {"value": None, "valid": True, "confidence": 0.0}}),
    # two contracts, both processed
    pred_rec({"total": SCALAR_CONTRACT,
              "payments": {"row": row_props({"desc": TEXT, "amount": NUM}),
                           "properties": {"amount": NUM}}},
             {"total": {"value": "42.50", "valid": True, "confidence": 0.9,
                        "span": None},
              "payments": {"value": {"desc": "Invoice total",
                                     "amount": "42.50"},
                           "valid": True, "confidence": 0.9, "span": None}},
             fields={"payments": row_props({"desc": TEXT,
                                            "amount": {"type": "text"}})}),
]

# --------------------------------------------------------------------- fuzz

WORD_POOL = [
    "Copy", "the", "total", "payment", "payments", "received", "Exclude",
    "exclude", "do not", "never", "calculate", "summarize", "amount",
    "tips", ".", "\n", "\u00a0", "received.", "42.50", "1,234", "$",
    "\u20ac", "(", ")", "+", "-", "kg", "USD", "abc", "  ", "Ignore",
    "\u0661\u0662\u0663", "normalization",
]
VALUE_POOL = [
    "42.50", "1,234.56", "$5", "(12.50)", "abc", "", "99.99", "42",
    "-3.5", "1e3", "0", None, 42.5, 7, True, "42.50 EUR", "\u00a042\u3000",
    "2.675",
]
ROW_VALUE_POOL = [
    {"desc": "Invoice total", "amount": "42.50"},
    {"desc": "Invoice total", "amount": "99.99"},
    {"desc": "Invoice total", "amount": 42.5},
    {"desc": "absent", "amount": "42.50"},
    {"desc": "Invoice total", "amount": None},
    None,
    {"desc": "Invoice total", "amount": "abc"},
]


def fuzz_cases(n: int) -> list[dict[str, Any]]:
    rng = random.Random(FUZZ_SEED)
    cases = []
    for i in range(n):
        fields: dict[str, Any] = {}
        rows: list[str] = []
        for f in range(rng.randint(1, 3)):
            name = rng.choice(["payments", "receipts", "total", "amounts",
                               "misc", "notes"])
            if name in fields:
                continue
            kind = rng.choice(["paylist", "row", "scalar", "text", "listnum"])
            instr = " ".join(rng.choice(WORD_POOL)
                             for _ in range(rng.randint(0, 6)))
            if kind == "paylist":
                fields[name] = plist(ROW_ITEMS, instr)
                if rng.random() < 0.8:
                    for k in range(rng.randint(1, 3)):
                        suffix = rng.choice(["0", "1", "2", "X", "\u00b2", ""])
                        rows.append(f"{name}.item{suffix}")
            elif kind == "row":
                fields[name] = row_props({"desc": TEXT, "amount": NUM},
                                         **({"instructions": instr} if instr else {}))
            elif kind == "scalar":
                spec: dict[str, Any] = {"type": "number"}
                if rng.random() < 0.6:
                    spec["source_only"] = rng.choice([True, False])
                if instr:
                    spec["instructions"] = instr
                if rng.random() < 0.3:
                    spec["decimals"] = rng.choice([0, 2])
                if rng.random() < 0.3:
                    spec["integer"] = rng.choice([True, False])
                if rng.random() < 0.3:
                    spec["unit"] = rng.choice(["kg", "USD"])
                if rng.random() < 0.2:
                    spec["knowledge"] = rng.choice([True, False])
                fields[name] = spec
            elif kind == "text":
                fields[name] = {"type": "text", "instructions": instr}
            else:
                fields[name] = {"type": "list", "items": "number",
                                "instructions": instr}
                if rng.random() < 0.5:
                    fields[name]["source_only"] = True
        # a row-shaped spec that may or may not be named in rows
        if rng.random() < 0.3:
            fields["rowmisc"] = row_props({"desc": TEXT, "amount": NUM})
            rows.append("rowmisc")
        input_text = " ".join(rng.choice(WORD_POOL)
                              for _ in range(rng.randint(3, 12)))
        media = {"p": 1} if rng.random() < 0.2 else None
        prepared, contracts = PN.prepare(fields, payment_rows=rows)
        record: dict[str, Any] = {
            "input": input_text,
            "fields": prepared,
            "_meta": {"printed_numbers": contracts},
        }
        if media is not None:
            record["_media_payload"] = media
        predictions: dict[str, Any] = {}
        for name in contracts:
            contract = contracts[name]
            if "properties" in contract:
                value = rng.choice(ROW_VALUE_POOL)
            else:
                value = rng.choice(VALUE_POOL)
                if isinstance(value, str) and rng.random() < 0.5:
                    # sometimes guarantee the source substring matches
                    value = "42.50" if "42.50" in input_text else value
            ans: dict[str, Any] = {"value": value}
            vroll = rng.random()
            if vroll < 0.75:
                ans["valid"] = True
            elif vroll < 0.9:
                ans["valid"] = False
            if rng.random() < 0.8:
                ans["confidence"] = round(rng.uniform(0, 1), 4)
            if rng.random() < 0.8:
                ans["span"] = [rng.randint(0, 5), rng.randint(5, 10)]
            predictions[name] = ans
        out = PN.normalize_predictions(record, predictions)
        cases.append({
            "name": f"fuzz[{i}]",
            "fields": fields, "payment_rows": rows, "record": record,
            "predictions": predictions,
            "expected_fields": prepared, "expected_contracts": contracts,
            "expected": out,
            "expected_fields_kinds": kind_sig(prepared),
            "expected_contracts_kinds": kind_sig(contracts),
            "expected_kinds": kind_sig(out),
        })
    return cases


# ---------------------------------------------------------------------- main

def with_rec(case: dict[str, Any], fn, *args) -> dict[str, Any]:
    out = dict(case)
    out.update(record_call(fn, *args))
    if "expected" in out:
        out["expected_kinds"] = kind_sig(out["expected"])
    return out


def main() -> None:
    global PN, AR
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ref", default="/tmp/clairic-ref/clairic_runtime",
                    help="clairic_runtime package directory")
    ap.add_argument("--out", default=str(HERE / "printed-numbers.json"))
    args = ap.parse_args()
    ref_dir = Path(args.ref).resolve()
    PN, AR = load_refs(ref_dir)

    sections: dict[str, Any] = {
        "literal": [with_rec(c, PN._literal, c["spec"]) for c in LITERAL_CASES],
        "payment_property": [
            with_rec(c, PN._payment_property, c["spec"])
            for c in PAYMENT_PROPERTY_CASES
        ],
        "payment_lists": [
            with_rec(c, PN.payment_lists, c["fields"])
            for c in PAYMENT_LISTS_CASES
        ],
        "normalize": [
            with_rec(c, PN.normalize, c["value"], c["spec"])
            for c in NORMALIZE_CASES
        ],
        "normalize_number": [
            with_rec(c, AR.normalize_number, c["value"], c["spec"])
            for c in NORMALIZE_NUMBER_CASES
        ],
        "prepare": build_prepare_cases(),
        "normalize_row": [
            with_rec(c, PN._normalize_row, c["raw"], c["contract"],
                     c["record"], c["name"])
            for c in NORMALIZE_ROW_CASES
        ],
        "predictions": build_predictions_cases(),
        "fuzz": fuzz_cases(150),
    }

    def sha256(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    try:
        from importlib.metadata import version as pkg_version  # noqa: PLC0415
        js_version = pkg_version("jsonschema")
    except Exception:  # noqa: BLE001
        js_version = "unknown"

    meta = {
        "module": "printed_numbers",
        "reference": str(ref_dir / "printed_numbers.py"),
        "reference_sha256": sha256(ref_dir / "printed_numbers.py"),
        "dependency_shas": {
            "ar.py": sha256(ref_dir / "ar.py"),
            "image_rows.py": sha256(ref_dir / "image_rows.py"),
        },
        "jsonschema": js_version,
        "fuzz_seed": FUZZ_SEED,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "generated": str(date.today()),
        "generator": "tests/heuristics/gen_printed_numbers.py",
        "consumer": "tests/test-printed-numbers.cpp",
    }
    out = Path(args.out)
    out.write_text(json.dumps({"meta": meta, "sections": sections}, indent=1)
                   + "\n")
    total = sum(len(v) for v in sections.values())
    print(f"wrote {out} ({total} cases across {len(sections)} sections)")


if __name__ == "__main__":
    main()
