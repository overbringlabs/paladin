#!/usr/bin/env python3
"""D7 ph1 module goldens for the paladin receipt_totals port.

The reference modules are the golden oracle: this generator loads them
standalone and records their outputs for a fixed battery.
tests/test-receipt-totals.cpp replays the same battery in C++ against the
ported tools/server/server-receipt-totals.{h,cpp} plus the ruling-(a′)
dependency-closure leaf tools/server/server-receipt-hybrid-inventory.{h,cpp}
and deep-compares.

    python3 tests/heuristics/gen_receipt_totals.py --ref /path/to/clairic_runtime \
        [--out tests/heuristics/receipt-totals.json]

Modules read (sha256 recorded in meta): receipt_totals.py (the port target),
receipt_hybrid_inventory.py (the leaf its prepare_task/validate_result
hard-depend on), source_sums.py, source_dates.py, ar.py, grounding.py and
model.py (via the committed shared surface).

Battery composition:
  - canonical: sorted compact dumps as UTF-8 strings (type pinning: int vs
    float vs bool vs null, float repr edges, unicode escapes) + the
    non-finite-float ValueError message;
  - eligible: the sums record gate (media, spec types, flags, annotation
    parent) + the receipt/total phrase requirements + the compound-operation
    and round-each negation scans (term battery incl. boundary negatives);
  - prepare: legacy block-boolean packets, hybrid paragraph packets
    (single/multi unresolved occurrence, metadata paragraphs) and every
    None path (currency conflict/unit filters, unresolved-fragment and
    coverage gates, empty blocks, MAX_BLOCKS and MAX_DECISIONS overflow,
    media, no candidates);
  - paragraphs / metadata_spans: geometry batteries incl. separator
    variants and the byte->codepoint offset conversion (non-ASCII source);
  - blocks: _blocks over legacy/hybrid/multi tasks, explicit paragraph
    overrides and the >MAX_BLOCKS overflow;
  - compatible: _compatible_currencies unit/code/symbol intersections;
  - supports: supports_sum subset certificates (True/False/None paths, the
    MAX_SUPPORT_BLOCKS and MAX_SUPPORT_PRECISION gates, the required-digits
    integral gate, decimal-None and normalization-mismatch None paths,
    int-vs-float primaries, tampered packets, the null packet);
  - validate: legacy per-block validation (valid paths incl. multi-block
    sums, operand-protocol delegation, coverage/incomplete/null/
    nonfinite/bad-json/KeyError errors, tampered provenance, and every
    _selection_scores gate surfacing as a missing selection_scores key);
  - validate_hybrid: the leaf contract (bool/complete rows, score and
    token gates, joint scores, coverage, tamper errors) + dispatch through
    receipt_totals.validate_result;
  - scores: _selection_scores direct battery (boundaries 0/-0.0/1e308,
    fsum overflow, every per-row gate, empty expected);
  - inventory / coverage / legacy_from: the leaf's inventory triple,
    unresolved_record_coverage intervals (record-marker, metadata-marker
    suppression, component-label structure, empty windows) and the legacy
    _from_sum_task None paths;
  - seeded differential fuzz: fragment soup through eligible, prepare_task,
    _blocks/_compatible_currencies and validate_result with randomized
    decision rows (fixed seed keeps the battery reproducible).

Golden-domain limits (the battery stays inside them; the module header
documents the port side):
  - non-finite floats and int literals beyond int64 are not expressible in
    the golden json (the canonical ValueError cases replay through a
    "make" marker the battery constructs in-process);
  - supports_sum's Decimal primary and hybrid validate's huge-int
    log_probability are likewise outside the json domain (header limits
    1/4); both sides reject them (the port at json parse time);
  - the hybrid validate currency-conflict and unresolved-fragment branches
    are unreachable behind the canonical-rebuild gate (prepare_task rejects
    both packet shapes) - recorded in meta.notes, not battery cases.

The meta carries the sre probe log the rt_regex engine's documented
semantics were derived from (ci-fold tower/fixpoints, windowed word
boundaries, lookbehind/lookahead endpos rules, multiline linebreak,
finditer restart).
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib
import json
import math
import platform
import random
import sys
from datetime import date
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
FUZZ_SEED = 20261215
_UNSET = object()

INSTR = "Sum of the receipt totals."

LEGACY_SRC = "Subtotal 12.50\nTax 2.00\nTotal 14.50\n"
MULTI_SRC = "Subtotal 12.50\nTax 2.00\nTotal 14.50\n\nReceipt 99\nRoom charge 5.00\nTotal 5.00\n"
HYB_SRC = "Subtotal 12.50\nTax 2.00\nTotal 14.50\n\nInvoice for Food 3.00\n"
HYB2_SRC = ("Subtotal 12.50\nTax 2.00\nTotal 14.50\n\n"
            "Invoice for Food 3.00\nReceipt for Hotel 20.00\n")
COV_SRC = "Subtotal 12.50\nTax 2.00\nTotal 14.50\n\nFood 3.00\n"
FRAG_SRC = "Subtotal 12.50\nTax 2.00\nTotal 14.50\n\nReceipt\n"
SC_SRC = "Subtotal 12.50\nTax 2.00\nTotal 14.50\n\n\u20ac fee\n"
META_SRC = "Subtotal 12.50\nTax 2.00\nTotal 14.50\n\nReference 123\n"
USD_SRC = "Subtotal 12.50\nTax 2.00 USD\nTotal 14.50\n"
EUR_SRC = "Subtotal 12.50 EUR\nTax 2.00\nTotal 14.50 EUR\n"
DOLLAR_SRC = "Subtotal $12.50\nTax 2.00\nTotal 14.50\n"
DEC_SRC = "Subtotal 0.125\nTotal 0.125\n"
INT_SRC = "Subtotal 12\nTax 2\nTotal 14\n"
ZERO12_SRC = "Total 0.000000000001\n"
ZERO260 = "0." + "0" * 259 + "1"          # decimal "1E-260"
ZERO250 = "0." + "0" * 249 + "1"          # decimal "1E-250"
BIG25_SRC = "\n\n".join("Subtotal 1.00\nTotal 1.00\n" for _ in range(25))
BIG24_SRC = "\n\n".join(["Total " + ZERO260 + "\n"] + ["Total 1.00\n"] * 23)
BIG23_SRC = "\n\n".join(["Total " + ZERO250 + "\n"] + ["Total 1.00\n"] * 22)
BLOCKS129_SRC = "\n\n".join("Subtotal 1.00\nTotal 1.00\n" for _ in range(129))
DECS129_SRC = "\n\n".join("Invoice for Food 1.00\n" for _ in range(129))
MARKER_SRC = "Receipt 1.00 and Receipt\n"
META_MARKER_SRC = "Receipt reference 99\nFood 3.00\n"


def load_ref(ref_dir: Path) -> tuple[Any, Any]:
    """Import clairic_runtime.receipt_totals + its hybrid leaf."""
    sys.path.insert(0, str(ref_dir.parent))
    importlib.import_module("clairic_runtime.model")  # torch pull-in, as the reference does
    rt = importlib.import_module("clairic_runtime.receipt_totals")
    hyb = importlib.import_module("clairic_runtime.receipt_hybrid_inventory")
    return rt, hyb


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rec(src: str, name: str = "amount", **spec: Any) -> dict[str, Any]:
    field_spec: dict[str, Any] = {"type": "number", "instructions": INSTR}
    field_spec.update(spec)
    return {"fields": {name: field_spec}, "input": src}


def spans(seq: Any) -> list[list[int]]:
    return [list(pair) for pair in seq]


def parse_raw(raw: str) -> Any:
    """json.loads for row synthesis; bad/nonfinite literals -> None.

    The validate paths re-parse raw_json themselves (the reference's
    parse_constant hook raises on NaN/Infinity), so the synthesized
    "value" field only needs to stay json-serializable and type-plausible.
    """
    try:
        parsed = json.loads(raw, parse_constant=lambda _: None)
    except ValueError:
        return None
    if isinstance(parsed, float) and not math.isfinite(parsed):
        return None
    return parsed

def make_row(rt: Any, raw: str = "true", value: Any = _UNSET,
             **over: Any) -> dict[str, Any]:
    if value is _UNSET:
        value = parse_raw(raw)
    row: dict[str, Any] = {
        "valid": True,
        "complete": True,
        "value": value,
        "raw_json": raw,
        "decoder": rt.ar.VERSION,
        "confidence_method": "ar_sequence_probability",
        "log_probability": -0.5,
        "confidence": math.exp(-0.5),
        "tokens": 1,
    }
    row.update(over)
    return row


def synth_rows(rt: Any, packet: dict[str, Any], raw: str = "true",
               raw_map: dict[str, str] | None = None,
               **over: Any) -> dict[str, Any]:
    rows: dict[str, Any] = {}
    for task in packet["tasks"]:
        identifier = task["occurrence_id"]
        rows[identifier] = make_row(rt, (raw_map or {}).get(identifier, raw),
                                    **over)
    return rows


# ---------------------------------------------------------------- canonical

def canonical_cases(rt: Any) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    values: list[Any] = [
        {"b": 1, "a": [1.5, "x"]},
        {"a": {"y": True, "x": None}, "z": -0.0},
        {"s": "h\u00e9llo\u00e9 \u4e2d\u6587", "t": "tab\tnl\nq\"r\\slash"},
        {"c": "\x1f\x7f\u0000", "k": ""},
        [1, "1", 1.0, True, None, [2, {"k": 2.50}]],
        {"e": 1e300, "neg": -2.5e-10, "big": 1234567890123456789,
         "small": 5e-324, "max": 1.7976931348623157e308},
        {"unicode_key": "\u00e9", "sorted": 1, "keys": ["z", "a"]},
        [],
        {},
        "bare string",
        42,
    ]
    for i, value in enumerate(values):
        cases.append({"name": f"canon[{i}]", "value": value,
                      "expected": rt.canonical(value).decode("utf-8")})
    for made in ("inf", "ninf", "nan"):
        try:
            value = {"inf": math.inf, "ninf": -math.inf,
                     "nan": math.nan}[made]
            rt.canonical({"f": value})
            raise AssertionError("canonical accepted a non-finite float")
        except ValueError as error:
            cases.append({"name": made, "make": made,
                          "expected_error": str(error)})
    return cases


# ---------------------------------------------------------------- eligible

COMPOUND_TERMS = [
    "average", "mean", "median", "subtract", "subtracting", "deduct",
    "deducted", "minus", "less", "plus", "add", "adds", "added", "adding",
    "multiply", "multiplied", "times", "divide", "divided", "quotient",
    "ratio", "percent", "percentage", "discount", "discounted", "surcharge",
    "convert", "conversion", "exchange", "fx", "clamp", "clamped", "cap",
    "capped", "net of", "*", "/", "\u00d7", "\u00f7", "%", "=", " + 5",
    " -12", " x -12", "in cents", "to cents", "to cent",
]
BOUNDARY_TERMS = [
    "address", "lessen", "caption", "percentile", "x-12", "totals",
    "receipts", "added to the pile", "net of of", "plusminus", "5+5",
]
ROUND_TERMS = [
    "round each", "round every receipt", "ceil each", "floor per",
    "truncate individually", "round before", "rounded per line",
    "rounding each total", "round the total", "ceiling each",
    "floor each receipt", "round each line before adding",
]
SPEC_OVERS = [
    {}, {"type": "text"}, {"source_only": True}, {"knowledge": True},
    {"decimals": 2}, {"unit": "USD"},
]
RECORD_OVERS = [
    {}, {"images": ["page"]}, {"documents": ["doc"]},
    {"_meta": {"extraction_contract": {"fields": {"amount": {"parent": "subtotal"}}}}},
    {"_meta": {"extraction_contract": {"fields": {"amount": {"parent": None}}}}},
]


def eligible_cases(rt: Any) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []

    def add(name: str, instr: str, src: str = LEGACY_SRC,
            has_media: bool = False, spec_over: dict[str, Any] | None = None,
            record_over: dict[str, Any] | None = None) -> None:
        field_spec: dict[str, Any] = {"instructions": instr}
        if spec_over:
            field_spec.update(spec_over)
        record = rec(src, **field_spec)
        if record_over:
            record.update(copy.deepcopy(record_over))
        cases.append({"name": name, "record": record, "field": "amount",
                      "has_media": has_media,
                      "expected": rt.eligible(record, "amount",
                                              has_media=has_media)})

    add("happy", INSTR)
    add("no-receipt-word", "Sum of the totals.")
    add("no-total-word", "Sum of the receipt lines.")
    add("total-only-phrase", "Totals please.")
    add("receipt-plural", "Sum of the receipts and totals.")
    for term in COMPOUND_TERMS:
        add(f"compound:{term}", INSTR + " " + term)
    for term in BOUNDARY_TERMS:
        add(f"boundary:{term}", INSTR + " " + term)
    for term in ROUND_TERMS:
        add(f"round-each:{term}", INSTR + " " + term)
    add("media-flag", INSTR, has_media=True)
    add("media-images", INSTR, record_over={"images": ["page"]})
    add("media-documents", INSTR, record_over={"documents": ["doc"]})
    add("media-flag-images", INSTR, has_media=True,
        record_over={"images": ["page"]})
    for i, spec_over in enumerate(SPEC_OVERS):
        add(f"spec[{i}]", INSTR, spec_over=spec_over)
    for i, record_over in enumerate(RECORD_OVERS):
        add(f"record[{i}]", INSTR, record_over=record_over)
    return cases


# ----------------------------------------------------------------- prepare

def prepare_cases(rt: Any) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []

    def add(name: str, src: str, field: str = "amount",
            has_media: bool = False, **spec: Any) -> None:
        record = rec(src, field, **spec)
        cases.append({"name": name, "record": record, "field": field,
                      "has_media": has_media,
                      "expected": rt.prepare_task(record, field,
                                                  has_media=has_media)})

    add("legacy-happy", LEGACY_SRC)
    add("legacy-multi", MULTI_SRC)
    add("hybrid", HYB_SRC)
    add("hybrid-two-unresolved", HYB2_SRC)
    add("hybrid-metadata-paragraph", META_SRC)
    add("currency-conflict-usd-src", USD_SRC, unit="EUR")
    add("currency-conflict-eur-src", EUR_SRC, unit="USD")
    add("eur-happy", EUR_SRC)
    add("eur-unit-lowercase", EUR_SRC, unit="eur")
    add("dollar-symbol-unit", DOLLAR_SRC, unit="$")
    add("dollar-src-no-unit", DOLLAR_SRC)
    add("dollar-unit-eur-conflict", DOLLAR_SRC, unit="EUR")
    add("unknown-unit", LEGACY_SRC, unit="XYZ")
    add("nonstring-unit", LEGACY_SRC, unit=5)
    add("empty-unit", LEGACY_SRC, unit="")
    add("coverage-gate", COV_SRC)
    add("unresolved-fragment-gate", FRAG_SRC)
    add("sc-fragment-gate", SC_SRC)
    add("no-candidates", "hello world\n")
    add("empty-input", "")
    add("media", LEGACY_SRC, has_media=True)
    add("blocks-overflow", BLOCKS129_SRC)
    add("descriptors-overflow", DECS129_SRC)
    add("decimals-spec", DEC_SRC, decimals=2)
    add("precision-24-blocks", BIG24_SRC)
    add("precision-23-blocks", BIG23_SRC)
    add("int-amounts", INT_SRC)
    add("tiny-decimal", ZERO12_SRC)
    return cases


# ---------------------------------------------- paragraphs / metadata spans

def geometry_cases(rt: Any, hyb: Any) -> dict[str, list[dict[str, Any]]]:
    para_sources = [
        LEGACY_SRC, HYB_SRC, MULTI_SRC, COV_SRC, BIG25_SRC, "", "\n\n",
        "\n", "a\r\n\r\nb", "a\n \t\nb", " lead\ntrail ", "x",
        "one\n\ntwo\n\nthree\n",
    ]
    paragraphs = [
        {"name": f"para[{i}]", "source": src,
         "expected": spans(rt._paragraphs(src))}
        for i, src in enumerate(para_sources)
    ]

    meta_sources = [
        "Receipt 1234\n",
        "12/05/2026\n",
        "2026-12-15 booking\n",
        "5 miles\n$0.5/mile\n",
        "**1234 card\n",
        "Confirmed ABC123\n",
        "14:30 check-in\n",
        "Caf\u00e9 na\u00efve 12/05/2026\n",   # byte != codepoint offsets
        "Room 12 at 9:15 on 01/02/2026\n",
        "no metadata here\n",
    ]
    metadata = [
        {"name": f"meta[{i}]", "source": src,
         "expected": spans(hyb.metadata_spans(src))}
        for i, src in enumerate(meta_sources)
    ]
    return {"paragraphs": paragraphs, "metadata_spans": metadata}


# ------------------------------------------------------------------- blocks

def blocks_cases(rt: Any) -> list[dict[str, Any]]:
    sums = rt.sums
    cases: list[dict[str, Any]] = []

    def task_of(src: str, **spec: Any) -> dict[str, Any] | None:
        return sums.prepare_task(rec(src, **spec), "amount")

    def add(name: str, src: str, paragraphs: list[tuple[int, int]] | None,
            **spec: Any) -> None:
        task = task_of(src, **spec)
        assert task is not None, f"{name}: sums task missing"
        cases.append({"name": name, "task": task,
                      "paragraphs": None if paragraphs is None
                      else [list(p) for p in paragraphs],
                      "expected": rt._blocks(task,
                                             paragraphs=paragraphs)})

    add("legacy", LEGACY_SRC, None)
    add("multi", MULTI_SRC, None)
    add("hybrid-p2-fails", HYB_SRC, None)
    add("int", INT_SRC, None)
    add("tiny-decimal", ZERO12_SRC, None)
    add("decimals-spec", DEC_SRC, None, decimals=2)
    add("big24", BIG24_SRC, None)
    add("overflow-129", BLOCKS129_SRC, None)
    add("override-full-first-para", LEGACY_SRC, [(0, 35)])
    add("override-truncated-window", LEGACY_SRC, [(0, 20)])
    add("override-second-para", LEGACY_SRC, [(37, 46)])
    add("override-empty-window", LEGACY_SRC, [(5, 5)])
    add("override-out-of-range", LEGACY_SRC, [(100, 110)])
    return cases


# -------------------------------------------------------------- compatible

def compatible_cases(rt: Any) -> list[dict[str, Any]]:
    sums = rt.sums
    cases: list[dict[str, Any]] = []

    def task_of(src: str, **spec: Any) -> dict[str, Any] | None:
        return sums.prepare_task(rec(src, **spec), "amount")

    def add(name: str, src: str, blocks: Any, **spec: Any) -> None:
        task = task_of(src, **spec)
        assert task is not None, f"{name}: sums task missing"
        if blocks == "derived":
            blocks = rt._blocks(task)
            assert blocks is not None, f"{name}: derived blocks missing"
        cases.append({"name": name, "task": task, "blocks": blocks,
                      "expected": rt._compatible_currencies(task, blocks)})

    add("no-unit-derived", LEGACY_SRC, "derived")
    add("usd-unit-derived", LEGACY_SRC, "derived", unit="USD")
    add("eur-unit-usd-src", USD_SRC, "derived", unit="EUR")
    add("eur-unit-eur-src", EUR_SRC, "derived", unit="EUR")
    add("usd-unit-usd-src", USD_SRC, "derived", unit="USD")
    add("dollar-unit-derived", DOLLAR_SRC, "derived", unit="$")
    add("dollar-unit-eur", DOLLAR_SRC, "derived", unit="EUR")
    add("unknown-unit", LEGACY_SRC, "derived", unit="XYZ")
    add("nonstring-unit", LEGACY_SRC, "derived", unit=5)
    add("instructions-code", "Subtotal 12.50\nTotal 14.50\n", "derived",
        instructions=INSTR + " Pay in USD.")
    add("instructions-code-eur-unit", "Subtotal 12.50\nTotal 14.50\n",
        "derived", instructions=INSTR + " Pay in USD.", unit="EUR")
    add("explicit-blocks-codes", LEGACY_SRC,
        [{"source_block": "Total 1.00 USD\nSubtotal 1.00 EUR"}])
    add("explicit-blocks-sc", LEGACY_SRC, [{"source_block": "\u20ac12.50"}])
    add("explicit-blocks-sc-eur-unit", LEGACY_SRC,
        [{"source_block": "\u20ac12.50"}], unit="EUR")
    return cases


# ---------------------------------------------------------------- supports

def supports_cases(rt: Any) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []

    def packet_of(src: str, **spec: Any) -> dict[str, Any] | None:
        return rt.prepare_task(rec(src, **spec), "amount")

    def add(name: str, packet: dict[str, Any] | None, primary: Any) -> None:
        cases.append({"name": name, "packet": packet, "primary": primary,
                      "expected": rt.supports_sum(packet, primary)})

    legacy = packet_of(LEGACY_SRC)
    multi = packet_of(MULTI_SRC)
    hybrid = packet_of(HYB_SRC)
    hybrid2 = packet_of(HYB2_SRC)
    dec = packet_of(DEC_SRC)
    dec_spec = packet_of(DEC_SRC, decimals=2)
    integer = packet_of(INT_SRC)
    big25 = packet_of(BIG25_SRC)
    big24 = packet_of(BIG24_SRC)
    big23 = packet_of(BIG23_SRC)
    tiny = packet_of(ZERO12_SRC)
    assert all(p is not None for p in
               (legacy, multi, hybrid, hybrid2, dec, dec_spec, integer,
                big25, big24, big23, tiny))

    for primary in (14.5, 14, 0, -14.5, 99, 14.0):
        add(f"legacy:{primary!r}", legacy, primary)
    for primary in (True, "x", None):
        add(f"legacy:{primary!r}", legacy, primary)
    add("multi:19.5", multi, 19.5)
    add("multi:14.5-subset", multi, 14.5)
    add("multi:5.0", multi, 5.0)
    add("multi:99", multi, 99)
    add("hybrid:14.5", hybrid, 14.5)
    add("hybrid:17.5", hybrid, 17.5)
    add("hybrid:3.0", hybrid, 3.0)
    add("hybrid:17.51", hybrid, 17.51)
    add("hybrid:11.5", hybrid, 11.5)
    add("hybrid2:34.5", hybrid2, 34.5)
    add("hybrid2:23.0", hybrid2, 23.0)
    add("hybrid2:11.5", hybrid2, 11.5)
    add("dec:0.125", dec, 0.125)
    add("dec:0.13", dec, 0.13)
    add("dec-spec:0.125", dec_spec, 0.125)
    add("int:14", integer, 14)
    add("int:14.0", integer, 14.0)
    add("int:14.5", integer, 14.5)
    add("int:12", integer, 12)
    add("big25:1.0", big25, 1.0)
    add("big25:25.0", big25, 25.0)
    add("big24:1.0-precision", big24, 1.0)
    add("big23:1.0-within-precision", big23, 1.0)
    add("tiny:2.0-integral-gate", tiny, 2.0)
    add("tiny:1e-12-subset", tiny, 1e-12)
    add("null-packet", None, 1.0)

    tampered_label = copy.deepcopy(legacy)
    tampered_label["blocks"][0]["total_label"] = "Total!"
    add("tampered-block-label", tampered_label, 14.5)
    tampered_input = copy.deepcopy(legacy)
    tampered_input["sum_task"]["input_text"] = LEGACY_SRC + "x"
    add("tampered-input-text", tampered_input, 14.5)
    tampered_hybrid = copy.deepcopy(hybrid)
    tampered_hybrid["descriptors"][0]["kind"] = "whole_total2"
    add("tampered-hybrid", tampered_hybrid, 14.5)
    return cases


# ---------------------------------------------------------------- validate

def validate_cases(rt: Any) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []

    def packet_of(src: str, **spec: Any) -> dict[str, Any] | None:
        return rt.prepare_task(rec(src, **spec), "amount")

    def add(name: str, packet: Any, decisions: Any) -> None:
        cases.append({"name": name,
                      "packet": copy.deepcopy(packet),
                      "decisions": copy.deepcopy(decisions),
                      "expected": rt.validate_result(copy.deepcopy(packet),
                                                     copy.deepcopy(decisions))})

    legacy = packet_of(LEGACY_SRC)
    multi = packet_of(MULTI_SRC)
    dec = packet_of(DEC_SRC)
    integer = packet_of(INT_SRC)
    assert legacy is not None and multi is not None
    assert dec is not None and integer is not None

    add("all-true", legacy, synth_rows(rt, legacy))
    add("all-false", legacy, synth_rows(rt, legacy, "false"))
    add("multi-both-true", multi, synth_rows(rt, multi))
    add("multi-n2-true", multi,
        synth_rows(rt, multi, raw_map={"N4": "false"}))
    add("multi-n4-true", multi,
        synth_rows(rt, multi, raw_map={"N2": "false"}))
    add("dec-all-true", dec, synth_rows(rt, dec))
    add("int-all-true", integer, synth_rows(rt, integer))

    extra = synth_rows(rt, legacy)
    extra["X9"] = make_row(rt)
    add("coverage-extra", legacy, extra)
    missing = synth_rows(rt, legacy)
    del missing["N2"]
    add("coverage-missing", legacy, missing)
    add("coverage-list-decisions", legacy, [])
    add("coverage-str-decisions", legacy, "x")
    add("row-not-dict", legacy, {"N2": "x"})
    add("row-incomplete", legacy,
        synth_rows(rt, legacy, complete=False))
    add("row-null-raw", legacy, synth_rows(rt, legacy, "null"))
    add("row-int-raw", legacy, synth_rows(rt, legacy, "5"))
    add("row-str-raw", legacy, synth_rows(rt, legacy, '"x"'))
    add("row-list-raw", legacy, synth_rows(rt, legacy, "[1]"))
    add("row-bad-json", legacy, synth_rows(rt, legacy, "tru"))
    add("row-leading-space-raw", legacy, synth_rows(rt, legacy, " TRUE"))
    add("row-nonfinite-raw", legacy, synth_rows(rt, legacy, "NaN"))
    add("row-nonstr-raw", legacy,
        {"N2": dict(make_row(rt, value=5), raw_json=5)})
    no_raw = synth_rows(rt, legacy)
    del no_raw["N2"]["raw_json"]
    add("row-missing-raw-json", legacy, no_raw)
    add("row-trailing-space-raw", legacy, synth_rows(rt, legacy, "true "))

    tampered = copy.deepcopy(legacy)
    tampered["blocks"][0]["total_label"] = "Total!"
    add("tampered-packet", tampered, synth_rows(rt, legacy))
    tampered2 = copy.deepcopy(legacy)
    tampered2["sum_task"]["field_spec"]["instructions"] += " x"
    add("tampered-spec", tampered2, synth_rows(rt, legacy))

    add("score-decoder-wrong", legacy,
        synth_rows(rt, legacy, decoder="v2"))
    add("score-method-wrong", legacy,
        synth_rows(rt, legacy, confidence_method="other"))
    add("score-positive", legacy,
        synth_rows(rt, legacy, log_probability=0.5, confidence=math.exp(0.5)))
    add("score-zero", legacy,
        synth_rows(rt, legacy, log_probability=0.0, confidence=1.0))
    add("score-str", legacy, synth_rows(rt, legacy, log_probability="x"))
    add("score-bool", legacy, synth_rows(rt, legacy, log_probability=True))
    score_missing = synth_rows(rt, legacy)
    del score_missing["N2"]["log_probability"]
    add("score-missing", legacy, score_missing)
    add("value-raw-mismatch", legacy,
        synth_rows(rt, legacy, raw_map={"N2": "false"}, value=True))
    add("value-str", legacy,
        synth_rows(rt, legacy, value="true"))
    add("valid-false-row", legacy,
        synth_rows(rt, legacy, valid=False))
    # null packet: the AttributeError propagates (outside the try).
    cases.append({"name": "null-packet", "packet": None, "decisions": {},
                  "expected_error":
                      "'NoneType' object has no attribute 'get'"})
    return cases


def validate_hybrid_cases(rt: Any, hyb: Any) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []

    def packet_of(src: str, **spec: Any) -> dict[str, Any] | None:
        return rt.prepare_task(rec(src, **spec), "amount")

    def add(name: str, packet: Any, decisions: Any,
            use_leaf: bool = True) -> None:
        validate = hyb.validate_result if use_leaf else rt.validate_result
        cases.append({"name": name,
                      "packet": copy.deepcopy(packet),
                      "decisions": copy.deepcopy(decisions),
                      "expected": validate(copy.deepcopy(packet),
                                           copy.deepcopy(decisions))})

    hybrid = packet_of(HYB_SRC)
    hybrid2 = packet_of(HYB2_SRC)
    assert hybrid is not None and hybrid2 is not None

    add("all-true", hybrid, synth_rows(rt, hybrid))
    add("all-false", hybrid, synth_rows(rt, hybrid, "false"))
    add("n2-only-true", hybrid,
        synth_rows(rt, hybrid, raw_map={"N3": "false"}))
    add("two-unresolved-mixed", hybrid2,
        synth_rows(rt, hybrid2, raw_map={"N3": "false", "N4": "false"}))
    add("tokens-zero", hybrid, synth_rows(rt, hybrid, tokens=0))
    add("tokens-nine", hybrid, synth_rows(rt, hybrid, tokens=9))
    add("tokens-bool", hybrid, synth_rows(rt, hybrid, tokens=True))
    add("tokens-str", hybrid, synth_rows(rt, hybrid, tokens="1"))
    add("tokens-eight-boundary", hybrid,
        synth_rows(rt, hybrid, tokens=8))
    add("score-str", hybrid, synth_rows(rt, hybrid, log_probability="x"))
    add("score-none", hybrid, synth_rows(rt, hybrid, log_probability=None))
    add("score-bool", hybrid, synth_rows(rt, hybrid, log_probability=True))
    add("score-positive", hybrid,
        synth_rows(rt, hybrid, log_probability=0.5,
                   confidence=math.exp(0.5)))
    add("score-zero", hybrid,
        synth_rows(rt, hybrid, log_probability=0.0, confidence=1.0))
    add("score-neg-zero", hybrid,
        synth_rows(rt, hybrid, log_probability=-0.0, confidence=1.0))
    add("confidence-high", hybrid, synth_rows(rt, hybrid, confidence=2.0))
    add("confidence-negative", hybrid,
        synth_rows(rt, hybrid, confidence=-0.1))
    add("confidence-isclose", hybrid,
        synth_rows(rt, hybrid, confidence=math.exp(-0.4)))
    add("confidence-str", hybrid, synth_rows(rt, hybrid, confidence="x"))
    add("row-value-nonbool", hybrid, synth_rows(rt, hybrid, value="true"))
    add("row-complete-false", hybrid,
        synth_rows(rt, hybrid, complete=False))
    add("row-null-raw", hybrid, synth_rows(rt, hybrid, "null"))
    add("row-int-raw", hybrid, synth_rows(rt, hybrid, "5"))
    add("row-bad-json", hybrid, synth_rows(rt, hybrid, "tru"))
    add("row-nonfinite-raw", hybrid, synth_rows(rt, hybrid, "NaN"))
    add("coverage-extra", hybrid,
        dict(synth_rows(rt, hybrid), X9=make_row(rt)))
    missing = synth_rows(rt, hybrid)
    del missing["N3"]
    add("coverage-missing", hybrid, missing)
    tampered = copy.deepcopy(hybrid)
    tampered["shared_prefix"] = "tampered"
    cases.append({"name": "tampered-prefix", "packet": tampered,
                  "decisions": synth_rows(rt, hybrid),
                  "expected": hyb.validate_result(tampered,
                                                  synth_rows(rt, hybrid))})
    add("joint-decoder-wrong", hybrid,
        synth_rows(rt, hybrid, decoder="v2"))
    add("joint-method-wrong", hybrid,
        synth_rows(rt, hybrid, confidence_method="other"))
    # dispatch through receipt_totals.validate_result (kind check).
    add("dispatch-all-true", hybrid, synth_rows(rt, hybrid),
        use_leaf=False)
    return cases


# ------------------------------------------------------------------ scores

def scores_cases(rt: Any) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []

    def add(name: str, decisions: Any, expected_ids: list[str]) -> None:
        cases.append({"name": name, "decisions": copy.deepcopy(decisions),
                      "expected_ids": expected_ids,
                      "expected": rt._selection_scores(decisions,
                                                       expected_ids)})

    good = {"N2": make_row(rt), "N3": make_row(rt, log_probability=-0.25,
                                               confidence=math.exp(-0.25))}
    add("two-rows", good, ["N2", "N3"])
    add("two-rows-reversed", good, ["N3", "N2"])
    add("empty-expected", {}, [])
    add("single-zero", {"N2": make_row(rt, log_probability=0.0,
                                       confidence=1.0)}, ["N2"])
    add("single-neg-zero", {"N2": make_row(rt, log_probability=-0.0,
                                           confidence=1.0)}, ["N2"])
    add("deep-negative", {"N2": make_row(rt, log_probability=-1e308,
                                         confidence=math.exp(-1e308))},
        ["N2"])
    add("fsum-overflow", {"N2": make_row(rt, log_probability=-1e308,
                                         confidence=math.exp(-1e308)),
                          "N3": make_row(rt, log_probability=-1e308,
                                         confidence=math.exp(-1e308))},
        ["N2", "N3"])
    add("score-bool", {"N2": make_row(rt, log_probability=True)}, ["N2"])
    add("score-str", {"N2": make_row(rt, log_probability="x")}, ["N2"])
    add("score-none", {"N2": make_row(rt, log_probability=None)}, ["N2"])
    score_missing = make_row(rt)
    del score_missing["log_probability"]
    add("score-missing", {"N2": score_missing}, ["N2"])
    add("valid-false", {"N2": make_row(rt, valid=False)}, ["N2"])
    add("valid-missing", {"N2": {k: v for k, v in make_row(rt).items()
                                 if k != "valid"}}, ["N2"])
    add("complete-false", {"N2": make_row(rt, complete=False)}, ["N2"])
    add("value-nonbool", {"N2": make_row(rt, value="true")}, ["N2"])
    add("value-raw-mismatch", {"N2": make_row(rt, value=True,
                                             raw_json="false")}, ["N2"])
    add("decoder-wrong", {"N2": make_row(rt, decoder="v2")}, ["N2"])
    add("decoder-missing", {"N2": {k: v for k, v in make_row(rt).items()
                                   if k != "decoder"}}, ["N2"])
    add("method-wrong", {"N2": make_row(rt,
                                        confidence_method="other")}, ["N2"])
    return cases


# --------------------------------------------- inventory / coverage / legacy

def leaf_cases(rt: Any, hyb: Any) -> dict[str, list[dict[str, Any]]]:
    sums = rt.sums

    def task_of(src: str, **spec: Any) -> dict[str, Any] | None:
        return sums.prepare_task(rec(src, **spec), "amount")

    inventory_cases: list[dict[str, Any]] = []
    for name, src in [("hybrid", HYB_SRC), ("two-unresolved", HYB2_SRC),
                      ("record-fragment", FRAG_SRC),
                      ("sc-fragment", SC_SRC),
                      ("metadata-paragraph", META_SRC),
                      ("legacy-shape", LEGACY_SRC)]:
        task = task_of(src)
        assert task is not None, f"inventory {name}: task missing"
        paragraphs, unresolved, coverage = hyb.inventory(task)
        inventory_cases.append({"name": name, "task": task,
                                "expected": {"paragraphs": paragraphs,
                                             "unresolved": unresolved,
                                             "unresolved_coverage": coverage}})

    coverage_cases: list[dict[str, Any]] = []

    def add_cov(name: str, src: str, start: int, end: int,
                monetary: list[dict[str, Any]]) -> None:
        coverage_cases.append({"name": name, "source": src, "start": start,
                               "end": end, "monetary": monetary,
                               "expected": hyb.unresolved_record_coverage(
                                   src, start, end, monetary)})

    cov_task = task_of(COV_SRC)
    assert cov_task is not None
    paras = spans(rt._paragraphs(COV_SRC))
    s2, e2 = paras[1]
    mon2 = [c for c in cov_task["candidates"] if s2 <= c["span"][0] < e2]
    add_cov("component-paragraph", COV_SRC, s2, e2, mon2)
    marker_task = task_of(MARKER_SRC)
    assert marker_task is not None
    add_cov("marker-tail", MARKER_SRC, 0, len(MARKER_SRC),
            marker_task["candidates"])
    add_cov("empty-monetary", "Receipt\n", 0, 7, [])
    add_cov("empty-window", "Receipt\n", 3, 3, [])
    meta_task = task_of(META_MARKER_SRC)
    assert meta_task is not None
    add_cov("metadata-marker-suppressed", META_MARKER_SRC, 0,
            len(META_MARKER_SRC), meta_task["candidates"])
    nomark_src = "Food 3.00 and 4.00\n"
    nomark_task = task_of(nomark_src)
    assert nomark_task is not None
    add_cov("no-markers", nomark_src, 0, len(nomark_src),
            nomark_task["candidates"])
    add_cov("full-window", COV_SRC, 0, len(COV_SRC), cov_task["candidates"])

    legacy_cases: list[dict[str, Any]] = []
    for name, src, spec in [("legacy", LEGACY_SRC, {}),
                            ("hybrid-shape", HYB_SRC, {}),
                            ("currency-incompatible", USD_SRC,
                             {"unit": "EUR"}),
                            ("overflow-129", BLOCKS129_SRC, {}),
                            ("tiny-decimal", ZERO12_SRC, {})]:
        task = task_of(src, **spec)
        assert task is not None, f"legacy_from {name}: task missing"
        legacy_cases.append({"name": name, "task": task,
                             "expected": rt._from_sum_task(task)})
    return {"inventory": inventory_cases, "coverage": coverage_cases,
            "legacy_from": legacy_cases}


# --------------------------------------------------------------------- fuzz

ELIG_WORDS = [
    "Sum", "sum", "of", "the", "receipt", "receipts", "totals", "total",
    "average", "mean", "minus", "plus", "discount", "fx", "percent",
    "round", "each", "per", "net", "of", "cents", "in", "to", "no", "if",
    "verbatim", "*", "/", "%", "+", "5", "line", "amount", "Invoice",
    "TOTAL", "Receipts", "\u00d7", "=", "clamped", "address", "tax", "food",
]
FRAGMENTS = [
    "Receipt", "Total", "Subtotal", "Tax", "12.50", "2.00", "14.50", "USD",
    "EUR", "$", "\u20ac", "\n", " ", "Invoice", "Food", "3.00", "0.125",
    "miles", "round each", "percent", "net of", "+", "5", "12/05/2026",
    "14:30", "**1234", "Room", "charge", "Balance", "(1,234.56)",
    "reference", "confirmation", "\t", "Caf\u00e9", "na\u00efve", "Total:",
    "TOTAL", "receipts", "totals", "0", "-3", "\u00d7", "%", "cents",
    "in cents", "clamped", "average", "fx", "1E-5", "0.000000000001",
]
FUZZ_UNITS: list[Any] = [None, "USD", "EUR", "$", "\u20ac", "XYZ", 5, "",
                         "usd"]
FUZZ_RAW = ["true", "false", "null", "5", "tru", "NaN", '"x"', "[1]",
            "true ", "", "5.5"]
FUZZ_SCORES: list[Any] = [-0.5, -0.25, 0, -0.0, 1e-300, "x", None, True,
                          -1.0, 2.5]
FUZZ_TOKENS: list[Any] = [1, 8, 0, 9, -1, "1", True, None]


def soup(rng: random.Random, max_parts: int = 8) -> str:
    parts = rng.randint(1, max_parts)
    return "".join(rng.choice(FRAGMENTS) + rng.choice(["", " ", "\n", "\n\n"])
                   for _ in range(parts))


def fuzz_instructions(rng: random.Random) -> str:
    if rng.random() < 0.5:
        return INSTR + " " + rng.choice(COMPOUND_TERMS + ROUND_TERMS
                                        + BOUNDARY_TERMS)
    k = rng.randint(2, 7)
    return " ".join(rng.choice(ELIG_WORDS) for _ in range(k))


def fuzz_eligible_cases(rt: Any, rng: random.Random) -> list[dict[str, Any]]:
    cases = []
    for i in range(40):
        instr = fuzz_instructions(rng)
        spec_over = rng.choice(SPEC_OVERS)
        field_spec = {"instructions": instr}
        field_spec.update(spec_over)
        record = rec(soup(rng), **field_spec)
        has_media = rng.random() < 0.3
        cases.append({"name": f"fe[{i}]", "record": record,
                      "field": "amount", "has_media": has_media,
                      "expected": rt.eligible(record, "amount",
                                              has_media=has_media)})
    return cases


def fuzz_prepare_cases(rt: Any, rng: random.Random) -> list[dict[str, Any]]:
    cases = []
    for i in range(40):
        instr = fuzz_instructions(rng)
        spec_over: dict[str, Any] = {"instructions": instr}
        if rng.random() < 0.6:
            spec_over["unit"] = rng.choice(FUZZ_UNITS)
        if rng.random() < 0.2:
            spec_over["decimals"] = rng.choice([0, 1, 2])
        record = rec(soup(rng), **spec_over)
        has_media = rng.random() < 0.2
        cases.append({"name": f"fp[{i}]", "record": record,
                      "field": "amount", "has_media": has_media,
                      "expected": rt.prepare_task(record, "amount",
                                                  has_media=has_media)})
    return cases


def fuzz_blocks_cases(rt: Any, rng: random.Random) -> list[dict[str, Any]]:
    sums = rt.sums
    cases = []
    for i in range(40):
        src = soup(rng, 6)
        spec_over: dict[str, Any] = {}
        if rng.random() < 0.4:
            spec_over["unit"] = rng.choice(FUZZ_UNITS)
        task = sums.prepare_task(rec(src, **spec_over), "amount")
        if task is None:
            continue
        paragraphs = None
        if rng.random() < 0.4:
            half = max(1, len(src) // 2)
            paragraphs = ([(0, half)] if rng.random() < 0.5
                          else [(half, len(src))])
        cases.append({"name": f"fb[{i}]", "task": task,
                      "paragraphs": None if paragraphs is None
                      else [list(p) for p in paragraphs],
                      "expected": rt._blocks(task, paragraphs=paragraphs)})
    return cases


def fuzz_compatible_cases(rt: Any, rng: random.Random) -> list[dict[str, Any]]:
    sums = rt.sums
    cases = []
    for i in range(30):
        src = soup(rng, 6)
        spec_over: dict[str, Any] = {}
        if rng.random() < 0.8:
            spec_over["unit"] = rng.choice(FUZZ_UNITS)
        task = sums.prepare_task(rec(src, **spec_over), "amount")
        if task is None:
            continue
        blocks = rt._blocks(task)
        if blocks is None:
            blocks = [{"source_block": src}]
        cases.append({"name": f"fc[{i}]", "task": task, "blocks": blocks,
                      "expected": rt._compatible_currencies(task, blocks)})
    return cases


def fuzz_decisions(rt: Any, rng: random.Random,
                   packet: dict[str, Any]) -> Any:
    ids = [t["occurrence_id"] for t in packet["tasks"]]
    roll = rng.random()
    if roll < 0.1:
        return rng.choice([[], "x", None])
    rows: dict[str, Any] = {}
    chosen = list(ids)
    if roll < 0.25 and chosen:
        chosen.pop(rng.randrange(len(chosen)))
    if roll >= 0.9:
        chosen.append("X9")
    for identifier in chosen:
        raw = rng.choice(FUZZ_RAW)
        row: dict[str, Any] = {}
        if rng.random() < 0.9:
            row["valid"] = rng.choice([True, True, False])
        if rng.random() < 0.9:
            row["complete"] = rng.choice([True, True, False])
        if rng.random() < 0.9:
            parsed = "MISSING"
            if raw:
                try:
                    parsed = json.loads(
                        raw, parse_constant=lambda _: "NONFINITE")
                except ValueError:
                    parsed = "MISSING"
                if parsed == "NONFINITE":
                    parsed = "MISSING"
            row["value"] = (parsed if parsed != "MISSING"
                            and rng.random() < 0.8
                            else rng.choice([True, False, "true", None, 5]))
        if rng.random() < 0.95:
            row["raw_json"] = raw
        if rng.random() < 0.8:
            row["decoder"] = rng.choice([rt.ar.VERSION, rt.ar.VERSION, "v2",
                                         None])
        if rng.random() < 0.8:
            row["confidence_method"] = rng.choice(
                ["ar_sequence_probability", "ar_sequence_probability",
                 "other"])
        if rng.random() < 0.9:
            row["log_probability"] = rng.choice(FUZZ_SCORES)
        if rng.random() < 0.9:
            row["confidence"] = rng.choice(
                [math.exp(-0.5), 1.0, 0.0, 2.0, "x", None])
        if rng.random() < 0.9:
            row["tokens"] = rng.choice(FUZZ_TOKENS)
        rows[identifier] = row
    return rows


def fuzz_validate_cases(rt: Any, rng: random.Random) -> list[dict[str, Any]]:
    cases = []
    sources = [LEGACY_SRC, HYB_SRC, MULTI_SRC, HYB2_SRC, DEC_SRC, INT_SRC]
    for i in range(40):
        src = sources[i % len(sources)] if rng.random() < 0.5 else soup(rng, 5)
        packet = rt.prepare_task(rec(src), "amount")
        if packet is None:
            continue
        decisions = fuzz_decisions(rt, rng, packet)
        cases.append({"name": f"fv[{i}]", "packet": packet,
                      "decisions": decisions,
                      "expected": rt.validate_result(
                          copy.deepcopy(packet), copy.deepcopy(decisions))})
    return cases


# -------------------------------------------------------------------- probes

def sre_probe_log(rt: Any) -> list[dict[str, Any]]:
    """The CPython behaviors the rt_regex engine semantics were pinned to."""
    probes: list[dict[str, Any]] = []

    def record_probe(name: str, note: str, calls: list[dict[str, Any]]) -> None:
        probes.append({"name": name, "note": note, "calls": calls})

    def call(op: str, pattern_name: str, subject: str,
             **kwargs: Any) -> dict[str, Any]:
        pattern = getattr(rt, pattern_name)
        entry: dict[str, Any] = {"op": op, "pattern": pattern_name,
                                 "pattern_source": pattern.pattern,
                                 "subject": subject}
        entry.update(kwargs)
        if op == "search":
            match = pattern.search(subject, kwargs.get("pos", 0),
                                   kwargs.get("endpos", len(subject)))
            entry["span"] = None if match is None else list(match.span())
        elif op == "finditer":
            entry["spans"] = [list(m.span()) for m in
                              pattern.finditer(subject, kwargs.get("pos", 0),
                                               kwargs.get("endpos",
                                                       len(subject)))]
        elif op == "fullmatch":
            entry["match"] = bool(pattern.fullmatch(subject))
        return entry

    record_probe("ci-fold", "IGNORECASE matches ASCII case variants", [
        call("search", "_RECEIPT", "RECEIPTS"),
        call("search", "_TOTAL", "ToTaL 1.00"),
        call("search", "_RECORD", "rEcEiPt"),
    ])
    record_probe("ci-fixpoints", "s <-> U+017F (long s) fold fixpoint", [
        call("search", "_RECEIPT", "receipt\u017f"),
        call("search", "_RECEIPT", "receipts"),
    ])
    record_probe("windowed-boundary", "before-side sees the full buffer", [
        call("search", "_RECEIPT", "xreceipt", pos=0),
        call("search", "_RECEIPT", "x receipt", pos=0),
        call("search", "_RECEIPT", "aa receipt bb", pos=3, endpos=9),
    ])
    record_probe("endpos-bounded-after", "the after-side boundary is endpos-bounded", [
        call("search", "_RECEIPT", "receipts", endpos=7),
        call("search", "_RECEIPT", "receipts"),
    ])
    record_probe("lookbehind-full-buffer", "lookbehind sees before pos", [
        call("search", "_COMPOUND", "+5", pos=0, endpos=2),
        call("search", "_COMPOUND", "a +5", pos=2, endpos=4),
    ])
    record_probe("multiline-linebreak", "multiline linebreak is U+000A only", [
        call("search", "_DATE_CELL", "x\n12/05/2026"),
        call("search", "_DATE_CELL", "x\r12/05/2026"),
    ])
    record_probe("finditer-restart", "finditer restarts at the match end", [
        call("finditer", "_RECORD", "Receipt and Receipt"),
        call("finditer", "_SEPARATOR", "a\n\n\n\nb"),
    ])
    record_probe("star-gap", "the amount-gap star scans every separator run", [
        call("finditer", "_AMOUNT_GAP", "a , b"),
        call("fullmatch", "_AMOUNT_GAP", " \t.,;:+-"),
    ])
    return probes


# --------------------------------------------------------------------- main

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ref", type=Path,
                        default=Path("/tmp/clairic-ref/clairic_runtime"),
                        help="clairic_runtime package directory (the reference tree)")
    parser.add_argument("--out", type=Path, default=HERE / "receipt-totals.json")
    args = parser.parse_args()

    ref_dir = args.ref
    rt, hyb = load_ref(ref_dir)
    rng = random.Random(FUZZ_SEED)

    sections: dict[str, Any] = {
        "canonical": canonical_cases(rt),
        "eligible": eligible_cases(rt),
        "prepare": prepare_cases(rt),
    }
    sections.update(geometry_cases(rt, hyb))
    sections["blocks"] = blocks_cases(rt)
    sections["compatible"] = compatible_cases(rt)
    sections["supports"] = supports_cases(rt)
    sections["validate"] = validate_cases(rt)
    sections["validate_hybrid"] = validate_hybrid_cases(rt, hyb)
    sections["scores"] = scores_cases(rt)
    sections.update(leaf_cases(rt, hyb))
    sections["fuzz_eligible"] = fuzz_eligible_cases(rt, rng)
    sections["fuzz_prepare"] = fuzz_prepare_cases(rt, rng)
    sections["fuzz_blocks"] = fuzz_blocks_cases(rt, rng)
    sections["fuzz_compatible"] = fuzz_compatible_cases(rt, rng)
    sections["fuzz_validate"] = fuzz_validate_cases(rt, rng)

    goldens = {
        "meta": {
            "module": "receipt_totals",
            "reference": str(ref_dir / "receipt_totals.py"),
            "reference_sha256": sha256_file(ref_dir / "receipt_totals.py"),
            "helpers": {
                name: {"path": str(ref_dir / name),
                       "sha256": sha256_file(ref_dir / name)}
                for name in ["receipt_hybrid_inventory.py", "source_sums.py",
                             "source_dates.py", "ar.py", "grounding.py",
                             "model.py"]
            },
            "constants": {
                "MAX_BLOCKS": rt.MAX_BLOCKS,
                "MAX_LABEL_AMOUNT_GAP": rt.MAX_LABEL_AMOUNT_GAP,
                "MAX_SUPPORT_BLOCKS": rt.MAX_SUPPORT_BLOCKS,
                "MAX_SUPPORT_PRECISION": rt.MAX_SUPPORT_PRECISION,
                "MAX_DECISIONS": hyb.MAX_DECISIONS,
                "BOOLEAN_EBNF": hyb.BOOLEAN_EBNF,
            },
            "sre_probes": sre_probe_log(rt),
            "notes": [
                "hybrid validate explicit_currency_conflict_no_conversion is "
                "unreachable: the canonical rebuild gate precedes it and "
                "prepare_task rejects currency-incompatible packets.",
                "hybrid validate unresolved_fragment_without_numeric_candidate "
                "is unreachable behind the same gate (prepare_task rejects "
                "non-empty unresolved fragments).",
                "supports_sum Decimal primaries and non-finite float "
                "primaries are outside the golden json domain; both sides "
                "reject them (None), the header documents the port side.",
                "huge-int log_probability literals (hybrid per-decision "
                "contract and legacy _selection_scores alike) are not "
                "expressible: common_json::parse throws on them (header "
                "limits 1/4); the reference rejects them by "
                "OverflowError/classification, the port at json parse.",
                "int literals beyond int64 throw common_json_error "
                "(out_of_range.406) at parse (header limit 1); the "
                "battery stays inside int64.",
            ],
            "fuzz_seed": FUZZ_SEED,
            "python": platform.python_version(),
            "generated": date.today().isoformat(),
            "generator": "tests/heuristics/gen_receipt_totals.py",
            "consumer": "tests/test-receipt-totals.cpp",
        },
        "sections": sections,
    }

    args.out.write_text(json.dumps(goldens, indent=1, ensure_ascii=False) + "\n")
    counts = {name: len(cases) for name, cases in sections.items()}
    print(f"wrote {args.out}: {counts}")
    return 0


if __name__ == "__main__":
    sys.exit(main())