#!/usr/bin/env python3
"""D7 ph1 module goldens for the paladin printed_temporal port.

The reference module (clairic_runtime/printed_temporal.py) is the golden
oracle: this generator loads it standalone and records its outputs for a
fixed battery. tests/test-printed-temporal.cpp replays the same battery in
C++ against the ported tools/server/server-printed-temporal.{h,cpp} and
deep-compares.

Regenerate after any reference change (the reference tree is ephemeral; the
golden file is the committed artifact and records its provenance in meta):

    python3 tests/heuristics/gen_printed_temporal.py \
        --ref /path/to/clairic_runtime [--out tests/heuristics/printed-temporal.json]

Battery composition:
  - explicit_fields: the guard matrix (TYPES/date_list gating, source_only/
    null_threshold membership-vs-truthiness, knowledge truthiness), the
    instruction regex branches (literal/derived/document-date word
    boundaries, IGNORECASE, casefolded role names), and the Unicode-
    whitespace folding the port applies before its ASCII regex searches;
  - clock/day: the format matrix - strptime subset over the 9 formats, a
    month-name sweep generated from the calendar module (content, case
    variants, day-first order), leap-year boundaries, the numeric fallback
    (backreference, ambiguity, set-dedup), whitespace including NBSP/NEL/
    LS/PS and the \\x1c-\\x1f separators;
  - normalize: null/type/kind dispatch, the datetime split (T/at/
    whitespace separators, lazy-date 'AT' edge, newline separator), and
    the day-before-clock error ordering;
  - prepare + compose: spec replacement, list-date items conversion,
    nullable verbatim carry, COPY_INSTRUCTION append (read from the
    reference constant, never transcribed), source_only truthiness, and
    the explicit_fields -> prepare pipeline composition;
  - normalize_predictions: valid gating, printed_value stamping,
    not_in_source vs invalid_printed_temporal reset paths, media-payload
    bypass, span/confidence preservation, non-string kinds and values;
  - seeded differential fuzz: clock/day/datetime fragment soups and random
    field specs through the compose pipeline (fixed seed 20261215).

Known port approximations (documented in the module header, not gated):
Python \\s/\\w/\\d are Unicode; the port's std::regex classes are ASCII.
Whitespace width is folded to ASCII space before the regex searches and
the hand-written scanners model the ASCII + NEL/NBSP/LS/PS whitespace set,
so the battery stays inside the agreed space; unmodelled Zs spaces and
non-ASCII digits would diverge (documented, not gated).
"""
from __future__ import annotations

import argparse
import calendar
import hashlib
import importlib.util
import json
import platform
import random
import sys
from datetime import date
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
FUZZ_SEED = 20261215

# ---------------------------------------------------------------- reference load

def load_ref(ref_dir: Path, stem: str):
    path = ref_dir / f"{stem}.py"
    spec = importlib.util.spec_from_file_location(f"ref_{stem}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module

# ---------------------------------------------------------------- recorders

def record_call(fn, *args) -> dict[str, Any]:
    try:
        return {"expected": fn(*args)}
    except (ValueError, TypeError) as e:
        return {"error_type": type(e).__name__, "error_message": str(e)}

def record_normalize(ref, value: Any, kind: str) -> dict[str, Any]:
    case: dict[str, Any] = {"value": value, "kind": kind}
    case.update(record_call(ref.normalize, value, kind))
    return case

def record_prepare(ref, fields: dict) -> dict[str, Any]:
    f, kinds = ref.prepare(fields)
    return {"fields": fields, "expected_fields": f, "expected_kinds": kinds}

def record_compose(ref, fields: dict) -> dict[str, Any]:
    e1 = ref.explicit_fields(fields)
    f, kinds = ref.prepare(e1)
    return {"fields": fields, "expected_explicit": e1,
            "expected_fields": f, "expected_kinds": kinds}

# ---------------------------------------------------------------- explicit_fields battery

EXPLICIT_CASES: list[dict[str, dict[str, Any]]] = [
    # role + literal instruction
    {"invoice_date": {"type": "date", "instructions": "Print the invoice date"}},
    {"invoice_date": {"type": "date", "instructions": "print the date"}},
    {"total": {"type": "date", "instructions": "print the total"}},
    # role without literal
    {"invoice_date": {"type": "date", "instructions": "the invoice date"}},
    {"period_start": {"type": "date", "instructions": "the billing period"}},
    {"due_date": {"type": "date", "instructions": "the service date"}},
    # casefolded role names
    {"INVOICE_DATE": {"type": "date", "instructions": "the invoice date"}},
    {"Invoice_Date": {"type": "date", "instructions": "invoice date"}},
    # near-miss role names / document words without the role
    {"service_date": {"type": "date", "instructions": "the service date"}},
    {"total": {"type": "date", "instructions": "the invoice total"}},
    # derived rejection
    {"invoice_date": {"type": "date", "instructions": "print the calculated invoice date"}},
    {"invoice_date": {"type": "date", "instructions": "the date 30 days after the invoice"}},
    {"due_date": {"type": "date", "instructions": "print the net 30 due date"}},
    {"due_date": {"type": "date", "instructions": "the net30 date"}},
    {"period_start": {"type": "date", "instructions": "print the first day of service"}},
    {"period_end": {"type": "date", "instructions": "the last day of the period"}},
    {"invoice_date": {"type": "date", "instructions": "PRINT THE COMPUTED DATE"}},
    {"invoice_date": {"type": "date", "instructions": "print the terms"}},
    {"period_start": {"type": "date", "instructions": "print the prior date"}},
    # word boundaries / IGNORECASE
    {"invoice_date": {"type": "date", "instructions": "reprint the invoice date"}},
    {"invoice_date": {"type": "date", "instructions": "the invoices"}},
    {"invoice_date": {"type": "date", "instructions": "PRINT THE INVOICE DATE"}},
    {"total": {"type": "date", "instructions": "as shown on the receipt"}},
    {"due_date": {"type": "date", "instructions": "verbatim value"}},
    {"start_date": {"type": "time", "instructions": "explicit time"}},
    {"period_end": {"type": "datetime", "instructions": "printing the datetime"}},
    # resume#4 ruling (a): multilingual adjacency - the reference \b sees
    # out-of-table scripts (Armenian etc.) as \w members; the port
    # normalization maps them to 'a' so boundary structure agrees
    # (SPURIOUS \b class retired).
    {"invoice_date": {"type": "date", "instructions": "print subtractայ"}},
    {"total": {"type": "date", "instructions": "այshown"}},
    # resume#4 ruling (a): non-ASCII digits in instructions - Python \d
    # matches Nd; the port normalization folds them to ASCII first.
    {"due_date": {"type": "date", "instructions": "print the net ٣٠ date"}},
    # multilingual decoration must not break a keyword that does match
    {"invoice_date": {"type": "date", "instructions": "print the date -այլ"}},
    # guard: type gating
    {"total": {"type": "number", "instructions": "print the total"}},
    {"total": {"type": "text", "instructions": "print"}},
    {"total": {"type": "", "instructions": "print"}},
    {"total": {"type": 5, "instructions": "print"}},
    {"total": {"instructions": "print"}},
    # guard: date_list passes the type gate
    {"items": {"type": "list", "items": "date", "instructions": "print each date"}},
    {"items": {"type": "list", "items": "text", "instructions": "print each"}},
    {"items": {"type": "list", "items": "date"}},
    # guard: membership (source_only/null_threshold) vs truthiness (knowledge)
    {"invoice_date": {"type": "date", "instructions": "print", "source_only": True}},
    {"invoice_date": {"type": "date", "instructions": "print", "source_only": False}},
    {"invoice_date": {"type": "date", "instructions": "print", "null_threshold": 0.5}},
    {"invoice_date": {"type": "date", "instructions": "print", "null_threshold": 0}},
    {"invoice_date": {"type": "date", "instructions": "print", "knowledge": True}},
    {"invoice_date": {"type": "date", "instructions": "print", "knowledge": "yes"}},
    {"invoice_date": {"type": "date", "instructions": "print", "knowledge": False}},
    {"invoice_date": {"type": "date", "instructions": "print", "knowledge": ""}},
    {"invoice_date": {"type": "date", "instructions": "print", "knowledge": 0}},
    # instructions gating
    {"invoice_date": {"type": "date", "instructions": 5}},
    {"invoice_date": {"type": "date", "instructions": ["print"]}},
    {"invoice_date": {"type": "date"}},
    # whitespace folding before the ASCII regex searches (port-side fold)
    {"period_start": {"type": "date", "instructions": "print the first\u00a0day of service"}},
    {"due_date": {"type": "date", "instructions": "print the net\u00a030 date"}},
    {"invoice_date": {"type": "date", "instructions": "print\x1cthe invoice date"}},
    {"period_end": {"type": "date", "instructions": "the invoice\u2028date"}},
    # multi-field
    {"invoice_date": {"type": "date", "instructions": "print the invoice date"},
     "total": {"type": "number", "instructions": "print"},
     "period_start": {"type": "time", "instructions": "the service start"}},
]

# ---------------------------------------------------------------- clock battery

CLOCK_CASES = [
    "10:30", "9:05", "09:05", "0:00", "00:00", "23:59", "10:30:45", "0:00:00",
    "1:2:33", "10:30 pm", "10:30 PM", "10:30p.m.", "10:30p.m", "10:30 a.m.",
    "12:00 am", "12:00 pm", "11:59 pm", "1 am", "1:30 pm", "10:30pm",
    "10:30 P.M.", "10:30 pm.", "10:30\tPM", "  10:30", "10:30  ", " 10:30 pm ",
    "10:30\u00a0pm", "10:30\u2028pm", "\x1c10:30\x1c", "10:30\u0085",
    "99:99", "9:60", "10:60", "24:00", "12:60", "13:00 pm", "0:30 am",
    "10:3", "1:2:3", "10:300", "1030", "noon", "", "10:30 AM PM",
    "10:30:45:6", "2026-01-05", "a.m", "10:30 A", "10:30 A.", "10:30a.m.x",
    ":30", "10:", "10", "1:30:", "999:99", "1 pm", "12:30 pm x", "2:5",
]

# ---------------------------------------------------------------- day battery

DAY_CASES = [
    "2026-12-15", "1999-01-01", "2024-02-29", "2023-02-29", "2000-02-29",
    "1900-02-29", "0001-01-01", "0000-01-01", "9999-12-31", "2026-1-5",
    "2026-01-5", "2026-13-01", "2026-00-05", "2026-01-32", "2026-04-31",
    "2026-12-31", "2026/12/15", "12/25/2026", "13/25/2026", "31.12.2026",
    "1.2.2026", "5.5.2026", "13.5.2026", "0.5.2026", "2026.01.05",
    "2026/1/5", "2026.1.5", "5-6-2026", "2026-02-30", "2024-02-30",
    "September 1, 2026", "December 25, 2026", "February 29, 2024",
    "February 29, 2023", "March 3, 2026", "May 3, 2026", "5 January 2026",
    "15 March 2026", "31 December 2026", "29 February 2024",
    "January  5,  2026", " January 5, 2026 ", "January\u00a05, 2026",
    "January\x1c5, 2026", "Jan5, 2026", "December 5th, 2026",
    "2026-01-05extra", "Smarch 5, 2026", "10000-01-01", "2026-01-05 10:30",
    "\u00a02026-01-05\u00a0", "\t5 January 2026\n", "05 Jan 2026",
    "5 jan 2026", "31 Feb 2026", "2026-01-05T10:30", "1/2/2026",
    "2026-12-05", "2026-05-03",
]

LEAP_CASES = [
    "2024-02-29", "2023-02-29", "2000-02-29", "1900-02-29", "2024-02-30",
    "2026-02-29", "February 29, 2000", "29 February 1900", "Feb 29, 2024",
]

def month_sweep_cases() -> list[str]:
    """Every C-locale month name through day(), generated from the calendar
    module (L-20261215-03 item 1: tables by generation, never transcription).
    Pins content, IGNORECASE variants and both word orders."""
    cases: list[str] = []
    for i in range(1, 13):
        full = calendar.month_name[i]
        abbr = calendar.month_abbr[i]
        for v in (full, full.upper(), full.lower()):
            cases.append(f"{v} 5, 2026")
        for v in (abbr, abbr.upper()):
            cases.append(f"{v} 5, 2026")
        cases.append(f"5 {full} 2026")
    return cases

# ---------------------------------------------------------------- normalize battery

NORMALIZE_CASES: list[tuple[Any, str]] = [
    (None, "date"), (None, "time"), (None, "datetime"), (None, "bogus"),
    (5, "date"), (True, "time"), ([1], "datetime"), ({"a": 1}, "date"),
    (3.5, "time"), (False, "datetime"),
    ("", "date"), ("", "time"), ("", "datetime"),
    ("2026-01-05", "date"), ("10:30 pm", "time"), ("2026-01-05", "time"),
    ("10:30", "date"),
    ("2026-01-05T10:30", "datetime"), ("2026-01-05t10:30", "datetime"),
    ("2026-01-05 10:30", "datetime"), ("2026-01-05 at 10:30 pm", "datetime"),
    ("2026-01-05AT10:30", "datetime"), ("2026-01-05at10:30", "datetime"),
    ("2026-01-05 at10:30", "datetime"), ("2026-01-05\n10:30", "datetime"),
    ("2026-01-05  25:30", "datetime"), ("2026-01-05 10:60", "datetime"),
    ("2026-13-05T10:30", "datetime"), ("2026-13-05T99:99", "datetime"),
    ("2026-01-05T99:99", "datetime"),
    ("10:30", "datetime"), ("2026-01-05", "datetime"),
    ("  2026-01-05  10:30  ", "datetime"),
    ("x", "bogus"), ("2026-01-05", "bogus"), ("", "bogus"),
    ("5 January 2026 at 9 am", "datetime"), ("9:05", "time"),
    ("2026-01-05T10:30:45", "datetime"), ("2026-01-05 10:30:45 pm", "datetime"),
    ("2026-01-05\u00a010:30", "datetime"), ("2026-01-05 at  9:05 pm", "datetime"),
    ("2026-01-05\u202810:30", "datetime"),
    ("10:30\u3000pm", "time"),
    ("2026-01-05\u300010:30", "datetime"),
    ("2026-01-05\u2000at\u20009:05", "datetime"),
    ("2026-01-05\u205f10:30", "datetime"),
    ("5\u202fJanuary 2026 at 9 am", "datetime"),
]

# ---------------------------------------------------------------- prepare battery

def prepare_cases(ref) -> list[dict[str, Any]]:
    return [
        {"invoice_date": {"type": "date", "source_only": True}},
        {"due_date": {"type": "date", "source_only": True,
                      "instructions": "Print the due date."}},
        {"start_date": {"type": "time", "source_only": True, "nullable": False}},
        {"period_end": {"type": "datetime", "source_only": True}},
        {"items": {"type": "list", "items": "date", "source_only": True}},
        {"items": {"type": "list", "items": "date", "source_only": True,
                   "instructions": "Each date"}},
        {"items": {"type": "list", "items": "text", "source_only": True}},
        {"items": {"type": "list", "items": 7, "source_only": True}},
        {"total": {"type": "number", "source_only": True}},
        {"invoice_date": {"type": "date", "source_only": False,
                          "instructions": "print"}},
        {"invoice_date": {"type": "date", "instructions": "print"}},
        {"period_start": {"type": "date", "source_only": 1}},
        {"period_start": {"type": "date", "source_only": "yes"}},
        {"period_start": {"type": "date", "source_only": []}},
        {"period_start": {"type": "date", "source_only": 0}},
        {"period_start": {"type": "date", "source_only": True, "nullable": "x"}},
        {"period_start": {"type": "date", "source_only": True, "nullable": 0}},
        {"invoice_date": {"type": "date", "source_only": True},
         "items": {"type": "list", "items": "date", "source_only": True},
         "total": {"type": "number", "source_only": True},
         "due_date": {"type": "date"}},
    ]

# ---------------------------------------------------------------- compose battery

COMPOSE_CASES: list[dict[str, dict[str, Any]]] = [
    {"invoice_date": {"type": "date", "instructions": "Print the invoice date"}},
    {"items": {"type": "list", "items": "date", "instructions": "print each date"}},
    {"invoice_date": {"type": "date", "instructions": "print the calculated date"}},
    {"period_end": {"type": "datetime", "instructions": "verbatim period end"}},
    {"due_date": {"type": "date", "instructions": "print", "knowledge": True}},
    {"start_date": {"type": "time", "instructions": "the service start",
                    "nullable": False}},
    {"invoice_date": {"type": "date", "instructions": "print", "source_only": False}},
    {"invoice_date": {"type": "date", "instructions": "print the invoice date"},
     "total": {"type": "number", "instructions": "print"},
     "period_start": {"type": "time", "instructions": "the service start"}},
]

# ---------------------------------------------------------------- normalize_predictions battery

def np_record(input_text: str, meta: Any, preds: dict, media: Any = None) -> dict:
    r: dict[str, Any] = {"input": input_text}
    if meta is not None:
        r["_meta"] = meta
    if media is not None:
        r["_media_payload"] = media
    return {"record": r, "predictions": preds}

def np_cases() -> list[dict[str, Any]]:
    pt = {"invoice_date": "date"}
    return [
        np_record("The invoice date is December 5, 2026.",
                  {"printed_temporal": pt},
                  {"invoice_date": {"valid": True, "value": "December 5, 2026",
                                    "confidence": 0.9, "span": "December 5, 2026"}}),
        np_record("The invoice date is December 5, 2026.",
                  {"printed_temporal": pt},
                  {"invoice_date": {"valid": True, "value": "January 1, 2000",
                                    "confidence": 0.7}}),
        np_record("Signed on February 30, 2026.", {"printed_temporal": pt},
                  {"invoice_date": {"valid": True, "value": "February 30, 2026",
                                    "span": "February 30, 2026"}}),
        np_record("no date here", {"printed_temporal": pt},
                  {"invoice_date": {"valid": True, "value": None,
                                    "confidence": 0.5, "span": None}}),
        np_record("x", {"printed_temporal": pt},
                  {"invoice_date": {"valid": False, "value": "December 5, 2026"}}),
        np_record("x", {"printed_temporal": pt},
                  {"invoice_date": {"value": "December 5, 2026"}}),
        np_record("x", {"printed_temporal": pt},
                  {"invoice_date": {"valid": 0, "value": "December 5, 2026"}}),
        np_record("x", {"printed_temporal": pt},
                  {"invoice_date": {"valid": "yes", "value": "December 5, 2026"}}),
        # media payload truthy bypasses the source check
        np_record("unrelated text", {"printed_temporal": pt},
                  {"invoice_date": {"valid": True, "value": "December 5, 2026"}},
                  media="base64data"),
        # media payload falsy keeps the source check active
        np_record("unrelated text", {"printed_temporal": pt},
                  {"invoice_date": {"valid": True, "value": "December 5, 2026"}},
                  media={}),
        # multiple names, an out-of-band kind and an unlisted prediction
        np_record("Invoice December 5, 2026, due January 9, 2026.",
                  {"printed_temporal": {"invoice_date": "date",
                                        "due_date": "date",
                                        "total": "number"}},
                  {"invoice_date": {"valid": True, "value": "December 5, 2026"},
                   "due_date": {"valid": True, "value": "January 9, 2026"},
                   "total": {"valid": True, "value": "42"},
                   "unlisted": {"valid": True, "value": "December 5, 2026"}}),
        np_record("Arrive at 9:05 am sharp.", {"printed_temporal": {"arrival": "time"}},
                  {"arrival": {"valid": True, "value": "9:05 am"}}),
        np_record("On 2026-01-05 at 9 am we land.",
                  {"printed_temporal": {"landing": "datetime"}},
                  {"landing": {"valid": True, "value": "2026-01-05 at 9 am"}}),
        # non-string kind: ValueError path (printed in source)
        np_record("2026-01-05", {"printed_temporal": {"invoice_date": 5}},
                  {"invoice_date": {"valid": True, "value": "2026-01-05"}}),
        # non-string kind + null printed: null passes the first dispatch
        np_record("x", {"printed_temporal": {"invoice_date": 5}},
                  {"invoice_date": {"valid": True, "value": None}}),
        # non-string printed value: not_in_source without touching input
        np_record("x", {"printed_temporal": pt},
                  {"invoice_date": {"valid": True, "value": 42}}),
        # substring semantics, not token semantics
        np_record("dated 5, 2026 somewhere", {"printed_temporal": pt},
                  {"invoice_date": {"valid": True, "value": "5, 2026"}}),
        # the empty string is a substring of everything -> normalize fails
        np_record("anything", {"printed_temporal": pt},
                  {"invoice_date": {"valid": True, "value": ""}}),
        # existing printed_value overwritten
        np_record("The invoice date is December 5, 2026.", {"printed_temporal": pt},
                  {"invoice_date": {"valid": True, "value": "December 5, 2026",
                                    "printed_value": "stale"}}),
        # _meta missing / printed_temporal missing / empty
        np_record("x", None,
                  {"invoice_date": {"valid": True, "value": "December 5, 2026"}}),
        np_record("x", {"other": 1},
                  {"invoice_date": {"valid": True, "value": "December 5, 2026"}}),
        np_record("x", {"printed_temporal": {}},
                  {"invoice_date": {"valid": True, "value": "December 5, 2026"}}),
        # confidence preserved on the success path
        np_record("The invoice date is December 5, 2026.", {"printed_temporal": pt},
                  {"invoice_date": {"valid": True, "value": "December 5, 2026",
                                    "confidence": 0.42}}),
        # not_in_source resets confidence and adds a null span
        np_record("nope", {"printed_temporal": pt},
                  {"invoice_date": {"valid": True, "value": "December 5, 2026",
                                    "confidence": 0.9}}),
    ]

# ---------------------------------------------------------------- fuzz

CLOCK_FRAGS = [
    "0", "1", "2", "5", "9", "10", "12", "13", "23", "24", "59", "60", "99",
    "30", "45", "00", "6", ":", " ", "  ", "\t", "\n", "\x1c", "\u00a0",
    "\u2028", "am", "AM", "a.m", "a.m.", "A.M.", "pm", "PM", "p.m", "p.m.",
    "P.M.", "x", "q", "noon", "",
]

DAY_FRAGS = [
    "0", "1", "2", "3", "5", "9", "05", "12", "13", "20", "25", "28", "29",
    "30", "31", "32", "00", "2026", "1999", "0000", "9999", "10000", "2024",
    "2023", "-", "/", ".", ",", " ", "  ", "\t", "\x1c", "\u00a0", "x",
    "January", "JANUARY", "january", "Jan", "JAN", "jan", "February", "feb",
    "Feb", "September", "sept", "Sept", "SEP", "september", "December", "dec",
    "Dec", "May", "may", "MAY", "July", "july", "March", "march", "April",
    "april", "August", "aug", "June", "june", "Nov", "nov", "Oct", "oct",
    "FEBRUARY",
]

DT_DATE_FRAGS = [
    "2026", "01", "05", "-", "/", ".", "January", "Jan", "january", "JAN",
    "31", "December", "dec", "Dec", "2024", "2", "9", "10", " ", "\t",
    "\u00a0", "x", "February", "feb", "May", "may", "September",
]

DT_SEP_FRAGS = [
    "T", "t", "AT", "at", "At", "aT", " at ", "at", "a", "AT ", "\n", "\t",
    "  ", "\u00a0", "\u2028", " x ",
]

DT_TIME_FRAGS = [
    "0:00", "1:30", "10:30", "23:59", "9:05", "12:00 am", "12:00 pm", "1:2:3",
    "10:30:45", "10:30 p.m.", "24:00", "13:00 pm", "10:3", "x", "00:60",
    "1:2", "10:30PM", "9 am", "9:05 pm", "12 am", "0:00 pm", "11:59 pm",
    "1:5", "59:60",
]

FIELD_NAMES = [
    "invoice_date", "due_date", "period_start", "period_end", "start_date",
    "end_date", "INVOICE_DATE", "Invoice_Date", "total", "items", "date", "x",
    "period", "service_date",
]

TYPE_CHOICES = ["date", "time", "datetime", "list", "number", "text", 5, ""]
ITEM_CHOICES = ["text", "date", 7]
SO_CHOICES = [True, False, 1, 0, "yes", "", []]
KN_CHOICES = [True, False, 0, 1, "", "yes", []]
NT_CHOICES = [0.5, 0, "x"]
INSTR_WORDS = [
    "print", "printed", "printing", "explicit", "explicitly", "verbatim",
    "shown", "display", "calculate", "calculated", "compute", "computed",
    "derived", "derive", "inferred", "infer", "after", "before", "ago",
    "next", "previous", "following", "prior", "add", "subtract", "plus",
    "minus", "earlier", "later", "offset", "duration", "terms", "net", "30",
    "7", "first", "day", "of", "last", "invoice", "billing", "service",
    "subscription", "document", "receipt", "invoices", "date", "time",
    "period", "total", "copy", "exactly", "null", "the", "for", "as",
]

def build_field_spec(rng: random.Random) -> dict[str, Any]:
    spec: dict[str, Any] = {}
    t = rng.choice(TYPE_CHOICES + [None])  # None -> key omitted
    if t is not None:
        spec["type"] = t
    if t == "list" or (t is None and rng.random() < 0.3):
        it = rng.choice(ITEM_CHOICES + [None])
        if it is not None:
            spec["items"] = it
    r = rng.random()
    if r < 0.75:
        spec["instructions"] = " ".join(rng.sample(INSTR_WORDS, rng.randint(0, 6)))
    elif r < 0.85:
        spec["instructions"] = rng.choice([5, ["print"], 0])
    so = rng.choice(SO_CHOICES + [None])
    if so is not None:
        spec["source_only"] = so
    if rng.random() < 0.15:
        spec["null_threshold"] = rng.choice(NT_CHOICES)
    kn = rng.choice(KN_CHOICES + [None])
    if kn is not None:
        spec["knowledge"] = kn
    if rng.random() < 0.3:
        spec["nullable"] = rng.choice([True, False, 0, "x"])
    return spec

def compose_safe(spec: dict[str, Any], rng: random.Random) -> dict[str, Any]:
    """Repair a random spec to the nearest input where the reference
    prepare() does not crash (the reference raises KeyError/TypeError on
    malformed specs; the port throws std::invalid_argument there and the
    battery pins agreement cases only - the fuzz must stay crash-free)."""
    spec = dict(spec)
    so = spec.get("source_only")
    if so is not None and bool(so):
        if "type" not in spec:
            spec["type"] = rng.choice(["date", "time", "datetime", "number"])
        if spec.get("type") == "list" and "items" not in spec:
            spec["items"] = rng.choice(["text", "date"])
        if "instructions" in spec and not isinstance(spec["instructions"], str):
            spec["instructions"] = rng.choice(["print the date", ""])
    return spec

def fuzz_fields(rng: random.Random, count: int) -> list[dict[str, Any]]:
    cases = []
    for _ in range(count):
        fields: dict[str, Any] = {}
        for _ in range(rng.randint(1, 3)):
            nm = rng.choice(FIELD_NAMES)
            if nm in fields:
                continue
            fields[nm] = compose_safe(build_field_spec(rng), rng)
        cases.append(fields)
    return cases

def fuzz_strings(rng: random.Random, count: int, frags: list[str],
                 lo: int, hi: int) -> list[str]:
    return ["".join(rng.choice(frags) for _ in range(rng.randint(lo, hi)))
            for _ in range(count)]

def fuzz_datetime(rng: random.Random, count: int) -> list[str]:
    out = []
    for _ in range(count):
        date_part = "".join(rng.choice(DT_DATE_FRAGS)
                            for _ in range(rng.randint(1, 5)))
        out.append(date_part + rng.choice(DT_SEP_FRAGS) + rng.choice(DT_TIME_FRAGS))
    return out

# ---------------------------------------------------------------- main

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ref", type=Path, default=Path("/tmp/clairic-ref/clairic_runtime"),
                        help="directory containing the reference printed_temporal.py")
    parser.add_argument("--out", type=Path, default=HERE / "printed-temporal.json")
    args = parser.parse_args()

    ref = load_ref(args.ref, "printed_temporal")
    ref_path = args.ref / "printed_temporal.py"

    rng = random.Random(FUZZ_SEED)
    sections: dict[str, list[dict[str, Any]]] = {
        "explicit_fields": [{"fields": f, "expected": ref.explicit_fields(f)}
                            for f in EXPLICIT_CASES],
        "clock": [{"input": s, **record_call(ref.clock, s)} for s in CLOCK_CASES],
        "day": [{"input": s, **record_call(ref.day, s)}
                for s in DAY_CASES + month_sweep_cases() + LEAP_CASES],
        "normalize": [record_normalize(ref, v, k) for v, k in NORMALIZE_CASES],
        "prepare": [record_prepare(ref, f) for f in prepare_cases(ref)],
        "compose": [record_compose(ref, f) for f in COMPOSE_CASES],
        "normalize_predictions": [
            {**c, "expected": ref.normalize_predictions(c["record"], c["predictions"])}
            for c in np_cases()],
        "fuzz_clock": [{"input": s, **record_call(ref.clock, s)}
                       for s in fuzz_strings(rng, 150, CLOCK_FRAGS, 2, 7)],
        "fuzz_day": [{"input": s, **record_call(ref.day, s)}
                     for s in fuzz_strings(rng, 150, DAY_FRAGS, 1, 8)],
        "fuzz_datetime": [record_normalize(ref, s, "datetime")
                          for s in fuzz_datetime(rng, 150)],
        "fuzz_fields": [record_compose(ref, f) for f in fuzz_fields(rng, 150)],
    }

    goldens = {
        "meta": {
            "module": "printed_temporal",
            "reference": str(ref_path),
            "reference_sha256": hashlib.sha256(ref_path.read_bytes()).hexdigest(),
            "copy_instruction_sha256":
                hashlib.sha256(ref.COPY_INSTRUCTION.encode()).hexdigest(),
            "fuzz_seed": FUZZ_SEED,
            "python": platform.python_version(),
            "generated": date.today().isoformat(),
            "generator": "tests/heuristics/gen_printed_temporal.py",
            "consumer": "tests/test-printed-temporal.cpp",
        },
        "sections": sections,
    }

    args.out.write_text(json.dumps(goldens, indent=1, ensure_ascii=False) + "\n")
    counts = {name: len(cases) for name, cases in sections.items()}
    print(f"wrote {args.out}: {counts}")
    return 0

if __name__ == "__main__":
    sys.exit(main())
