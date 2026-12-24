#!/usr/bin/env python3
"""D7 ph1 module goldens for the paladin source_dates port.

The reference module (clairic_runtime/source_dates.py, source-date-candidates-v1)
is the golden oracle: this generator loads it standalone and records its outputs
for a fixed battery. tests/test-source-dates.cpp replays the same battery in C++
against the ported tools/server/server-source-dates.{h,cpp} and deep-compares.

Regenerate after any reference change (the reference tree is ephemeral; the
golden file is the committed artifact and records its provenance in meta):

    python3 tests/heuristics/gen_source_dates.py --ref /path/to/clairic_runtime \
        [--out tests/heuristics/source-dates.json]

Battery composition:
  - fixture states: every distinct "state" string under tests/fixtures/**/*.json
    (the realistic corpus distribution);
  - targeted synthetics: every date-pattern path (named-month DMY/MDY with
    ordinals, year-first, ambiguous numeric, ordinal/calendar validity edges,
    Unicode-boundary edges the port approximates only where it agrees with the
    reference, calendar-expression detection);
  - eligible-spec matrix, annotate and merge case batteries (happy paths build
    their input spans through the reference API so they exercise the success
    branches, not just the skips).

Known port approximation (documented in the module header, not gated): Python
\\w is Unicode; the C++ port treats any non-ASCII byte as a word character at
pattern edges. Exact on the ASCII parity corpus; non-ASCII punctuation adjacent
to a date would over-reject in the port. The battery pins agreement cases
(e.g. CJK adjacent to a YMD date rejects on both sides).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import platform
import sys
from datetime import date
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
FIXTURES = HERE.parent / "fixtures"

# ---------------------------------------------------------------- reference load

def load_ref(ref_dir: Path):
    path = ref_dir / "source_dates.py"
    spec = importlib.util.spec_from_file_location("ref_source_dates", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # dataclasses._is_type resolves annotations via sys.modules[cls.__module__];
    # register before exec or the @dataclass decorator crashes.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module

# ---------------------------------------------------------------- battery inputs

# Realistic corpus: every distinct state string in the fixture corpus.
def fixture_states() -> list[str]:
    states: list[str] = []
    seen: set[str] = set()

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                if key == "state" and isinstance(value, str):
                    if value not in seen:
                        seen.add(value)
                        states.append(value)
                else:
                    walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    for path in sorted(FIXTURES.rglob("*.json")):
        try:
            walk(json.loads(path.read_text()))
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
    return states

# Targeted synthetics: one group per path through the port.
SYNTH_STATE_GROUPS: dict[str, list[str]] = {
    "named_month_dmy": [
        "3rd January 2024",
        "the 3rd of January 2024",
        "1st February 2024",
        "21st March 2024",
        "22nd April 2024",
        "23rd May 2024",
        "31st December 2024",
        "11th June 2024",
        "12th July 2024",
        "13th August 2024",
        "4th September 2024",
        "1th October 2024",  # invalid ordinal: 1 expects st
        "24th February 2025",
        "11 January 2024",  # no ordinal
        "The 12th day of march 2024",
        "the 23rd day of april 2024,",
        "25 dec 2026",
        "1st jan 2024",
        "Signed 3rd February 2026 and 4th March 2026.",
        "Range 2026-01-01 to 2026-12-31, audited 15 JANUARY 2027.",
    ],
    "named_month_mdy": [
        "January 3rd, 2024",
        "January 3, 2024",
        "Jan. 3rd 2024",
        "sept. 5 2024",
        "25 December 2026",
        "December 25, 2026",
        "Dec. 25, 2026",
        "February 29, 2024",
        "February 29, 2023",  # invalid leap day: no candidate
    ],
    "named_month_edges": [
        "31 February 2024",  # semantic reject; finditer consumes, no inner match
        "31 February 2024 and 1 February 2025",  # reject consumes through year
        "3 rd January 2024",  # space before ordinal: no match
        "January 3, 2024é",  # non-ASCII word suffix: both sides reject
        "xthe 3rd January 2024",  # word prefix: both sides reject
    ],
    "year_first": [
        "2024-01-15",
        "2024/1/5",
        "2024.12.01",
        "2024-13-01",  # month 13: no candidate
        "2023-02-29",  # invalid leap day: no candidate
        "2024-02-29",
        "2024-01-00",  # day 0: no candidate
        "2024-00-15",  # month 0: no candidate
        "0000-01-15",  # year 0: no candidate
        "0079-01-15",  # year 79: zero-padded ISO
        "9999-12-31",
        "2024-1-5",
        "2024-01-15.",  # trailing dot is fine
        "x2024-01-15",  # word prefix: no candidate
        "2024-01-15x",  # word suffix: no candidate
        "v2024.1.5",
        "2024-01-15.2024-01-16",  # dot+digit suffix, then dot prefix
        "2024-01-15/2024-01-16",  # slash suffix, then slash prefix
        "2024-01-15日",  # CJK suffix: both sides reject
        "前日2024-01-15",  # CJK prefix: both sides reject
        "Issued 2026-11-28, due 2026-12-13.",  # values in insertion order
        "Due 2026-12-13, issued 2026-11-28.",  # insertion order != alphabetical
        "Issued 2026-11-28 and reissued 2026-11-28.",  # repeated value: span None
        "2024-01-15 2024-01-16",
        "2024-01-15,2024-01-16",
        "date: 2024-01-15",
    ],
    "numeric": [
        "03/04/2024",  # ambiguous mdy+dmy
        "01-15-2024",  # mdy only valid: unambiguous
        "15-01-2024",  # dmy only valid: unambiguous
        "32/04/2024",  # both orders invalid: no candidate
        "1.2.2024",  # both orders valid: ambiguous
        "31.12.2024",  # dmy only valid: unambiguous
        "03/04/2024",  # numeric_order variants appended below
    ],
    "numeric_order_variants": [
        "03/04/2024",
    ],
    "calendar_expression_true": [
        "date_add(start, 30)",
        "x = date(2024, 1, 15) + timedelta(days=1)",
        "timedelta(days=7)",
        ".setDate(2024, 0, 15)",
        "interval '3 days'",
        "interval 3",
        "EDATE(report_date, 1)",
        "add_days(5)",
        "subtract_months(1)",
        "x.shift_days(2)",
        "set_business_days(1)",
        "date_add (",
        "WORKDAY(start, 5) plus 3",
        "relativedelta(days=1)",
        "DateOffset(days=3)",
        "EOMONTH(date, 0)",
        "datediff(a, b)",
        "datetime(2024,1,1) + x",
        "x.datetime.foo(1) - 2",
        "set date(x) + 1",
    ],
    "calendar_expression_false": [
        "The date(2024) is printed.",
        "set date(",
        "interval",
        "add days",
        "net 30 terms",
        "The contract was signed three days before the reference date.",
    ],
}

# numeric_order variants for the ambiguous numeric state.
NUMERIC_ORDER_CASES: list[tuple[str, str | None]] = [
    ("03/04/2024", None),
    ("03/04/2024", "mdy"),
    ("03/04/2024", "dmy"),
]

# Invalid numeric_order values: the reference raises ValueError.
ORDER_ERROR_CASES: list[tuple[str, str]] = [
    ("03/04/2024", "ymd"),
    ("03/04/2024", "MDY"),
]

# eligible() matrix: type gate, key-presence gates, reading intent, exclusions.
ELIGIBLE_SPECS: list[dict[str, Any]] = [
    {"type": "date", "instructions": "The printed issue date."},
    {"type": "date", "instructions": "The date stated on the invoice."},
    {"type": "date", "instructions": "Return the date verbatim."},
    {"type": "date", "instructions": "The explicitly printed calendar day."},
    {"type": "date", "instructions": "The recorded date, shown in full."},
    {"type": "date", "instructions": "The printed date.", "knowledge": False},
    {"type": "date"},
    {"type": "date", "instructions": "Calculate the due date."},
    {"type": "date", "instructions": "The date 30 days after signing."},
    {"type": "date", "instructions": "Today's date."},
    {"type": "date", "instructions": "Due 3 business days from issue."},
    {"type": "date", "instructions": "IN 3 BUSINESS DAYS"},
    {"type": "date", "instructions": "The date last week."},
    {"type": "date", "instructions": "days from today"},
    {"type": "date", "instructions": "The value of the contract date."},
    {"type": "date", "instructions": "Evaluate the date expression."},
    {"type": "date", "instructions": "The printed date, not a formula."},
    {"type": "date", "instructions": "The anniversary date."},
    {"type": "date", "instructions": "Net 30 date."},
    {"type": "date", "instructions": "The date of the first day of the term."},
    {"type": "date", "instructions": "The current date."},
    {"type": "date", "instructions": "The duration date."},
    {"type": "date", "instructions": "Turns over the printed date."},
    {"type": "date", "instructions": "The printed date.", "knowledge": True},
    {"type": "date", "instructions": "The printed date.", "source_only": True},
    {"type": "date", "instructions": "The printed date.", "null_threshold": 0.5},
    {"type": "date", "instructions": "The printed date.", "source_only": None},
    {"type": "text", "instructions": "The printed date."},
    {"instructions": "The printed date."},
    {"type": "date", "instructions": ["printed", "date"]},
    {"type": "date", "instructions": 42},
]

# annotate() states: A1 two-value route-safe, A2 ambiguous, A3 empty, A4 repeated.
ANNOTATE_STATES = {
    "two_values": "Invoice NW-2026-0917 issued 2026-11-28, due 2026-12-13.",
    "ambiguous": "Signed 3rd February 2026, filed 04/03/2026.",
    "empty": "No dates in this note.",
    "repeated": "Issued 2026-11-28 and reissued 2026-11-28.",
}

# merge() states reuse the annotate states (route-safe vs not).
MERGE_STATE_KEYS = ["two_values", "ambiguous", "empty", "repeated"]

VERSION_FALLBACK = "source-date-candidates-v1"


def annotate_cases(ref) -> list[dict[str, Any]]:
    """Annotate battery. Happy-path spans are computed through the reference."""
    ds_two = ref.DateSource(ANNOTATE_STATES["two_values"])
    span_1128 = ds_two.span("2026-11-28")[1]
    ds_amb = ref.DateSource(ANNOTATE_STATES["ambiguous"])
    span_0203 = ds_amb.span("2026-02-03")[1]
    assert span_1128 is not None and span_0203 is not None

    version = getattr(ref, "VERSION", VERSION_FALLBACK)
    grounding = "printed_date_candidates_source"

    def answer(value: Any, **extra: Any) -> dict[str, Any]:
        base: dict[str, Any] = {"valid": True, "complete": True, "value": value}
        base.update(extra)
        return base

    # (state key, predictions, names)
    cases = [
        ("two_values", {"when": answer("2026-11-28", span=[0, 5], span_method="x"),
                        "other": answer("2026-12-13")}, ["when"]),
        ("two_values", {"when": answer("2026-12-13")}, ["when", "absent"]),
        ("two_values", {"when": answer("2020-01-01", raw='"2020-01-01"')}, ["when"]),
        ("two_values", {"when": answer(42)}, ["when"]),
        ("two_values", {"when": {"valid": False, "complete": True, "value": "2026-11-28"}}, ["when"]),
        ("two_values", {"when": {"valid": True, "complete": False, "value": "2026-11-28"}}, ["when"]),
        ("two_values", {"when": answer(None)}, ["when"]),
        ("two_values", {"when": answer("")}, ["when"]),
        ("two_values", {"when": {"valid": 1, "complete": 1, "value": "2026-11-28"}}, ["when"]),
        ("two_values", {"when": answer("2026-11-28", span_method="x")}, ["when"]),
        ("ambiguous", {"when": answer("2026-02-03")}, ["when"]),
        ("ambiguous", {"when": answer("2026-04-03")}, ["when"]),
        ("empty", {"when": answer("2026-11-28")}, ["when"]),
        ("repeated", {"when": answer("2026-11-28", raw='"2026-11-28"',
                                        grounding_method=grounding,
                                        date_decoder=version,
                                        span=None)}, ["when"]),
        ("two_values", {}, ["when"]),
    ]
    out = []
    for state_key, predictions, names in cases:
        state = ANNOTATE_STATES[state_key]
        ds = (ds_two if state_key == "two_values"
              else ds_amb if state_key == "ambiguous"
              else ref.DateSource(state))
        out.append({
            "state": state,
            "predictions": predictions,
            "names": names,
            "expected": ds.annotate_predictions(predictions, names),
        })
    # keep the repeated-state evidence deterministic: evidence list order is
    # candidate order; already so. Sanity: the repeated case must show two
    # evidence items and a null span.
    repeated = out[-2]
    assert repeated["expected"]["when"]["span"] is None
    assert len(repeated["expected"]["when"]["source_date_candidates"]) == 2
    assert span_0203 is not None
    return out


def merge_cases(ref) -> list[dict[str, Any]]:
    """Merge battery. Happy-path spans computed through the reference."""
    version = getattr(ref, "VERSION", VERSION_FALLBACK)
    grounding = "printed_date_candidates_source"
    ds_two = ref.DateSource(ANNOTATE_STATES["two_values"])
    span_1128 = ds_two.span("2026-11-28")[1]
    span_1213 = ds_two.span("2026-12-13")[1]
    assert span_1128 and span_1213

    def prev(value: Any, type_: Any = "date") -> dict[str, Any]:
        out: dict[str, Any] = {"value": value}
        if type_ is not None:
            out["type"] = type_
        return out

    def alt(value: str, span: Any, **extra: Any) -> dict[str, Any]:
        base: dict[str, Any] = {
            "type": "date",
            "valid": True,
            "complete": True,
            "value": value,
            "date_decoder": version,
            "grounding_method": grounding,
            "span": span,
            "raw": json.dumps(value),
        }
        base.update(extra)
        return base

    s_two = ANNOTATE_STATES["two_values"]
    s_amb = ANNOTATE_STATES["ambiguous"]
    s_empty = ANNOTATE_STATES["empty"]
    s_rep = ANNOTATE_STATES["repeated"]

    # (state, original, alternatives, names)
    cases: list[tuple[str, dict, dict, list]] = [
        # happy merge: previous value unsupported, alternative fully qualified
        (s_two, {"when": prev("2026-12-01")},
         {"when": alt("2026-11-28", span_1128)}, ["when"]),
        # previous type missing -> None is allowed
        (s_two, {"when": prev("2026-12-01", type_=None)},
         {"when": alt("2026-11-28", span_1128)}, ["when"]),
        # answer type is overwritten to date in the result
        (s_two, {"when": prev("2026-12-01")},
         {"when": alt("2026-11-28", span_1128, type="number")}, ["when"]),
        # multiple names merge independently
        (s_two, {"when": prev("2026-12-01"), "due": prev("2026-01-05")},
         {"when": alt("2026-11-28", span_1128), "due": alt("2026-12-13", span_1213)},
         ["when", "due"]),
        # name missing from one side -> skip
        (s_two, {"when": prev("2026-12-01")}, {}, ["when", "ghost"]),
        # route not safe (ambiguous candidate) -> original returned untouched
        (s_amb, {"when": prev("2026-12-01")},
         {"when": alt("2026-02-03", [9, 19])}, ["when"]),
        # previous type text -> skip
        (s_two, {"when": prev("2026-12-01", type_="text")},
         {"when": alt("2026-11-28", span_1128)}, ["when"]),
        # previous value already supported -> skip
        (s_two, {"when": prev("2026-12-13")},
         {"when": alt("2026-11-28", span_1128)}, ["when"]),
        # previous value not a string -> skip
        (s_two, {"when": prev(42)},
         {"when": alt("2026-11-28", span_1128)}, ["when"]),
        # previous not a dict -> skip
        (s_two, {"when": "2026-12-01"},
         {"when": alt("2026-11-28", span_1128)}, ["when"]),
        # alternative valid is 1, not True -> skip
        (s_two, {"when": prev("2026-12-01")},
         {"when": alt("2026-11-28", span_1128, valid=1)}, ["when"]),
        # alternative complete missing -> skip
        (s_two, {"when": prev("2026-12-01")},
         {"when": {k: v for k, v in alt("2026-11-28", span_1128).items() if k != "complete"}},
         ["when"]),
        # alternative value not supported -> skip
        (s_two, {"when": prev("2026-12-01")},
         {"when": alt("2020-01-01", [0, 5])}, ["when"]),
        # alternative value not a string -> skip
        (s_two, {"when": prev("2026-12-01")},
         {"when": alt(42, span_1128)}, ["when"]),
        # date_decoder wrong -> skip
        (s_two, {"when": prev("2026-12-01")},
         {"when": alt("2026-11-28", span_1128, date_decoder="other-v1")}, ["when"]),
        # grounding_method wrong -> skip
        (s_two, {"when": prev("2026-12-01")},
         {"when": alt("2026-11-28", span_1128, grounding_method="guess")}, ["when"]),
        # span mismatch -> skip
        (s_two, {"when": prev("2026-12-01")},
         {"when": alt("2026-11-28", [0, 5])}, ["when"]),
        # raw not a string -> skip
        (s_two, {"when": prev("2026-12-01")},
         {"when": alt("2026-11-28", span_1128, raw=2026)}, ["when"]),
        # raw is not valid JSON -> skip
        (s_two, {"when": prev("2026-12-01")},
         {"when": alt("2026-11-28", span_1128, raw="2026-11-28")}, ["when"]),
        # raw parses to a different string -> skip
        (s_two, {"when": prev("2026-12-01")},
         {"when": alt("2026-11-28", span_1128, raw='"2026-12-13"')}, ["when"]),
        # value equals previous value -> skip
        (s_two, {"when": prev("2026-11-28")},
         {"when": alt("2026-11-28", span_1128)}, ["when"]),
        # repeated state: computed span is None, alternative span None -> merge
        (s_rep, {"when": prev("2026-12-01")},
         {"when": alt("2026-11-28", None)}, ["when"]),
        # repeated state: alternative span missing -> None == None -> merge
        (s_rep, {"when": prev("2026-12-01")},
         {"when": {k: v for k, v in alt("2026-11-28", None).items() if k != "span"}},
         ["when"]),
        # empty state: nothing supported -> alternative value not in support -> skip
        (s_empty, {"when": prev("2026-12-01")},
         {"when": alt("2026-11-28", [0, 5])}, ["when"]),
    ]
    out = []
    for state, original, alternatives, names in cases:
        ds = ref.DateSource(state)
        out.append({
            "state": state,
            "original": original,
            "alternatives": alternatives,
            "names": names,
            "expected": ds.merge_predictions(original, alternatives, names),
        })
    # sanity: the first case must actually have merged
    assert out[0]["expected"]["when"]["value"] == "2026-11-28"
    assert out[0]["expected"]["when"]["type"] == "date"
    # and the route-unsafe case must be untouched
    assert out[5]["expected"] == {"when": prev("2026-12-01")}
    return out


# ---------------------------------------------------------------- recording

def record_constraint(ds, nullable: bool) -> Any:
    try:
        return ds.constraint(nullable=nullable)
    except ValueError as exc:
        return {"error": str(exc)}


def surface_case(ds_ref, state: str, order: str | None) -> dict[str, Any]:
    ds = ds_ref.DateSource(state, numeric_order=order)
    return {
        "input": state,
        "numeric_order": order,
        "expected": {
            "report": ds.report(),
            "constraint_nullable": ds.constraint(nullable=True),
            "constraint_nonnullable": record_constraint(ds, False),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ref", type=Path, default=Path("/tmp/clairic-ref/clairic_runtime"),
                        help="directory containing the reference source_dates.py")
    parser.add_argument("--out", type=Path, default=HERE / "source-dates.json")
    args = parser.parse_args()

    ref = load_ref(args.ref)
    ref_path = args.ref / "source_dates.py"

    surface: list[dict[str, Any]] = []
    for group, states in SYNTH_STATE_GROUPS.items():
        if group == "numeric_order_variants":
            continue
        for state in states:
            surface.append(surface_case(ref, state, None))
    for state, order in NUMERIC_ORDER_CASES:
        surface.append(surface_case(ref, state, order))
    for state in fixture_states():
        surface.append(surface_case(ref, state, None))

    order_error = []
    for state, order in ORDER_ERROR_CASES:
        try:
            ref.DateSource(state, numeric_order=order)
        except ValueError as exc:
            order_error.append({"input": state, "numeric_order": order, "expected_error": str(exc)})
        else:
            raise SystemExit(f"reference did not raise for numeric_order={order!r}")

    eligible = [
        {"spec": spec, "expected": ref.eligible(spec)}
        for spec in ELIGIBLE_SPECS
    ]

    goldens = {
        "meta": {
            "module": "source_dates",
            "version": getattr(ref, "VERSION", VERSION_FALLBACK),
            "instruction_sha256": hashlib.sha256(
                getattr(ref, "INSTRUCTION", "").encode()).hexdigest(),
            "reference": str(ref_path),
            "reference_sha256": hashlib.sha256(ref_path.read_bytes()).hexdigest(),
            "python": platform.python_version(),
            "generated": date.today().isoformat(),
            "generator": "tests/heuristics/gen_source_dates.py",
            "consumer": "tests/test-source-dates.cpp",
        },
        "sections": {
            "surface": surface,
            "order_error": order_error,
            "eligible": eligible,
            "annotate": annotate_cases(ref),
            "merge": merge_cases(ref),
        },
    }

    args.out.write_text(json.dumps(goldens, indent=1, ensure_ascii=False) + "\n")
    counts = {name: len(cases) for name, cases in goldens["sections"].items()}
    print(f"wrote {args.out}: {counts}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
