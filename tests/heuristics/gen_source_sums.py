#!/usr/bin/env python3
"""D7 ph1 module goldens for the paladin source_sums port.

The reference modules (clairic_runtime/source_sums.py + its helpers
clairic_runtime/ar.py (schema/normalize_number), grounding.py (numbers,
state_only/document_only) and model.py (NUMERAL_RUN, pulled in by
_signed_readings)) are the golden oracle: this generator loads them
standalone and records their outputs for a fixed battery.
tests/test-source-sums.cpp replays the same battery in C++ against the
ported tools/server/server-source-sums.{h,cpp} and deep-compares.

Regenerate after any reference change (the reference tree is ephemeral; the
golden file is the committed artifact and records its provenance in meta):

    python3 tests/heuristics/gen_source_sums.py --ref /path/to/clairic_runtime \
        [--out tests/heuristics/source-sums.json]

Battery composition:
  - eligible: the record gate (media, spec types, flags, annotation parent,
    row gates, state/document-only instructions, the sum-phrase regex and
    the protected-vocabulary scan, including boundary negatives);
  - candidates: _source_candidates over a source battery (US/EU/currency
    prefixes, the long-s currency fold, sign prefix rules incl. the
    alnum-adjacent rejection, accounting-paren open paths, date rule,
    context windows, unicode digits/separators, ambiguous multi-reading
    spans, empty-value spans, the >512 and overlap None paths);
  - grammar: _grammar outputs (empty/single/multi/long + escape-tricky ids);
  - prepare: prepare_task records (full task dicts: prompt, grammar, json
    schema, candidates, field_spec, sha provenance) + every None path;
  - validate: validate_result batteries - valid paths, the null path,
    operand-protocol errors (count/type/reuse/mapping/order/ambiguous),
    tampered-task provenance errors, jsonschema bound/enum error strings
    (jsonschema 4.16 message format), json parse-failure strings
    (CPython JSONDecodeError messages), nonfinite constants, incomplete
    generations and Decimal sum-chain edges;
  - seeded differential fuzz: random fragment soup through
    _source_candidates, prepare_task, validate_result raw json and the
    instruction gate (fixed seed keeps the battery reproducible).

Port approximations (documented in the module header, not gated): the
pprint.pformat of schema/instance error contexts is single-line (the
battery keeps every schema under 80 columns); json int literals beyond
int64 are carried as doubles (the only consumer classification is
string-or-not, which both agree on).
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib
import json
import platform
import random
import sys
from datetime import date
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
FUZZ_SEED = 20261215

SUM_INSTR = "Sum of the line amounts."


def load_ref(ref_dir: Path) -> Any:
    """Import clairic_runtime.source_sums with its package helpers."""
    sys.path.insert(0, str(ref_dir.parent))
    importlib.import_module("clairic_runtime.model")  # torch pull-in, as the reference does
    return importlib.import_module("clairic_runtime.source_sums")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_record(spec_over: dict[str, Any] | None = None, *, src: str = "",
                name: str = "amount", **extra: Any) -> dict[str, Any]:
    spec: dict[str, Any] = {"type": "number", "instructions": SUM_INSTR}
    if spec_over:
        spec.update(spec_over)
    record: dict[str, Any] = {"fields": {name: spec}, "input": src}
    record.update(extra)
    return record


RECEIPT_SRC = "Line A 12.50\nLine B 20.00\nTotal 32.50\n"
EU_SRC = "Position 1.234,56 EUR\nFee 2.000,00 EUR\n"
ACCOUNTING_SRC = "Balance (1,234.56) due\nCredit 500.00\n"


# ---------------------------------------------------------------- eligible

def eligible_cases(ref: Any) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []

    def add(name: str, record: dict[str, Any], *, has_media: bool = False) -> None:
        cases.append({
            "name": name,
            "record": record,
            "has_media": has_media,
            "expected": ref.eligible(record, "amount", has_media=has_media),
        })

    add("happy", make_record(src=RECEIPT_SRC))
    add("has_media_flag", make_record(src=RECEIPT_SRC), has_media=True)
    add("images_key", make_record(src=RECEIPT_SRC, images=["x"]))
    add("images_empty", make_record(src=RECEIPT_SRC, images=[]))
    add("documents_key", make_record(src=RECEIPT_SRC, documents=["a.pdf"]))
    add("media_payload", make_record(src=RECEIPT_SRC, _media_payload={"x": 1}))
    add("type_text", make_record({"type": "text"}, src=RECEIPT_SRC))
    add("type_missing", {"fields": {"amount": {"instructions": SUM_INSTR}}, "input": RECEIPT_SRC})
    add("type_int", make_record({"type": 5}, src=RECEIPT_SRC))
    add("source_only", make_record({"source_only": True}, src=RECEIPT_SRC))
    add("knowledge", make_record({"knowledge": True}, src=RECEIPT_SRC))
    add("physical_row_scope", make_record({"_physical_row_scope": True}, src=RECEIPT_SRC))
    add("annotation_parent", make_record(
        src=RECEIPT_SRC,
        _meta={"extraction_contract": {"fields": {"amount": {"parent": "subtotal"}}}}))
    add("annotation_no_parent", make_record(
        src=RECEIPT_SRC,
        _meta={"extraction_contract": {"fields": {"amount": {"parent": None}}}}))
    add("row_gates_hit", make_record(src=RECEIPT_SRC, _source_row_gates=["amount"]))
    add("row_gates_miss", make_record(src=RECEIPT_SRC, _source_row_gates=["other"]))
    add("instructions_missing", {"fields": {"amount": {"type": "number"}}, "input": RECEIPT_SRC})
    add("instructions_empty", make_record({"instructions": ""}, src=RECEIPT_SRC))
    add("no_sum_word", make_record({"instructions": "Total of the line amounts."}, src=RECEIPT_SRC))
    add("sums_plural", make_record({"instructions": "sums of the amounts"}, src=RECEIPT_SRC))
    add("thesum glued", make_record({"instructions": "thesum of amounts"}, src=RECEIPT_SRC))
    add("sum_of_x glued", make_record({"instructions": "sum ofx amounts"}, src=RECEIPT_SRC))
    add("sum_of_dot", make_record({"instructions": "sum of."}, src=RECEIPT_SRC))
    add("capitalized", make_record({"instructions": "The Sum Of Amounts."}, src=RECEIPT_SRC))
    add("newline separated", make_record({"instructions": "  sum\n  of the amounts"}, src=RECEIPT_SRC))
    add("the_multispace", make_record({"instructions": "the   sum    of amounts"}, src=RECEIPT_SRC))
    add("no_of", make_record({"instructions": "Sum the amounts"}, src=RECEIPT_SRC))
    for word in ["not", "never", "no", "without", "don't", "avoid", "unless", "if",
                 "copy", "copies", "copied", "printed", "verbatim", "literal",
                 "quoted", "label", "named", "called"]:
        add(f"protected_{word.replace(chr(39), '')}",
            make_record({"instructions": f"Sum of the amounts, {word} skip anything."},
                        src=RECEIPT_SRC))
    add("protected_upper", make_record({"instructions": "SUM OF THE AMOUNTS, NEVER SKIP."},
                                       src=RECEIPT_SRC))
    add("protected_word_internal",
        make_record({"instructions": "Sum of the nothing and uncalled amounts."}, src=RECEIPT_SRC))
    add("state_only", make_record(
        {"instructions": "Sum of the amounts from the accompanying state text only."},
        src=RECEIPT_SRC))
    add("state_only_supplied", make_record(
        {"instructions": "Supplied in the accompanying state text: sum of amounts."},
        src=RECEIPT_SRC))
    add("document_only", make_record(
        {"instructions": "Read the amounts from the document only."}, src=RECEIPT_SRC))
    add("document_only_supplied", make_record(
        {"instructions": "Select the amounts from this supplied note only."},
        src=RECEIPT_SRC))
    return cases


# -------------------------------------------------------------- candidates

CANDIDATE_SOURCES = [
    ("plain_two_lines", "Line A 12.50\nLine B 20.00\nTotal 32.50"),
    ("dollar_prefix", "Amount: $1,234.56 and $2,000.00 paid"),
    ("code_prefix", "USD 100.00, EUR 200.50, GBP 50"),
    ("code_prefix_lower", "usd 100.00 and eur 20.00"),
    ("code_glued", "USD100.00 total"),
    ("code_prefixed_by_alnum", "xUSD100.00 total"),
    ("long_s_currency", "u\u017fd 123.45 rest"),
    ("euro_symbol", "\u20ac12,50 and \u00a35.00"),
    ("currency_sign_prefix", "\u20ac-5.00 due"),
    ("eu_grouped", "Betrag: 1.234,56 EUR und 2.000,00 EUR"),
    ("eu_nbsp", "1\u00a0234,56 EUR"),
    ("eu_narrow_nbsp", "1\u202f234.56"),
    ("accounting_paren_dot", "Balance (1,234.56) due"),
    ("accounting_paren_line_end", "Tax (500.00)"),
    ("accounting_paren_dollar", "Fee ($50.00) due"),
    ("accounting_paren_word_after", "Balance (12) dollars due"),
    ("accounting_paren_alone", "Balance (12)"),
    ("accounting_paren_comma", "Fee (1,234) due"),
    ("accounting_paren_spaced", "Fee (12)   \n"),
    ("accounting_unclosed", "(12.50 due later"),
    ("accounting_explicit_sign", "(-12.50) due"),
    ("plus_sign", "+15.00 and -20.00"),
    ("unicode_minus", "\u221225.00 and \u2212 30.00"),
    ("sign_after_alnum", "item-5 quantity"),
    ("sign_after_space", "x -5.00 due"),
    ("sign_after_alnum_multi", "a+-5.00 due"),
    ("date_plain", "2026-12-15 due"),
    ("date_prefixed_minus", "Due -2026-12-15 today"),
    ("date_like_run", "Ref 12-25"),
    ("zero_forms", "0.00 and -0.00 and 0"),
    ("huge_and_tiny", "12345678901234567890 and 0.0000001"),
    ("unicode_digits", "\u0661\u0662\u0663,\u0665\u0660 and \u06f1\u06f2\u06f3"),
    ("ambiguous_grouped", "1.000"),
    ("ambiguous_invoice", "Invoice 1.000 total"),
    ("ambiguous_not_eu", "1.000,50"),
    ("empty_value_paren", "(1 2)"),
    ("empty_value_double_paren", "((1))"),
    ("overlap_none", "Price 12.34.56"),
    ("leading_dot_run", ".5.5"),
    ("empty_source", ""),
    ("no_numbers", "hello world"),
    ("long_line_context", "x" * 80 + " 12.50 y"),
    ("prefix_window_64", "x" + " " * 79 + "-5"),
    ("multiline_context", "first line 10.00\nsecond line 20.00\nthird 30.00"),
    ("six_hundred", "\n".join(f"{i}.50" for i in range(600))),
    ("many_amounts_line", " ".join(f"${i}.00" for i in range(10))),
]


def candidate_cases(ref: Any) -> list[dict[str, Any]]:
    cases = []
    for name, src in CANDIDATE_SOURCES:
        cases.append({"name": name, "input": src, "expected": ref._source_candidates(src)})
    return cases


# ----------------------------------------------------------------- grammar

def grammar_cases(ref: Any) -> list[dict[str, Any]]:
    id_lists = [
        [],
        ["N0"],
        ["N0", "N1"],
        ["N0", "N1", "N2"],
        [f"N{i}" for i in range(5)],
        ['N"0', "N\\1", "N\u00e9"],
    ]
    cases = []
    for index, ids in enumerate(id_lists):
        candidates = [{"id": item} for item in ids]
        cases.append({"name": f"grammar[{index}]", "ids": ids,
                      "expected": ref._grammar(candidates)})
    return cases


# ----------------------------------------------------------------- prepare

def prepare_records() -> list[tuple[str, dict[str, Any], bool]]:
    return [
        ("receipt_us", make_record(src=RECEIPT_SRC), False),
        ("invoice_eu", make_record(src=EU_SRC), False),
        ("accounting", make_record(src=ACCOUNTING_SRC), False),
        ("bounded_spec", make_record({"minimum": 0, "maximum": 100}, src=RECEIPT_SRC), False),
        ("decimal_spec", make_record({"decimals": 2}, src="Fee 0.125 and 0.005\n"), False),
        ("integer_spec", make_record({"integer": True}, src="Fee 12.00 and 5.00\n"), False),
        ("enum_spec", make_record({"enum": [5, 10, 32.5]}, src=RECEIPT_SRC), False),
        ("ambiguous_source", make_record(src="Invoice 1.000 total\n"), False),
        ("unicode_source", make_record(src="\u0661\u0662\u0663,\u0665\u0660 und \u20ac5,00\n"), False),
        ("long_instructions", make_record(
            {"instructions": "Sum of the line amounts, including the totals of every "
                             "section listed above."}, src=RECEIPT_SRC), False),
        ("media_record", make_record(src=RECEIPT_SRC, images=["x"]), False),
        ("has_media_flag", make_record(src=RECEIPT_SRC), True),
        ("source_only_spec", make_record({"source_only": True}, src=RECEIPT_SRC), False),
        ("no_sum_instruction", make_record({"instructions": "Total of amounts."},
                                           src=RECEIPT_SRC), False),
        ("no_numbers", make_record(src="hello world\n"), False),
        ("too_many_candidates", make_record(
            src="\n".join(f"{i}.50" for i in range(600))), False),
        ("empty_input", make_record(src=""), False),
        ("field_name_total", make_record(src=RECEIPT_SRC, name="total"), False),
    ]


def prepare_cases(ref: Any) -> list[dict[str, Any]]:
    cases = []
    for name, record, has_media in prepare_records():
        field = "total" if record.get("fields", {}).get("total") else "amount"
        cases.append({
            "name": name,
            "record": record,
            "has_media": has_media,
            "field": field,
            "expected": ref.prepare_task(record, field, has_media=has_media),
        })
    return cases


# ---------------------------------------------------------------- validate

BAD_JSON_STRINGS = [
    "not json",
    "",
    "   ",
    "[1, 2",
    "[1,]",
    '{"a": 1} extra',
    "[1, 2] [3]",
    '"abc',
    "[1 2]",
    '{"a" 1}',
    '{"a":}',
    '{"a": 1,}',
    "[1e]",
    "[.5]",
    "[+1]",
    "[--1]",
    "[tru]",
    "[1.5.2]",
    "[0123]",
    '["\\q"]',
    '["\\uZZZZ"]',
    '["\\u12"]',
    '["\\"]',
    '["\x00"]',
    '["a\tb"]',
    "NaN",
    "[NaN]",
    "Infinity",
    "[-Infinity]",
]

PARSE_SOUP = ['"N0"', '"N1"', ",", "[", "]", "null", "1", "12.5", "true", "false",
              "{", "}", '"x"', '"N99"', " ", ":", '"a"', "NaN"]


def validate_cases(ref: Any) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    base = ref.prepare_task(make_record(src=RECEIPT_SRC), "amount")
    assert base is not None
    base2 = ref.prepare_task(make_record(src="Balance (1,234.56) due\nCredit 500.00\n"),
                             "amount")
    assert base2 is not None
    ambiguous_src = "Invoice 1.000 total\n"
    ambiguous_task = ref.prepare_task(make_record(src=ambiguous_src), "amount")
    assert ambiguous_task is not None

    def add(name: str, task: dict[str, Any] | None, raw: str, *,
            complete: bool = True) -> None:
        assert task is not None
        cases.append({
            "name": name,
            "task": task,
            "raw": raw,
            "complete": complete,
            "expected": ref.validate_result(task, raw, complete=complete),
        })

    def add_bounded(name: str, spec_over: dict[str, Any], raw: str = '["N0"]',
                    src: str = RECEIPT_SRC) -> None:
        task = ref.prepare_task(make_record(spec_over, src=src), "amount")
        add(name, task, raw)

    # valid paths
    add("valid_first", base, '["N0"]')
    add("valid_both", base, '["N0","N1"]')
    add("valid_second", base, '["N1"]')
    add("valid_spaced", base, '["N0", "N1"]')
    add("valid_null", base, "null")
    add("valid_null_spaced", base, " null ")
    add("valid_accounting_negative", base2, '["N0"]')
    add("valid_accounting_both", base2, '["N0","N1"]')
    add("ambiguous_prepare_ok", ambiguous_task, "null")
    # operand protocol
    add("empty_list", base, "[]")
    add("over_max", base, '["N0","N1","N2"]')
    add("not_string_int", base, "[1]")
    add("not_string_bool", base, "[true]")
    add("not_string_null", base, "[null]")
    add("not_string_object", base, "[{}]")
    add("not_string_list", base, "[[]]")
    add("reused", base, '["N0","N0"]')
    add("unknown_id", base, '["N99"]')
    add("unknown_id_prefix", base, '["N01"]')
    add("order_changed", base, '["N1","N0"]')
    add("ambiguous_operand", ambiguous_task, '["N0"]')
    # tampered tasks
    tampered = copy.deepcopy(base)
    tampered["input_text"] += " x"
    add("source_changed", tampered, '["N0"]')
    tampered = copy.deepcopy(base)
    tampered["source_sha256"] = "0" * 64
    add("source_sha_tampered", tampered, '["N0"]')
    tampered = copy.deepcopy(base)
    tampered["field_spec"]["instructions"] = "changed"
    add("field_spec_changed", tampered, '["N0"]')
    tampered = copy.deepcopy(base)
    tampered["candidates"][0]["decimal"] = "9.99"
    add("candidate_decimal_tampered", tampered, '["N0"]')
    tampered = copy.deepcopy(base)
    tampered["candidates"][0]["context"] = "elsewhere"
    add("candidate_context_tampered", tampered, '["N0"]')
    tampered = copy.deepcopy(base)
    tampered["candidates"].pop()
    add("candidate_dropped", tampered, '["N0"]')
    tampered = copy.deepcopy(base)
    tampered["max_operands"] = 1
    add("max_operands_tampered", tampered, '["N0","N1"]')
    # jsonschema bound/enum errors
    add_bounded("maximum_violated", {"maximum": 10})
    add_bounded("maximum_ok", {"maximum": 40})
    add_bounded("minimum_violated", {"minimum": 100})
    add_bounded("minimum_ok", {"minimum": 10})
    add_bounded("exclusive_maximum_equal", {"exclusiveMaximum": 17}, raw='["N0","N1"]',
                src="Fee 12.00 and 5.00\n")
    add_bounded("exclusive_minimum_equal", {"exclusiveMinimum": 17}, raw='["N0","N1"]',
                src="Fee 12.00 and 5.00\n")
    add_bounded("enum_violated", {"enum": [5, 10]})
    add_bounded("enum_ok", {"enum": [12.5, 5]})
    add_bounded("null_with_enum", {"enum": [5, 10]}, "null")
    add_bounded("null_not_nullable", {"nullable": False}, "null")
    add_bounded("null_nullable_ok", {"nullable": True}, "null")
    # incomplete generation
    add("incomplete", base, '["N0"]', complete=False)
    add("incomplete_null", base, "null", complete=False)
    # json parse failures (CPython JSONDecodeError message strings)
    for index, bad in enumerate(BAD_JSON_STRINGS):
        add(f"parse_fail[{index}]", base, bad)
    # non-list valid json
    add("object_not_list", base, '{"a": 1}')
    add("string_not_list", base, '"N0"')
    add("int_not_list", base, "5")
    add("bool_not_list", base, "true")
    # decimal sum-chain edges
    add("zero_sum", ref.prepare_task(
        make_record(src="Fee 0.00 and -0.00\n"), "amount"), '["N0","N1"]')
    add("zero_sum_single", ref.prepare_task(
        make_record(src="Fee -0.00\n"), "amount"), '["N0"]')
    add("negative_total", ref.prepare_task(
        make_record(src="Refund -12.00 and -5.50\n"), "amount"), '["N0","N1"]')
    add("float_total", ref.prepare_task(
        make_record({"decimals": 2}, src="Fee $0.12 and $0.01\n"), "amount"), '["N0"]')
    add("integer_total", ref.prepare_task(
        make_record({"integer": True}, src="Fee 12.00 and 5.00\n"), "amount"), '["N0","N1"]')
    add("huge_total", ref.prepare_task(
        make_record(src="Fee 12345678901234567890 and 1\n"), "amount"), '["N0"]')
    add("tiny_total", ref.prepare_task(
        make_record(src="Fee 0.0000001 and 0.0000002\n"), "amount"), '["N0","N1"]')
    return cases


def fuzz_cases(ref: Any, rng: random.Random) -> dict[str, list[dict[str, Any]]]:
    # fuzz_sources: fragment soup through _source_candidates
    fragments = ["12", "3.5", "0", "99.99", ",", ".", " ", "\n", "$", "\u20ac", "USD",
                 "EUR", "(", ")", "-", "+", "\u2212", "x", "a", "1 234", "1234567890",
                 "0.0001", "\u00a0", "\u202f", "\u0661", ":", "\t", "e", "5"]
    fuzz_sources = []
    for index in range(60):
        parts = rng.randint(1, 10)
        src = "".join(rng.choice(fragments) for _ in range(parts))
        fuzz_sources.append({"name": f"fuzz_sources[{index}]", "input": src,
                             "expected": ref._source_candidates(src)})

    # fuzz_prepare: random records through prepare_task
    spec_pool: list[dict[str, Any]] = [
        {},
        {"minimum": 0},
        {"maximum": 100},
        {"minimum": -10, "maximum": 10},
        {"enum": [5, 10]},
        {"decimals": 2},
        {"integer": True},
        {"nullable": False},
        {"source_only": True},
        {"knowledge": True},
        {"instructions": "Total of amounts."},
        {"instructions": "sum of"},
        {"type": "text"},
    ]
    src_pool = [src for (_name, src) in CANDIDATE_SOURCES if src]
    words = ["Sum", "of", "the", "amounts", "total", "do", "not", "no", "never", "if",
             "unless", "only", "copy", "verbatim", "printed", "x"]
    fuzz_prepare = []
    for index in range(40):
        spec_over = dict(rng.choice(spec_pool))
        if rng.random() < 0.3:
            spec_over["instructions"] = " ".join(rng.choice(words) for _ in range(rng.randint(1, 6)))
        record = make_record(spec_over or None, src=rng.choice(src_pool))
        if rng.random() < 0.2:
            record["images"] = ["x"]
        if rng.random() < 0.2:
            record["_source_row_gates"] = ["amount"]
        has_media = rng.random() < 0.15
        fuzz_prepare.append({
            "name": f"fuzz_prepare[{index}]",
            "record": record,
            "has_media": has_media,
            "field": "amount",
            "expected": ref.prepare_task(record, "amount", has_media=has_media),
        })

    # fuzz_json: random raw json through validate_result on a fixed task
    task = ref.prepare_task(make_record(src=RECEIPT_SRC), "amount")
    assert task is not None
    fuzz_json = []
    for index in range(50):
        if rng.random() < 0.5:
            raw = "".join(rng.choice(PARSE_SOUP) for _ in range(rng.randint(1, 8)))
        else:
            raw = '["N0","N1"]'
            cut = rng.randint(0, len(raw))
            raw = raw[:cut] + rng.choice(PARSE_SOUP) * rng.randint(0, 2) + raw[cut:]
        complete = rng.random() >= 0.1
        fuzz_json.append({
            "name": f"fuzz_json[{index}]",
            "task": task,
            "raw": raw,
            "complete": complete,
            "expected": ref.validate_result(task, raw, complete=complete),
        })

    # fuzz_instructions: word soup through eligible
    instr_words = ["Sum", "sum", "of", "the", "amounts", "total", "do", "not", "no",
                   "never", "if", "unless", "only", "copy", "copies", "copied",
                   "verbatim", "printed", "literal", "quoted", "label", "named",
                   "called", "avoid", "without", "don't", "x", "", " ", "\n"]
    fuzz_instructions = []
    for index in range(40):
        soup = " ".join(rng.choice(instr_words) for _ in range(rng.randint(1, 8)))
        record = make_record({"instructions": soup}, src=RECEIPT_SRC)
        fuzz_instructions.append({
            "name": f"fuzz_instructions[{index}]",
            "record": record,
            "has_media": False,
            "expected": ref.eligible(record, "amount"),
        })

    return {
        "fuzz_sources": fuzz_sources,
        "fuzz_prepare": fuzz_prepare,
        "fuzz_json": fuzz_json,
        "fuzz_instructions": fuzz_instructions,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ref", type=Path, default=Path("/tmp/clairic-ref/clairic_runtime"),
                        help="clairic_runtime package directory (the reference tree)")
    parser.add_argument("--out", type=Path, default=HERE / "source-sums.json")
    args = parser.parse_args()

    ref_dir = args.ref
    ref = load_ref(ref_dir)
    rng = random.Random(FUZZ_SEED)

    sections: dict[str, Any] = {
        "eligible": eligible_cases(ref),
        "candidates": candidate_cases(ref),
        "grammar": grammar_cases(ref),
        "prepare": prepare_cases(ref),
        "validate": validate_cases(ref),
    }
    sections.update(fuzz_cases(ref, rng))

    goldens = {
        "meta": {
            "module": "source_sums",
            "reference": str(ref_dir / "source_sums.py"),
            "reference_sha256": sha256_file(ref_dir / "source_sums.py"),
            "helpers": {
                name: {"path": str(ref_dir / name), "sha256": sha256_file(ref_dir / name)}
                for name in ["ar.py", "grounding.py", "model.py"]
            },
            "constants": {
                "INSTRUCTION": ref.INSTRUCTION,
                "MAX_SOURCE_CANDIDATES": ref.MAX_SOURCE_CANDIDATES,
                "MAX_OPERANDS": ref.MAX_OPERANDS,
            },
            "fuzz_seed": FUZZ_SEED,
            "python": platform.python_version(),
            "generated": date.today().isoformat(),
            "generator": "tests/heuristics/gen_source_sums.py",
            "consumer": "tests/test-source-sums.cpp",
        },
        "sections": sections,
    }

    args.out.write_text(json.dumps(goldens, indent=1, ensure_ascii=False) + "\n")
    counts = {name: len(cases) for name, cases in sections.items()}
    print(f"wrote {args.out}: {counts}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
