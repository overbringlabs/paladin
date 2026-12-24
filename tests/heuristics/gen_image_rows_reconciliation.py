#!/usr/bin/env python3
"""D7 ph2 S11f Cluster B segment-4 reconciliation goldens for the paladin
image_rows full-entry surface port.

The reference module (clairic_runtime/image_rows.py - the entry points
prepare, instruction, shared_description_instruction, output_limit and
assemble; image_rows.py:11-46, 73-165, 257-323) is the golden oracle. It
is imported as the real package (clairic_runtime.image_rows); outputs are
recorded into tests/goldens/image-rows-reconciliation.json.
tests/test-image-rows-reconciliation.cpp replays the same battery in C++
against tools/server/server-image-rows.{h,cpp} (the d20135d6d0 surface).

The selection battery (tests/test-image-rows-selection.cpp +
tests/heuristics/image-rows-selection.json) covers _words/_assignment/
_select and stays byte-identical - this battery adds no duplication; it
reconciles the entry surface only.

Regenerate after any reference change (the reference tree is ephemeral; the
golden file is the committed artifact and records its provenance in meta):

    python3 tests/heuristics/gen_image_rows_reconciliation.py \
        --ref /path/to/clairic_runtime \
        [--out tests/goldens/image-rows-reconciliation.json]

Battery composition:
  - prepare: the has_media gate, every spec-gate miss (type/items/items.type/
    query_fields/source_fields/instructions), the _ROW_REQUEST regex matrix
    (positive phrasings, case folding, word-boundary and gap-constraint
    negatives, newline spans, unicode prefixes), the mutation shape
    (nullable/_image_row_inventory, query_fields -> image_row_fields,
    per-child proposal flags + the 1-based "Item {i} of {name}" instructions
    incl. duplicate children and pre-existing keys), share_description,
    multi-field records, and the pinned crash domains (missing _meta/fields,
    missing child field, non-str instructions at the gate);
  - instruction: the inventory branch (compact inventory_schema dump + the
    {"label": LABEL} default-separators dump), the proposal branch (stub
    schema dump + spec["properties"] dump), the shared-description
    delegation, the plain-spec None, and the KeyError/TypeError domains;
  - shared_description_instruction: the resolving case (ordinal prefix,
    scope tail, rstripped ordinal, unicode parent), every gate miss
    (proposal flag, parent/index matrix incl. the bool exclusion and
    non-int indexes, description type/instructions, ordinal mismatch),
    and the AttributeError domains;
  - output_limit: inventory vs row budget, the min() both-sides matrix
    incl. negative results and boundaries, truthy non-bool inventory flag,
    and the missing-name KeyError;
  - assemble: the clean answer, int-vs-float log_probability promotion,
    the isfinite gate, the inventory-lp membership gate, operand-preserving
    complete/valid leaks (int 0, None), row-level complete/valid/value
    gates (incl. the passthrough text_keys-empty branch and the
    row["value"] KeyError), conflicts (failure_reason + None rows +
    complete impact), the labels[:maximum] slice (incl. negative and zero
    maximum), empty/falsy inventory value, annotation skips, multi-field
    answers, exp(0) on positive probability, and the pinned crash domains;
  - fuzz_output_limit: seeded differential fuzz.

The schema callable threaded into instruction()/shared_description_
instruction() is a deterministic stub on both sides:
    {"stub_schema": True, "spec_keys": sorted(spec.keys())}
Every case spec key is ASCII - the compact dumps must stay byte-identical
between json.dumps(separators=(",", ":")) and the nlohmann dump().

Domain limits (module header + meta record them; out-of-domain input is not
recorded): non-object specs/annotations/chain intermediates where the port
skips instead of raising (the contract layer owns typing upstream),
non-array query_fields/queries, non-str children, non-str labels, and
non-int max_items/log_probability (the reference raises; no crash
equivalence recorded - server-image-rows.h).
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
GOLDENS = HERE.parent / "goldens"
FUZZ_SEED = 20261216

# Reference exception name -> the port's crash-equivalent token. The port's
# contract (server-image-rows.h): missing keys -> common_json_error (the
# battery token "KeyError"); the reference's TypeError/AttributeError crash
# boundaries -> std::logic_error ("logic_error"). Unmapped exception names
# surface as battery failures (divergence catcher).
PORT_ERROR_MAP = {"TypeError": "logic_error", "AttributeError": "logic_error"}

ROW_REQUEST = "List one object per row of the table."


# ---------------------------------------------------------------- reference load

def load_ref(ref_dir: Path):
    """Import the real clairic_runtime package: image_rows uses relative
    imports (`from . import MAX_OUTPUT_TOKENS`, `from .schema import
    MAX_LIST_ITEMS`) and the package __init__ is light constants only."""
    sys.path.insert(0, str(ref_dir.parent))
    import clairic_runtime.image_rows as image_rows  # noqa: PLC0415
    return image_rows


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def copy(value: Any) -> Any:
    return json.loads(json.dumps(value))


def stub_schema(spec: dict) -> dict:
    """The deterministic schema callable - mirrored byte-for-byte by the
    battery's C++ stub. ASCII keys only (see the module docstring)."""
    return {"stub_schema": True, "spec_keys": sorted(spec.keys())}


def error_case(err: Exception) -> dict:
    name = type(err).__name__
    return {"expected_error": name,
            "expected_error_port": PORT_ERROR_MAP.get(name, name)}


def without(spec: dict, key: str) -> dict:
    out = copy(spec)
    out.pop(key, None)
    return out


# ---------------------------------------------------------------- builders

def base_row_spec(**extra: Any) -> dict:
    spec = {
        "type": "list",
        "items": {"type": "object",
                  "properties": {"label": {"type": "text"},
                                 "amount": {"type": "text"}}},
        "instructions": ROW_REQUEST,
    }
    spec.update(extra)
    return spec


def base_child_spec(**extra: Any) -> dict:
    spec = {
        "type": "object",
        "properties": {"label": {"type": "text"},
                       "amount": {"type": "text"}},
        "instructions": "Keep it short.",
    }
    spec.update(extra)
    return spec


def prep_record(invoices: dict | None = None, line_item: dict | None = None,
                annotations: dict | None = None, with_meta: bool = True,
                with_fields: bool = True, extra_field: dict | None = None,
                extra_annotation: dict | None = None) -> dict:
    record: dict[str, Any] = {}
    if with_meta:
        fields = {"invoices": annotations if annotations is not None
                  else {"query_fields": ["line_item"]}}
        if extra_annotation is not None:
            fields["extra_row"] = extra_annotation
        record["_meta"] = {"extraction_contract": {"fields": fields}}
    if with_fields:
        fields_out = {
            "invoices": invoices if invoices is not None else base_row_spec(),
            "line_item": line_item if line_item is not None else base_child_spec(),
        }
        if extra_field is not None:
            fields_out["extra_row"] = extra_field
        record["fields"] = fields_out
    return record


def instr_record(spec: dict, annotation: dict | None = None,
                 with_meta: bool = True, name: str = "invoices") -> dict:
    record: dict[str, Any] = {}
    if with_meta:
        record["_meta"] = {"extraction_contract": {"fields": {
            name: annotation if annotation is not None else {}}}}
    record["fields"] = {name: spec}
    return record


def shared_base_spec(**extra: Any) -> dict:
    spec = {
        "type": "object",
        "instructions": ("Item 2 of Invoice in the supplied document. "
                         "Extract label and amount."),
        "properties": {
            "description": {"type": "text", "instructions": "Describe the row."},
            "label": {"type": "text"},
        },
        "_image_row_proposal": True,
    }
    spec.update(extra)
    return spec


def shared_record(spec: dict | None = None, annotation: dict | None = None,
                  with_meta: bool = True, name: str = "invoices") -> dict:
    record: dict[str, Any] = {}
    if with_meta:
        record["_meta"] = {"extraction_contract": {"fields": {
            name: annotation if annotation is not None
            else {"parent": "Invoice", "index": 2}}}}
    record["fields"] = {name: spec if spec is not None else shared_base_spec()}
    return record


def asm_spec(max_items: int | None = None,
             prop_types: tuple[str, str] = ("text", "text")) -> dict:
    spec = {"type": "object",
            "items": {"type": "object",
                      "properties": {"label": {"type": prop_types[0]},
                                     "amount": {"type": prop_types[1]}}}}
    if max_items is not None:
        spec["max_items"] = max_items
    return spec


def asm_inventory(value: Any = None, **extra: Any) -> dict:
    inv = {"valid": True, "complete": True,
           "value": value if value is not None else [{"label": "ALPHA"}],
           "p_null": 0.25, "log_probability": -1}
    inv.update(extra)
    return inv


def asm_child(**extra: Any) -> dict:
    child = {"valid": True, "complete": True,
             "value": {"label": "ALPHA", "amount": "5.00"},
             "confidence": 0.9, "log_probability": -2}
    child.update(extra)
    return child


def asm_record(annotation: dict | None = None, spec: dict | None = None,
               name: str = "invoices", child: str = "line_item",
               extra_spec: dict | None = None) -> dict:
    return {
        "_meta": {"extraction_contract": {"fields": {
            name: annotation if annotation is not None
            else {"image_row_fields": [child]}}}},
        "fields": {name: spec if spec is not None else asm_spec(),
                   **({"extra_row": extra_spec} if extra_spec else {})},
    }


def asm_predictions(inventory: dict, child: dict | None = None,
                    child_name: str = "line_item") -> dict:
    return {"invoices": inventory,
            child_name: child if child is not None else asm_child()}


# ---------------------------------------------------------------- recorders

def rec_prepare(ref, case: dict) -> dict:
    out = dict(case)
    try:
        out["expected"] = ref.prepare(
            copy(case["record"]), has_media=case["has_media"],
            share_description=case["share_description"])
    except Exception as err:  # the pinned crash domains
        out.update(error_case(err))
    return out


def rec_instruction(ref, case: dict) -> dict:
    out = dict(case)
    try:
        out["expected"] = ref.instruction(copy(case["record"]), case["field"],
                                          stub_schema)
    except Exception as err:
        out.update(error_case(err))
    return out


def rec_shared(ref, case: dict) -> dict:
    out = dict(case)
    try:
        out["expected"] = ref.shared_description_instruction(
            copy(case["record"]), case["field"], stub_schema)
    except Exception as err:
        out.update(error_case(err))
    return out


def rec_output_limit(ref, case: dict) -> dict:
    out = dict(case)
    try:
        out["expected"] = ref.output_limit(copy(case["record"]), case["field"],
                                           case["length"], case["max_input"])
    except Exception as err:
        out.update(error_case(err))
    return out


def rec_assemble(ref, case: dict) -> dict:
    out = dict(case)
    try:
        out["expected"] = ref.assemble(copy(case["record"]),
                                       copy(case["predictions"]))
    except Exception as err:
        out.update(error_case(err))
    return out


# ---------------------------------------------------------------- sections

def section_prepare(ref) -> list[dict]:
    out: list[dict] = []

    def add(name: str, record: dict, has_media: bool = True,
            share: bool = False) -> None:
        out.append({"name": name, "record": record, "has_media": has_media,
                    "share_description": share})

    add("passthrough", prep_record(), has_media=False)
    add("basic", prep_record())
    add("share_description", prep_record(), share=True)
    add("dup_children", prep_record(
        annotations={"query_fields": ["line_item", "line_item"]}))
    add("multi_field", prep_record(
        annotations={"query_fields": ["line_item"]},
        extra_field=base_row_spec(instructions="a record for each row"),
        extra_annotation={"query_fields": ["line_item"]}))
    add("spec_nullable_preexisting",
        prep_record(invoices=base_row_spec(nullable=False)))
    add("child_unicode_instructions", prep_record(
        line_item=base_child_spec(instructions="Conserver le montant.")))
    # gate misses (each leaves the record unchanged)
    add("gate_type_text", prep_record(invoices=base_row_spec(type="text")))
    add("gate_items_nonobject", prep_record(invoices=base_row_spec(items="x")))
    add("gate_items_type_array",
        prep_record(invoices=base_row_spec(items={"type": "array"})))
    add("gate_items_type_missing", prep_record(invoices=base_row_spec(items={})))
    add("gate_query_missing", prep_record(annotations={}))
    add("gate_query_empty",
        prep_record(annotations={"query_fields": []}))
    add("gate_source_fields", prep_record(annotations={
        "query_fields": ["line_item"], "source_fields": ["other"]}))
    add("gate_instructions_missing", prep_record(
        invoices=without(base_row_spec(), "instructions")))
    add("gate_instructions_nomatch", prep_record(
        invoices=base_row_spec(instructions="Extract the labels")))
    # the _ROW_REQUEST regex matrix (11-14): positives mutate, negatives
    # skip - the golden pins which is which
    regex_matrix = [
        ("one_object_per_row", "one object per row"),
        ("uppercase_for_each", "ONE OBJECT FOR EACH ROW"),
        ("entry_for_each", "one entry for each row of the document"),
        ("record_per_row", "a record per row: label, amount"),
        ("newline_after_object", "one object\nper row"),
        ("newline_before_row", "one object per\nrow"),
        ("first_sentence", "one object per row. Extract labels."),
        ("except_clause", "one object per row, except tax rows"),
        ("unicode_prefix", "Résumé: one object per row"),
        ("plural_rows", "one object per rows"),
        ("arrow", "one object per arrow"),
        ("brow", "one object per brow"),
        ("for_each_row_first", "for each row one object"),
        ("no_row_word", "one object per line"),
        ("two_objects", "two objects per row"),
        ("row_only", "extract the row labels"),
    ]
    for name, instructions in regex_matrix:
        add(f"regex_{name}", prep_record(
            invoices=base_row_spec(instructions=instructions)))
    # pinned crash domains
    add("gate_instructions_nonstr",
        prep_record(invoices=base_row_spec(instructions=42)))
    add("missing_child_field", prep_record(
        annotations={"query_fields": ["ghost"]}))
    add("missing_meta", prep_record(with_meta=False))
    add("missing_fields", prep_record(with_fields=False))
    return [rec_prepare(ref, case) for case in out]


def section_instruction(ref) -> list[dict]:
    out: list[dict] = []

    def add(name: str, record: dict, field: str = "invoices") -> None:
        out.append({"name": name, "record": record, "field": field})

    inventory_spec = base_row_spec()
    inventory_spec["_image_row_inventory"] = True
    inventory_spec["nullable"] = True
    add("inventory", instr_record(inventory_spec))
    add("inventory_no_instructions",
        instr_record(without(inventory_spec, "instructions")))
    add("inventory_max_items_5",
        instr_record({**copy(inventory_spec), "max_items": 5}))
    proposal_spec = {
        "type": "object",
        "properties": {"label": {"type": "text"},
                       "description": {"type": "text"}},
        "instructions": "Extract label and description.",
        "_image_row_proposal": True,
    }
    add("proposal_row", instr_record(proposal_spec))
    add("proposal_share_no_annotation",
        instr_record({**copy(proposal_spec),
                      "_share_image_row_description": True}))
    add("proposal_share_flag_falsy",
        instr_record({**copy(proposal_spec),
                      "_share_image_row_description": False}))
    add("plain_none", instr_record({"type": "object"}))
    add("proposal_missing_properties",
        instr_record({"_image_row_proposal": True,
                      "_share_image_row_description": True,
                      "instructions": "x."}))
    add("name_missing", instr_record(proposal_spec), field="ghost")
    add("instructions_nonstr",
        instr_record({**copy(proposal_spec), "instructions": 42}))
    add("properties_nonascii",
        instr_record({**copy(proposal_spec),
                      "properties": {"libellé": {
                          "type": "text", "instructions": "Motif — exacte."}}}))
    add("properties_nested",
        instr_record({**copy(proposal_spec),
                      "properties": {
                          "n": {"type": "number", "default": 42},
                          "flag": {"type": "text", "optional": True},
                          "nil": None,
                          "list": [1, "two", False],
                          "nest": {"a": 1}}}))
    # the shared delegation through instruction()
    add("shared_resolves_via_instruction",
        instr_record(shared_base_spec(),
                     annotation={"parent": "Invoice", "index": 2}))
    return [rec_instruction(ref, case) for case in out]


def section_shared(ref) -> list[dict]:
    out: list[dict] = []

    def add(name: str, record: dict, field: str = "invoices") -> None:
        out.append({"name": name, "record": record, "field": field})

    add("resolves", shared_record())
    add("scope_tail_only", shared_record(shared_base_spec(
        instructions=("Item 2 of Invoice in the supplied document. "
                      "Only tax rows."))))
    add("unicode_parent", shared_record(
        shared_base_spec(instructions=(
            "Item 1 of Facture Émise in the supplied document. "
            "Only tax rows.")),
        annotation={"parent": "Facture Émise", "index": 1}))
    add("not_proposal", shared_record(
        without(shared_base_spec(), "_image_row_proposal")))
    add("proposal_falsy", shared_record(
        shared_base_spec(_image_row_proposal=False)))
    add("parent_empty", shared_record(
        annotation={"parent": "", "index": 2}))
    add("parent_nonstr", shared_record(
        annotation={"parent": 5, "index": 2}))
    add("parent_missing", shared_record(
        annotation={"index": 2}))
    add("index_zero", shared_record(
        annotation={"parent": "Invoice", "index": 0}))
    add("index_bool", shared_record(
        annotation={"parent": "Invoice", "index": True}))
    add("index_float", shared_record(
        annotation={"parent": "Invoice", "index": 1.5}))
    add("index_missing", shared_record(
        annotation={"parent": "Invoice"}))
    add("index_negative", shared_record(
        annotation={"parent": "Invoice", "index": -1}))
    add("index_mismatch", shared_record(
        annotation={"parent": "Invoice", "index": 3}))
    add("ordinal_nomatch", shared_record(shared_base_spec(
        instructions="Extract label and amount.")))
    add("instructions_missing",
        shared_record(without(shared_base_spec(), "instructions")))
    add("instructions_nonstr",
        shared_record(shared_base_spec(instructions=42)))
    add("properties_missing",
        shared_record(without(shared_base_spec(), "properties")))
    add("properties_nonobject",
        shared_record(shared_base_spec(properties="x")))
    add("description_nonobject",
        shared_record(shared_base_spec(properties={"description": 5})))
    add("description_type_nonstr",
        shared_record(shared_base_spec(
            properties={"description": {"type": 5,
                                        "instructions": "x"}})))
    add("description_type_number",
        shared_record(shared_base_spec(
            properties={"description": {"type": "number",
                                        "instructions": "x"}})))
    add("description_instructions_missing",
        shared_record(shared_base_spec(
            properties={"description": {"type": "text"}})))
    add("description_instructions_empty",
        shared_record(shared_base_spec(
            properties={"description": {"type": "text",
                                        "instructions": ""}})))
    add("description_instructions_false",
        shared_record(shared_base_spec(
            properties={"description": {"type": "text",
                                        "instructions": False}})))
    add("annotation_missing", shared_record(with_meta=False))
    add("name_missing_fields", shared_record(name="ghost"), field="ghost")
    return [rec_shared(ref, case) for case in out]


def section_output_limit(ref) -> list[dict]:
    out: list[dict] = []

    def add(name: str, spec: dict, length: int, max_input: int,
            field: str = "invoices") -> None:
        out.append({"name": name, "record": {"fields": {field: spec}},
                    "field": field, "length": length,
                    "max_input": max_input})

    inv = base_row_spec()
    inv["_image_row_inventory"] = True
    row = base_row_spec()
    add("inventory_basic", inv, 0, 0)             # min(2048, 256) = 256
    add("inventory_large", inv, 0, 5000)          # min(2048, 5256) = 2048
    add("inventory_negative", inv, 1900, 100)     # min(2048, -1544)
    add("row_basic", row, 0, 1000)                # min(256, 1256) = 256
    add("row_capped", row, 1100, 1000)            # 156
    add("row_negative", row, 1356, 1000)          # -100
    add("row_boundary", row, 1000, 1000)          # min(256, 256) = 256
    add("row_boundary_minus_1", row, 1001, 1000)  # 255
    add("inventory_flag_falsy",
        {**inv, "_image_row_inventory": False}, 0, 1000)   # row budget
    add("inventory_flag_truthy_nonbool",
        {**inv, "_image_row_inventory": "yes"}, 0, 1000)   # inventory budget
    add("name_missing", row, 0, 1000, field="ghost")
    add("large_max_input", row, 0, 10 ** 9)
    return [rec_output_limit(ref, case) for case in out]


def section_assemble(ref) -> list[dict]:
    out: list[dict] = []

    def add(name: str, record: dict, predictions: dict) -> None:
        out.append({"name": name, "record": record, "predictions": predictions})

    passthrough_spec = asm_spec(prop_types=("number", "number"))
    two_labels = [{"label": "ALPHA"}, {"label": "BETA"}]

    # ---- the clean answer + probability promotion
    add("clean", asm_record(), asm_predictions(asm_inventory()))
    add("int_vs_float_lp", asm_record(),
        asm_predictions(asm_inventory(log_probability=-1),
                        asm_child(log_probability=-2.5)))
    add("float_only_lp", asm_record(),
        asm_predictions(asm_inventory(log_probability=-0.5),
                        asm_child(log_probability=-1.5)))
    add("positive_lp", asm_record(),
        asm_predictions(asm_inventory(log_probability=2),
                        asm_child(log_probability=3)))
    add("inf_both_sides", asm_record(),
        asm_predictions(asm_inventory(log_probability=1e308),
                        asm_child(log_probability=1e308)))
    add("inf_cancel", asm_record(),
        asm_predictions(asm_inventory(log_probability=-1e308),
                        asm_child(log_probability=1e308)))
    # the reference's all() subjects EVERY scores element - inventory
    # included - to `row and "log_probability" in row`
    add("inventory_lp_missing", asm_record(),
        asm_predictions(without(asm_inventory(), "log_probability")))
    add("row_lp_missing", asm_record(),
        asm_predictions(asm_inventory(),
                        without(asm_child(), "log_probability")))
    # ---- operand-preserving complete/valid leaks
    add("valid_false_inventory",
        asm_record(), asm_predictions(asm_inventory(valid=False)))
    add("valid_none_leak",
        asm_record(), asm_predictions(asm_inventory(valid=None, complete=None)))
    add("valid_zero_leak",
        asm_record(), asm_predictions(asm_inventory(valid=0)))
    add("valid_missing",
        asm_record(), asm_predictions(without(asm_inventory(), "valid")))
    add("complete_false_inventory",
        asm_record(), asm_predictions(asm_inventory(complete=False)))
    # ---- row-level gates
    add("row_complete_false", asm_record(),
        asm_predictions(asm_inventory(), asm_child(complete=False)))
    add("row_complete_missing", asm_record(),
        asm_predictions(asm_inventory(), without(asm_child(), "complete")))
    add("row_valid_missing", asm_record(),
        asm_predictions(asm_inventory(), without(asm_child(), "valid")))
    add("row_value_all_null", asm_record(spec=passthrough_spec),
        asm_predictions(asm_inventory(),
                        asm_child(value={"amount": None, "note": None})))
    add("row_value_missing_keyerror", asm_record(spec=passthrough_spec),
        asm_predictions(asm_inventory(),
                        {"valid": True, "complete": True}))
    add("row_confidence_missing", asm_record(),
        asm_predictions(asm_inventory(), without(asm_child(), "confidence")))
    add("row_confidence_bool", asm_record(),
        asm_predictions(asm_inventory(), asm_child(confidence=True)))
    # ---- conflicts
    add("conflict_two_labels", asm_record(),
        asm_predictions(asm_inventory(value=two_labels)))
    add("conflict_lp_skipped", asm_record(),
        asm_predictions(asm_inventory(value=two_labels),
                        asm_child(log_probability=-2)))
    # ---- the labels[:maximum] slice
    add("maximum_slice", asm_record(spec=asm_spec(max_items=1)),
        asm_predictions(asm_inventory(value=two_labels)))
    add("maximum_negative", asm_record(spec=asm_spec(max_items=-1)),
        asm_predictions(asm_inventory(value=two_labels)))
    add("maximum_zero_empty", asm_record(spec=asm_spec(max_items=0)),
        asm_predictions(asm_inventory(value=[])))
    add("inventory_value_zero", asm_record(),
        asm_predictions(asm_inventory(value=0)))
    # ---- annotation skips + multi-field
    add("annotation_skip",
        asm_record(annotation={"query_fields": ["line_item"]}),
        asm_predictions(asm_inventory()))
    add("annotation_falsy",
        asm_record(annotation={"image_row_fields": []}),
        asm_predictions(asm_inventory()))
    add("multi_field_answers",
        {"_meta": {"extraction_contract": {"fields": {
            "invoices": {"image_row_fields": ["line_item"]},
            "extra_row": {"image_row_fields": ["line_item"]}}}},
         "fields": {"invoices": asm_spec(), "extra_row": asm_spec()}},
        {"invoices": asm_inventory(), "extra_row": asm_inventory(),
         "line_item": asm_child()})
    # ---- pinned crash domains
    add("prediction_missing", asm_record(), {"line_item": asm_child()})
    add("child_prediction_missing",
        asm_record(annotation={"image_row_fields": ["ghost"]}),
        asm_predictions(asm_inventory()))
    add("spec_missing", {"_meta": {"extraction_contract": {"fields": {
        "invoices": {"image_row_fields": ["line_item"]}}}}, "fields": {}},
        asm_predictions(asm_inventory()))
    add("inventory_nonobject", asm_record(),
        {"invoices": "x", "line_item": asm_child()})
    add("inventory_value_nonarray_str", asm_record(),
        asm_predictions(asm_inventory(value="x")))
    add("inventory_value_nonarray_dict", asm_record(),
        asm_predictions(asm_inventory(value={"label": "ALPHA"})))
    add("spec_items_nonobject",
        asm_record(spec={"type": "object", "items": "x"}),
        asm_predictions(asm_inventory()))
    add("spec_properties_nonobject",
        asm_record(spec={"type": "object",
                         "items": {"type": "object", "properties": "x"}}),
        asm_predictions(asm_inventory()))
    add("spec_child_type_missing",
        asm_record(spec={"type": "object",
                         "items": {"type": "object",
                                   "properties": {"label": {}}}}),
        asm_predictions(asm_inventory()))
    add("p_null_missing", asm_record(),
        asm_predictions(without(asm_inventory(), "p_null")))
    return [rec_assemble(ref, case) for case in out]


def section_spec_child_type_nonstr(ref) -> list[dict]:
    # child["type"] != "text" never crashes (the reference's != on
    # arbitrary objects): non-str types leave text_keys empty -> the
    # _select positional passthrough branch.
    record = asm_record(spec={
        "type": "object",
        "items": {"type": "object",
                  "properties": {"label": {"type": 5},
                                 "amount": {"type": []}}}})
    return [rec_assemble(ref, {"name": "spec_child_type_nonstr",
                               "record": record,
                               "predictions": asm_predictions(asm_inventory())})]


def fuzz_output_limit(ref, rng: random.Random, n: int = 200) -> list[dict]:
    out: list[dict] = []
    for k in range(n):
        inventory = rng.choice([True, False])
        length = rng.randint(0, 2200)
        max_input = rng.randint(0, 3000)
        spec = base_row_spec()
        if inventory:
            spec["_image_row_inventory"] = True
        out.append(rec_output_limit(ref, {
            "name": f"fuzz[{k}]",
            "record": {"fields": {"invoices": spec}},
            "field": "invoices", "length": length, "max_input": max_input}))
    return out


# ---------------------------------------------------------------- main

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ref", required=True, type=Path,
                        help="clairic_runtime package directory")
    parser.add_argument("--out", default=GOLDENS / "image-rows-reconciliation.json",
                        type=Path, help="golden output path")
    args = parser.parse_args()
    ref_dir = args.ref.resolve()
    out = args.out

    ref = load_ref(ref_dir)
    rng = random.Random(FUZZ_SEED)

    sections = {
        "prepare": section_prepare(ref),
        "instruction": section_instruction(ref),
        "shared": section_shared(ref),
        "output_limit": section_output_limit(ref),
        "assemble": section_assemble(ref),
        "spec_child_type_nonstr": section_spec_child_type_nonstr(ref),
        "fuzz_output_limit": fuzz_output_limit(ref, rng),
    }
    golden = {
        "meta": {
            "module": "image_rows_reconciliation",
            "reference": str(ref_dir / "image_rows.py"),
            "reference_sha256": sha256_file(ref_dir / "image_rows.py"),
            "schema_sha256": sha256_file(ref_dir / "schema.py"),  # MAX_LIST_ITEMS
            "init_sha256": sha256_file(ref_dir / "__init__.py"),  # MAX_OUTPUT_TOKENS
            "stub_schema": (
                "instruction()/shared_description_instruction() thread a "
                'deterministic stub on both sides: {"stub_schema": True, '
                '"spec_keys": sorted(spec.keys())}; case spec keys are '
                'ASCII only (compact-dump byte parity between '
                'json.dumps(separators=(",", ":")) and nlohmann dump())'
            ),
            "error_map": (
                "PORT_ERROR_MAP: TypeError/AttributeError -> logic_error; "
                "KeyError identity (common_json_error). Out-of-domain input "
                "where the port skips instead of raising is not recorded "
                "(server-image-rows.h domain limits)"
            ),
            "fuzz_seed": FUZZ_SEED,
            "python": platform.python_version(),
            "generated": date.today().isoformat(),
            "generator": "tests/heuristics/gen_image_rows_reconciliation.py",
            "consumer": "tests/test-image-rows-reconciliation.cpp",
        },
        "sections": sections,
    }
    out.write_text(json.dumps(golden, indent=1, ensure_ascii=False) + "\n",
                   encoding="utf-8")
    total = sum(len(v) for v in sections.values())
    print(f"wrote {out} ({total} cases across {len(sections)} sections)")
    for name, cases in sections.items():
        print(f"  {name}: {len(cases)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
