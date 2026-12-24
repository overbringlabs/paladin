#!/usr/bin/env python3
"""D7 ph1 goldens for the paladin row_omission port.

The reference module (clairic_runtime/row_omission.py prepare()/merge()) is
the golden oracle, imported as the real package (relative imports; the
package __init__ is light). Outputs are recorded verbatim: prepare returns
(repair, contexts) | None, merge returns (result, evidence).

Sections:
  prepare       - structured qualification/guard matrix: happy paths, every
                  parent-skip and every child-guard break, the repair dict
                  (task/constraint replacement positions, flags), the
                  recorded contexts, and the json.dumps byte-exactness of
                  the anyOf constraint strings (unicode escapes, floats,
                  enum mixes).
  merge         - structured retry rounds: acceptance, rejected candidates
                  (unconditional account stamping), conflict persistence,
                  multi-parent evidence order, ids-length accounting.
  fuzz_prepare  - seeded random records/predictions with per-guard
                  perturbations (in-domain only: crash-equivalents are
                  never recorded).
  fuzz_merge    - seeded retry rounds over every fuzz prepare that produced
                  a plan, with perturbed alternatives.

Every merge case re-runs prepare first and asserts the plan exists, so the
C++ replay derives its plan from the same port entry point the caller uses.

usage: gen_row_omission.py [--ref DIR] [--out PATH]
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

PARENT = "rows_parent"

# ---------------------------------------------------------------- reference load

def load_ref(ref_dir: Path):
    """Import the real clairic_runtime package (row_omission.py uses
    relative imports; the package __init__ is light constants only)."""
    sys.path.insert(0, str(ref_dir.parent))
    from clairic_runtime import ar, row_omission
    return row_omission, ar


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------- fixture builders

def child_spec(text_keys=("name",), **extra) -> dict[str, Any]:
    s: dict[str, Any] = {"type": "object", "_image_row_proposal": True,
                         "properties": {k: {"type": "text"} for k in text_keys}}
    s.update(extra)
    return s


def parent_spec(text_keys=("name",), **extra) -> dict[str, Any]:
    s: dict[str, Any] = {"_image_row_inventory": True,
                         "items": {"properties": {k: {"type": "text"} for k in text_keys}}}
    s.update(extra)
    return s


def native(cspec: dict[str, Any]) -> dict[str, Any]:
    return {"json_schema": json.dumps(AR.schema(cspec))}


def make_task(name: str, n_ids: int = 2, media: Any = "media-0") -> list:
    return [name, [f"{name}-id-{k}" for k in range(n_ids)], media]


def child_pred(text: Any, text_keys=("name",), *, valid: bool = True,
               complete: bool = True, tokens: int = 50,
               retry: int | None = 3) -> dict[str, Any]:
    value = ({k: None for k in text_keys} if text is None
             else ({text_keys[0]: text} if len(text_keys) == 1
                   else {k: text for k in text_keys}))
    p: dict[str, Any] = {"valid": valid, "complete": complete,
                         "value": value, "tokens": tokens}
    if retry is not None:
        p["retry_input_tokens"] = retry
    return p


def assemble(labels: list, texts: list, *, parent: str = PARENT,
             prefix: str = "child", text_keys=("name",),
             pred_parent: dict | None = None, pred_children: dict | None = None,
             child_specs: dict | None = None, spec: dict | None = None,
             tasks: list | None = None, constraints: dict | None = None,
             child_annotations: dict | None = None,
             parent_annotation: dict | None = None,
             record_extra: dict | None = None, fields_extra: dict | None = None,
             drop_fields: tuple = (), drop_annotations: tuple = ()):
    """Build (record, predictions) for one inventory parent.

    labels align with inventory rows; texts align with queries (None text =
    all-null child value = the conflict shape). Defaults produce the
    contract-shaped record; each keyword perturbs exactly one dimension.
    """
    queries = [f"{prefix}_{i}" for i in range(len(texts))]
    if child_specs is None:
        child_specs = {q: child_spec(text_keys) for q in queries}
    if spec is None:
        spec = parent_spec(text_keys)
    if tasks is None:
        tasks = [make_task(q) for q in queries]
    if constraints is None:
        constraints = {q: native(child_specs[q]) for q in queries}
    if parent_annotation is None:
        parent_annotation = {"image_row_fields": list(queries)}
    ann: dict[str, Any] = {parent: parent_annotation}
    for i, q in enumerate(queries):
        if q in drop_annotations:
            continue
        if child_annotations is not None and q in child_annotations:
            ann[q] = child_annotations[q]
        else:
            ann[q] = {"parent": parent, "index": i + 1}
    fields: dict[str, Any] = {parent: spec}
    fields.update(child_specs)
    if fields_extra:
        fields.update(fields_extra)
    for q in drop_fields:
        fields.pop(q, None)
    record: dict[str, Any] = {
        "fields": fields,
        "_ar_tasks": tasks,
        "_meta": {"extraction_contract": {"fields": ann}},
    }
    if constraints is not None:
        record["_ar_constraints"] = constraints
    if record_extra:
        record.update(record_extra)
    preds: dict[str, Any] = {}
    if pred_parent is None:
        preds[parent] = {"valid": True, "complete": True,
                         "value": [{"label": l} for l in labels], "tokens": 100}
    else:
        preds[parent] = pred_parent
    for i, q in enumerate(queries):
        if pred_children is not None and q in pred_children:
            preds[q] = pred_children[q]
        else:
            preds[q] = child_pred(texts[i] if i < len(texts) else None, text_keys)
    return record, preds


def two_parent():
    """Two inventory parents (annotation order: rows_a then rows_b)."""
    ra, pa = assemble(["ALPHA", "BETA"], ["alpha inc", None],
                      parent="rows_a", prefix="a")
    rb, pb = assemble(["GAMMA", "DELTA"], ["gamma inc", None],
                      parent="rows_b", prefix="b")
    record = {
        "fields": {**ra["fields"], **rb["fields"]},
        "_ar_tasks": ra["_ar_tasks"] + rb["_ar_tasks"],
        "_ar_constraints": {**ra["_ar_constraints"], **rb["_ar_constraints"]},
        "_meta": {"extraction_contract": {"fields": {
            **ra["_meta"]["extraction_contract"]["fields"],
            **rb["_meta"]["extraction_contract"]["fields"]}}},
    }
    return record, {**pa, **pb}


# ---------------------------------------------------------------- scenario battery

def structured_cases() -> tuple[list, list]:
    prepare_cases: list[dict] = []
    merge_cases: list[dict] = []

    def add(name: str, record, preds) -> None:
        plan = RO.prepare(record, preds)
        expected = None if plan is None else {"repair": plan[0], "contexts": plan[1]}
        prepare_cases.append({"name": name, "record": record,
                              "predictions": preds, "expected": expected})

    def add_merge(name: str, record, preds, alternatives) -> None:
        plan = RO.prepare(record, preds)
        assert plan is not None, f"{name}: baseline must produce a plan"
        result, evidence = RO.merge(record, preds, alternatives, plan)
        merge_cases.append({"name": name, "record": record, "predictions": preds,
                            "alternatives": alternatives,
                            "expected_result": result, "expected_evidence": evidence})

    # --- A. happy paths -----------------------------------------------------
    add("happy_single_conflict", *assemble(["ALPHA", "BETA"], ["alpha inc", None]))
    add("happy_two_conflicts",
        *assemble(["ALPHA", "BETA", "GAMMA"], ["alpha inc", None, None]))
    add("happy_noncontiguous_conflict",
        *assemble(["ALPHA", "BETA", "GAMMA"], ["alpha inc", None, "gamma inc"]))
    add("happy_extra_query", *assemble(["ALPHA", "BETA"], ["alpha inc", None, None]))
    add("happy_max_items_exact", *assemble(
        ["ALPHA", "BETA"], ["alpha inc", None], spec=parent_spec(max_items=2)))
    add("happy_max_items_over_default", *assemble(
        ["ALPHA", "BETA"], ["alpha inc", None], spec=parent_spec(max_items=50)))
    add("happy_padded_labels",
        *assemble([" ALPHA ", "\tBETA\n"], ["alpha inc", None]))
    add("happy_nbsp_padded_label",
        *assemble(["ALPHA", "\u00a0BETA\u00a0"], ["alpha inc", None]))
    add("happy_multi_parent", *two_parent())
    # 32 rows == the default budget (min(32, queries) boundary, inclusive)
    labels32 = [f"row{i}" for i in range(32)]
    texts32 = [f"row{i} inc" for i in range(31)] + [None]
    add("happy_32_rows_default_budget", *assemble(labels32, texts32))
    add("skip_33_rows_default_budget", *assemble(
        [f"row{i}" for i in range(33)], [f"row{i} inc" for i in range(32)] + [None]))
    # 40 rows with max_items 50: no <=32 clamp anywhere in row_omission
    labels40 = [f"row{i}" for i in range(40)]
    texts40 = [f"row{i} inc" for i in range(39)] + [None]
    add("happy_40_rows_max_items_50",
        *assemble(labels40, texts40, spec=parent_spec(max_items=50)))

    # --- B. parent-level skips (all -> None) --------------------------------
    add("skip_null_recovery_flag",
        *assemble(["ALPHA", "BETA"], ["alpha inc", None],
                  record_extra={"_null_recovery": True}))
    add("skip_row_omission_recovery_flag",
        *assemble(["ALPHA", "BETA"], ["alpha inc", None],
                  record_extra={"_row_omission_recovery": True}))
    add("happy_falsy_recovery_flags",
        *assemble(["ALPHA", "BETA"], ["alpha inc", None],
                  record_extra={"_null_recovery": 0, "_row_omission_recovery": ""}))
    add("skip_duplicate_task_names",
        *assemble(["ALPHA", "BETA"], ["alpha inc", None],
                  tasks=[make_task("child_0"), make_task("child_0")]))
    add("skip_annotation_extra_key",
        *assemble(["ALPHA", "BETA"], ["alpha inc", None],
                  parent_annotation={"image_row_fields": ["child_0", "child_1"],
                                     "note": "x"}))
    add("skip_annotation_missing_field",
        *assemble(["ALPHA", "BETA"], ["alpha inc", None], parent_annotation={}))
    add("skip_queries_not_list",
        *assemble(["ALPHA", "BETA"], ["alpha inc", None],
                  parent_annotation={"image_row_fields": "child_0"}))
    add("skip_queries_duplicate",
        *assemble(["ALPHA", "BETA"], ["alpha inc", None],
                  parent_annotation={"image_row_fields": ["child_0", "child_0"]}))
    add("skip_queries_empty",
        *assemble(["ALPHA", "BETA"], ["alpha inc", None],
                  parent_annotation={"image_row_fields": []}))
    add("skip_spec_not_inventory",
        *assemble(["ALPHA", "BETA"], ["alpha inc", None],
                  spec={"items": {"properties": {"name": {"type": "text"}}}}))
    add("skip_spec_knowledge",
        *assemble(["ALPHA", "BETA"], ["alpha inc", None],
                  spec=parent_spec(knowledge="yes")))
    add("skip_inventory_not_valid",
        *assemble(["ALPHA", "BETA"], ["alpha inc", None],
                  pred_parent={"valid": False, "complete": True,
                               "value": [{"label": "ALPHA"}, {"label": "BETA"}],
                               "tokens": 100}))
    add("skip_inventory_not_complete",
        *assemble(["ALPHA", "BETA"], ["alpha inc", None],
                  pred_parent={"valid": True, "complete": False,
                               "value": [{"label": "ALPHA"}, {"label": "BETA"}],
                               "tokens": 100}))
    add("skip_value_not_list",
        *assemble(["ALPHA", "BETA"], ["alpha inc", None],
                  pred_parent={"valid": True, "complete": True,
                               "value": {"label": "ALPHA"}, "tokens": 100}))
    add("skip_value_empty",
        *assemble(["ALPHA", "BETA"], ["alpha inc", None],
                  pred_parent={"valid": True, "complete": True,
                               "value": [], "tokens": 100}))
    add("skip_rows_exceed_max_items",
        *assemble(["ALPHA", "BETA"], ["alpha inc", None],
                  spec=parent_spec(max_items=1)))
    add("skip_max_items_zero",
        *assemble(["ALPHA", "BETA"], ["alpha inc", None],
                  spec=parent_spec(max_items=0)))
    add("skip_rows_exceed_queries",
        *assemble(["ALPHA", "BETA", "GAMMA"], ["alpha inc"]))
    add("skip_row_not_dict",
        *assemble(["ALPHA", "BETA"], ["alpha inc", None],
                  pred_parent={"valid": True, "complete": True,
                               "value": ["ALPHA", "BETA"], "tokens": 100}))
    add("skip_row_extra_key",
        *assemble(["ALPHA", "BETA"], ["alpha inc", None],
                  pred_parent={"valid": True, "complete": True,
                               "value": [{"label": "ALPHA", "x": 1},
                                         {"label": "BETA"}], "tokens": 100}))
    add("skip_label_not_string",
        *assemble(["ALPHA", "BETA"], ["alpha inc", None],
                  pred_parent={"valid": True, "complete": True,
                               "value": [{"label": 5}, {"label": "BETA"}],
                               "tokens": 100}))
    add("skip_label_whitespace",
        *assemble(["ALPHA", "BETA"], ["alpha inc", None],
                  pred_parent={"valid": True, "complete": True,
                               "value": [{"label": "   "}, {"label": "BETA"}],
                               "tokens": 100}))
    add("skip_label_nbsp_only",
        *assemble(["ALPHA", "BETA"], ["alpha inc", None],
                  pred_parent={"valid": True, "complete": True,
                               "value": [{"label": "\u00a0"}, {"label": "BETA"}],
                               "tokens": 100}))
    add("skip_label_nel_ls_ps_only",
        *assemble(["ALPHA", "BETA", "\u0085", "\u2028", "\u2029", "GAMMA"],
                  ["alpha inc", "beta inc", None, None, None, "gamma inc"]))
    add("skip_label_ogham_space_only",
        *assemble(["ALPHA", "BETA"], ["alpha inc", None],
                  pred_parent={"valid": True, "complete": True,
                               "value": [{"label": "\u1680"}, {"label": "BETA"}],
                               "tokens": 100}))
    add("skip_label_ideographic_space_only",
        *assemble(["ALPHA", "BETA"], ["alpha inc", None],
                  pred_parent={"valid": True, "complete": True,
                               "value": [{"label": "\u3000"}, {"label": "BETA"}],
                               "tokens": 100}))
    add("skip_label_zs_range_only",
        *assemble(["ALPHA", "BETA", "\u2000", "\u202f", "\u205f", "GAMMA"],
                  ["alpha inc", "beta inc", None, None, None, "gamma inc"]))
    add("label_inner_zs_separator",
        *assemble(["ALPHA\u2000INC", "BETA"], ["alpha inc", None]))
    rec, preds = assemble(["ALPHA", "BETA"], ["alpha inc", None])
    preds.pop("child_1")
    add("skip_query_not_in_predictions", rec, preds)
    add("skip_no_text_keys_empty_props",
        *assemble(["ALPHA", "BETA"], ["alpha inc", None],
                  spec={"_image_row_inventory": True,
                        "items": {"properties": {}}}))
    add("skip_no_text_keys_non_text",
        *assemble(["ALPHA", "BETA"], ["alpha inc", None],
                  spec={"_image_row_inventory": True,
                        "items": {"properties": {"x": {"type": "number"}}}}))
    add("skip_text_key_knowledge",
        *assemble(["ALPHA", "BETA"], ["alpha inc", None],
                  spec={"_image_row_inventory": True,
                        "items": {"properties":
                                  {"name": {"type": "text", "knowledge": True}}}}))
    add("skip_selected_incomplete",
        *assemble(["ALPHA", "BETA"], ["alpha inc", None],
                  pred_children={"child_0": child_pred("alpha inc", complete=False)}))
    add("skip_no_conflicts",
        *assemble(["ALPHA", "BETA"], ["alpha inc", "beta inc"]))

    # --- C. child-guard breaks (single-conflict baseline; all -> None) ------
    add("break_annotation_index_wrong",
        *assemble(["ALPHA", "BETA"], ["alpha inc", None],
                  child_annotations={"child_1": {"parent": PARENT, "index": 1}}))
    add("break_annotation_parent_wrong",
        *assemble(["ALPHA", "BETA"], ["alpha inc", None],
                  child_annotations={"child_1": {"parent": "other", "index": 2}}))
    add("break_annotation_extra_key",
        *assemble(["ALPHA", "BETA"], ["alpha inc", None],
                  child_annotations={"child_1": {"parent": PARENT, "index": 2,
                                                 "x": 1}}))
    add("break_annotation_missing",
        *assemble(["ALPHA", "BETA"], ["alpha inc", None],
                  drop_annotations=("child_1",)))
    add("break_annotation_parent_not_string",
        *assemble(["ALPHA", "BETA"], ["alpha inc", None],
                  child_annotations={"child_1": {"parent": 5, "index": 2}}))
    add("break_child_spec_type_text",
        *assemble(["ALPHA", "BETA"], ["alpha inc", None],
                  child_specs={"child_0": child_spec(),
                               "child_1": {"type": "text",
                                           "_image_row_proposal": True}}))
    add("break_child_spec_no_proposal",
        *assemble(["ALPHA", "BETA"], ["alpha inc", None],
                  child_specs={"child_0": child_spec(),
                               "child_1": {"type": "object",
                                           "properties": {"name": {"type": "text"}}}}))
    add("break_child_spec_proposal_falsy",
        *assemble(["ALPHA", "BETA"], ["alpha inc", None],
                  child_specs={"child_0": child_spec(),
                               "child_1": child_spec(_image_row_proposal=0)}))
    add("break_child_spec_knowledge",
        *assemble(["ALPHA", "BETA"], ["alpha inc", None],
                  child_specs={"child_0": child_spec(),
                               "child_1": child_spec(knowledge="yes")}))
    add("break_child_row_not_valid",
        *assemble(["ALPHA", "BETA"], ["alpha inc", None],
                  pred_children={"child_1": child_pred(None, valid=False)}))
    add("break_child_row_not_complete",
        *assemble(["ALPHA", "BETA"], ["alpha inc", None],
                  pred_children={"child_1": child_pred(None, complete=False)}))
    add("break_child_row_value_not_dict",
        *assemble(["ALPHA", "BETA"], ["alpha inc", None],
                  pred_children={"child_1": {"valid": True, "complete": True,
                                             "value": ["x"], "tokens": 50}}))
    add("break_child_row_value_empty",
        *assemble(["ALPHA", "BETA"], ["alpha inc", None],
                  pred_children={"child_1": {"valid": True, "complete": True,
                                             "value": {}, "tokens": 50}}))
    add("break_child_row_value_resolved",
        *assemble(["ALPHA", "BETA"], ["alpha inc", None],
                  pred_children={"child_1": child_pred("zeta zeta")}))
    add("break_task_missing",
        *assemble(["ALPHA", "BETA"], ["alpha inc", None],
                  tasks=[make_task("child_0")]))
    add("break_task_media_none",
        *assemble(["ALPHA", "BETA"], ["alpha inc", None],
                  tasks=[make_task("child_0"), make_task("child_1", media=None)]))
    add("break_native_missing",
        *assemble(["ALPHA", "BETA"], ["alpha inc", None], constraints={}))
    add("break_native_extra_key",
        *assemble(["ALPHA", "BETA"], ["alpha inc", None],
                  constraints={"child_0": native(child_spec()),
                               "child_1": {"json_schema":
                                           json.dumps(AR.schema(child_spec())),
                                           "x": 1}}))
    add("break_native_empty",
        *assemble(["ALPHA", "BETA"], ["alpha inc", None],
                  constraints={"child_0": native(child_spec()), "child_1": {}}))
    mismatched = AR.schema(child_spec())
    mismatched["properties"]["name"]["type"] = "string"
    add("break_schema_mismatch",
        *assemble(["ALPHA", "BETA"], ["alpha inc", None],
                  constraints={"child_0": native(child_spec()),
                               "child_1": {"json_schema": json.dumps(mismatched)}}))
    add("break_schema_not_subset",
        *assemble(["ALPHA", "BETA"], ["alpha inc", None],
                  child_specs={"child_0": child_spec(),
                               "child_1": child_spec(("other",))}))
    add("break_child_spec_missing_from_fields",
        *assemble(["ALPHA", "BETA"], ["alpha inc", None],
                  drop_fields=("child_1",)))

    # --- D. merge scenarios -------------------------------------------------
    base_r, base_p = assemble(["ALPHA", "BETA"], ["alpha inc", None])
    add_merge("merge_accepted", base_r, base_p,
              {"child_1": {"valid": True, "complete": True,
                           "value": {"name": "beta inc"}, "tokens": 30}})
    add_merge("merge_candidate_incomplete", base_r, base_p,
              {"child_1": {"valid": True, "complete": False,
                           "value": {"name": "beta inc"}, "tokens": 30}})
    add_merge("merge_candidate_invalid", base_r, base_p,
              {"child_1": {"valid": False, "complete": True,
                           "value": {"name": "beta inc"}, "tokens": 30}})
    add_merge("merge_candidate_value_not_dict", base_r, base_p,
              {"child_1": {"valid": True, "complete": True,
                           "value": "beta inc", "tokens": 30}})
    add_merge("merge_candidate_value_empty", base_r, base_p,
              {"child_1": {"valid": True, "complete": True,
                           "value": {}, "tokens": 30}})
    add_merge("merge_candidate_all_null", base_r, base_p,
              {"child_1": {"valid": True, "complete": True,
                           "value": {"name": None}, "tokens": 30}})
    add_merge("merge_missing_alternative", base_r, base_p, {})
    add_merge("merge_alt_tokens_missing", base_r, base_p,
              {"child_1": {"valid": True, "complete": True,
                           "value": {"name": "beta inc"}}})
    r_no_retry, p_no_retry = assemble(
        ["ALPHA", "BETA"], ["alpha inc", None],
        pred_children={"child_1": child_pred(None, retry=None)})
    add_merge("merge_orig_retry_missing", r_no_retry, p_no_retry,
              {"child_1": {"valid": True, "complete": True,
                           "value": {"name": "beta inc"}, "tokens": 30}})
    r_long, p_long = assemble(["ALPHA", "BETA"], ["alpha inc", None],
                              tasks=[make_task("child_0"),
                                     make_task("child_1", n_ids=5)])
    add_merge("merge_long_ids_accounting", r_long, p_long,
              {"child_1": {"valid": True, "complete": True,
                           "value": {"name": "beta inc"}, "tokens": 30}})
    r_two, p_two = assemble(["ALPHA", "BETA"], [None, None])
    add_merge("merge_two_children_accepted", r_two, p_two,
              {"child_0": {"valid": True, "complete": True,
                           "value": {"name": "alpha inc"}, "tokens": 10},
               "child_1": {"valid": True, "complete": True,
                           "value": {"name": "beta inc"}, "tokens": 20}})
    add_merge("merge_conflicts_remain", base_r, base_p,
              {"child_1": {"valid": True, "complete": True,
                           "value": {"name": "zeta zeta"}, "tokens": 30}})
    r_mp, p_mp = two_parent()
    add_merge("merge_multi_parent", r_mp, p_mp,
              {"a_1": {"valid": True, "complete": True,
                       "value": {"name": "beta inc"}, "tokens": 5},
               "b_1": {"valid": True, "complete": True,
                       "value": {"name": "delta inc"}, "tokens": 7}})
    # json.dumps byte-exactness: unicode escapes, control chars, floats,
    # enum mixes, multi-key branches.
    dump_spec = child_spec(("name", "code"),
                           pattern="^\u00e9\u4e2d\U0001F600\x1f\x7f\"\\\t$",
                           minLength=1, maxLength=40,
                           enum=["a\u00a0b", 1, None, 1.5, True, 100.0,
                                 0.0001, 1e-5, -0.5, 1234.5])
    dump_parent = parent_spec(("name", "code"))
    r_dump = {
        "fields": {PARENT: dump_parent, "child_0": child_spec(("name", "code")),
                   "child_1": dump_spec},
        "_ar_tasks": [make_task("child_0"), make_task("child_1")],
        "_ar_constraints": {"child_0": native(child_spec(("name", "code"))),
                            "child_1": native(dump_spec)},
        "_meta": {"extraction_contract": {"fields": {
            PARENT: {"image_row_fields": ["child_0", "child_1"]},
            "child_0": {"parent": PARENT, "index": 1},
            "child_1": {"parent": PARENT, "index": 2}}}},
    }
    p_dump = {
        PARENT: {"valid": True, "complete": True,
                 "value": [{"label": "ALPHA"}, {"label": "BETA"}], "tokens": 100},
        "child_0": {"valid": True, "complete": True,
                    "value": {"name": "alpha inc", "code": "A-1"}, "tokens": 50,
                    "retry_input_tokens": 3},
        "child_1": {"valid": True, "complete": True,
                    "value": {"name": None, "code": None}, "tokens": 50,
                    "retry_input_tokens": 3},
    }
    add("happy_dump_escaping_prepare", r_dump, p_dump)
    add_merge("merge_dump_escaping_accepted", r_dump, p_dump,
              {"child_1": {"valid": True, "complete": True,
                           "value": {"name": "beta", "code": "B-2"},
                           "tokens": 30}})
    return prepare_cases, merge_cases


# ---------------------------------------------------------------- fuzz battery

LABEL_POOL = ["alpha", "beta", "gamma", "delta", "ALPHA inc", "x", "z z",
              "\u00a0beta", "  ", "", "row0", "row1", "alpha beta", "\tx\n",
              "gamma delta inc", "\u2028beta", "zz z", "a"]
TEXT_POOL = ["alpha inc", "beta", "gamma delta", None, "", "zz",
             "alpha beta", " x ", "row0 inc", "row1 inc", "delta ray",
             "a b c", None, "gamma", "\u00a0alpha", "beta inc", "zz z z"]


def fuzz_records(rng: random.Random, n: int, perturb: bool = True) -> list[dict]:
    cases = []
    for k in range(n):
        multi_parent = rng.random() < 0.12
        if multi_parent:
            record, preds = two_parent()
            # perturb the merged shape like a single-parent case
            parent = rng.choice(["rows_a", "rows_b"])
            queries = [q for q in preds if q.startswith(parent[-1])]
        else:
            n_rows = rng.randint(1, 4)
            n_props = rng.choice([n_rows, n_rows, max(1, n_rows - 1), n_rows + 1])
            labels = [rng.choice(LABEL_POOL) for _ in range(n_rows)]
            texts = [rng.choice(TEXT_POOL) for _ in range(n_props)]
            record, preds = assemble(labels, texts)
            parent = PARENT
            queries = [f"child_{i}" for i in range(n_props)]
        # guard perturbations, in-domain only
        if not perturb:
            cases.append({"record": record, "predictions": preds})
            continue
        r = rng.random()
        if r < 0.06:
            record["_null_recovery"] = rng.choice([True, 1, "x"])
        elif r < 0.12:
            record["_row_omission_recovery"] = rng.choice([True, "x"])
        elif r < 0.18:
            preds[parent]["valid"] = rng.choice([False, 0, None])
        elif r < 0.24:
            preds[parent]["complete"] = rng.choice([False, ""])
        elif r < 0.28:
            preds[parent]["value"] = rng.choice([[], {}, "x", None])
        elif r < 0.32:
            record["fields"][parent] = {
                "items": {"properties": {"name": {"type": "text",
                                                  "knowledge": True}}}}
        elif r < 0.36:
            record["fields"][parent] = {
                "_image_row_inventory": True, "items": {"properties": {}}}
        elif r < 0.40:
            record["_meta"]["extraction_contract"]["fields"][parent] = {
                "image_row_fields": list(queries), "note": "x"}
        elif r < 0.44:
            record["_meta"]["extraction_contract"]["fields"][parent] = {
                "image_row_fields": queries + [queries[0]]}
        elif r < 0.48:
            record["_meta"]["extraction_contract"]["fields"][parent] = {
                "image_row_fields": []}
        elif r < 0.52 and len(preds[parent]["value"]) > 1:
            preds[parent]["value"][rng.randrange(len(preds[parent]["value"]))] = \
                rng.choice(["plain", 5, {"label": "ALPHA", "x": 1},
                            {"label": "  "}, {"label": "\u00a0"}, {"label": 7}])
        elif r < 0.56:
            preds.pop(queries[0], None)
        elif r < 0.62:
            q = queries[-1]
            if q in preds:
                preds[q] = rng.choice([
                    {"valid": False, "complete": True,
                     "value": {"name": None}, "tokens": 50,
                     "retry_input_tokens": 3},
                    {"valid": True, "complete": False,
                     "value": {"name": None}, "tokens": 50,
                     "retry_input_tokens": 3},
                    {"valid": True, "complete": True, "value": {},
                     "tokens": 50, "retry_input_tokens": 3},
                    {"valid": True, "complete": True, "value": [],
                     "tokens": 50, "retry_input_tokens": 3},
                    {"valid": True, "complete": True,
                     "value": {"name": "resolved inc"}, "tokens": 50,
                     "retry_input_tokens": 3},
                ])
        elif r < 0.66:
            q = queries[-1]
            record["_meta"]["extraction_contract"]["fields"][q] = rng.choice([
                {"parent": parent, "index": 99},
                {"parent": "wrong", "index": len(queries)},
                {"parent": parent, "index": len(queries), "x": 1},
            ])
        elif r < 0.70:
            record["_meta"]["extraction_contract"]["fields"].pop(queries[-1], None)
        elif r < 0.74:
            record["fields"].pop(queries[-1], None)
        elif r < 0.78:
            record["fields"][queries[-1]] = rng.choice([
                {"type": "text", "_image_row_proposal": True},
                {"type": "object", "properties": {"name": {"type": "text"}}},
                {"type": "object", "_image_row_proposal": 0,
                 "properties": {"name": {"type": "text"}}},
                {"type": "object", "_image_row_proposal": True,
                 "knowledge": "yes", "properties": {"name": {"type": "text"}}},
                {"type": "object", "_image_row_proposal": True,
                 "properties": {"other": {"type": "text"}}},
            ])
        elif r < 0.82:
            q = queries[-1]
            record["_ar_constraints"][q] = rng.choice([
                {},
                {"json_schema": json.dumps(AR.schema(child_spec())),
                 "x": 1},
                {"json_schema": json.dumps(AR.schema(
                    {"type": "object", "properties": {}}))},
            ])
        elif r < 0.86:
            record["_ar_tasks"] = [t for t in record["_ar_tasks"]
                                   if t[0] != queries[-1]]
        elif r < 0.90:
            for t in record["_ar_tasks"]:
                if t[0] == queries[-1]:
                    t[2] = None
        elif r < 0.94:
            record["_ar_tasks"].append(list(record["_ar_tasks"][0]))
        else:
            record["fields"][parent]["max_items"] = rng.choice([0, 1, 50])
        cases.append({"record": record, "predictions": preds})
    return cases


def fuzz_alternatives(rng: random.Random, queries: list) -> dict:
    alts = {}
    for q in queries:
        if rng.random() < 0.15:
            continue  # missing alternative
        alts[q] = rng.choice([
            {"valid": True, "complete": True,
             "value": {"name": rng.choice(["alpha inc", "beta", "gamma delta",
                                           "zz", "delta inc", "x"])},
             "tokens": rng.choice([0, 5, 30, 120])},
            {"valid": True, "complete": True, "value": {"name": None},
             "tokens": 7},
            {"valid": True, "complete": True, "value": {}, "tokens": 7},
            {"valid": True, "complete": True, "value": [], "tokens": 7},
            {"valid": False, "complete": True, "value": {"name": "beta"},
             "tokens": 7},
            {"valid": True, "complete": False, "value": {"name": "beta"},
             "tokens": 7},
            {"valid": True, "complete": True, "value": {"name": "beta"}},
            {"valid": True, "complete": True, "value": {"code": "x"},
             "tokens": 9},
        ])
    return alts


# ---------------------------------------------------------------- main

def main() -> int:
    global RO, AR
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ref", default="/tmp/clairic-ref/clairic_runtime",
                        type=Path, help="clairic_runtime package directory")
    parser.add_argument("--out", default=None, type=Path,
                        help="golden output path (default: beside this generator)")
    args = parser.parse_args()
    ref_dir = args.ref.resolve()
    out = args.out or (HERE / "row-omission.json")

    RO, AR = load_ref(ref_dir)
    rng = random.Random(FUZZ_SEED)

    prepare_cases, merge_cases = structured_cases()

    # fuzz prepare: record what the reference produces (None or plan)
    fuzz_prepare = []
    for case in fuzz_records(rng, 400):
        plan = RO.prepare(case["record"], case["predictions"])
        expected = None if plan is None else {"repair": plan[0], "contexts": plan[1]}
        fuzz_prepare.append({**case, "expected": expected})

    # fuzz merge: every fuzz prepare that produced a plan, plus a clean-shape
    # pool (no prepare perturbations) for deeper retry-round coverage; the
    # plan is recomputed (deterministic) so the C++ replay can derive it from
    # the port entry point.
    merge_sources = [case for case in fuzz_prepare if case["expected"] is not None]
    for case in fuzz_records(rng, 400, perturb=False):
        if RO.prepare(case["record"], case["predictions"]) is not None:
            merge_sources.append(case)
    fuzz_merge = []
    for case in merge_sources:
        # gather every query across parents
        queries = []
        for ann in case["record"]["_meta"]["extraction_contract"]["fields"].values():
            if isinstance(ann, dict) and isinstance(ann.get("image_row_fields"), list):
                queries.extend(ann["image_row_fields"])
        alts = fuzz_alternatives(rng, queries)
        plan = RO.prepare(case["record"], case["predictions"])
        assert plan is not None
        result, evidence = RO.merge(case["record"], case["predictions"], alts, plan)
        fuzz_merge.append({"record": case["record"], "predictions": case["predictions"],
                           "alternatives": alts, "expected_result": result,
                           "expected_evidence": evidence})

    sections = {
        "prepare": prepare_cases,
        "merge": merge_cases,
        "fuzz_prepare": fuzz_prepare,
        "fuzz_merge": fuzz_merge,
    }
    golden = {
        "meta": {
            "module": "row_omission",
            "reference": str(ref_dir / "row_omission.py"),
            "reference_sha256": sha256_file(ref_dir / "row_omission.py"),
            "ar_sha256": sha256_file(ref_dir / "ar.py"),
            "image_rows_sha256": sha256_file(ref_dir / "image_rows.py"),
            "schema_sha256": sha256_file(ref_dir / "schema.py"),
            "domain": (
                "records are extraction-contract shaped (fields, _ar_tasks "
                "3-element lists, _meta.extraction_contract.fields "
                "annotations, _ar_constraints native schemas); predictions "
                "carry int tokens on every child; crash-equivalents (missing "
                "record fields/_ar_tasks/tokens, non-int max_items, "
                "unparseable native json_schema, non-object annotations "
                "segments) are out of domain and never recorded; the strip "
                "whitespace set is pinned to ASCII + NEL/NBSP/LS/PS"
            ),
            "fuzz_seed": FUZZ_SEED,
            "python": platform.python_version(),
            "generated": date.today().isoformat(),
            "generator": "tests/heuristics/gen_row_omission.py",
            "consumer": "tests/test-row-omission.cpp",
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
