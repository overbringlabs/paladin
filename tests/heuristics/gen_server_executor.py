#!/usr/bin/env python3
"""S12c Wave 2 goldens for the paladin server executor battery.

The oracle is the reference runtime (/tmp/clairic-ref, clairic_runtime):
  - pure modules are imported and CALLED (row_omission.prepare/merge,
    receipt_totals.prepare_task/validate_result, identifier_spelling.
    merge_fallback, source_dates.DateSource, batch_completion.
    _ordinary_lists/_row_cohorts, schema.list_item_name, embedded.
    normalize_embedded_image, documents.ClairDocument, ar.VERSION);
  - backend.py is NOT importable on the generator python (LiteralString
    needs py>=3.11), so its orchestration is mirrored with line citations:
    the usage block backend.py:1584-1643 (py_usage below, term for term),
    the gating decision loop batch_completion.py:396-449 (py_apply), the
    receipt update rule backend.py:1240-1290, and the predict_async stage
    skeleton backend.py:1372-1490.
  - the rejection-flip messages are the reference literals (embedded.py /
    documents.py / api.py, pinned in mtmd-vision.h error::) plus the two
    pydantic-native gates probed empirically (pydantic 2.14.1:
    "Input should be a valid tuple" for a non-list documents field,
    "Tuple should have at most 4 items after validation, not N" for the
    max_length overflow).

Fixture builders for the row-omission stage are reused from the Wave-1
gen_row_omission.py (same directory; proven builders).

usage: gen_server_executor.py [--ref DIR] [--out PATH]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

DEFAULT_REF = "/tmp/clairic-ref"

# ---------------------------------------------------------------- reference load

def load_ref(ref_dir: Path) -> dict[str, Any]:
    """Import the real clairic_runtime modules the goldens call as oracle."""
    sys.path.insert(0, str(ref_dir.parent))
    from clairic_runtime import (ar, batch_completion, documents, embedded,
                                 identifier_spelling, receipt_totals,
                                 row_omission, schema, source_dates)
    import gen_row_omission as gro
    # native() builds the child constraints via AR.schema; the sibling
    # generator assigns its module-level AR only inside main() - do the same.
    gro.AR = ar
    return {
        "ar": ar, "batch_completion": batch_completion,
        "documents": documents, "embedded": embedded,
        "identifier_spelling": identifier_spelling,
        "receipt_totals": receipt_totals, "row_omission": row_omission,
        "schema": schema, "source_dates": source_dates,
        "PARENT": gro.PARENT, "assemble": gro.assemble,
        "child_pred": gro.child_pred, "child_spec": gro.child_spec,
        "make_task": gro.make_task, "native": gro.native,
        "parent_spec": gro.parent_spec,
    }


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------- usage mirror
# backend.py:1584-1643, term for term. Units carry the folded accounts the
# stage runners report (server-executor.h usage_unit / fallback_account).

def py_usage(seed: dict[str, Any]) -> dict[str, int]:
    state = seed["state_tokens"]
    pass1 = seed["pass1"]
    has_item = seed["has_typed_item"]
    fallback = seed["fallback"]
    date = seed["date"]
    receipt = seed["receipt"]
    unexecuted_count = seed["unexecuted_count"]
    unexecuted_sum = seed["unexecuted_input_sum"]

    input_tokens = sum(u["input_length"] for u in pass1)
    if has_item:
        input_tokens += seed["typed_item_length"]
    input_tokens += sum(u["retry_input_tokens"] for u in pass1)
    # backend.py:1593-1599: merged retry minus the attempt's own
    input_tokens += sum(f["retry_input_tokens"] - f["attempt_retry_input_tokens"]
                        for f in fallback)
    input_tokens += sum(u["input_length"] for u in date)
    input_tokens += sum(u["input_length"] for u in receipt)
    # backend.py:1603-1604: cohort-gating omissions
    input_tokens -= unexecuted_sum

    input_work = (len(pass1) + (1 if has_item else 0) - unexecuted_count
                  + len(fallback) + len(date) + len(receipt))

    image_tokens = 0
    if seed["has_media"]:
        if pass1:
            image_tokens = seed["image_tokens_first_task"]
        elif has_item:
            image_tokens = seed["image_tokens_typed_item"]

    schema_tokens = max(0, input_tokens - (state + image_tokens) * input_work)

    # backend.py:1629-1633: pass-1 units + fallback RAW + date + receipt
    output_tokens = (sum(u["tokens"] for u in pass1)
                     + sum(f["raw_tokens"] for f in fallback)
                     + sum(u["tokens"] for u in date)
                     + sum(u["tokens"] for u in receipt))

    # backend.py:1634-1643: max([1] + pass-1 + MERGED fallback + date + receipt)
    passes = max([1]
                 + [u["tokens"] for u in pass1]
                 + [f["merged_tokens"] for f in fallback]
                 + [u["tokens"] for u in date]
                 + [u["tokens"] for u in receipt])

    return {
        "state_tokens": state,
        "image_tokens": image_tokens,
        "schema_tokens": schema_tokens,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "passes": passes,
    }


def usage_seed(**over: Any) -> dict[str, Any]:
    seed: dict[str, Any] = {
        "state_tokens": 0, "pass1": [], "has_typed_item": False,
        "typed_item_length": 0, "fallback": [], "date": [], "receipt": [],
        "unexecuted_count": 0, "unexecuted_input_sum": 0, "has_media": False,
        "image_tokens_first_task": 0, "image_tokens_typed_item": 0,
    }
    seed.update(over)
    return seed


def unit(name: str, input_length: int, tokens: int, retry: int = 0) -> dict:
    return {"name": name, "input_length": input_length, "tokens": tokens,
            "retry_input_tokens": retry}


def usage_cases() -> list[dict[str, Any]]:
    cases = []

    def add(name: str, seed: dict[str, Any]) -> None:
        cases.append({"name": name, "seed": seed, "expected": py_usage(seed)})

    # the server-context.cpp integration seed (head-only serving): no
    # generative units, the typed item is prefill-only (native.py:470-504)
    add("head_only", usage_seed(state_tokens=601, has_typed_item=True,
                                typed_item_length=1201))
    add("empty", usage_seed())
    add("folded_retries", usage_seed(
        pass1=[unit("a", 10, 3, retry=4), unit("b", 20, 5, retry=6)]))
    # the output/passes asymmetry (backend.py:1631 RAW vs :1637 MERGED)
    add("fallback_asymmetry", usage_seed(
        pass1=[unit("a", 8, 2)],
        fallback=[{"raw_tokens": 5, "merged_tokens": 12,
                   "retry_input_tokens": 30, "attempt_retry_input_tokens": 10}]))
    add("date_receipt", usage_seed(
        pass1=[unit("a", 5, 6)],
        date=[unit("d", 12, 4)], receipt=[unit("r", 9, 3)]))
    add("unexecuted", usage_seed(
        pass1=[unit("a", 10, 1), unit("b", 20, 2), unit("c", 30, 3)],
        unexecuted_count=1, unexecuted_input_sum=20))
    add("media_first_task", usage_seed(
        state_tokens=7, has_media=True, pass1=[unit("a", 100, 2)],
        image_tokens_first_task=128, image_tokens_typed_item=64))
    add("media_typed_item", usage_seed(
        state_tokens=7, has_media=True, has_typed_item=True,
        typed_item_length=50, image_tokens_first_task=128,
        image_tokens_typed_item=64))
    add("schema_clamp", usage_seed(state_tokens=10, has_typed_item=True,
                                   typed_item_length=5))
    return cases


# ---------------------------------------------------------------- caps
# __init__.py:4 MAX_OUTPUT_TOKENS=256; image_rows.py:11 INVENTORY=2048;
# backend.py:1220 "_ar_max_output_tokens": 8; receipt_hybrid_inventory.py:357-358.

CAPS = (256, 2048, 8)


def caps_cases() -> list[dict[str, Any]]:
    cases = [{"max_new_tokens": c, "expected": c} for c in CAPS]
    for bad in (0, 1, -1, 255, 257, 2047, 2049, 9):
        cases.append({"max_new_tokens": bad, "throw": True})
    return cases


# ---------------------------------------------------------------- admission
# chain_budget: backend.py:1441-1447/1468-1474 timeout=max(0, min(600s, deadline-now));
# admission_prompt_ok: the ENCODE-guard shape (server-context.cpp:4073-4088).

def admission_cases() -> list[dict[str, Any]]:
    cases = [
        # prompt within n_ubatch and spans within the pool cap
        {"prompt_tokens": 100, "n_ubatch": 2048, "span_count": 4,
         "max_pool_spans": 8, "expected": True},
        {"prompt_tokens": 2048, "n_ubatch": 2048, "span_count": 8,
         "max_pool_spans": 8, "expected": True},   # both boundaries inclusive
        {"prompt_tokens": 2049, "n_ubatch": 2048, "span_count": 1,
         "max_pool_spans": 8, "expected": False},
        {"prompt_tokens": 10, "n_ubatch": 2048, "span_count": 9,
         "max_pool_spans": 8, "expected": False},
    ]
    # supplement budget clamps: deadline = admission + 600 s
    for now, expect in ((0, 600000), (599000, 1000), (600000, 0), (700000, 0)):
        cases.append({"deadline_ms": 600000, "now_ms": now,
                      "stage_timeout_s": 600, "expected": expect})
    # a shorter stage timeout wins while the deadline is far
    cases.append({"deadline_ms": 600000, "now_ms": 0, "stage_timeout_s": 8,
                  "expected": 8000})
    return cases


# ---------------------------------------------------------------- cohort gating
# plan oracle: batch_completion._ordinary_lists/_row_cohorts (called) + the
# tails/first_batch structure (:369-373, :405); apply oracle: the decision
# loop :396-449 mirrored below.

def gating_fixtures(ref: dict) -> list[tuple[str, dict, list]]:
    """(name, record, tasks) triples; tasks are [name, ids, media] triples."""
    fixtures = []

    # ungated: no _first_item_list_gating flag
    rec, _ = build_ordinary_group(ref)
    rec = {k: v for k, v in rec.items() if k != "_first_item_list_gating"}
    fixtures.append(("ungated", rec, build_ordinary_tasks()))

    # gated ordinary list group: head + 3 children
    rec, _ = build_ordinary_group(ref)
    fixtures.append(("ordinary_group", rec, build_ordinary_tasks()))

    # gated image-row cohort: 9 proposals (> 8)
    rec, _ = build_cohort(ref, 9)
    fixtures.append(("cohort_9", rec, build_cohort_tasks(9)))

    # nested recovery record: the gate excludes _null_recovery (:345-350)
    rec, _ = build_ordinary_group(ref)
    rec["_null_recovery"] = True
    fixtures.append(("nested_recovery", rec, build_ordinary_tasks()))

    # gated but the list fails the child guards: plain submission
    rec, _ = build_ordinary_group(ref)
    fields = rec["fields"]
    for key in list(fields):
        if key.endswith(".item1"):
            fields[key]["nullable"] = False  # `is not True` disqualifies (:104)
            break
    fixtures.append(("gated_but_plain", rec, build_ordinary_tasks()))

    # mixed: one ordinary group and one cohort in the same record
    rec_o, _ = build_ordinary_group(ref)
    rec_c, tasks_c = build_cohort(ref, 9)
    rec_m = dict(rec_o)
    rec_m["fields"] = {**rec_o["fields"], **rec_c["fields"]}
    ann_o = rec_o["_meta"]["extraction_contract"]["fields"]
    ann_c = rec_c["_meta"]["extraction_contract"]["fields"]
    rec_m["_meta"] = {"extraction_contract": {"fields": {**ann_o, **ann_c}}}
    rec_m["_ar_tasks"] = build_ordinary_tasks() + rec_c["_ar_tasks"]
    rec_m["_first_item_list_gating"] = True
    fixtures.append(("mixed", rec_m, rec_m["_ar_tasks"]))
    return fixtures


def build_ordinary_tasks() -> list:
    parent = "items"
    return [[f"{parent}.item{i}", [10 + i], None] for i in range(1, 4)]


def build_ordinary_group(ref: dict) -> tuple[dict, dict]:
    """A list field with three date-typed children, gating on."""
    parent = "items"
    queries = [f"{parent}.item{i}" for i in range(1, 4)]
    fields: dict[str, Any] = {
        parent: {"type": "list", "items": "date"},
    }
    ann: dict[str, Any] = {parent: {"query_fields": list(queries)}}
    for i, q in enumerate(queries, 1):
        fields[q] = {"type": "date", "nullable": True}
        ann[q] = {"parent": parent, "index": i}
    record: dict[str, Any] = {
        "fields": fields,
        "_first_item_list_gating": True,
        "_meta": {"extraction_contract": {"fields": ann}},
    }
    return record, {"predictions": {}}


def build_cohort(ref: dict, n: int) -> tuple[dict, dict]:
    """An image-row inventory parent with n proposal children."""
    parent = "rows_parent"
    queries = [f"{parent}.item{i}" for i in range(1, n + 1)]
    text_keys = ("name",)
    pspec = ref["parent_spec"](text_keys, _image_row_inventory=True)
    # production inventory parents are lists of objects (image_rows.py:33-41);
    # batch_completion._row_cohorts requires items.type == "object" (:176) —
    # gen_row_omission's parent_spec omits it (the row_omission guard does
    # not check), so the fixture must complete the production shape
    pspec["type"] = "list"
    pspec["nullable"] = True
    pspec["items"]["type"] = "object"
    fields: dict[str, Any] = {parent: pspec}
    ann: dict[str, Any] = {parent: {"image_row_fields": list(queries)}}
    for i, q in enumerate(queries, 1):
        fields[q] = ref["child_spec"](text_keys, _image_row_proposal=True)
        ann[q] = {"parent": parent, "index": i}
    record: dict[str, Any] = {
        "fields": fields,
        "_first_item_list_gating": True,
        "_ar_tasks": [[q, [1], None] for q in [parent, *queries]],
        "_meta": {"extraction_contract": {"fields": ann}},
    }
    return record, {"predictions": {}}


def build_cohort_tasks(n: int) -> list:
    parent = "rows_parent"
    return [[parent, [1], None]] + [[f"{parent}.item{i}", [1], None]
                                     for i in range(1, n + 1)]


def py_plan(ref: dict, record: dict, tasks: list) -> dict:
    gated = bool(record.get("_first_item_list_gating")) and not record.get("_null_recovery")
    if not gated:
        return {"gated": False, "groups": [], "cohorts": [], "tails": [],
                "first_batch": list(range(len(tasks)))}
    triples = [(name, ids, media) for (name, ids, media) in tasks]
    groups_ref = ref["batch_completion"]._ordinary_lists(
        record, triples, ref["schema"].list_item_name)
    cohorts_ref = ref["batch_completion"]._row_cohorts(
        record, triples, ref["schema"].list_item_name)
    groups = [{"parent": p, "indices": list(idx)} for p, idx in groups_ref.items()]
    cohorts = [{"parent": p, "inventory": c["inventory"],
                "proposals": list(c["proposals"]), "text_keys": c["text_keys"]}
               for p, c in cohorts_ref.items()]
    # tails (:369-373): group[1:] ∪ proposals[8:], ascending
    tail_set = set()
    for g in groups:
        tail_set.update(g["indices"][1:])
    for c in cohorts:
        tail_set.update(c["proposals"][8:])
    tails = sorted(tail_set)
    first_batch = [i for i in range(len(tasks)) if i not in tail_set]
    return {"gated": True, "groups": groups, "cohorts": cohorts,
            "tails": tails, "first_batch": first_batch}


def gating_plan_cases(ref: dict) -> list[dict[str, Any]]:
    cases = []
    for name, record, tasks in gating_fixtures(ref):
        cases.append({"name": name, "record": record, "tasks": tasks,
                      "expected": py_plan(ref, record, tasks)})
    return cases


def py_apply(plan: dict, tasks: list, head_null: list[bool],
             cohort_proofs: list) -> dict:
    """The decision loop (batch_completion.py:396-449), mirrored."""
    out = {"omitted": [], "continued": [], "unexecuted": {}, "proofs": [],
           "omitted_results": []}
    if not plan["gated"]:
        return out

    def omit(index: int, marker: str) -> None:
        name = tasks[index][0]
        out["unexecuted"][name] = len(tasks[index][1])
        out["omitted"].append(index)
        out["omitted_results"].append({
            "_clair_unused_row_proposal": True, marker: True,
            "meta_info": {"completion_tokens": 0},
        })

    for g, group in enumerate(plan["groups"]):
        if head_null[g]:
            for index in group["indices"][1:]:
                omit(index, "_first_item_unexecuted")
        else:
            out["continued"].extend(group["indices"][1:])
    for c, cohort in enumerate(plan["cohorts"]):
        proof = cohort_proofs[c]
        out["proofs"].append({"parent": cohort["parent"], "proof": proof,
                              "fallback": proof is None})
        if proof is None:
            out["continued"].extend(cohort["proposals"][8:])
        else:
            for index in cohort["proposals"][8:]:
                omit(index, "_row_cohort_unexecuted")
    out["continued"] = sorted(out["continued"])
    return out


def gating_apply_cases(ref: dict) -> list[dict[str, Any]]:
    cases = []
    fixtures = {name: (record, tasks) for name, record, tasks
                in gating_fixtures(ref)}

    def plan_of(name: str) -> tuple[dict, dict, list]:
        record, tasks = fixtures[name]
        return record, py_plan(ref, record, tasks), tasks

    # ordinary group: head not null -> tails continue
    record, plan, tasks = plan_of("ordinary_group")
    cases.append({
        "name": "group_continues", "plan": plan, "tasks": tasks,
        "head_null": [False], "cohort_proofs": [],
        "expected": py_apply(plan, tasks, [False], []),
    })
    # ordinary group: null head -> tails omitted with the unused shape
    cases.append({
        "name": "group_null_omits", "plan": plan, "tasks": tasks,
        "head_null": [True], "cohort_proofs": [],
        "expected": py_apply(plan, tasks, [True], []),
    })
    # cohort: a proof omits the proposals past 8
    record, plan, tasks = plan_of("cohort_9")
    proof = {"selected": [0, 1, 2, 3, 4, 5, 6, 7]}
    cases.append({
        "name": "cohort_proof_omits", "plan": plan, "tasks": tasks,
        "head_null": [], "cohort_proofs": [proof],
        "expected": py_apply(plan, tasks, [], [proof]),
    })
    # cohort: None => fallback, the proposals past 8 continue
    cases.append({
        "name": "cohort_proof_null_continues", "plan": plan, "tasks": tasks,
        "head_null": [], "cohort_proofs": [None],
        "expected": py_apply(plan, tasks, [], [None]),
    })
    # caller contract: outcome sizes differ from the plan -> throw
    cases.append({
        "name": "mismatch_throws", "plan": plan, "tasks": tasks,
        "head_null": [], "cohort_proofs": [], "throw": True,
    })
    return cases


# ---------------------------------------------------------------- the fixed DAG
# The orchestration skeleton is mirrored from predict_async (backend.py:
# 1372-1490) + _ar/_ar_all (backend.py:949-1158) with the reference's pure
# functions CALLED for every merge/validate step. Clock injection: the case
# carries clock_ms, the now_ms sequence (exhaustion -> last value), the C++
# battery scripts the same sequence.

def task_triple(name: str, n_ids: int = 5, media: Any = None) -> list:
    return [name, list(range(100, 100 + n_ids)), media]


def receipt_row(raw: str = "true", value: Any = None, tokens: int = 2) -> dict:
    """One selector decision row (gen_receipt_totals make_row pattern)."""
    if value is None:
        try:
            parsed = json.loads(raw)
        except ValueError:
            parsed = None
        value = parsed
    return {
        "valid": True, "complete": True, "value": value, "raw": raw,
        "raw_json": raw, "decoder": None, "tokens": tokens,
    }


def dag_cases(ref: dict) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    ar_version = ref["ar"].VERSION

    def add(name: str, record: dict, predictions: dict, expected: dict,
            seed: dict | None = None, runners: dict | None = None,
            clock: list[int] | None = None, start_ms: int = 0) -> None:
        case: dict[str, Any] = {
            "name": name, "record": record, "predictions": predictions,
            "start_ms": start_ms, "clock_ms": clock or [0],
            "expected": expected,
        }
        if seed is not None:
            case["pass1_seed"] = seed
        if runners is not None:
            case["runners"] = runners
        cases.append(case)

    def trace(fired: list[bool], errors: list | None = None,
              swallowed: list[bool] | None = None,
              budgets: list | None = None) -> list:
        errors = errors or [None] * 5
        swallowed = swallowed or [False] * 5
        budgets = budgets or [None] * 5
        names = ["null_recovery", "row_omission", "identifier_fallback",
                 "date_supplement", "receipt_totals"]
        return [{"stage": names[i], "fired": fired[i],
                 "swallowed": swallowed[i], "error": errors[i],
                 "budget_ms": budgets[i]} for i in range(5)]

    def seed_usage(state: int = 0, pass1: list | None = None,
                   has_item: bool = False, item_len: int = 0) -> dict:
        return usage_seed(state_tokens=state, pass1=pass1 or [],
                          has_typed_item=has_item, typed_item_length=item_len)

    # -- 1. no stage triggers: everything structurally false ----------------
    record: dict = {"fields": {"a": {"type": "number"}}}
    predictions = {"a": {"value": 1.0, "valid": True, "complete": True,
                         "tokens": 3}}
    seed = seed_usage(state=7, pass1=[unit("a", 12, 3)])
    add("no_stages", record, predictions,
        {"trace": trace([False] * 5),
         "predictions": predictions,
         "usage": py_usage(seed)},
        seed=seed)

    # -- 2. null recovery fires: a valid null on a number field -------------
    record = {
        "fields": {"a": {"type": "number"}},
        "_ar_tasks": [task_triple("a", 5)],
    }
    predictions = {"a": {"value": None, "valid": True, "complete": True,
                         "tokens": 4, "p_null": 0.6}}
    alt = {"value": 42.0, "valid": True, "complete": True,
           "grounding_method": "literal_source"}
    runners = {"null_recovery": {"answers": {
        "a": {"tokens": 6, "retry_task_len": 5, "prediction": alt}}}}
    seed = seed_usage(state=7, pass1=[unit("a", 12, 4)])
    # fold (backend.py:1099-1115): tokens 4+6=10, retry = the repair task len
    merged_a = {**alt, "null_recovered": True, "tokens": 10,
                "retry_input_tokens": 5}
    seed2 = seed_usage(state=7, pass1=[unit("a", 12, 10, retry=5)])
    add("null_recovery_fires", record, predictions,
        {"trace": trace([True, False, False, False, False]),
         "predictions": {"a": merged_a},
         "usage": py_usage(seed2),
         "repair_checks": {"null_recovery": {
             "_null_recovery": True, "_ar_prefix": None,
             "_null_recovery_fields": [{"name": "a", "instruction": "recovery"}]}}},
        seed=seed, runners=runners)

    # -- 3. null recovery excluded by the printed-numbers set ---------------
    record = {
        "fields": {"a": {"type": "number"}},
        "_meta": {"printed_numbers": {"a": [1]}},
    }
    predictions = {"a": {"value": None, "valid": True, "complete": True,
                         "tokens": 4}}
    seed = seed_usage(state=7, pass1=[unit("a", 12, 4)])
    add("null_recovery_excluded_printed", record, predictions,
        {"trace": trace([False] * 5), "predictions": predictions,
         "usage": py_usage(seed)},
        seed=seed,
        runners={"null_recovery": {"throw": "must not run"}})

    # -- 4. depth <= 2: the recovery flag suppresses the stage --------------
    record = {"fields": {"a": {"type": "number"}}, "_null_recovery": True}
    predictions = {"a": {"value": None, "valid": True, "complete": True,
                         "tokens": 4}}
    seed = seed_usage(state=7, pass1=[unit("a", 12, 4)])
    add("null_recovery_depth", record, predictions,
        {"trace": trace([False] * 5), "predictions": predictions,
         "usage": py_usage(seed)},
        seed=seed,
        runners={"null_recovery": {"throw": "must not run"}})

    # -- 5. stage a PROPAGATES ----------------------------------------------
    record = {"fields": {"a": {"type": "number"}}}
    predictions = {"a": {"value": None, "valid": True, "complete": True,
                         "tokens": 4}}
    add("null_recovery_propagates", record, predictions,
        {"throw": "null-recovery boom",
         "trace": None, "predictions": None, "usage": None},
        seed=seed_usage(state=7),
        runners={"null_recovery": {"throw": "null-recovery boom"}})

    # -- 6. row omission fires: the Wave-1 qualifying fixture ---------------
    # The gen_row_omission merge_accepted shape: one all-null conflict child,
    # the runner answers with a label-matching dict value -> accepted.
    ro_record, ro_predictions = build_row_omission_fixture(ref)
    plan = ref["row_omission"].prepare(ro_record, ro_predictions)
    assert plan is not None, "row-omission fixture must produce a plan"
    repair, contexts = plan
    # the runner answers every conflict child (merge_accepted's alternative)
    alternatives = {}
    answers = {}
    for context in contexts:
        for child in context["children"]:
            prediction = {"valid": True, "complete": True,
                          "value": {"name": "beta inc"}}
            answers[child] = {"tokens": 30, "retry_task_len": 2,
                              "prediction": prediction}
            # the C++ injects answer.tokens into the alternative before the
            # merge (backend.py:1119-1120: _ar_all results carry tokens)
            alternatives[child] = {**prediction, "tokens": 30}
    merged, evidence = ref["row_omission"].merge(
        ro_record, ro_predictions, alternatives, plan)
    assert any(item["accepted"] for item in evidence), \
        "the row-omission fixture must exercise the accepted path"
    task_lens = {name: len(ids) for name, ids, _ in ro_record["_ar_tasks"]}
    seed = seed_usage(state=11, pass1=[
        unit(c, task_lens.get(c, 2), ro_predictions[c].get("tokens", 0),
             retry=ro_predictions[c].get("retry_input_tokens", 0))
        for c in ro_predictions])
    seed2 = seed_usage(state=11, pass1=[
        unit(name, task_lens.get(name, 2), p.get("tokens", 0),
             retry=p.get("retry_input_tokens", 0))
        for name, p in merged.items()])
    add("row_omission_fires", ro_record, ro_predictions,
        {"trace": trace([False, True, False, False, False]),
         "predictions": merged, "usage": py_usage(seed2)},
        seed=seed, runners={"row_omission": {"answers": answers}})

    # -- 7. identifier fallback fires ---------------------------------------
    record = {
        "fields": {"shop": {"type": "text"}},
        "_identifier_spelling_fallback": {
            "fields": {"shop": {"type": "text"}},
            "_ar_tasks": [task_triple("shop", 3)],
        },
    }
    original = {"value": "zzz", "valid": True, "complete": True,
                "failure_reason": "invalid_identifier_spelling", "tokens": 2}
    predictions = {"shop": dict(original)}
    alt_pred = {"value": "ZZZ", "valid": True, "complete": True}
    runners = {"identifier_fallback": {"answers": {
        "shop": {"tokens": 5, "retry_task_len": 0, "prediction": alt_pred}}}}
    seed = seed_usage(state=9, pass1=[unit("shop", 8, 2)])
    # merge_fallback (identifier_spelling.py:264-281): tokens 2+5=7,
    # retry = 0 + len(fallback task ids) = 3
    merged_shop = {**alt_pred, "identifier_spelling_fallback": True,
                   "identifier_spelling_attempt": original,
                   "score_representation": "native_json_scalar_fallback",
                   "tokens": 7, "retry_input_tokens": 3}
    seed2 = usage_seed(
        state_tokens=9, pass1=[unit("shop", 8, 2)],
        fallback=[{"raw_tokens": 5, "merged_tokens": 7,
                   "retry_input_tokens": 3, "attempt_retry_input_tokens": 0}])
    add("identifier_fallback_fires", record, predictions,
        {"trace": trace([False, False, True, False, False]),
         # the output/passes asymmetry: output_tokens folds the RAW 5,
         # passes folds the MERGED 7 (backend.py:1629-1643)
         "predictions": {"shop": merged_shop}, "usage": py_usage(seed2)},
        seed=seed, runners=runners)

    # -- 8. date supplement: fires, the runner throws, SWALLOWED -------------
    source_text = "The invoice is dated March 14th, 2025 and shipped April 2nd, 2025."
    source = ref["source_dates"].DateSource(source_text)
    dates = sorted(source.support)
    assert dates, "date fixture needs at least one unambiguous source date"
    supplement = {
        "source_text": source_text,
        "names": ["invoice_date"],
        "dated": {"_ar_tasks": [task_triple("invoice_date", 4)]},
        "date_eos": 248046,
    }
    record = {
        "fields": {"invoice_date": {"type": "date"}},
        "_date_supplement": supplement,
    }
    # the pass value is a string NOT in source.support -> selected
    predictions = {"invoice_date": {"value": "1999-01-01", "valid": True,
                                    "complete": True, "tokens": 3}}
    seed = seed_usage(state=13, pass1=[unit("invoice_date", 10, 3)])
    add("date_supplement_swallow", record, predictions,
        {"trace": trace([False, False, False, True, False],
                        errors=[None, None, None, "date boom", None],
                        swallowed=[False, False, False, True, False],
                        budgets=[None, None, None, 600000, None]),
         "predictions": predictions,  # swallowed: no merge, no accounting
         "usage": py_usage(seed)},
        seed=seed, runners={"date_supplement": {"throw": "date boom"}})

    # -- 9. date supplement: runner absent -> backend-unavailable swallow ----
    add("date_supplement_unavailable", record, predictions,
        {"trace": trace([False, False, False, True, False],
                        errors=[None, None, None,
                                "date-supplement runner is not available", None],
                        swallowed=[False, False, False, True, False],
                        budgets=[None, None, None, 600000, None]),
         "predictions": predictions, "usage": py_usage(seed)},
        seed=seed)

    # -- 10. date supplement: a supported value does not fire ----------------
    predictions_ok = {"invoice_date": {"value": dates[0], "valid": True,
                                       "complete": True, "tokens": 3}}
    add("date_supplement_supported", record, predictions_ok,
        {"trace": trace([False] * 5), "predictions": predictions_ok,
         "usage": py_usage(seed)},
        seed=seed,
        runners={"date_supplement": {"throw": "must not run"}})

    # -- 11. receipt totals fire: the qualifying fixture --------------------
    rec_e, pred_e, runners_e, expected_e = build_receipt_case(ref, ar_version)
    add("receipt_totals_fires", rec_e, pred_e, expected_e,
        seed=seed_usage(state=17, pass1=[unit("amount", 14, 10)]),
        runners=runners_e)

    # -- 12. receipt partial progress: the runner throws mid-flight ----------
    rec_p, pred_p, runners_p, exp_p = build_receipt_case(ref, ar_version,
                                                         partial=True)
    seed_p = seed_usage(state=17, pass1=[unit("amount", 14, 10)])
    add("receipt_partial_progress", rec_p, pred_p, exp_p,
        seed=seed_p, runners=runners_p)

    # -- 13. deadline clamp: the chain is admitted near its 600 s deadline --
    # Empty answers: annotate/merge no-op, but the dated task lengths still
    # count toward input_tokens (backend.py:1600) with zero output (:1632).
    seed_d = usage_seed(state_tokens=13, pass1=[unit("invoice_date", 10, 3)],
                        date=[unit("invoice_date", 4, 0)])
    add("deadline_clamp", record, predictions,
        {"trace": trace([False, False, False, True, False],
                        budgets=[None, None, None, 1000, None]),
         "predictions": predictions, "usage": py_usage(seed_d)},
        seed=seed, clock=[599_000], start_ms=0,
        runners={"date_supplement": {"answers": {}}})

    # -- 14. fixed order: one chain traces all five stages exactly once -----
    # Per-stage firing coverage: cases 2/6/7/8/11; here stage d fires with
    # empty answers and the trace pins the DAG order + each-once structure.
    add("once_each_order", record, predictions,
        {"trace": trace([False, False, False, True, False],
                        budgets=[None, None, None, 600000, None]),
         "predictions": predictions, "usage": py_usage(seed_d)},
        seed=seed,
        runners={"date_supplement": {"answers": {}}})
    return cases


def build_row_omission_fixture(ref: dict) -> tuple[dict, dict]:
    """The Wave-1 happy-path shape: one inventory parent, two children, the
    second child's value all-null (the conflict shape prepare() qualifies)."""
    labels = ["ALPHA", "BETA"]
    texts = ["alpha inc", None]
    record, predictions = ref["assemble"](labels, texts)
    return record, predictions


def build_receipt_case(ref: dict, ar_version: str,
                       partial: bool = False):
    """The receipt stage-e fixture: gen_receipt_totals' qualifying shape."""
    rt = ref["receipt_totals"]
    instr = "Sum of the receipt totals."
    src = ("Subtotal 12.50\nTax 2.00\nTotal 14.50\n\n"
           "Receipt 99\nRoom charge 5.00\nTotal 5.00\n")  # MULTI_SRC
    record: dict[str, Any] = {
        "fields": {"amount": {"type": "number", "instructions": instr}},
        "input": src,
        "_receipt_sum_fields": ["amount"],
    }
    predictions = {"amount": {"value": 99.0, "p_null": 0.5,
                              "decoder": ar_version, "tokens": 10,
                              "valid": True, "complete": True}}
    packet = rt.prepare_task(record, "amount")
    assert packet is not None, "receipt fixture must produce a packet"
    # one decision row per selector task (the gen_receipt_totals synth_rows
    # pattern): raw "true" parses as a boolean block decision; the row also
    # carries the decoder/confidence fields _selection_scores requires
    # (receipt_totals.py:444-481) so the joint-score gate can fire.
    decisions_runner = {}
    rows = {}
    progress_tasks = []
    progress_readings = []
    for task in packet["tasks"]:
        occ = task["occurrence_id"]
        row = receipt_row("true", tokens=2)
        row["decoder"] = ar_version
        row["confidence_method"] = "ar_sequence_probability"
        row["log_probability"] = -0.5
        row["confidence"] = math.exp(-0.5)
        rows[occ] = row
        decisions_runner[occ] = {"tokens": 2, "task_len": 6, "prediction": row}
        progress_tasks.append([occ, list(range(200, 206)), None])
        progress_readings.append({"tokens": 2, "value": True,
                                  "valid": True, "complete": True})
    runners = {"receipt_totals": {
        "fields": {"amount": decisions_runner},
        "progress": {"tasks": progress_tasks, "readings": progress_readings},
    }}
    if partial:
        # the runner throws after reporting one completed batch: the partial
        # progress counts (backend.py:1257-1261)
        runners["receipt_totals"] = {
            "fields": {"amount": decisions_runner},
            "progress": {"tasks": progress_tasks[:1],
                         "readings": progress_readings[:1]},
            "throw": "receipt boom",
        }
    # expected: the reference's update rule verbatim (backend.py:1268-1290)
    decisions = {occ: dict(row) for occ, row in rows.items()}
    checked = rt.validate_result(packet, decisions)
    expected_predictions = predictions
    prev = predictions["amount"]
    fired_update = (checked["valid"] and checked["value"] is not None
                    and bool(checked.get("selection_scores"))
                    and checked["value"] != prev["value"])
    if not fired_update:
        print(f"WARN: receipt update gate not fired "
              f"(valid={checked['valid']}, value={checked['value']!r}, "
              f"scores={bool(checked.get('selection_scores'))})",
              file=sys.stderr)
    elif not partial:
        expected_predictions = {**predictions, "amount": {
            "value": checked["value"],
            "valid": True,
            "complete": True,
            "decoder": "source_receipt_block_sum_v1",
            "span": None,
            "raw": checked["decimal_sum"],
            **checked["selection_scores"],
            "p_null": prev["p_null"],
            "p_null_method": "primary_numeric_ar_first_token_null_probability",
            "source_receipt_operands": [
                {key: item[key] for key in ("span", "printed")}
                for item in checked["operands"]
            ],
            "tokens": sum(answer["tokens"] for answer in decisions.values()),
        }}
    n_receipt = 1 if partial else len(packet["tasks"])
    seed_e = usage_seed(state_tokens=17, pass1=[unit("amount", 14, 10)],
                        receipt=[unit("", 6, 2)] * n_receipt)
    stages = ["null_recovery", "row_omission", "identifier_fallback",
              "date_supplement", "receipt_totals"]
    exp_trace = []
    for stage_name in stages:
        fires = stage_name == "receipt_totals"
        exp_trace.append({
            "stage": stage_name, "fired": fires,
            "swallowed": fires and partial,
            "error": "receipt boom" if (fires and partial) else None,
            "budget_ms": 600000 if fires else None,
        })
    expected = {"trace": exp_trace, "predictions": expected_predictions,
                "usage": py_usage(seed_e)}
    return record, predictions, runners, expected


# ---------------------------------------------------------------- rejection flip
# The boundary parity: the C++ battery calls server_extraction_context::
# parse_request on each body and compares the throw message (or the accept).
# Messages: reference literals (embedded.py / documents.py / api.py, pinned
# in mtmd-vision.h) + the two pydantic-native gates probed (2.14.1).

PNG_1PX = None  # built below (a valid 1x1 PNG, base64)


def minimal_png_b64() -> str:
    import base64
    import struct
    import zlib

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)  # 1x1 RGB
    raw = zlib.compress(b"\x00\xff\x00\x00")  # filter 0 + one green pixel
    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr)
           + chunk(b"IDAT", raw) + chunk(b"IEND", b""))
    return base64.b64encode(png).decode()


MINIMAL_PDF = None  # built below


def minimal_pdf_b64() -> str:
    import base64
    # validate_document checks the %PDF- magic + the byte limit only (the
    # raster gate is render-time, documents.py render()); a minimal file body
    # qualifies at the boundary.
    pdf = b"%PDF-1.4\n1 0 obj<</Type/Catalog>>endobj\ntrailer<</Root 1 0 R>>\n%%EOF\n"
    return base64.b64encode(pdf).decode()


def rejection_cases(ref: dict) -> list[dict[str, Any]]:
    png = minimal_png_b64()
    pdf = minimal_pdf_b64()
    cases: list[dict[str, Any]] = []

    def reject(name: str, body: dict, message: str, source: str) -> None:
        cases.append({"name": name, "body": body,
                      "reject": True, "message": message, "source": source})

    def accept(name: str, body: dict, source: str) -> None:
        cases.append({"name": name, "body": body,
                      "reject": False, "source": source})

    base = {"state": "text", "fields": {"a": {"type": "date"}}}

    # images: the before-validator shape/count gates run before coercion
    reject("images_non_array", {**base, "images": 5},
           "images must be an array", "embedded.py:128-131 (invalid_image)")
    reject("images_count_limit", {**base, "images": ["x"] * 5},
           "request exceeds the image count limit",
           "embedded.py:132-135 (too_many_images)")
    reject("images_bad_uri", {**base, "images": ["x"]},
           "image must be an embedded base64 data URI",
           "embedded.py normalize (strict) — mtmd-vision.h error::IMAGE_DATA_URI")
    reject("images_bad_b64", {**base, "images": [
        {"content_type": "image/png", "base64": "###"}]},
        "image base64 is malformed", "embedded.py — error::IMAGE_B64")
    reject("images_fields_not_strings", {**base, "images": [
        {"content_type": 5, "base64": "x"}]},
        "image fields must be strings", "embedded.py:60-61 — error::IMAGE_STRINGS")
    reject("images_rotation_domain", {**base, "images": [
        {"content_type": "image/png", "base64": png, "rotation": 45}]},
        "rotation must be 0, 90, 180 or 270 clockwise degrees",
        "api.py:62-66 — error::IMAGE_ROTATION")
    reject("images_keys_extra", {**base, "images": [
        {"content_type": "image/png", "base64": png, "extra": 1}]},
        "image object has invalid fields", "embedded.py:59 — error::IMAGE_FIELDS")
    reject("images_ctype", {**base, "images": [
        {"content_type": "image/tiff", "base64": png}]},
        "image content type is not supported", "embedded.py — error::IMAGE_CTYPE")

    # documents: per-item coercion precedes the pydantic max_length gate
    reject("documents_non_array", {**base, "documents": 5},
           "Input should be a valid tuple",
           "pydantic 2.14.1 tuple_type (probed verbatim)")
    reject("documents_count_limit", {**base, "documents": [
        {"content_type": "application/pdf", "base64": pdf}] * 5},
        "Tuple should have at most 4 items after validation, not 5",
        "pydantic 2.14.1 too_long (probed verbatim)")
    reject("documents_bad_uri", {**base, "documents": ["x"]},
           "document must be an embedded PDF data URI",
           "documents.py:31 — error::DOCUMENT_DATA_URI")
    reject("documents_ctype", {**base, "documents": [
        {"content_type": "image/png", "base64": pdf}]},
        "document content type must be application/pdf",
        "documents.py:41-44 — error::DOCUMENT_CTYPE")
    reject("documents_base64_not_string", {**base, "documents": [
        {"content_type": "application/pdf", "base64": 5}]},
        "document content type must be application/pdf",
        "documents.py:41-44 (the isinstance branch folds into DOCUMENT_CTYPE)")

    # the state rule: required exactly when no media is sent (api.py:140-142)
    reject("state_blank_no_media", {**base, "state": "  "},
           "state must be non-empty when no images are sent",
           "api.py:140-142 (empty_state)")

    # accepts: the boundary lets validated media and media-backed empty state
    # through (the serving gate is post_extraction, server-context.cpp)
    accept("images_valid_object", {**base, "images": [
        {"content_type": "image/png", "base64": png}]},
        "S12a validate_image on a minimal 1x1 PNG")
    accept("images_valid_uri", {**base, "images": [
        f"data:image/png;base64,{png}"]},
        "str branch: the strict data-URI form")
    accept("documents_valid", {**base, "documents": [
        {"content_type": "application/pdf", "base64": pdf}]},
        "S12a validate_document on a minimal %PDF- body")
    accept("state_empty_with_media", {**base, "state": "", "images": [
        {"content_type": "image/png", "base64": png}]},
        "api.py:140-142: media satisfies the state rule at the boundary")
    accept("rotation_explicit", {**base, "images": [
        {"content_type": "image/png", "base64": png, "rotation": 90}]},
        "api.py:52-70: the popped rotation is in the domain")
    return cases


# ---------------------------------------------------------------- output

def build_golden(ref_dir: Path) -> dict:
    ref = load_ref(ref_dir)
    golden: dict[str, Any] = {"sections": {}}
    sections = {
        "usage": usage_cases(),
        "caps": caps_cases(),
        "admission": admission_cases(),
        "gating_plan": gating_plan_cases(ref),
        "gating_apply": gating_apply_cases(ref),
        "dag": dag_cases(ref),
        "rejection": rejection_cases(ref),
    }
    for name, cases in sections.items():
        golden["sections"][name] = {"count": len(cases), "cases": cases}

    ref_files = ["backend.py", "batch_completion.py", "row_omission.py",
                 "receipt_totals.py", "identifier_spelling.py", "source_dates.py",
                 "schema.py", "embedded.py", "documents.py", "ar.py",
                 "__init__.py", "image_rows.py", "receipt_hybrid_inventory.py",
                 "native.py", "settings.py"]
    golden["provenance"] = {
        "generator": "tests/heuristics/gen_server_executor.py",
        "generator_sha256": sha256_file(HERE / "gen_server_executor.py"),
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "oracle": {
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "reference_sha256": {
            name: sha256_file(ref_dir / name)
            for name in ref_files if (ref_dir / name).exists()
        },
        "notes": ("pure reference modules are called as oracle; backend.py is "
                  "mirrored with line citations (not importable: LiteralString "
                  "needs py>=3.11); pydantic-native gate messages probed on "
                  "2.14.1 (see the rejection section sources)"),
    }
    return golden


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ref", default=DEFAULT_REF, type=Path)
    parser.add_argument("--out",
                        default=HERE.parent / "goldens" / "server-executor.json",
                        type=Path)
    args = parser.parse_args()
    ref_dir = args.ref.resolve()
    if not (ref_dir / "clairic_runtime").is_dir():
        print(f"error: {ref_dir} does not contain clairic_runtime/", file=sys.stderr)
        return 2
    golden = build_golden(ref_dir / "clairic_runtime")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(golden, indent=1, ensure_ascii=False) + "\n")
    total = sum(s["count"] for s in golden["sections"].values())
    print(f"wrote {args.out} ({total} cases; "
          + ", ".join(f"{k}={v['count']}" for k, v in golden["sections"].items()) + ")")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
