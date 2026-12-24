#!/usr/bin/env python3
"""G3 phase-2 (GEN-5 S7) goldens for the paladin integration chain.

The reference modules (clairic_runtime ar.py / schema.py / grounding.py /
image_rows.py / printed_temporal.py / printed_numbers.py / source_rows.py /
contracts.py) are the golden oracle, imported as the real package (the
package __init__ is light constants only; the heavy backend.py is NEVER
imported - house pattern: its constants/rules are mirrored below with cited
pins). Outputs are recorded into tests/goldens/server-extraction-integration.json;
tests/test-server-extraction-integration.cpp replays the battery against
tools/server/server-integration.{h,cpp} (the pinned contract) + the executor
+ the generative routing surface.

    python3 tests/heuristics/gen_server_extraction_integration.py \
        --ref /tmp/clairic-ref \
        [--out tests/goldens/server-extraction-integration.json]

--ref accepts either shape: the clairic_runtime package dir (the GEN-1
precedent's default) or its parent. The oracle load is FAIL-LOUD (house
lesson: a silent ImportError except hid a hallucinated import for a whole
run) - a dead oracle dies here with the real traceback, never degrades.

Battery composition (the GEN-5 S7 plan's seven sections; the decode seam is
SCRIPTED per fixture - the reference's decode is model-bound, the decode
entry itself is battery-verified with the model smoke; the house pattern is
the GEN-1 precedent's stage_runners section):

  - encode_fixtures: request JSON -> the routing split (head vs generated,
    server-extraction.cpp:62/:1314-1323) + answer_fields body order +
    typed-item presence + forecast expansion (zs.expand_forecasts,
    schema.py:182 - backend.py:50/:83) + the machine-built record shapes
    validated by the real zs.validate_fields (schema.py:394);
  - routing_fixtures: the 13-type field set + mixed requests -> which
    fields route head vs AR (the parse_request split), the cap dispatch
    (backend.py:997-1000), the score-token names (backend.py:962-967) and
    the fallback grammar (backend.py:795/:1006 via the precedent helper);
  - pass1_fixtures: scripted typed-item rows + scripted AR decode results ->
    merged predictions (gather order: tasks first, the typed item last -
    backend.py:1396-1415; the head-truncated drop, server-integration.cpp:
    2286-2293); the task answers are the precedent's scalar_result
    replication (backend.py:229-382) over the real ar/grounding/schema
    oracles with the run_chain ctx gating (server-integration.cpp:2222-
    2250);
  - stage_fixtures: repair contexts -> runner request capture (the GEN-4
    pattern: expected_requests in task order) + fold accounting (the null-
    recovery fold backend.py:1099-1115, the restamp server-executor.cpp:
    200-217, the identifier-fallback fold identifier_spelling.py:271-281);
  - assembly_fixtures: the normalize chain order (backend.py:1412-1414,
    the real printed_temporal/printed_numbers normalize_predictions),
    bounded + list assembly (source_rows.bounded_predictions :132 +
    schema.assemble_list_predictions :62, the construction gate schema.py:
    11), the query_fields merge + truncated flags (server-integration.cpp:
    2537-2662);
  - response_fixtures: the wire shape + usage numbers (compute_usage on the
    full seed, server-executor.cpp:272-358 mirroring backend.py:1584-1643;
    the head-readout 0-token contribution, native.py:470-504) + state_text
    + the quantile strip (server-integration.cpp:831-850);
  - error_fixtures: stage d/e swallow (traced, never silent -
    server-executor.cpp:1148-1153/:1320-1324), a/b/c propagate + the
    pass-1 seam propagation (server-generative-decode.h:355), the seam
    caller contracts (server-integration.cpp:2096-2106), the F3 length
    gate (backend.py:778-781) and the reject retirement (the generated
    types no longer 4xx - contracts.validate_public_fields over the real
    oracle).

Domain limits (meta records them; out-of-domain input is not recorded):
plan_request itself is vocab-bound (render_chat_template/encode/fill_task) -
the battery replays run_chain over FIXTURE-BUILT chain_plans; the parse-
request surface (server_extraction_context::parse_request) and the pure
record functions are model-free and pinned directly. The decode seam is
scripted per call order (decode_request carries no field name - the order
is the pin); the encode vocab is synthetic (instruction-subsequence ids
910+, filler below 900, the GEN-4 precedent); stub token ids ar_eos=500/
null=501/false=502; text-only records (media appears nowhere); the d/e
stage budgets are wall-clock (run_chain opts.now_ms = nullptr,
server-integration.cpp:2393; budget_ms_for server-executor.cpp:730-734) -
the golden records budget_ms null for fired d/e stages and the consumer
range-checks them instead of byte-comparing. Stage b's prepare gate past
its first line (server-row-omission.cpp:412-421) is list-structure
specific; no fixture carries a stage-b list trigger (the propagate
semantics are stage-agnostic, server-executor.h:120-122/:254).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from datetime import date
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
FUZZ_SEED = 20261218

# House reuse: the GEN-1 precedent generator's oracle-verified helpers -
# the scalar_result replication (backend.py:229-382), the fallback grammar
# (backend.py:795/:1006), the scripted decode-fact shape and the stub ids.
sys.path.insert(0, str(HERE))
import gen_server_extraction_generative as precedent  # noqa: E402

EOS_ID = precedent.EOS_ID        # 500
NULL_ID = precedent.NULL_ID      # 501
FALSE_ID = precedent.FALSE_ID    # 502

# The stub token_id table - two query contracts ride the one table: the
# integration path queries the symbolic "ar_eos" (server-integration.h:
# 236-238: "ar_eos" stop, "null" / "false" score ids - backend.py:964-
# 966); the generative repair runner queries the raw EOS string (ar.EOS,
# ar.py:9 = server-ar-schema.h:82 ar_eos - backend.py:1001), the
# precedent's table shape (gen_server_extraction_generative.py:1221).
TOKEN_IDS = {"ar_eos": EOS_ID, "<|im_end|>": EOS_ID,
             "null": NULL_ID, "false": FALSE_ID}

# ---------------------------------------------------------------- reference load

def load_ref(ref_dir: Path):
    """Import the real clairic_runtime package (ar.py uses relative
    imports; __init__ is light constants only). FAIL-LOUD: no except."""
    sys.path.insert(0, str(ref_dir.parent))
    import clairic_runtime.ar as ar  # noqa: PLC0415
    return ar


def load_ref_modules(ref_dir: Path):
    """The integration oracle imports. `import clairic_runtime.schema as zs`
    is the MODULE ALIAS (house precedent :137) - there is no symbol named
    `zs` inside schema.py. All light - the heavy backend.py is never
    imported; its rules are mirrored below with cited pins."""
    sys.path.insert(0, str(ref_dir.parent))
    import clairic_runtime.contracts as contracts        # noqa: PLC0415
    import clairic_runtime.grounding as grounding        # noqa: PLC0415
    import clairic_runtime.image_rows as image_rows      # noqa: PLC0415
    import clairic_runtime.printed_numbers as printed_numbers  # noqa: PLC0415
    import clairic_runtime.printed_temporal as printed_temporal  # noqa: PLC0415
    import clairic_runtime.schema as zs                  # noqa: PLC0415
    import clairic_runtime.source_rows as source_rows    # noqa: PLC0415
    from clairic_runtime import MAX_OUTPUT_TOKENS        # noqa: PLC0415
    return (contracts, grounding, image_rows, printed_numbers,
            printed_temporal, zs, source_rows, MAX_OUTPUT_TOKENS)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------- mirrors (cited pins)

# server-extraction.cpp:62 - the generated types; :1319-1323 - the routing
# decision (a list with items == "date" stays head; every other list and
# every generated type routes to the AR tasks; the head-only rejects retire).
GENERATED_TYPES = frozenset({"text", "number", "boolean", "enum", "object"})


def _head_list(spec: dict) -> bool:
    items = spec.get("items")
    return spec.get("type") == "list" and isinstance(items, str) and items == "date"


def route_split(fields: dict) -> tuple[list[str], list[str]]:
    """(head_names, generated_names) in body order - the parse_request split."""
    head: list[str] = []
    generated: list[str] = []
    for name, spec in fields.items():
        kind = spec.get("type")
        if kind in GENERATED_TYPES or (kind == "list" and not _head_list(spec)):
            generated.append(name)
        else:
            head.append(name)
    return head, generated


def cap_mirror(record: dict, name: str, max_output_tokens: int) -> int:
    """backend.py:997-1000 + image_rows.py:159-166 (the inventory path is
    dead on the battery's non-inventory specs - image_rows.is_inventory
    probed False): ordinary -> record['_ar_max_output_tokens'] when present
    else MAX_OUTPUT_TOKENS."""
    value = record.get("_ar_max_output_tokens")
    if value is not None:
        return int(value)
    return int(max_output_tokens)


def score_tokens_mirror(record: dict) -> list[str]:
    """backend.py:962-967 + server-integration.cpp:2138-2161: gates non-empty
    -> ["null", "false"], else ["null"] (the battery's domain: gates absent
    or non-empty; the empty-gates middle case is the precedent's)."""
    gates = record.get("_source_row_gates")
    if isinstance(gates, list) and len(gates) > 0:
        return ["null", "false"]
    return ["null"]


def compute_usage_mirror(state_tokens: int, pass1: list[dict], has_typed: bool,
                         typed_len: int, fallback: list[dict],
                         date_units: list[dict], receipt_units: list[dict]) -> dict:
    """server-executor.cpp:272-358 term for term (backend.py:1584-1643).
    pass1/fallback entries carry the mirrored account fields; text-only:
    no media, no cohort gating."""
    input_tokens = sum(u["input_length"] for u in pass1)
    if has_typed:
        input_tokens += typed_len
    input_tokens += sum(u.get("retry_input_tokens", 0) for u in pass1)
    input_tokens += sum(f["retry_input_tokens"] - f["attempt_retry_input_tokens"]
                        for f in fallback)
    input_tokens += sum(u["input_length"] for u in date_units)
    input_tokens += sum(u["input_length"] for u in receipt_units)
    input_work = (len(pass1) + (1 if has_typed else 0) + len(fallback)
                  + len(date_units) + len(receipt_units))
    image_tokens = 0  # text-only (backend.py:1613-1620: media absent)
    schema_tokens = max(0, input_tokens - (state_tokens + image_tokens) * input_work)
    output_tokens = (sum(u["tokens"] for u in pass1)
                     + sum(f["raw_tokens"] for f in fallback)
                     + sum(u["tokens"] for u in date_units)
                     + sum(u["tokens"] for u in receipt_units))
    passes = 1
    for u in pass1:
        passes = max(passes, u["tokens"])
    for f in fallback:
        passes = max(passes, f["merged_tokens"])
    for u in date_units:
        passes = max(passes, u["tokens"])
    for u in receipt_units:
        passes = max(passes, u["tokens"])
    return {
        "state_tokens": state_tokens,
        "image_tokens": image_tokens,
        "schema_tokens": schema_tokens,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "passes": passes,
    }


# backend.py:1099-1115 (the executor port server-executor.cpp:364-370):
# tokens fold unconditionally; retry_input_tokens is the repair task's own
# length.
def fold_null_recovery_mirror(original_tokens: int, alternative_tokens: int,
                              retry_task_len: int) -> tuple[int, int]:
    return original_tokens + alternative_tokens, retry_task_len


# identifier_spelling.py:271-281 (server-executor.cpp:372-379).
def fold_fallback_mirror(original_tokens: int, original_retry: int,
                         alternative_tokens: int, fallback_task_len: int) -> tuple[int, int]:
    return original_tokens + alternative_tokens, original_retry + fallback_task_len


# server-integration.cpp:831-850 (api.py:169-186): the "quantiles" key
# drops; "steps" recurse.
def strip_quantiles_mirror(answer: Any) -> Any:
    if not isinstance(answer, dict):
        return answer
    out: dict = {}
    for key, value in answer.items():
        if key == "quantiles":
            continue
        if key == "steps" and isinstance(value, list):
            out[key] = [strip_quantiles_mirror(step) for step in value]
        else:
            out[key] = value
    return out


# model.py:2984-3003 (the port server-integration.cpp:770): the parent
# carries the per-key step lists + the steps themselves; the step names
# leave the top level.
def merge_forecasts_mirror(predictions: dict, groups: dict) -> dict:
    merged = {
        name: prediction
        for name, prediction in predictions.items()
        if not any(name in names for names in groups.values())
    }
    for name, names in groups.items():
        steps = [predictions[step] for step in names]
        merged[name] = {
            key: [step[key] for step in steps]
            for key in ("value", "median", "p10", "p90")
        }
        merged[name]["steps"] = steps
    return merged


# The fixed DAG order (server-executor.h:109-116); every stage pushes one
# trace entry (server-executor.cpp:929/:963/:1056/:1158/:1350). budget_ms
# is null for a FIRED d/e stage (wall-clock - the consumer range-checks);
# 0 elsewhere (the event default, server-executor.h:426).
STAGE_NAMES = ["null_recovery", "row_omission", "identifier_fallback",
               "date_supplement", "receipt_totals"]


def trace_mirror(fired: set[str], swallowed: dict[str, str] | None = None) -> list[dict]:
    swallowed = swallowed or {}
    rows = []
    for name in STAGE_NAMES:
        is_fired = name in fired
        budget = None if (is_fired and name in ("date_supplement", "receipt_totals")) else 0
        rows.append({
            "stage": name,
            "fired": is_fired,
            "swallowed": is_fired and name in swallowed,
            "error": swallowed.get(name, ""),
            "budget_ms": budget,
        })
    return rows


# ---------------------------------------------------------------- fixture scaffolding

def machine_record(fields: dict, input_text: str,
                   ar_tasks: list | None = None,
                   meta_extra: dict | None = None,
                   extra: dict | None = None) -> dict:
    """A machine-built executor record (the GEN-4 precedent's shape): the
    annotation domain the chain reads (_meta.extraction_contract.fields -
    server-integration.cpp:2449-2451 reads it unguarded), the presence
    marker (integration cpp:1037 pattern), the task triples."""
    record: dict = {
        "fields": fields,
        "input": input_text,
        "_ar_source": True,
        "_meta": {"extraction_contract": {"fields": {}}, **(meta_extra or {})},
    }
    if ar_tasks is not None:
        record["_ar_tasks"] = ar_tasks
    if extra:
        record.update(extra)
    return record


def typed_prediction(value: Any, **extra: Any) -> dict:
    """A scripted typed (head-readout) prediction - the format_answers seam
    output domain (server-extraction.h:70)."""
    prediction = {
        "value": value,
        "valid": True,
        "complete": True,
        "tokens": 0,
        "decoder": "parallel-ar-json-scalar-v1",
        "span": None,
        "confidence": 0.9,
        "log_probability": -0.10536051565782628,
        "p_null": 0.1,
    }
    prediction.update(extra)
    return prediction


def task_descriptor(ar, spec: dict, name: str) -> dict:
    """The plan.tasks descriptor run_chain reads (name + grammar only -
    server-integration.cpp:2182-2186); the grammar is the fallback dumps
    (backend.py:795/:1006, the precedent helper)."""
    return {
        "name": name,
        "grammar": precedent._replicate_fallback_grammar(ar, spec),
        "inventory": False,
    }


def instruction_vocab(ar, input_text: str, input_ids: list[int]) -> dict:
    """The synthetic encode vocab: the input text + the three instruction
    texts (the surgery encodings, backend.py:1124/1136; the runner encodes
    them for the match) - the GEN-4 precedent's vocab shape."""
    return {
        input_text: input_ids,
        ar.EXTRACTION_INSTRUCTION: precedent.EXTRACTION_IDS,
        ar.COMPUTATION_INSTRUCTION: precedent.COMPUTATION_IDS,
        ar.RECOVERY_INSTRUCTION: precedent.RECOVERY_IDS,
    }


def seams_fixture(encode_vocab: dict, max_length: int = 0,
                  head_rows: list[float] | None = None,
                  head_predictions: dict | None = None,
                  head_truncated: bool = False,
                  selector_vocab: dict | None = None,
                  decode_script: list | None = None,
                  omit_head_seams: bool = False,
                  omit_decode: bool = False) -> dict:
    seams: dict = {
        "encode_vocab": encode_vocab,
        "token_ids": TOKEN_IDS,
        "max_length": max_length,
        "head_truncated": head_truncated,
        "decode_script": decode_script or [],
    }
    if head_rows is not None:
        seams["head_rows"] = head_rows
    if head_predictions is not None:
        seams["head_predictions"] = head_predictions
    if selector_vocab is not None:
        seams["selector_vocab"] = selector_vocab
    if omit_head_seams:
        seams["omit_head_seams"] = True
    if omit_decode:
        seams["omit_decode"] = True
    return seams


def build_plan(record: dict, tasks: list[dict], has_head: bool,
               head_tokens: list[int], head_span_types: list[int],
               state: str, answer_fields: list[list[str]],
               forecasts: dict | None = None,
               include_quantiles: bool = False,
               return_state_text: bool = False,
               admission_ms: int = 0) -> dict:
    return {
        "record": record,
        "tasks": tasks,
        "has_head": has_head,
        "head_tokens": head_tokens,
        "head_span_types": head_span_types,
        "head_request": {
            "state": state,
            "include_quantiles": include_quantiles,
            "return_state_text": return_state_text,
        },
        "forecasts": forecasts if forecasts is not None else {},
        "answer_fields": answer_fields,
        "admission_ms": admission_ms,
    }


def expected_task_answer(ar, grounding, zs, record: dict, name: str,
                         facts: dict, has_tasks: bool) -> dict:
    """The pass-1 task answer: the run_chain ctx gating (server-integration.cpp:
    2222-2250 - evidence when the grounding gate applies over the marker,
    provenance when the knowledge is not truthy, ctx.source = record input,
    the excluded id only with non-empty gates) over the precedent's
    scalar_result replication (backend.py:229-382)."""
    spec = record["fields"][name]
    case = {
        "text": facts["text"],
        "finish_type": "stop" if facts.get("finished_by_stop", True) else "end_of_turn",
        "matched": facts.get("matched_stop_token", EOS_ID),
        "completion_tokens": facts.get("completion_tokens", 1),
        "output_token_logprobs": facts.get("output_token_logprobs", []),
        "first_token_logprobs": facts.get("first_token_logprobs", []),
        "spec": spec,
        "source": record["input"],
        "evidence": ({"text": record["input"], "normalize_whitespace": True}
                     if has_tasks and grounding.applies(spec, None) else None),
        "provenance": ({"text": record["input"], "normalize_whitespace": True}
                       if has_tasks and not precedent._jtruthy(spec.get("knowledge"))
                       else None),
    }
    return precedent._replicate_assembly(ar, grounding, zs, case)


def expected_request(grammar: dict, prompt_ids: list[int], max_new_tokens: int,
                     token_ids: dict, score_names: list[str]) -> dict:
    """The captured decode request (server_generative_decode::decode_request -
    no field name; the capture order is the pin)."""
    return {
        "grammar": grammar,
        "prompt_tokens": prompt_ids,
        "max_new_tokens": max_new_tokens,
        "stop_token_ids": [token_ids["ar_eos"]],
        "score_ids": [token_ids[name] for name in score_names],
    }


def usage_for_case(state_tokens: int, record: dict, tasks_ids: list[list[int]],
                   task_units_tokens: list[int], has_head: bool,
                   head_tokens: list[int], fallback: list[dict] | None = None,
                   restamped: dict | None = None) -> dict:
    """The pass-1 usage seed mirror: input_length = the task id counts,
    tokens = the scalar envelope's completion tokens; the stage folds
    re-stamp by name (server-executor.cpp:200-217) when `restamped`
    carries the folded accounts."""
    pass1 = []
    for i, ids in enumerate(tasks_ids):
        unit = {"name": None, "input_length": len(ids),
                "tokens": task_units_tokens[i], "retry_input_tokens": 0}
        pass1.append(unit)
    if restamped:
        for unit in pass1:
            pass1_units = restamped
    # the restamp targeting is by name; the callers pass names via tasks_ids
    # order - handled inline by the sections below.
    return compute_usage_mirror(state_tokens, pass1, has_head,
                                len(head_tokens), fallback or [], [], [])


# ---------------------------------------------------------------- sections

def encode_fixtures(ar, grounding, image_rows, printed_numbers,
                    printed_temporal, zs, source_rows, contracts,
                    max_output_tokens) -> list[dict]:
    cases = []

    # e1: the routing split + answer_fields body order (the head-only
    # rejects retire here - the generated types ROUTE, server-extraction.cpp:
    # 1314-1323).
    body = {
        "state": "Invoice total 42 due",
        "fields": {
            "when": {"type": "date"},
            "note": {"type": "text"},
            "total": {"type": "number"},
            "days": {"type": "list", "items": "date", "max_items": 2},
        },
    }
    contracts.validate_public_fields(body["fields"])  # the real oracle: the body is in-domain
    head, generated = route_split(body["fields"])
    cases.append({
        "name": "e1_split_and_answer_fields",
        "note": ("the parse_request split: head reads date + the date list; "
                 "text/number route to the AR tasks; answer_fields = every "
                 "body field as (name, type) in body order (evolution (h), "
                 "server-integration.cpp:1011+)."),
        "body": body,
        "expected": {
            "head_names": head,
            "generated_names": generated,
            "answer_fields": [[name, spec["type"]] for name, spec in body["fields"].items()],
        },
    })

    # e2: typed-item presence - a head field routes the typed item, a
    # generated field an AR task; the chain replays over the fixture-built
    # plan (the head_read seam receives the plan's head tokens).
    fields = {"when": {"type": "date"}, "note": {"type": "text"}}
    record = machine_record(fields, "Some note here",
                            ar_tasks=[["note", [100, 101, 102], None]])
    note_facts = precedent._decode_facts(
        '"Some note"', completion_tokens=3,
        output_logprobs=[[-0.4, 600]],
        first_logprobs=[[-0.6931471805599453, NULL_ID]])
    note_pred = expected_task_answer(ar, grounding, zs, record, "note",
                                     note_facts, has_tasks=True)
    typed_when = typed_prediction("2026-01-05")
    state_tokens = 2  # the vocab maps the input to [900, 901]
    usage = compute_usage_mirror(
        state_tokens,
        [{"name": "note", "input_length": 3, "tokens": 3, "retry_input_tokens": 0}],
        True, 2, [], [], [])
    cases.append({
        "name": "e2_typed_item_presence",
        "note": ("has_head routes the typed item (head_read receives the "
                 "plan's head_tokens/head_span_types - server-integration.cpp:"
                 "2280-2285); the merge is typed-base + task assignment "
                 "(backend.py:1407-1411)."),
        "plan": build_plan(record, [task_descriptor(ar, fields["note"], "note")],
                           True, [400, 401], [1], "Some note here",
                           [["when", "date"], ["note", "text"]]),
        "seams": seams_fixture(
            instruction_vocab(ar, "Some note here", [900, 901]),
            head_rows=[0.5, 0.25], head_predictions={"when": typed_when},
            decode_script=[note_facts]),
        "expected": {
            "decode_requests": [expected_request(
                task_descriptor(ar, fields["note"], "note")["grammar"],
                [100, 101, 102], cap_mirror(record, "note", max_output_tokens),
                TOKEN_IDS, score_tokens_mirror(record))],
            "head_calls": [{"prompt_tokens": [400, 401], "span_types": [1]}],
            "seam_kinds": ["decode", "head_read", "format_answers"],
            "response": {
                "answers": {
                    "when": {"type": "date", **typed_when},
                    "note": {"type": "text", **note_pred},
                },
                "truncated": False,
                "usage": usage,
            },
            "trace": trace_mirror(set()),
        },
    })

    # e3: forecast expansion - zs.expand_forecasts (schema.py:182;
    # backend.py:50/:83) over the real oracle; the merge (model.py:2984) +
    # the quantile strip (server-integration.cpp:831-850).
    forecast_spec = {"type": "forecast", "min": 0, "max": 10, "horizon": 2,
                     "interval": "day", "instructions": "Units sold.\n"}
    expanded, groups = zs.expand_forecasts({"sales": forecast_spec})
    step1 = typed_prediction(3.5, median=3.5, p10=1.0, p90=6.0,
                             quantiles={"p10": 1.0, "p90": 6.0})
    step2 = typed_prediction(4.5, median=4.5, p10=1.5, p90=7.0,
                             quantiles={"p10": 1.5, "p90": 7.0})
    merged = merge_forecasts_mirror({"sales.1": step1, "sales.2": step2}, groups)
    answer_sales = strip_quantiles_mirror({"type": "forecast", **merged["sales"]})
    usage = compute_usage_mirror(2, [], True, 3, [], [], [])
    cases.append({
        "name": "e3_forecast_expansion",
        "note": ("zs.expand_forecasts turns the forecast into estimate steps "
                 "+ the groups; the chain merges the step predictions "
                 "(model.py:2984) and the wire tail strips the quantiles "
                 "when include_quantiles is false (api.py:169-186)."),
        "body": {"state": "Units sold.", "fields": {"sales": forecast_spec}},
        "expected_oracle": {
            "expanded_names": list(expanded),
            "groups": groups,
        },
        "plan": build_plan(
            machine_record(expanded, "Units sold."), [], True, [410, 411, 412],
            [1, 1, 1], "Units sold.", [["sales", "forecast"]],
            forecasts=groups),
        "seams": seams_fixture(
            instruction_vocab(ar, "Units sold.", [900, 901]),
            head_rows=[0.1, 0.2, 0.3],
            head_predictions={"sales.1": step1, "sales.2": step2}),
        "expected": {
            "decode_requests": [],
            "head_calls": [{"prompt_tokens": [410, 411, 412],
                            "span_types": [1, 1, 1]}],
            "seam_kinds": ["head_read", "format_answers"],
            "response": {"answers": {"sales": answer_sales},
                         "truncated": False, "usage": usage},
            "trace": trace_mirror(set()),
        },
    })

    # e4: the machine-built record shapes pass the real record-side
    # validator (zs.validate_fields, schema.py:394; the C++ port
    # extraction_validate_fields, server-extraction.h:47-52).
    record_fields = {
        "when": {"type": "date"},
        "note": {"type": "text"},
        "total": {"type": "number"},
        "days": {"type": "list", "items": "date", "max_items": 2},
        "days.item1": {"type": "date"},
        "days.item2": {"type": "date"},
    }
    zs.validate_fields(record_fields)  # fail-loud: the fixture record is in-domain
    cases.append({
        "name": "e4_record_validation",
        "note": ("the record-side validator (backend.py:91) accepts the "
                 "machine-built shapes both sides build; the C++ consumer "
                 "runs the shared port over the golden record fields."),
        "record_fields": record_fields,
        "expected": {"validated": True},
    })
    return cases


def routing_fixtures(ar, grounding, image_rows, printed_numbers,
                     printed_temporal, zs, source_rows, contracts,
                     max_output_tokens) -> list[dict]:
    cases = []

    # r1: the 13-type field set - one field per API type; the split is the
    # head 8 (date/time/datetime/duration/estimate/list-of-date/compute/
    # forecast) vs the generated 5 (number/text/boolean/enum/object).
    thirteen = {
        "when": {"type": "date"},
        "at": {"type": "time"},
        "stamp": {"type": "datetime"},
        "total": {"type": "number"},
        "span": {"type": "duration", "unit": "days"},
        "estimate": {"type": "estimate", "min": 0, "max": 10},
        "days": {"type": "list", "items": "date", "max_items": 2},
        "note": {"type": "text"},
        "flag": {"type": "boolean"},
        "choice": {"type": "enum", "enum": ["a", "b"]},
        "obj": {"type": "object", "properties": {"x": {"type": "number"}}},
        "ratio": {"type": "compute", "decimals": 1},
        "sales": {"type": "forecast", "min": 0, "max": 10, "horizon": 2,
                  "interval": "day"},
    }
    contracts.validate_public_fields(thirteen)  # the real oracle: in-domain
    head, generated = route_split(thirteen)
    cases.append({
        "name": "r1_thirteen_type_set",
        "note": ("one field per API type: the generated set (server-extraction."
                 "cpp:62) + every non-date list route; the head-only rejects "
                 "retire (the types answer, they no longer 4xx)."),
        "body": {"state": "Text with a number 42.", "fields": thirteen},
        "expected": {
            "head_names": head,
            "generated_names": generated,
        },
    })

    # r2: the cap dispatch (backend.py:997-1000) - ordinary 256 vs the
    # record's _ar_max_output_tokens (the receipt selector's 8, backend.py:
    # 1220).
    plain_record = machine_record({"total": {"type": "number"}}, "Total 42 due",
                                  ar_tasks=[["total", [100, 101], None]])
    receipt_record = machine_record(
        {"total": {"type": "number"}}, "Total 42 due",
        ar_tasks=[["total", [100, 101], None]],
        extra={"_ar_max_output_tokens": 8})
    cases.append({
        "name": "r2_cap_dispatch",
        "note": ("ar_cap_for: ordinary -> 256 (MAX_OUTPUT_TOKENS, __init__.py:"
                 "4); the record's _ar_max_output_tokens (the receipt "
                 "selector's 8, backend.py:1220) when present."),
        "caps": [
            {"record": plain_record, "name": "total",
             "expected": cap_mirror(plain_record, "total", max_output_tokens)},
            {"record": receipt_record, "name": "total",
             "expected": cap_mirror(receipt_record, "total", max_output_tokens)},
        ],
    })

    # r3: the score-token names (backend.py:962-967) + the fallback grammar
    # (backend.py:795/:1006).
    gated_record = machine_record(
        {"total": {"type": "number"}, "vendor": {"type": "text"}},
        "Total 5 at Vendor",
        ar_tasks=[["total", [110, 111], None], ["vendor", [120, 121], None]],
        extra={"_source_row_gates": ["vendor"]})
    ungated_record = machine_record({"total": {"type": "number"}}, "Total 5",
                                    ar_tasks=[["total", [110, 111], None]])
    text_spec = {"type": "text"}
    cases.append({
        "name": "r3_score_tokens_and_grammar",
        "note": ("ar_score_tokens: gates non-empty -> ['null', 'false'] "
                 "(backend.py:963-966), else ['null']; the fallback grammar "
                 "is the ar.schema dumps (the precedent's verbatim helper)."),
        "scores": [
            {"record": ungated_record, "expected": score_tokens_mirror(ungated_record)},
            {"record": gated_record, "expected": score_tokens_mirror(gated_record)},
        ],
        "grammar": {"spec": text_spec,
                    "expected": precedent._replicate_fallback_grammar(ar, text_spec)},
    })
    return cases


def pass1_fixtures(ar, grounding, image_rows, printed_numbers,
                   printed_temporal, zs, source_rows, contracts,
                   max_output_tokens) -> list[dict]:
    cases = []

    # p1: two AR tasks - the decode capture order is the task order (the
    # launch order mirrors the reference, backend.py:1397-1403); no head.
    fields = {"note": {"type": "text"}, "total": {"type": "number"}}
    record = machine_record(fields, "note ok, total 42",
                            ar_tasks=[["note", [100, 101, 102], None],
                                      ["total", [110, 111, 112], None]])
    note_facts = precedent._decode_facts(
        '"note ok"', completion_tokens=2,
        output_logprobs=[[-0.4, 600], [-0.3, 601]],
        first_logprobs=[[-0.6931471805599453, NULL_ID]])
    total_facts = precedent._decode_facts(
        "42", completion_tokens=1,
        output_logprobs=[[-0.4, 600]],
        first_logprobs=[[-0.6931471805599453, NULL_ID]])
    note_pred = expected_task_answer(ar, grounding, zs, record, "note",
                                     note_facts, has_tasks=True)
    total_pred = expected_task_answer(ar, grounding, zs, record, "total",
                                      total_facts, has_tasks=True)
    usage = compute_usage_mirror(
        3, [{"name": "note", "input_length": 3, "tokens": 2, "retry_input_tokens": 0},
            {"name": "total", "input_length": 3, "tokens": 1, "retry_input_tokens": 0}],
        False, 0, [], [], [])
    cap = cap_mirror(record, "note", max_output_tokens)
    tasks = [task_descriptor(ar, fields["note"], "note"),
             task_descriptor(ar, fields["total"], "total")]
    cases.append({
        "name": "p1_gather_order_task_outputs",
        "note": ("the decode capture order is the task order (the reference's "
                 "launch order, backend.py:1397-1403); the answers are the "
                 "scalar_result replication per task."),
        "plan": build_plan(record, tasks, False, [], [], "note ok, total 42",
                           [["note", "text"], ["total", "number"]]),
        "seams": seams_fixture(
            instruction_vocab(ar, "note ok, total 42", [900, 901, 902]),
            decode_script=[note_facts, total_facts]),
        "expected": {
            "decode_requests": [
                expected_request(tasks[0]["grammar"], [100, 101, 102], cap,
                                 TOKEN_IDS, score_tokens_mirror(record)),
                expected_request(tasks[1]["grammar"], [110, 111, 112], cap,
                                 TOKEN_IDS, score_tokens_mirror(record)),
            ],
            "seam_kinds": ["decode", "decode"],
            "response": {
                "answers": {"note": {"type": "text", **note_pred},
                            "total": {"type": "number", **total_pred}},
                "truncated": False,
                "usage": usage,
            },
            "trace": trace_mirror(set()),
        },
    })

    # p2: typed base + task assignment - the typed predictions are the
    # merge base, the task outputs assign in order (backend.py:1407-1411);
    # the capture order pins tasks-first / typed-last.
    fields2 = {"when": {"type": "date"}, "note": {"type": "text"}}
    record2 = machine_record(fields2, "Some note here",
                             ar_tasks=[["note", [130, 131], None]])
    note_facts2 = precedent._decode_facts(
        '"Some note"', completion_tokens=2,
        output_logprobs=[[-0.4, 600]],
        first_logprobs=[[-0.6931471805599453, NULL_ID]])
    note_pred2 = expected_task_answer(ar, grounding, zs, record2, "note",
                                      note_facts2, has_tasks=True)
    typed_when2 = typed_prediction("2026-01-05")
    usage2 = compute_usage_mirror(
        2, [{"name": "note", "input_length": 2, "tokens": 2, "retry_input_tokens": 0}],
        True, 2, [], [], [])
    tasks2 = [task_descriptor(ar, fields2["note"], "note")]
    cases.append({
        "name": "p2_typed_base_merge",
        "note": ("the typed item is the base when present; the task outputs "
                 "assign in order (routing keeps the name sets disjoint, "
                 "server-integration.cpp:2276-2297); the head_read runs "
                 "AFTER the task decodes (the gather order)."),
        "plan": build_plan(record2, tasks2, True, [420, 421], [1],
                           "Some note here", [["when", "date"], ["note", "text"]]),
        "seams": seams_fixture(
            instruction_vocab(ar, "Some note here", [900, 901]),
            head_rows=[0.5], head_predictions={"when": typed_when2},
            decode_script=[note_facts2]),
        "expected": {
            "decode_requests": [expected_request(
                tasks2[0]["grammar"], [130, 131],
                cap_mirror(record2, "note", max_output_tokens), TOKEN_IDS,
                score_tokens_mirror(record2))],
            "head_calls": [{"prompt_tokens": [420, 421], "span_types": [1]}],
            "seam_kinds": ["decode", "head_read", "format_answers"],
            "response": {
                "answers": {"when": {"type": "date", **typed_when2},
                            "note": {"type": "text", **note_pred2}},
                "truncated": False,
                "usage": usage2,
            },
            "trace": trace_mirror(set()),
        },
    })

    # p3: the head-readout's own truncation never reaches the full-chain
    # response (server-integration.cpp:2286-2293: pin 11's truncated is
    # the tail scans alone).
    fields3 = {"when": {"type": "date"}, "note": {"type": "text"}}
    record3 = machine_record(fields3, "Some note here",
                             ar_tasks=[["note", [140, 141], None]])
    note_facts3 = precedent._decode_facts(
        '"Some note"', completion_tokens=1,
        output_logprobs=[[-0.4, 600]],
        first_logprobs=[[-0.6931471805599453, NULL_ID]])
    note_pred3 = expected_task_answer(ar, grounding, zs, record3, "note",
                                      note_facts3, has_tasks=True)
    typed_when3 = typed_prediction("2026-01-05")
    usage3 = compute_usage_mirror(
        2, [{"name": "note", "input_length": 2, "tokens": 1, "retry_input_tokens": 0}],
        True, 1, [], [], [])
    tasks3 = [task_descriptor(ar, fields3["note"], "note")]
    cases.append({
        "name": "p3_head_truncated_dropped",
        "note": ("the format_answers seam reports truncation by-ref; the "
                 "reference's typed path drops it (the head-only handler's "
                 "flag belongs to its own serving path, backend.py:1398-1408 "
                 "-> :1623)."),
        "plan": build_plan(record3, tasks3, True, [430], [1], "Some note here",
                           [["when", "date"], ["note", "text"]]),
        "seams": seams_fixture(
            instruction_vocab(ar, "Some note here", [900, 901]),
            head_rows=[0.5], head_predictions={"when": typed_when3},
            head_truncated=True, decode_script=[note_facts3]),
        "expected": {
            "decode_requests": [expected_request(
                tasks3[0]["grammar"], [140, 141],
                cap_mirror(record3, "note", max_output_tokens), TOKEN_IDS,
                score_tokens_mirror(record3))],
            "head_calls": [{"prompt_tokens": [430], "span_types": [1]}],
            "seam_kinds": ["decode", "head_read", "format_answers"],
            "response": {
                "answers": {"when": {"type": "date", **typed_when3},
                            "note": {"type": "text", **note_pred3}},
                "truncated": False,
                "usage": usage3,
            },
            "trace": trace_mirror(set()),
        },
    })
    return cases


def stage_fixtures(ar, grounding, image_rows, printed_numbers,
                   printed_temporal, zs, source_rows, contracts,
                   max_output_tokens) -> list[dict]:
    cases = []

    # s1: stage a fires (a valid-null prediction), the recovery qualifies
    # (grounding literal), the fold accounts (backend.py:1099-1115) and the
    # restamp feeds the usage (server-executor.cpp:200-217). The surgery:
    # the task ids embed the extraction-instruction subsequence
    # (EXTRACTION_IDS at 0 - the precedent's embed domain) -> the unique
    # match replaces it with the computation instruction, and the
    # post-surgery prompt feeds the recovery decode.
    fields = {"note": {"type": "text"}}
    record = machine_record(fields, "Some note here",
                            ar_tasks=[["note", [910, 911, 912, 900, 901], None]])
    pass1_facts = precedent._decode_facts(
        "null", completion_tokens=3,
        output_logprobs=[[-0.4, 600]],
        first_logprobs=[[-0.6931471805599453, NULL_ID]])
    recovery_facts = precedent._decode_facts(
        '"Some note"', completion_tokens=5,
        output_logprobs=[[-0.4, 600], [-0.3, 601]],
        first_logprobs=[[-0.6931471805599453, NULL_ID]])
    alt = expected_task_answer(ar, grounding, zs, record, "note",
                               recovery_facts, has_tasks=True)
    # the fold's retry term: the repair task's own length - the
    # post-surgery prompt [920, 921, 900, 901].
    folded_tokens, folded_retry = fold_null_recovery_mirror(3, 5, 4)
    merged = dict(alt)
    merged["null_recovered"] = True
    merged["tokens"] = folded_tokens
    merged["retry_input_tokens"] = folded_retry
    usage = compute_usage_mirror(
        2, [{"name": "note", "input_length": 5, "tokens": folded_tokens,
             "retry_input_tokens": folded_retry}],
        False, 0, [], [], [])
    grammar = task_descriptor(ar, fields["note"], "note")["grammar"]
    cap = cap_mirror(record, "note", max_output_tokens)
    scores = score_tokens_mirror(record)
    request = expected_request(grammar, [910, 911, 912, 900, 901], cap,
                               TOKEN_IDS, scores)
    # the surgery's post-match prompt: COMPUTATION_IDS + the input tail.
    recovery_request = expected_request(grammar, [920, 921, 900, 901], cap,
                                        TOKEN_IDS, scores)
    cases.append({
        "name": "s1_null_recovery_fold",
        "note": ("the stage-a trigger (valid-null prediction, server-executor."
                 "cpp:785-796); the repair instruction is 'computation' "
                 "(the record carries the source marker, :849-859); the "
                 "surgery replaces the embedded extraction subsequence "
                 "(backend.py:1139-1150); the fold replaces the prediction "
                 "(the alternative qualifies via the grounding literal, "
                 ":910-918) and folds the tokens; the restamp feeds the "
                 "usage."),
        "plan": build_plan(record, [task_descriptor(ar, fields["note"], "note")],
                           False, [], [], "Some note here", [["note", "text"]]),
        "seams": seams_fixture(
            instruction_vocab(ar, "Some note here", [900, 901]),
            max_length=4096,
            decode_script=[pass1_facts, recovery_facts]),
        "expected": {
            "decode_requests": [request, recovery_request],
            "seam_kinds": ["decode", "decode"],
            "response": {
                "answers": {"note": {"type": "text", **merged}},
                "truncated": False,
                "usage": usage,
            },
            "trace": trace_mirror({"null_recovery"}),
        },
    })

    # s2: stage c fires (the scripted typed prediction carries the
    # identifier-spelling failure reason), the fallback record's selected
    # task decodes, the merge_fallback fold accounts
    # (identifier_spelling.py:265-281).
    record = machine_record(
        {"vendor": {"type": "date"}}, "Vendor: Gamma",
        extra={"_identifier_spelling_fallback": {
            "input": "Vendor: Gamma",
            "fields": {"vendor": {"type": "text"}},
            "_ar_source": True,
            "_ar_tasks": [["vendor", [300, 301], None]],
        }})
    typed_vendor = {"value": None, "valid": False, "complete": False,
                    "tokens": 7, "decoder": "parallel-ar-json-scalar-v1",
                    "span": None, "confidence": 0.0, "p_null": 0.9,
                    "failure_reason": "invalid_identifier_spelling"}
    fallback_facts = precedent._decode_facts(
        '"Gamma"', completion_tokens=4,
        output_logprobs=[[-0.5, 600]],
        first_logprobs=[[-0.6931471805599453, NULL_ID]])
    alt = precedent._replicate_assembly(ar, grounding, zs, {
        "text": '"Gamma"',
        "finish_type": "stop",
        "matched": EOS_ID,
        "completion_tokens": 4,
        "output_token_logprobs": [[-0.5, 600]],
        "first_token_logprobs": [[-0.6931471805599453, NULL_ID]],
        "spec": {"type": "text"},
        "source": "Vendor: Gamma",
        "evidence": {"text": "Vendor: Gamma", "normalize_whitespace": True},
        "provenance": {"text": "Vendor: Gamma", "normalize_whitespace": True},
    })
    folded_tokens, folded_retry = fold_fallback_mirror(7, 0, 4, 2)
    merged = dict(alt)
    merged["identifier_spelling_fallback"] = True
    merged["identifier_spelling_attempt"] = typed_vendor
    merged["score_representation"] = "native_json_scalar_fallback"
    merged["tokens"] = folded_tokens
    merged["retry_input_tokens"] = folded_retry
    usage = compute_usage_mirror(
        3, [], True, 1,
        [{"raw_tokens": 4, "merged_tokens": folded_tokens,
          "retry_input_tokens": folded_retry, "attempt_retry_input_tokens": 0}],
        [], [])
    fallback_grammar = precedent._replicate_fallback_grammar(ar, {"type": "text"})
    cases.append({
        "name": "s2_identifier_fallback_merge",
        "note": ("the stage-c selection (failure_reason, server-executor.cpp:"
                 "972-982); the fallback record's selected task decodes "
                 "(no surgery, backend.py:1415-1420); the merge stamps the "
                 "attempt + the folded account pair; the typed prediction "
                 "is scripted (the seam's domain - the text-only pass-1 "
                 "never produces the reason itself, server-integration.cpp:"
                 "2300-2305)."),
        "plan": build_plan(record, [], True, [440], [1], "Vendor: Gamma",
                           [["vendor", "date"]]),
        "seams": seams_fixture(
            instruction_vocab(ar, "Vendor: Gamma", [900, 901, 902]),
            head_rows=[0.5], head_predictions={"vendor": typed_vendor},
            decode_script=[fallback_facts]),
        "expected": {
            "decode_requests": [expected_request(
                fallback_grammar, [300, 301], 256, TOKEN_IDS, ["null"])],
            "head_calls": [{"prompt_tokens": [440], "span_types": [1]}],
            "seam_kinds": ["head_read", "format_answers", "decode"],
            "response": {
                "answers": {"vendor": {"type": "date", **merged}},
                "truncated": False,
                "usage": usage,
            },
            "trace": trace_mirror({"identifier_fallback"}),
        },
    })

    # s3: stage e fires on the sum-field record; the prediction fails the
    # decoder/value gate (server-executor.cpp:1204-1215 - a text value is
    # not int/float), the prepared list stays empty and the runner is a
    # no-op: fired, never swallowed.
    fields = {"total": {"type": "text"}}
    record = machine_record(fields, "Total 42.50 due",
                            ar_tasks=[["total", [150, 151], None]],
                            extra={"_receipt_sum_fields": ["total"]})
    total_facts = precedent._decode_facts(
        '"42.50"', completion_tokens=2,
        output_logprobs=[[-0.4, 600], [-0.3, 601]],
        first_logprobs=[[-0.6931471805599453, NULL_ID]])
    total_pred = expected_task_answer(ar, grounding, zs, record, "total",
                                      total_facts, has_tasks=True)
    usage = compute_usage_mirror(
        3, [{"name": "total", "input_length": 2, "tokens": 2,
             "retry_input_tokens": 0}],
        False, 0, [], [], [])
    cases.append({
        "name": "s3_receipt_gate_noop",
        "note": ("stage e fires on the record's _receipt_sum_fields "
                 "(server-executor.cpp:1167-1171); the pass-1 text value "
                 "fails the numeric/decoder gate -> the prepared list is "
                 "empty -> the runner decodes nothing (the selector_encode "
                 "seam stays uncalled)."),
        "plan": build_plan(record, [task_descriptor(ar, fields["total"], "total")],
                           False, [], [], "Total 42.50 due", [["total", "text"]]),
        "seams": seams_fixture(
            instruction_vocab(ar, "Total 42.50 due", [900, 901, 902]),
            selector_vocab={}, decode_script=[total_facts]),
        "expected": {
            "decode_requests": [expected_request(
                task_descriptor(ar, fields["total"], "total")["grammar"],
                [150, 151], cap_mirror(record, "total", max_output_tokens),
                TOKEN_IDS, score_tokens_mirror(record))],
            "seam_kinds": ["decode"],
            "response": {
                "answers": {"total": {"type": "text", **total_pred}},
                "truncated": False,
                "usage": usage,
            },
            "trace": trace_mirror({"receipt_totals"}),
        },
    })
    return cases


def assembly_fixtures(ar, grounding, image_rows, printed_numbers,
                      printed_temporal, zs, source_rows, contracts,
                      max_output_tokens) -> list[dict]:
    cases = []

    # a1: the normalize chain - the temporal leg first, the numbers leg
    # second (backend.py:1412-1414), both over the REAL oracle functions;
    # the order is observable through the chained oracle output.
    fields = {"when": {"type": "date"}, "total": {"type": "text"}}
    record = machine_record(
        fields, "Invoice total 42.50 due",
        ar_tasks=[["total", [160, 161], None]],
        meta_extra={"printed_temporal": {"when": "date"},
                    "printed_numbers": {"total": {"scalar": {"type": "number"}}}})
    typed_when = typed_prediction("2026-1-5")
    total_facts = precedent._decode_facts(
        '"42.50"', completion_tokens=2,
        output_logprobs=[[-0.4, 600], [-0.3, 601]],
        first_logprobs=[[-0.6931471805599453, NULL_ID]])
    total_pred = expected_task_answer(ar, grounding, zs, record, "total",
                                      total_facts, has_tasks=True)
    predictions = {"when": typed_when, "total": total_pred}
    after_temporal = printed_temporal.normalize_predictions(record, predictions)
    after_numbers = printed_numbers.normalize_predictions(record, after_temporal)
    usage = compute_usage_mirror(
        3, [{"name": "total", "input_length": 2, "tokens": 2,
             "retry_input_tokens": 0}],
        True, 1, [], [], [])
    tasks = [task_descriptor(ar, fields["total"], "total")]
    cases.append({
        "name": "a1_normalize_chain_order",
        "note": ("printed_temporal -> printed_numbers (backend.py:1412-1414, "
                 "GEN-4 pin 1: post-gather, integration territory); the "
                 "expected predictions are the real oracle calls chained in "
                 "the reference order - but the order is NOT observable "
                 "through fixtures: printed_temporal keys only source_only "
                 "date fields (printed_temporal.py:120-143) and printed_"
                 "numbers only number/payment fields (printed_numbers.py:"
                 "131-195), disjoint by field type, so a swapped chain is "
                 "mutation-green; the committed order matches the reference "
                 "(run_chain's normalize pair: printed_temporal then pn) and "
                 "is pinned by reading, not by fixture."),
        "plan": build_plan(record, tasks, True, [450], [1],
                           "Invoice total 42.50 due",
                           [["when", "date"], ["total", "text"]]),
        "seams": seams_fixture(
            instruction_vocab(ar, "Invoice total 42.50 due", [900, 901, 902]),
            head_rows=[0.5], head_predictions={"when": typed_when},
            decode_script=[total_facts]),
        "expected": {
            "decode_requests": [expected_request(
                tasks[0]["grammar"], [160, 161],
                cap_mirror(record, "total", max_output_tokens), TOKEN_IDS,
                score_tokens_mirror(record))],
            "head_calls": [{"prompt_tokens": [450], "span_types": [1]}],
            "seam_kinds": ["decode", "head_read", "format_answers"],
            "response": {
                "answers": {
                    "when": {"type": "date", **after_temporal["when"]},
                    "total": {"type": "text", **after_numbers["total"]},
                },
                "truncated": False,
                "usage": usage,
            },
            "trace": trace_mirror(set()),
        },
    })

    # a2: bounded + list assembly - the real oracle functions over the
    # scripted typed children (source_rows.bounded_predictions :132 +
    # schema.assemble_list_predictions :62, the construction gate
    # schema.py:11); the overflow item resets, the parent assembles.
    list_fields = {
        "days": {"type": "list", "items": "date", "max_items": 3},
        "days.item1": {"type": "date"},
        "days.item2": {"type": "date"},
        "days.item3": {"type": "date"},
    }
    record = machine_record(
        list_fields, "Days listed",
        meta_extra={"construction": "evidence-v1"},
        extra={"_list_source_bounds": {"days": 2}})
    children = {
        "days.item1": typed_prediction("2026-01-05", confidence=0.9, p_null=0.1),
        "days.item2": typed_prediction("2026-01-06", confidence=0.85, p_null=0.12),
        "days.item3": typed_prediction("extra", confidence=0.9, p_null=0.1),
    }
    bounded = source_rows.bounded_predictions(
        children, list_fields, {"days": 2},
        lambda parent, index: f"{parent}.item{index}")
    assembled = zs.assemble_list_predictions(record, bounded)
    usage = compute_usage_mirror(2, [], True, 3, [], [], [])
    cases.append({
        "name": "a2_bounded_list_assembly",
        "note": ("the bounded view resets the overflow item (value non-null "
                 "-> the source_row_bound reset, source_rows.py:132-175); "
                 "the list parent assembles under the construction gate "
                 "(schema.py:11/:62-104); the children stay out of the "
                 "answers (body order)."),
        "plan": build_plan(record, [], True, [460, 461, 462], [1, 1, 1],
                           "Days listed", [["days", "list"]]),
        "seams": seams_fixture(
            instruction_vocab(ar, "Days listed", [900, 901]),
            head_rows=[0.1, 0.2, 0.3], head_predictions=children),
        "expected": {
            "decode_requests": [],
            "head_calls": [{"prompt_tokens": [460, 461, 462],
                            "span_types": [1, 1, 1]}],
            "seam_kinds": ["head_read", "format_answers"],
            "response": {
                "answers": {"days": {"type": "list", **assembled["days"]}},
                "truncated": False,
                "usage": usage,
            },
            "trace": trace_mirror(set()),
        },
    })

    # a3: the query_fields merge + the truncated flag - the children
    # accumulate to the first null (none: all values non-null), the
    # parent's completeness fails, truncated goes true
    # (server-integration.cpp:2537-2662, backend.py:1529-1575).
    qf_fields = {
        "days": {"type": "list", "items": "date", "max_items": 2},
        "days.item1": {"type": "date"},
        "days.item2": {"type": "date"},
    }
    record = machine_record(
        qf_fields, "Days listed",
        meta_extra={"construction": "evidence-v1",
                    "extraction_contract": {"fields": {
                        "days": {"query_fields": ["days.item1", "days.item2"]}}}})
    children = {
        "days": typed_prediction(None),
        "days.item1": typed_prediction("2026-01-05", confidence=0.9, p_null=0.1,
                                       log_probability=-0.10536051565782628,
                                       span=[3, 13]),
        "days.item2": typed_prediction("2026-01-06", confidence=0.85, p_null=0.12,
                                       log_probability=-0.16251892949777494,
                                       span=[14, 24]),
    }
    # the merge block (server-integration.cpp:2537-2662) mirrored:
    assembled = zs.assemble_list_predictions(record, children)
    parent = dict(assembled["days"])
    used = [children["days.item1"], children["days.item2"]]
    valid = all(not (child.get("valid") is not None and not child["valid"])
                for child in used)
    last = used[-1]
    complete = valid and last.get("value") is None and bool(
        last.get("complete", True))
    parent["valid"] = valid
    parent["complete"] = complete
    parent["p_null"] = used[0]["p_null"]
    parent["p_null_method"] = "first_item_null_probability"
    parent["p_nulls"] = [c["p_null"] for c in used if c.get("value") is not None]
    all_decoder = all(c.get("decoder") == "parallel-ar-json-scalar-v1" for c in used)
    if all_decoder:
        parent["confidence"] = 0.0
        if all(c.get("log_probability") is not None for c in used):
            log_probability = sum(c["log_probability"] for c in used)
            structural_end = any(
                c.get("grounding_method") == "source_row_bound" for c in used)
            parent["confidence"] = 0.0 if not complete else (
                __import__("math").exp(min(0.0, log_probability)))
            parent["log_probability"] = log_probability
            parent["confidence_method"] = (
                "ar_sequence_probability_with_structural_end" if structural_end
                else "ar_sequence_probability")
        parent["spans"] = [c.get("span") for c in used if c.get("value") is not None]
    truncated = True  # the parent's completeness failed (scan, :2662)
    usage = compute_usage_mirror(2, [], True, 3, [], [], [])
    cases.append({
        "name": "a3_query_fields_truncated",
        "note": ("the query_fields merge (server-integration.cpp:2537-2662, "
                 "backend.py:1529-1575): the child accumulation stops at the "
                 "first null (none here), the parent's completeness fails on "
                 "the non-null last value -> truncated true; the confidence "
                 "block rides the decoder gate."),
        "plan": build_plan(record, [], True, [470, 471, 472], [1, 1, 1],
                           "Days listed", [["days", "list"]]),
        "seams": seams_fixture(
            instruction_vocab(ar, "Days listed", [900, 901]),
            head_rows=[0.1, 0.2, 0.3], head_predictions=children),
        "expected": {
            "decode_requests": [],
            "head_calls": [{"prompt_tokens": [470, 471, 472],
                            "span_types": [1, 1, 1]}],
            "seam_kinds": ["head_read", "format_answers"],
            "response": {
                "answers": {"days": {"type": "list", **parent}},
                "truncated": truncated,
                "usage": usage,
            },
            "trace": trace_mirror(set()),
        },
    })
    return cases


def response_fixtures(ar, grounding, image_rows, printed_numbers,
                      printed_temporal, zs, source_rows, contracts,
                      max_output_tokens) -> list[dict]:
    cases = []

    # f1: the wire shape + the full-seed usage (the head-readout contributes
    # its prompt length to input_tokens and ZERO to output_tokens -
    # native.py:470-504).
    fields = {"when": {"type": "date"}, "note": {"type": "text"},
              "total": {"type": "number"}}
    record = machine_record(fields, "note ok, total 42",
                            ar_tasks=[["note", [100, 101], None],
                                      ["total", [110, 111, 112], None]])
    note_facts = precedent._decode_facts(
        '"note ok"', completion_tokens=2,
        output_logprobs=[[-0.4, 600], [-0.3, 601]],
        first_logprobs=[[-0.6931471805599453, NULL_ID]])
    total_facts = precedent._decode_facts(
        "42", completion_tokens=3,
        output_logprobs=[[-0.4, 600], [-0.3, 601], [-0.2, 602]],
        first_logprobs=[[-0.6931471805599453, NULL_ID]])
    note_pred = expected_task_answer(ar, grounding, zs, record, "note",
                                     note_facts, has_tasks=True)
    total_pred = expected_task_answer(ar, grounding, zs, record, "total",
                                      total_facts, has_tasks=True)
    typed_when = typed_prediction("2026-01-05")
    usage = compute_usage_mirror(
        3, [{"name": "note", "input_length": 2, "tokens": 2,
             "retry_input_tokens": 0},
            {"name": "total", "input_length": 3, "tokens": 3,
             "retry_input_tokens": 0}],
        True, 2, [], [], [])
    tasks = [task_descriptor(ar, fields["note"], "note"),
             task_descriptor(ar, fields["total"], "total")]
    cap = cap_mirror(record, "note", max_output_tokens)
    cases.append({
        "name": "f1_wire_shape_usage",
        "note": ("the wire shape (api.py:179-201 serialize_response; pin 12): "
                 "answers/truncated/usage{6 keys}; the usage is compute_usage "
                 "over the full seed (server-executor.cpp:272-358): the typed "
                 "item adds its prompt length to input_tokens and ZERO to "
                 "output_tokens (native.py:470-504); state_tokens is the RAW "
                 "encode of the input (backend.py:1584-1586)."),
        "plan": build_plan(record, tasks, True, [400, 401], [1],
                           "note ok, total 42",
                           [["when", "date"], ["note", "text"], ["total", "number"]]),
        "seams": seams_fixture(
            instruction_vocab(ar, "note ok, total 42", [900, 901, 902]),
            head_rows=[0.5, 0.25], head_predictions={"when": typed_when},
            decode_script=[note_facts, total_facts]),
        "expected": {
            "decode_requests": [
                expected_request(tasks[0]["grammar"], [100, 101], cap,
                                 TOKEN_IDS, score_tokens_mirror(record)),
                expected_request(tasks[1]["grammar"], [110, 111, 112], cap,
                                 TOKEN_IDS, score_tokens_mirror(record)),
            ],
            "head_calls": [{"prompt_tokens": [400, 401], "span_types": [1]}],
            "seam_kinds": ["decode", "decode", "head_read", "format_answers"],
            "response": {
                "answers": {"when": {"type": "date", **typed_when},
                            "note": {"type": "text", **note_pred},
                            "total": {"type": "number", **total_pred}},
                "truncated": False,
                "usage": usage,
            },
            "trace": trace_mirror(set()),
        },
    })

    # f2: return_state_text + the quantile strip (include_quantiles false).
    record = machine_record({"when": {"type": "date"}}, "Invoice dated")
    typed_when = typed_prediction("2026-01-05",
                                  quantiles={"p10": 1.0, "p90": 6.0})
    usage = compute_usage_mirror(2, [], True, 2, [], [], [])
    cases.append({
        "name": "f2_state_text_and_strip",
        "note": ("return_state_text stamps the request's own state "
                 "(backend.py:1644); the quantile strip drops the "
                 "'quantiles' key unless include_quantiles "
                 "(server-integration.cpp:2687-2693, api.py:169-186)."),
        "plan": build_plan(record, [], True, [480, 481], [1], "Invoice dated",
                           [["when", "date"]], return_state_text=True),
        "seams": seams_fixture(
            instruction_vocab(ar, "Invoice dated", [900, 901]),
            head_rows=[0.5, 0.25], head_predictions={"when": typed_when}),
        "expected": {
            "decode_requests": [],
            "head_calls": [{"prompt_tokens": [480, 481], "span_types": [1]}],
            "seam_kinds": ["head_read", "format_answers"],
            "response": {
                "answers": {"when": {"type": "date",
                                     "value": "2026-01-05", "valid": True,
                                     "complete": True, "tokens": 0,
                                     "decoder": "parallel-ar-json-scalar-v1",
                                     "span": None, "confidence": 0.9,
                                     "log_probability": -0.10536051565782628,
                                     "p_null": 0.1}},
                "truncated": False,
                "usage": usage,
                "state_text": "Invoice dated",
            },
            "trace": trace_mirror(set()),
        },
    })

    # f3: include_quantiles true keeps the quantiles.
    record = machine_record({"when": {"type": "date"}}, "Invoice dated")
    typed_when = typed_prediction("2026-01-05",
                                  quantiles={"p10": 1.0, "p90": 6.0})
    usage = compute_usage_mirror(2, [], True, 2, [], [], [])
    cases.append({
        "name": "f3_quantiles_kept",
        "note": ("include_quantiles true: the wire tail keeps the quantiles "
                 "(the strip is the false branch only, server-integration."
                 "cpp:2687)."),
        "plan": build_plan(record, [], True, [480, 481], [1], "Invoice dated",
                           [["when", "date"]], include_quantiles=True),
        "seams": seams_fixture(
            instruction_vocab(ar, "Invoice dated", [900, 901]),
            head_rows=[0.5, 0.25], head_predictions={"when": typed_when}),
        "expected": {
            "decode_requests": [],
            "head_calls": [{"prompt_tokens": [480, 481], "span_types": [1]}],
            "seam_kinds": ["head_read", "format_answers"],
            "response": {
                "answers": {"when": {"type": "date", **typed_when}},
                "truncated": False,
                "usage": usage,
            },
            "trace": trace_mirror(set()),
        },
    })
    return cases


def error_fixtures(ar, grounding, image_rows, printed_numbers,
                   printed_temporal, zs, source_rows, contracts,
                   max_output_tokens) -> list[dict]:
    cases = []

    # x1: the pass-1 seam exception propagates unchanged (the reference's
    # decode seam contract, server-generative-decode.h:355).
    fields = {"note": {"type": "text"}}
    record = machine_record(fields, "Some note here",
                            ar_tasks=[["note", [100, 101], None]])
    cases.append({
        "name": "x1_pass1_decode_throw_propagates",
        "note": ("the decode seam exception propagates unchanged "
                 "(server-generative-decode.h:355; the stage semantics "
                 "apply upstream)."),
        "plan": build_plan(record, [task_descriptor(ar, fields["note"], "note")],
                           False, [], [], "Some note here", [["note", "text"]]),
        "seams": seams_fixture(
            instruction_vocab(ar, "Some note here", [900, 901]),
            decode_script=[{"throw": "scripted decode failure"}]),
        "expected": {"error": {"message": "scripted decode failure"}},
    })

    # x2: stage a's runner failure PROPAGATES (server-executor.h:109-122).
    record = machine_record(fields, "Some note here",
                            ar_tasks=[["note", [910, 911, 912, 900, 901], None]])
    pass1_facts = precedent._decode_facts(
        "null", completion_tokens=3,
        output_logprobs=[[-0.4, 600]],
        first_logprobs=[[-0.6931471805599453, NULL_ID]])
    cases.append({
        "name": "x2_stage_a_runner_throw_propagates",
        "note": ("stage a PROPAGATES (the reference's ClairInferenceError "
                 "equivalent, server-executor.h:120-122): the recovery "
                 "decode failure escapes run_chain."),
        "plan": build_plan(record, [task_descriptor(ar, fields["note"], "note")],
                           False, [], [], "Some note here", [["note", "text"]]),
        "seams": seams_fixture(
            instruction_vocab(ar, "Some note here", [900, 901]),
            max_length=4096,
            decode_script=[pass1_facts, {"throw": "scripted recovery failure"}]),
        "expected": {"error": {"message": "scripted recovery failure"}},
    })

    # x3: stage c's runner failure PROPAGATES.
    record = machine_record(
        {"vendor": {"type": "date"}}, "Vendor: Gamma",
        extra={"_identifier_spelling_fallback": {
            "input": "Vendor: Gamma",
            "fields": {"vendor": {"type": "text"}},
            "_ar_source": True,
            "_ar_tasks": [["vendor", [300, 301], None]],
        }})
    typed_vendor = {"value": None, "valid": False, "complete": False,
                    "tokens": 7, "decoder": "parallel-ar-json-scalar-v1",
                    "span": None, "confidence": 0.0, "p_null": 0.9,
                    "failure_reason": "invalid_identifier_spelling"}
    cases.append({
        "name": "x3_stage_c_runner_throw_propagates",
        "note": ("stage c PROPAGATES: the fallback decode failure escapes "
                 "run_chain (the fallback_record selection, server-executor."
                 "cpp:972-998)."),
        "plan": build_plan(record, [], True, [440], [1], "Vendor: Gamma",
                           [["vendor", "date"]]),
        "seams": seams_fixture(
            instruction_vocab(ar, "Vendor: Gamma", [900, 901, 902]),
            head_rows=[0.5], head_predictions={"vendor": typed_vendor},
            decode_script=[{"throw": "scripted fallback failure"}]),
        "expected": {"error": {"message": "scripted fallback failure"}},
    })

    # x4: stage d SWALLOWS - the supplement lacks date_eos (the machine-
    # built contract, server-integration.cpp:1694-1701); the swallow is
    # traced with the exact message, never silent, and the DAG CONTINUES
    # (server-executor.cpp:1148-1153, backend.py:1453-1454).
    record = machine_record(
        {"when": {"type": "date"}}, "Invoice dated 2026-01-05",
        extra={"_date_supplement": {
            "source_text": "Invoice dated 2026-01-05",
            "names": ["when"],
            "dated": {"_ar_tasks": []},
        }})
    typed_when = typed_prediction("2026-03-04")  # a valid date, NOT in the source support
    usage = compute_usage_mirror(4, [], True, 2, [], [], [])
    cases.append({
        "name": "x4_date_supplement_swallow_traced",
        "note": ("the names filter (the current value not in the source "
                 "support, server-executor.cpp:1078-1099) fires stage d; "
                 "the runner's dated/date_eos contract miss throws; the "
                 "swallow is traced (fired + swallowed + the exact "
                 "message), the response still serializes, stage e still "
                 "runs."),
        "plan": build_plan(record, [], True, [490, 491], [1],
                           "Invoice dated 2026-01-05", [["when", "date"]]),
        "seams": seams_fixture(
            instruction_vocab(ar, "Invoice dated 2026-01-05", [900, 901, 902, 903]),
            head_rows=[0.5, 0.25], head_predictions={"when": typed_when}),
        "expected": {
            "head_calls": [{"prompt_tokens": [490, 491], "span_types": [1]}],
            "seam_kinds": ["head_read", "format_answers"],
            "response": {
                "answers": {"when": {"type": "date", **typed_when}},
                "truncated": False,
                "usage": usage,
            },
            "trace": trace_mirror(
                {"date_supplement"},
                {"date_supplement": "date runner: the supplement lacks dated/date_eos"}),
        },
    })

    # x5: stage e SWALLOWS - the selector_encode seam is required (the
    # fixture omits it); the caller-contract throw is swallowed + traced
    # (server-executor.cpp:1320-1324, backend.py:1475-1477).
    fields = {"total": {"type": "text"}}
    record = machine_record(fields, "Total 42.50 due",
                            ar_tasks=[["total", [150, 151], None]],
                            extra={"_receipt_sum_fields": ["total"]})
    total_facts = precedent._decode_facts(
        '"42.50"', completion_tokens=2,
        output_logprobs=[[-0.4, 600], [-0.3, 601]],
        first_logprobs=[[-0.6931471805599453, NULL_ID]])
    total_pred = expected_task_answer(ar, grounding, zs, record, "total",
                                      total_facts, has_tasks=True)
    usage = compute_usage_mirror(
        3, [{"name": "total", "input_length": 2, "tokens": 2,
             "retry_input_tokens": 0}],
        False, 0, [], [], [])
    cases.append({
        "name": "x5_receipt_totals_swallow_traced",
        "note": ("the receipt runner's selector_encode caller contract "
                 "(server-integration.cpp:1855-1860): the throw is swallowed "
                 "+ traced (never silent), the response still serializes."),
        "plan": build_plan(record, [task_descriptor(ar, fields["total"], "total")],
                           False, [], [], "Total 42.50 due", [["total", "text"]]),
        "seams": seams_fixture(
            instruction_vocab(ar, "Total 42.50 due", [900, 901, 902]),
            decode_script=[total_facts]),  # NO selector_vocab: the seam stays null
        "expected": {
            "decode_requests": [expected_request(
                task_descriptor(ar, fields["total"], "total")["grammar"],
                [150, 151], cap_mirror(record, "total", max_output_tokens),
                TOKEN_IDS, score_tokens_mirror(record))],
            "seam_kinds": ["decode"],
            "response": {
                "answers": {"total": {"type": "text", **total_pred}},
                "truncated": False,
                "usage": usage,
            },
            "trace": trace_mirror(
                {"receipt_totals"},
                {"receipt_totals": "receipt runner: the selector_encode seam is required (caller contract)"}),
        },
    })

    # x6: the reject retirement - the generated types (and every non-date
    # list) no longer 4xx at the boundary: parse_request accepts them and
    # routes (server-extraction.cpp:1314-1323); the real oracle validator
    # (contracts.validate_public_fields) confirms the bodies in-domain.
    generated_body = {
        "state": "Text with a number 42.",
        "fields": {
            "note": {"type": "text"},
            "total": {"type": "number"},
            "flag": {"type": "boolean"},
            "choice": {"type": "enum", "enum": ["a", "b"]},
            "obj": {"type": "object", "properties": {"x": {"type": "number"}}},
        },
    }
    list_body = {
        "state": "Days listed.",
        "fields": {"days": {"type": "list", "items": "text", "max_items": 2}},
    }
    contracts.validate_public_fields(generated_body["fields"])
    contracts.validate_public_fields(list_body["fields"])
    _, generated = route_split(generated_body["fields"])
    _, list_generated = route_split(list_body["fields"])
    cases.append({
        "name": "x6_reject_retirement_generated_types",
        "note": ("the two head-only rejects retire (server-extraction.cpp:"
                 "722-723/:839 -> routing): the generated types + the "
                 "non-date list answer instead of 4xx; parse_request "
                 "accepts (the consumer pins no-throw + the generated set)."),
        "bodies": [
            {"body": generated_body, "generated_names": generated},
            {"body": list_body, "generated_names": list_generated},
        ],
    })

    # x7: the seam caller contracts (server-integration.cpp:2096-2106).
    fields = {"when": {"type": "date"}}
    record = machine_record(fields, "Invoice dated")
    cases.append({
        "name": "x7_head_seams_contract",
        "note": ("has_head without the head_read + format_answers seams is "
                 "a caller contract violation -> loud std::runtime_error, "
                 "never a silent empty answer (server-integration.h:213-215)."),
        "plan": build_plan(record, [], True, [400], [1], "Invoice dated",
                           [["when", "date"]]),
        "seams": seams_fixture(
            instruction_vocab(ar, "Invoice dated", [900, 901]),
            omit_head_seams=True),
        "expected": {"error": {"message": (
            "run_chain: has_head requires the head_read + format_answers "
            "seams (caller contract)")}},
    })
    fields = {"note": {"type": "text"}}
    record = machine_record(fields, "Some note here",
                            ar_tasks=[["note", [100, 101], None]])
    cases.append({
        "name": "x8_decode_seam_contract",
        "note": ("AR tasks without the decode seam is a caller contract "
                 "violation -> loud std::runtime_error "
                 "(server-integration.cpp:2102-2106)."),
        "plan": build_plan(record, [task_descriptor(ar, fields["note"], "note")],
                           False, [], [], "Some note here", [["note", "text"]]),
        "seams": seams_fixture(
            instruction_vocab(ar, "Some note here", [900, 901]),
            omit_decode=True),
        "expected": {"error": {"message": (
            "run_chain: the decode seam is required for AR tasks "
            "(caller contract)")}},
    })

    # x9: the pass-1 F3 gate (backend.py:778-781; evolution (d)): any
    # overlong task -> the exact ValueError message as std::runtime_error.
    fields = {"note": {"type": "text"}}
    record = machine_record(fields, "Some note here",
                            ar_tasks=[["note", [100, 101, 102], None]])
    cases.append({
        "name": "x9_f3_length_gate",
        "note": ("the F3 gate fires BEFORE any decode (server-integration."
                 "cpp:2108-2126): the exact reference message, the S6 "
                 "admission maps it to the per-request 400."),
        "plan": build_plan(record, [task_descriptor(ar, fields["note"], "note")],
                           False, [], [], "Some note here", [["note", "text"]]),
        "seams": seams_fixture(
            instruction_vocab(ar, "Some note here", [900, 901]),
            max_length=2, decode_script=[]),
        "expected": {"error": {"message": (
            "AR input exceeds the model context; no input was truncated")}},
    })
    return cases


# ---------------------------------------------------------------- main

def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate the GEN-5 S7 integration goldens from the clairic_runtime reference."
    )
    parser.add_argument("--ref", type=Path,
                        default=Path("/tmp/clairic-ref/clairic_runtime"),
                        help="path to the clairic_runtime package directory "
                             "(or its parent)")
    parser.add_argument("--out", type=Path, default=None,
                        help="golden output (default: ../goldens/server-extraction-integration.json)")
    args = parser.parse_args()

    ref_arg = args.ref.resolve()
    if (ref_arg / "ar.py").is_file():
        ref_dir = ref_arg
    elif (ref_arg / "clairic_runtime" / "ar.py").is_file():
        ref_dir = ref_arg / "clairic_runtime"
    else:
        parser.error(f"no clairic_runtime/ar.py under {ref_arg}")
    out = args.out or (HERE.parent / "goldens" / "server-extraction-integration.json")
    out.parent.mkdir(parents=True, exist_ok=True)

    # FAIL-LOUD: a dead oracle dies here with the real traceback.
    ref = load_ref(ref_dir)
    (contracts, grounding, image_rows, printed_numbers, printed_temporal,
     zs, source_rows, max_output_tokens) = load_ref_modules(ref_dir)

    oracle_args = (ref, grounding, image_rows, printed_numbers,
                   printed_temporal, zs, source_rows, contracts,
                   max_output_tokens)
    sections = {
        "encode_fixtures": encode_fixtures(*oracle_args),
        "routing_fixtures": routing_fixtures(*oracle_args),
        "pass1_fixtures": pass1_fixtures(*oracle_args),
        "stage_fixtures": stage_fixtures(*oracle_args),
        "assembly_fixtures": assembly_fixtures(*oracle_args),
        "response_fixtures": response_fixtures(*oracle_args),
        "error_fixtures": error_fixtures(*oracle_args),
    }
    golden = {
        "meta": {
            "module": "server_integration",
            "reference": str(ref_dir / "ar.py"),
            "reference_sha256": sha256_file(ref_dir / "ar.py"),
            "schema_sha256": sha256_file(ref_dir / "schema.py"),
            "grounding_sha256": sha256_file(ref_dir / "grounding.py"),
            "image_rows_sha256": sha256_file(ref_dir / "image_rows.py"),
            "printed_temporal_sha256": sha256_file(ref_dir / "printed_temporal.py"),
            "printed_numbers_sha256": sha256_file(ref_dir / "printed_numbers.py"),
            "source_rows_sha256": sha256_file(ref_dir / "source_rows.py"),
            "contracts_sha256": sha256_file(ref_dir / "contracts.py"),
            "backend_sha256": sha256_file(ref_dir / "backend.py"),
            "domain": (
                "text-only; decode seam scripted per call order (decode_request "
                "carries no field name - the order is the pin); synthetic encode "
                "vocab (instruction-subsequence ids 910+, filler below 900); "
                "stub token ids ar_eos=500/null=501/false=502; plan_request is "
                "vocab-bound - the battery replays run_chain over fixture-built "
                "chain_plans (parse_request + the pure record functions are "
                "model-free); d/e stage budgets are wall-clock (budget_ms null "
                "in the golden, range-checked); stage b's list-structure gate "
                "is not triggered by any fixture (the propagate semantics are "
                "stage-agnostic)"
            ),
            "fuzz_seed": FUZZ_SEED,
            "python": platform.python_version(),
            "generated": date.today().isoformat(),
            "generator": "tests/heuristics/gen_server_extraction_integration.py",
            "consumer": "tests/test-server-extraction-integration.cpp",
        },
        "sections": sections,
    }
    out.write_text(json.dumps(golden, indent=1, ensure_ascii=False) + "\n")

    print(f"wrote {out}")
    for name, cases in sections.items():
        print(f"  {name}: {len(cases)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
