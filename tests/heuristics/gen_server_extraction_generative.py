#!/usr/bin/env python3
"""G3 phase-1 (GEN-1) goldens for the paladin ar.py scalar/record surface.

The reference module (clairic_runtime/ar.py: normalize_number / names /
complete_spec / instruction / typed_record + the module constants) is the
golden oracle, imported as the real package (ar.py uses relative imports;
the package __init__ is light constants only). Outputs are recorded into
tests/goldens/server-extraction-generative.json;
tests/test-server-extraction-generative.cpp replays the battery against
tools/server/server-ar-schema.{h,cpp}.

Regenerate after any reference change (the reference tree is ephemeral; the
golden file is the committed artifact and records its provenance in meta):

    python3 tests/heuristics/gen_server_extraction_generative.py \
        --ref /path/to/clairic_runtime \
        [--out tests/goldens/server-extraction-generative.json]

Battery composition (GEN-1 surface + the GEN-2a routing sections + the
GEN-2b provider seam; the GEN-3 assembly + GEN-4 runner sections record below):
  - normalize_number: passthrough matrix (null value - short-circuit BEFORE
    the strict type read; non-number spec; bool under a number spec ->
    TypeError), decimals-absent passthrough (int/float/str values), and
    the quantize matrix (integer flag, decimals 0/-1/2/6, ROUND_HALF_UP
    tie boundaries x.xx5, negative values, -0.0, int64-scale magnitudes,
    repr-exact floats (2.675 -> 2.68), decimal strings, "inf"/"nan"
    spellings -> ValueError);
  - names: mixed-type records (text/number/boolean/enum/object/list/
    compute/estimate) + inventory-flagged list spec + empty fields;
  - complete_spec: no annotation, empty annotation, parent list with/without
    instructions, missing parent -> ValueError, non-list parent ->
    ValueError, falsy parent (""/None) -> passthrough;
  - instruction: branch matrix - image_rows passthrough (inventory field),
    default scalar, knowledge intro, numeric unit (str + int), boolean
    append + each negation gate (parent / _physical_row_scope /
    _source_row_gates), compact list-item (index, parent instructions),
    compact_lists=False fallthrough, object plain vs source_bound,
    parent-source-bound via annotation source_fields, _source_row_names
    display override;
  - typed_record: compute->number replacement, list omission (all-active /
    partial / no queries / query_fields precedence), answers filter in
    field order, empty fields -> null, extra record keys preserved;
  - fuzz_normalize: seeded (value, spec) grid - tie-boundary decimals,
    repr-exact floats, int64-scale ints, decimal strings.
  - task_routing: the text-only assembly (backend.py:740-760, replicated
    with placeholder template parts): mixed types + head-read exclusions,
    row-input overrides, inventory lists, parent annotations, unicode,
    empty fields;
  - provider_seam: the constraint seam under an injected provider
    (backend.py:790-796): per-field gate selection (sentinel grammar
    gate-true, fallback gate-false), laziness (the provider is never
    consulted for a gate-false field), throw propagation, and the pass
    order (a pass-1 instruction error precedes a pass-2 provider throw);
  - caps: the backend.py:997-1000 dispatch (ordinary 256 / receipt 8 /
    inventory output_limit clamps);
  - score_ids: the backend.py:962-967 token names (gates absent/empty/
    non-empty);
  - applies_gate: grounding.applies(spec, None) matrix (type x knowledge x
    source_only x the state_only/document_only instruction patterns);
  - grammar_fallback: the backend.py:795/:1006 dumps bytes (default
    separators + ensure_ascii; unicode enums pin the \\uXXXX escaping).
  - stage_runners: the GEN-4 runner contract over scripted decode
    (backend.py:957-1065 + :1123-1158): the stage a surgery (exactly-one
    match computation/recovery, zero/many-match skip, length gate,
    field-list skip, empty survivors, duplicate last-wins), cap/grammar/
    stop/score selection, assembly ctx gating (source-presence markers,
    applies gate, knowledge gate, row-gates membership), the two omission
    guards + their order, and the requery_answer envelope;

Domain limits (meta records them; out-of-domain input is not recorded):
int64 magnitudes (the reference's arbitrary-precision ints diverge - cases
stay below 10^18); |decimals| <= 1000; schema-payload floats inside
instruction dumps are out of domain (image-rows byte contract); the
reference's InvalidOperation crash-equivalents (non-decimal string values,
non-scalar values) and non-finite floats (unrepresentable via JSON) and
KeyError crash domains (specs without "type" under non-null values) are
skipped, never recorded; Decimal-instance values are unreachable (paladin
values are JSON scalars); queries/gates are arrays (the reference iterates
non-lists -> crash).
GEN-2a domain: the chat-template parts are placeholders (<<HEADER>>/
<<FOOTER>> - the caller owns the rendering, backend.py:730-735); every
recorded routing record carries _source_row_inputs (the builder always sets
it, backend.py:199); _source_row_gates array domain; prompt_len/max_length
synthetic ints (the reference computes len(ids) at generate time).
GEN-3 domain: the answer-assembly records replicate backend.py:229-382
scalar_result (the reference's backend import is 3.11+-only on the
battery's 3.10 runtime - house replication pattern) over the real
ar/grounding/schema oracles + jsonschema; stub tokenizer ids
EOS=500/null=501/false=502; text-path records only (output_ids is
decode-layer territory); int/absent decimals (the contract layer owns
the rest); no schema "pattern" (the validator subset limit); grounded
values inside the double-exact domain (the C++ repr parity note in
server-extraction-generative.h).
GEN-4 domain: the decode seam is scripted per fixture (the reference's
decode is model-bound; the decode entry itself is battery-verified with
the model smoke); synthetic encode vocab (instruction-subsequence ids
910+, filler tokens below 900); stub token ids EOS=500/null=501/
false=502; text-only tasks (media appears only as a passthrough payload
on one record); repair records are machine-built executor shapes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import random
import sys
from datetime import date
from decimal import DecimalException, InvalidOperation
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
FUZZ_SEED = 20261217

# ---------------------------------------------------------------- reference load

def load_ref(ref_dir: Path):
    """Import the real clairic_runtime package (ar.py uses relative
    imports; __init__ is light constants only)."""
    sys.path.insert(0, str(ref_dir.parent))
    import clairic_runtime.ar as ar  # noqa: PLC0415
    return ar


def load_ref_modules(ref_dir: Path):
    """GEN-2a oracle imports: grounding (applies gate + Source spans), image_rows
    (inventory flag + output cap), schema (zs.allowed_decimals, GEN-3),
    MAX_OUTPUT_TOKENS (__init__.py:4). All light - the heavy backend.py is
    never imported; its COMPACT_LIST_PROMPTS constant (:402 = True) is
    mirrored by the replication below."""
    sys.path.insert(0, str(ref_dir.parent))
    import clairic_runtime.grounding as grounding  # noqa: PLC0415
    import clairic_runtime.image_rows as image_rows  # noqa: PLC0415
    import clairic_runtime.schema as zs  # noqa: PLC0415
    from clairic_runtime import MAX_OUTPUT_TOKENS  # noqa: PLC0415
    return grounding, image_rows, MAX_OUTPUT_TOKENS, zs


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_oracle(fn, *args, **kwargs) -> dict[str, Any]:
    """One oracle call -> {"expected": value} / {"error": {type, message}} /
    {"skip": reason}. The skip domain: the reference's uncaught
    InvalidOperation (Decimal(str) of a non-decimal string) and KeyError
    crash-equivalents - out of domain, never recorded."""
    try:
        return {"expected": fn(*args, **kwargs)}
    except TypeError as error:
        return {"error": {"type": "TypeError", "message": str(error)}}
    except ValueError as error:
        return {"error": {"type": "ValueError", "message": str(error)}}
    except (InvalidOperation, DecimalException, KeyError) as error:
        return {"skip": f"{type(error).__name__}: {error}"}

# ---------------------------------------------------------------- normalize_number battery

NORMALIZE_SPECS: list[dict[str, Any]] = [
    {"type": "number", "integer": True},
    {"type": "number", "integer": False},
    {"type": "number", "decimals": 0},
    {"type": "number", "decimals": 2},
    {"type": "number", "decimals": 6},
    {"type": "number", "decimals": -1},
    {"type": "number"},                    # decimals absent -> passthrough
    {"type": "number", "decimals": None},  # explicit None -> passthrough
    {"type": "text"},                      # non-number spec -> passthrough
    {},                                    # no type: None value -> passthrough;
                                           # non-null -> KeyError (skipped)
]

NORMALIZE_VALUES: list[Any] = [
    None, True, False,
    0, 1, -1, 2, 100, -100,
    2.675, 0.1, 0.30000000000000004, -0.0, 0.0,
    0.005, 0.004, -0.005, -0.004,
    2.5, -2.5, 123.456, -123.456, 999.995, 1.005,
    123456789012345, 987654321098765432,
    1e16, 1e-5, 123456789.123456789,
    "12.5", "42", "-3.75", "0", "1e3",
    "inf", "-Infinity", "nan", "-inf", "+Infinity", "NAN",
]


# ---------------------------------------------------------------- names / complete_spec / instruction / typed_record records

def names_records() -> list[dict[str, Any]]:
    return [
        {"fields": {
            "a": {"type": "text"},
            "b": {"type": "number"},
            "c": {"type": "boolean"},
            "d": {"type": "enum", "enum": ["x", "y"]},
            "e": {"type": "object", "properties": {}},
            "f": {"type": "list", "items": {"type": "text"}},
            "g": {"type": "compute", "expression": "b + 1"},
            "h": {"type": "estimate"},
            "i": {"type": "list", "_image_row_inventory": True, "max_items": 3},
        }},
        {"fields": {}},
        {"fields": {"z": {"type": "number"}, "y": {"type": "text"}}},
        {"fields": {"keep": {"type": "object", "properties": {}},
                    "drop": {"type": "compute"},
                    "inv": {"type": "list", "_image_row_inventory": True}}},
    ]


def _rec(fields: dict, annotation: dict | None = None,
         extra: dict | None = None) -> dict[str, Any]:
    r: dict[str, Any] = {"fields": fields}
    if annotation is not None:
        r["_meta"] = {"extraction_contract": {"fields": annotation}}
    if extra:
        r.update(extra)
    return r


def complete_spec_records() -> list[tuple[dict[str, Any], str]]:
    return [
        (_rec({"plain": {"type": "text", "instructions": "The text."}}), "plain"),
        (_rec({"plain": {"type": "text", "instructions": "The text."}}, {}), "plain"),
        (_rec({"rows": {"type": "list", "instructions": "Row list."},
               "cell": {"type": "text", "instructions": "Cell."}},
              {"cell": {"parent": "rows"}}), "cell"),
        (_rec({"rows": {"type": "list"},
               "cell": {"type": "text", "instructions": "Cell."}},
              {"cell": {"parent": "rows", "index": 1}}), "cell"),
        (_rec({"rows": {"type": "list"}, "cell": {"type": "text"}},
              {"cell": {"parent": "missing"}}), "cell"),
        (_rec({"rows": {"type": "text"}, "cell": {"type": "text"}},
              {"cell": {"parent": "rows"}}), "cell"),
        (_rec({"rows": {"type": "list"}, "cell": {"type": "text"}},
              {"cell": {"parent": ""}}), "cell"),
        (_rec({"rows": {"type": "list"}, "cell": {"type": "text"}},
              {"cell": {"parent": None}}), "cell"),
    ]


def instruction_records() -> list[tuple[dict[str, Any], str, bool]]:
    return [
        # default scalar
        (_rec({"amount": {"type": "number", "instructions": "The total."}}),
         "amount", True),
        # knowledge intro
        (_rec({"cap": {"type": "text", "knowledge": True}}), "cap", True),
        # numeric unit (str / int)
        (_rec({"price": {"type": "number", "unit": "USD"}}), "price", True),
        (_rec({"qty": {"type": "number", "unit": 5}}), "qty", True),
        # boolean append
        (_rec({"flag": {"type": "boolean", "instructions": "Base."}}), "flag", True),
        # boolean negation gates: parent / row scope / source-row gates
        (_rec({"flag": {"type": "boolean"}}, {"flag": {"parent": "rows"}}),
         "flag", True),
        (_rec({"flag": {"type": "boolean", "_physical_row_scope": "row 1"}}),
         "flag", True),
        (_rec({"flag": {"type": "boolean"}}, None,
              {"_source_row_gates": ["flag"]}), "flag", True),
        # compact list-item (index + parent instructions)
        (_rec({"rows": {"type": "list", "instructions": "Row list."},
               "cell": {"type": "text", "instructions": "Cell."}},
              {"cell": {"parent": "rows", "index": 2}}), "cell", True),
        (_rec({"rows": {"type": "list", "instructions": "Row list."},
               "cell": {"type": "text", "instructions": "Cell."}},
              {"cell": {"parent": "rows", "index": 2}}), "cell", False),
        # object: plain vs source_bound
        (_rec({"row": {"type": "object",
                       "properties": {"name": {"type": "text",
                                               "instructions": "The name."},
                                      "age": {"type": "number"}}}}),
         "row", True),
        (_rec({"row": {"type": "object", "_physical_row_scope": "row 3",
                       "properties": {"name": {"type": "text"}}}}),
         "row", True),
        # parent source-bound via annotation source_fields
        (_rec({"rows": {"type": "list"}, "cell": {"type": "text"}},
              {"cell": {"parent": "rows", "index": 1},
               "rows": {"source_fields": ["cell"]}}), "cell", True),
        # _source_row_names display override
        (_rec({"amount": {"type": "number"}}, None,
              {"_source_row_names": {"amount": "Total Amount"}}), "amount", True),
        # image_rows passthrough (inventory field)
        (_rec({"items": {"type": "list", "_image_row_inventory": True,
                         "max_items": 3, "label": "Item"}}), "items", True),
    ]


def typed_records() -> list[dict[str, Any]]:
    return [
        # compute -> number replacement, position kept
        {"fields": {"total": {"type": "compute", "expression": "a + b"},
                    "a": {"type": "number"}, "b": {"type": "number"}}},
        # qualifying list omitted + active scalars stripped -> null
        {"fields": {"rows": {"type": "list", "items": {"type": "object"}},
                    "a": {"type": "text"}, "b": {"type": "text"}},
         "_meta": {"extraction_contract": {"fields": {"rows": {"query_fields": ["a", "b"]}}}},
         "answers": {"a": 1, "rows": [], "b": 2}},
        # partial queries -> no list omission
        {"fields": {"rows": {"type": "list"}, "a": {"type": "text"},
                    "z": {"type": "text"}},
         "_meta": {"extraction_contract": {"fields": {"rows": {"query_fields": ["a", "missing"]}}}}},
        # query_fields wins over source_fields
        {"fields": {"rows": {"type": "list"}, "a": {"type": "text"}},
         "_meta": {"extraction_contract": {"fields": {"rows": {"query_fields": ["a"],
                                                               "source_fields": ["zzz"]}}}}},
        # no annotation -> list stays, answers filtered in field order
        {"fields": {"rows": {"type": "list"}, "total": {"type": "compute"},
                    "a": {"type": "text"}},
         "answers": {"rows": [], "total": 9, "a": "x"}},
        # empty fields -> null
        {"fields": {}},
        # inventory list is active -> omitted; extra keys + order preserved
        {"_meta": {"x": 1},
         "fields": {"z": {"type": "compute"}, "a": {"type": "text"},
                    "rows": {"type": "list", "_image_row_inventory": True}},
         "answers": {"z": 5, "a": "x", "rows": []}},
    ]


# ---------------------------------------------------------------- fuzz grid

def fuzz_pairs(rng: random.Random, n: int) -> list[tuple[Any, dict[str, Any]]]:
    int_pool = [rng.randint(-(10**15), 10**15) for _ in range(24)]
    tie_pool = [(2 * k + 1) / 200 for k in range(24)]     # .xx5 boundaries
    rand_pool = [rng.random() * 10 ** rng.randint(-5, 6) for _ in range(24)]
    str_pool = ["1.5", "10", "-3.25", "0", "1000000", "123456789.123456789",
                "2.675", "0.005", "-0.005"]
    spec_pool = [
        {"type": "number", "integer": True},
        {"type": "number", "integer": False},
        {"type": "number", "decimals": 0},
        {"type": "number", "decimals": 2},
        {"type": "number", "decimals": 4},
        {"type": "number", "decimals": -2},
        {"type": "number", "decimals": 10},
        {"type": "number"},
        {"type": "text"},
    ]
    value_pool = int_pool + tie_pool + rand_pool + str_pool
    return [(rng.choice(value_pool), rng.choice(spec_pool)) for _ in range(n)]


# ------------------------------------------------- GEN-2a: routing / caps / score / gate / grammar-fallback

HEADER_PH = "<<HEADER>>"  # The caller-owned chat-template seam: the golden
FOOTER_PH = "<<FOOTER>>"  # pins the assembly AROUND the template parts
                          # (backend.py:730-735 renders them from the
                          # tokenizer; the generator has none by design).

PROVIDER_SENTINEL = {"json_schema": "provider-sentinel"}  # The injected
# provider's grammar (the test-side std::function mirror): gate-true fields
# receive it verbatim; gate-false fields never reach the provider.
PROVIDER_THROW_MSG = "provider-sentinel-threw"  # Throw-mode provider: the
# test-side std::invalid_argument message = the golden's ValueError message.


def routing_records() -> list[tuple[dict[str, Any], str, str]]:
    """(record, state, label) - text-only assembly cases (backend.py:728-
    760): mixed generated types + head-read exclusions, row-input overrides,
    inventory flags, parent-list annotations, unicode, empty fields. Every
    record carries _source_row_inputs (the reference's builder always sets
    it, backend.py:199; encode() reads it unguarded, :757)."""
    return [
        ({"fields": {
            "total": {"type": "number", "instructions": "the grand total"},
            "vendor": {"type": "text", "instructions": "the vendor name"},
            "paid": {"type": "boolean"},
            "status": {"type": "enum", "enum": ["paid", "due", "void"]},
            "date": {"type": "date"},           # head-read -> not a task
            "compute_total": {"type": "compute"},  # head-read -> not a task
        }, "_source_row_inputs": {}}, "Invoice text", "mixed types + head exclusions"),
        ({"fields": {
            "total": {"type": "number"},
            "note": {"type": "text", "instructions": "the row note"},
        }, "_source_row_inputs": {"note": "row-scoped override text"}},
         "Full request state", "row-input override"),
        ({"fields": {
            "items": {"type": "list", "_image_row_inventory": True,
                      "max_items": 3, "label": "Item"},
        }, "_source_row_inputs": {}}, "Inventory state", "inventory list"),
        (_rec({"rows": {"type": "list", "instructions": "Row list."},
               "cell": {"type": "text", "instructions": "Cell."}},
              {"cell": {"parent": "rows", "index": 2}},
              {"_source_row_inputs": {}}), "Parent state", "parent-list instruction"),
        ({"fields": {
            "city": {"type": "text", "instructions": "the city (unicode: Zürich, 東京)"},
            "grade": {"type": "enum", "enum": ["café", "naïve"]},
        }, "_source_row_inputs": {}}, "Unicode state", "unicode escapes"),
        ({"fields": {}, "_source_row_inputs": {}}, "", "empty fields + empty state"),
        ({"fields": {
            "cap": {"type": "text", "knowledge": True},
            "qty": {"type": "number", "source_only": True},
        }, "_source_row_inputs": {}}, "Knowledge state", "gate matrix fields"),
    ]


def _replicate_routing(ar, grounding, image_rows, rec: dict, state: str) -> dict:
    """Replicates backend.py:740-760 (the text-only marker path): one task
    per ar.names(record), fields insertion order; prefix = header +
    instruction(compact) + joiner; source = row-input override else state;
    suffix = footer; grammar = the GEN-2a fallback for every field (the
    provider seam is null - backend.py:792-793's constraint path lands with
    GEN-2b); stop = [ar.EOS] (backend.py:1001). ar.names/instruction/schema,
    grounding.applies and image_rows.is_inventory are the direct oracle;
    only the loop + composition is replicated (method-internal reference)."""
    tasks = []
    row_inputs = rec["_source_row_inputs"]  # unguarded in the reference (:757)
    for name in ar.names(rec):
        spec = rec["fields"][name]
        tasks.append({
            "name": name,
            "prompt_prefix": (HEADER_PH
                              + ar.instruction(rec, name, compact_lists=True)
                              + "\n\nDocument:\n"),
            "prompt_source": row_inputs[name] if name in row_inputs else state,
            "prompt_suffix": FOOTER_PH,
            "grammar": {"json_schema": json.dumps(ar.schema(spec))},
            "inventory": image_rows.is_inventory(spec),
            "stop_tokens": [ar.EOS],
        })
    return tasks

def seam_records() -> list[tuple[dict[str, Any], str, str, str]]:
    """(record, state, label, provider_mode) - the constraint seam under an
    injected provider (backend.py:790-796 comprehension over tasks). Every
    spec carries "type": the gate's unguarded subscript (grounding.py:134)
    makes a missing type a KeyError, which run_oracle skips, never records."""
    return [
        ({"fields": {
            "plain_text": {"type": "text"},                        # gate true
            "knowledge_text": {"type": "text",
                               "knowledge": True},                 # false
            "src_num": {"type": "number", "source_only": True},    # true
            "plain_num": {"type": "number"},                       # false
            "flag": {"type": "boolean"},                           # false
        }, "_source_row_inputs": {}}, "Invoice text",
         "gate matrix selection", "sentinel"),
        ({"fields": {
            "k": {"type": "text", "knowledge": True},
            "n": {"type": "number"},
            "b": {"type": "boolean"},
        }, "_source_row_inputs": {}}, "State text",
         "laziness: throw provider never called on gate-false", "throw"),
        (_rec({"gate_hit": {"type": "text"},
               "flag": {"type": "boolean"}},
              {"flag": {"parent": "rows"}},
              {"_source_row_inputs": {}}), "State text",
         "ordering: pass-1 instruction error precedes pass-2 throw", "throw"),
        ({"fields": {"plain_text": {"type": "text"}},
          "_source_row_inputs": {}}, "State text",
         "throw propagates on a gate-true field", "throw"),
    ]


def _replicate_seam(ar, grounding, image_rows, rec: dict, state: str,
                    mode: str) -> dict:
    """Replicates the reference's phase order: pass 1 = the task loop
    (backend.py:740-760, ar.instruction for every name), pass 2 = the
    constraint comprehension (:790-796, gate -> provider-or-fallback in task
    order). The typed-readout/length phases (:771-786) are GEN-3/4 surface
    and sit between the passes. mode: "sentinel" (gate-true fields receive
    PROVIDER_SENTINEL) or "throw" (a gate-true field raises the provider's
    ValueError - the reference's constraint() crash domain propagating
    through the comprehension); laziness is pinned by gate-false fields
    never consulting the provider."""
    row_inputs = rec["_source_row_inputs"]  # unguarded in the reference (:757)
    pass1 = []
    for name in ar.names(rec):
        spec = rec["fields"][name]
        pass1.append({
            "name": name,
            "prompt_prefix": (HEADER_PH
                              + ar.instruction(rec, name, compact_lists=True)
                              + "\n\nDocument:\n"),
            "prompt_source": row_inputs[name] if name in row_inputs else state,
            "prompt_suffix": FOOTER_PH,
            "inventory": image_rows.is_inventory(spec),
            "stop_tokens": [ar.EOS],
        })
    tasks = []
    for task in pass1:
        spec = rec["fields"][task["name"]]
        gate = grounding.applies(spec, None)  # media=None: the text-only path
        if gate and mode == "throw":
            raise ValueError(PROVIDER_THROW_MSG)
        grammar = (dict(PROVIDER_SENTINEL) if gate and mode == "sentinel"
                   else {"json_schema": json.dumps(ar.schema(spec))})
        tasks.append({
            "name": task["name"],
            "prompt_prefix": task["prompt_prefix"],
            "prompt_source": task["prompt_source"],
            "prompt_suffix": task["prompt_suffix"],
            "grammar": grammar,
            "inventory": task["inventory"],
            "stop_tokens": task["stop_tokens"],
        })
    return tasks


def cap_records() -> list[tuple[dict[str, Any], str, int, int]]:
    """(record, name, prompt_len, max_length) - backend.py:997-1000
    dispatch: inventory -> image_rows.output_limit(record, name, len(ids),
    max_length); ordinary -> record["_ar_max_output_tokens"] else
    MAX_OUTPUT_TOKENS (256)."""
    return [
        ({"fields": {"total": {"type": "number"}}}, "total", 500, 4096),
        ({"fields": {"total": {"type": "number"}},
          "_ar_max_output_tokens": 8}, "total", 500, 4096),
        ({"fields": {"items": {"type": "list", "_image_row_inventory": True}}},
         "items", 500, 4096),
        ({"fields": {"items": {"type": "list", "_image_row_inventory": True}}},
         "items", 500, 600),
        ({"fields": {"items": {"type": "list", "_image_row_inventory": True}}},
         "items", 3000, 4096),
    ]


def _replicate_cap(image_rows, rec: dict, name: str, plen: int,
                   mlen: int, max_tokens: int) -> dict:
    """Replicates backend.py:997-1000 (the dispatch line; output_limit
    itself is the direct oracle, image_rows.py:158-165)."""
    return (
        image_rows.output_limit(rec, name, plen, mlen)
        if image_rows.is_inventory(rec["fields"][name])
        else rec.get("_ar_max_output_tokens", max_tokens)
    )


def score_records() -> list[dict]:
    return [
        {"fields": {}},
        {"fields": {}, "_source_row_gates": []},
        {"fields": {}, "_source_row_gates": ["total"]},
        {"fields": {}, "_source_row_gates": ["a", "b"]},
    ]


def _replicate_score(record: dict) -> dict:
    """Replicates backend.py:962-967 (token NAMES - the vocab-id resolution
    is the caller's). Array domain only: the reference's set() over the
    builder's list (backend.py:200-205); non-iterables are out of domain."""
    row_gates = set(record.get("_source_row_gates", ()))
    score = ["null"]
    if row_gates:
        score.append("false")
    return score


def applies_specs() -> list[dict]:
    """The gate matrix (grounding.py:132-143 applies(spec, media=None)):
    type x knowledge x source_only x the state_only/document_only
    instruction patterns (regexes grounding.py:10-31)."""
    return [
        {"type": "text"},
        {"type": "text", "knowledge": True},
        {"type": "text", "knowledge": False},
        {"type": "number"},
        {"type": "number", "source_only": True},
        {"type": "number", "source_only": False},
        {"type": "number", "instructions": "Return the value from the state text only."},
        {"type": "number", "instructions": "Use only the supplied document."},
        {"type": "number", "instructions": "Use only this note."},
        {"type": "number", "instructions": "If the value is missing, return null."},
        {"type": "number", "instructions": "Calculate the total from the values."},
        {"type": "number", "instructions": "Compare the two totals."},
        {"type": "text", "instructions": "use only the provided text"},
        {"type": "boolean"},
        {"type": "enum", "enum": ["x"]},
        {"type": "object", "properties": {}},
        {"type": "number", "knowledge": True, "source_only": True},
    ]


def grammar_specs() -> list[dict]:
    """The fallback dumps byte contract (backend.py:795/:1006):
    json.dumps(ar.schema(spec)) - Python default separators + ensure_ascii.
    NOT the compact instruction convention (ar.py:169) and NOT grounding's
    ensure_ascii=False (grounding.py:343)."""
    return [
        {"type": "text"},
        {"type": "number", "integer": True},
        {"type": "number", "minimum": 0, "maximum": 100},
        {"type": "text", "pattern": "^[A-Z]{2}$"},
        {"type": "enum", "enum": ["paid", "due"]},
        {"type": "enum", "enum": ["café", "naïve"]},
        {"type": "text", "instructions": "quote \" and backslash \\ in instructions"},
        {"type": "object", "properties": {"a": {"type": "text"},
                                          "b": {"type": "number", "decimals": 2}},
         "required": ["a"]},
        {"type": "list", "items": {"type": "number"}},
        {"type": "boolean"},
    ]


def _replicate_fallback_grammar(ar, spec: dict) -> dict:
    """backend.py:795/:1006 verbatim expression - zero replication risk."""
    return {"json_schema": json.dumps(ar.schema(spec))}


# The stub tokenizer's fixed vocab (assembly_records): ar.EOS / "null" /
# "false" resolve to these ids; records carry eos_id/matched/null_token_id/
# excluded_token_id against them.
EOS_ID = 500
NULL_ID = 501
FALSE_ID = 502


def assembly_records() -> list[dict]:
    """GEN-3 answer-assembly battery (backend.py:229-382 scalar_result,
    replicated verbatim over the real ar/grounding/schema oracles +
    jsonschema - the reference's backend import is 3.11+-only on the
    battery's 3.10 runtime, house replication pattern). Domain: text-path
    records (output_ids is decode-layer territory), int/absent decimals
    (the contract layer owns the rest), no schema "pattern" (the
    validator subset limit), grounded values inside the double-exact
    domain. Guards record as ValueError -> invalid_argument (message-
    exact); the not_in_source path records the failure_reason quirk
    (value None, valid False, key kept)."""
    text_spec = {"type": "text"}
    num_spec = {"type": "number", "decimals": 2}
    int_spec = {"type": "number", "integer": True}
    plain_num = {"type": "number"}
    enum_spec = {"type": "enum", "enum": ["paid", "due"]}
    obj_spec = {"type": "object",
                "properties": {"a": {"type": "text"},
                               "b": {"type": "number", "decimals": 2}}}
    evidence_ws = {"text": "the  vendor\n\tname", "normalize_whitespace": True}
    return [
        {"name": "text_valid_confidence", "text": "Invoice 42",
         "finish_type": "stop", "matched": EOS_ID, "eos_id": EOS_ID,
         "completion_tokens": 3,
         "output_token_logprobs": [[-0.5, 600], [-0.3, 601]],
         "first_token_logprobs": [], "null_token_id": NULL_ID,
         "spec": text_spec, "source": None, "evidence": None,
         "provenance": None, "excluded_token_id": None},
        {"name": "text_schema_invalid", "text": "42",
         "finish_type": "stop", "matched": EOS_ID, "eos_id": EOS_ID,
         "completion_tokens": 1, "output_token_logprobs": [],
         "first_token_logprobs": [], "null_token_id": NULL_ID,
         "spec": text_spec, "source": None, "evidence": None,
         "provenance": None, "excluded_token_id": None},
        {"name": "incomplete_length", "text": "paid",
         "finish_type": "length", "matched": EOS_ID, "eos_id": EOS_ID,
         "completion_tokens": 1, "output_token_logprobs": [],
         "first_token_logprobs": [], "null_token_id": NULL_ID,
         "spec": text_spec, "source": None, "evidence": None,
         "provenance": None, "excluded_token_id": None},
        {"name": "matched_mismatch", "text": "paid",
         "finish_type": "stop", "matched": 600, "eos_id": EOS_ID,
         "completion_tokens": 1, "output_token_logprobs": [],
         "first_token_logprobs": [], "null_token_id": NULL_ID,
         "spec": text_spec, "source": None, "evidence": None,
         "provenance": None, "excluded_token_id": None},
        {"name": "matched_null", "text": "paid",
         "finish_type": "stop", "matched": None, "eos_id": EOS_ID,
         "completion_tokens": 1, "output_token_logprobs": [],
         "first_token_logprobs": [], "null_token_id": NULL_ID,
         "spec": text_spec, "source": None, "evidence": None,
         "provenance": None, "excluded_token_id": None},
        {"name": "eos_strip", "text": "paid<|im_end|>",
         "finish_type": "stop", "matched": EOS_ID, "eos_id": EOS_ID,
         "completion_tokens": 2, "output_token_logprobs": [],
         "first_token_logprobs": [], "null_token_id": NULL_ID,
         "spec": text_spec, "source": None, "evidence": None,
         "provenance": None, "excluded_token_id": None},
        {"name": "whitespace_strip", "text": "  paid \n",
         "finish_type": "stop", "matched": EOS_ID, "eos_id": EOS_ID,
         "completion_tokens": 1, "output_token_logprobs": [],
         "first_token_logprobs": [], "null_token_id": NULL_ID,
         "spec": text_spec, "source": None, "evidence": None,
         "provenance": None, "excluded_token_id": None},
        {"name": "number_decimals", "text": "1234.567",
         "finish_type": "stop", "matched": EOS_ID, "eos_id": EOS_ID,
         "completion_tokens": 1, "output_token_logprobs": [],
         "first_token_logprobs": [], "null_token_id": NULL_ID,
         "spec": num_spec, "source": None, "evidence": None,
         "provenance": None, "excluded_token_id": None},
        {"name": "number_integer", "text": "30",
         "finish_type": "stop", "matched": EOS_ID, "eos_id": EOS_ID,
         "completion_tokens": 1, "output_token_logprobs": [],
         "first_token_logprobs": [], "null_token_id": NULL_ID,
         "spec": int_spec, "source": None, "evidence": None,
         "provenance": None, "excluded_token_id": None},
        {"name": "number_half_up", "text": "10.005",
         "finish_type": "stop", "matched": EOS_ID, "eos_id": EOS_ID,
         "completion_tokens": 1, "output_token_logprobs": [],
         "first_token_logprobs": [], "null_token_id": NULL_ID,
         "spec": num_spec, "source": None, "evidence": None,
         "provenance": None, "excluded_token_id": None},
        # Passthrough (decimals None): :279 gates on decimals not None, so
        # normalize never runs - value stays the FIRST parse (30.0 float,
        # not int 30; 1000.0 float for "1e3").
        {"name": "number_passthrough_float", "text": "30.0",
         "finish_type": "stop", "matched": EOS_ID, "eos_id": EOS_ID,
         "completion_tokens": 1, "output_token_logprobs": [],
         "first_token_logprobs": [], "null_token_id": NULL_ID,
         "spec": plain_num, "source": None, "evidence": None,
         "provenance": None, "excluded_token_id": None},
        {"name": "number_passthrough_exponent", "text": "1e3",
         "finish_type": "stop", "matched": EOS_ID, "eos_id": EOS_ID,
         "completion_tokens": 1, "output_token_logprobs": [],
         "first_token_logprobs": [], "null_token_id": NULL_ID,
         "spec": plain_num, "source": None, "evidence": None,
         "provenance": None, "excluded_token_id": None},
        {"name": "parse_failure", "text": "{oops",
         "finish_type": "stop", "matched": EOS_ID, "eos_id": EOS_ID,
         "completion_tokens": 1, "output_token_logprobs": [],
         "first_token_logprobs": [], "null_token_id": NULL_ID,
         "spec": text_spec, "source": None, "evidence": None,
         "provenance": None, "excluded_token_id": None},
        {"name": "enum_valid", "text": '"paid"',
         "finish_type": "stop", "matched": EOS_ID, "eos_id": EOS_ID,
         "completion_tokens": 1, "output_token_logprobs": [],
         "first_token_logprobs": [], "null_token_id": NULL_ID,
         "spec": enum_spec, "source": None, "evidence": None,
         "provenance": None, "excluded_token_id": None},
        {"name": "enum_invalid", "text": '"void"',
         "finish_type": "stop", "matched": EOS_ID, "eos_id": EOS_ID,
         "completion_tokens": 1, "output_token_logprobs": [],
         "first_token_logprobs": [], "null_token_id": NULL_ID,
         "spec": enum_spec, "source": None, "evidence": None,
         "provenance": None, "excluded_token_id": None},
        {"name": "boolean_valid", "text": "true",
         "finish_type": "stop", "matched": EOS_ID, "eos_id": EOS_ID,
         "completion_tokens": 1, "output_token_logprobs": [],
         "first_token_logprobs": [], "null_token_id": NULL_ID,
         "spec": {"type": "boolean"}, "source": None, "evidence": None,
         "provenance": None, "excluded_token_id": None},
        {"name": "object_recursion", "text": '{"a": "x", "b": 1.005}',
         "finish_type": "stop", "matched": EOS_ID, "eos_id": EOS_ID,
         "completion_tokens": 1, "output_token_logprobs": [],
         "first_token_logprobs": [], "null_token_id": NULL_ID,
         "spec": obj_spec, "source": None, "evidence": None,
         "provenance": None, "excluded_token_id": None},
        {"name": "object_child_invalid", "text": '{"a": "x", "b": "no"}',
         "finish_type": "stop", "matched": EOS_ID, "eos_id": EOS_ID,
         "completion_tokens": 1, "output_token_logprobs": [],
         "first_token_logprobs": [], "null_token_id": NULL_ID,
         "spec": obj_spec, "source": None, "evidence": None,
         "provenance": None, "excluded_token_id": None},
        # Null values are schema-legal (the nullable None member): valid
        # TRUE with value None - the grounding/confidence skips key off
        # `value is not None` / token_logprobs truthiness.
        {"name": "enum_null_value", "text": "null",
         "finish_type": "stop", "matched": EOS_ID, "eos_id": EOS_ID,
         "completion_tokens": 1, "output_token_logprobs": [],
         "first_token_logprobs": [], "null_token_id": NULL_ID,
         "spec": enum_spec, "source": None, "evidence": None,
         "provenance": None, "excluded_token_id": None},
        {"name": "text_null_value", "text": "null",
         "finish_type": "stop", "matched": EOS_ID, "eos_id": EOS_ID,
         "completion_tokens": 1, "output_token_logprobs": [],
         "first_token_logprobs": [], "null_token_id": NULL_ID,
         "spec": text_spec, "source": None, "evidence": None,
         "provenance": None, "excluded_token_id": None},
        {"name": "evidence_null_value", "text": "null",
         "finish_type": "stop", "matched": EOS_ID, "eos_id": EOS_ID,
         "completion_tokens": 1, "output_token_logprobs": [],
         "first_token_logprobs": [], "null_token_id": NULL_ID,
         "spec": text_spec,
         "source": None,
         "evidence": {"text": "unrelated", "normalize_whitespace": False},
         "provenance": None, "excluded_token_id": None},
        # Evidence spans (literal + numerals + whitespace-normalized).
        {"name": "evidence_text_found", "text": '"Invoice 42"',
         "finish_type": "stop", "matched": EOS_ID, "eos_id": EOS_ID,
         "completion_tokens": 1, "output_token_logprobs": [[-0.4, 600]],
         "first_token_logprobs": [], "null_token_id": NULL_ID,
         "spec": text_spec, "source": None,
         "evidence": {"text": "The vendor is Invoice 42 ok",
                      "normalize_whitespace": False},
         "provenance": None, "excluded_token_id": None},
        {"name": "evidence_text_not_found", "text": '"Invoice 42"',
         "finish_type": "stop", "matched": EOS_ID, "eos_id": EOS_ID,
         "completion_tokens": 1, "output_token_logprobs": [],
         "first_token_logprobs": [], "null_token_id": NULL_ID,
         "spec": text_spec, "source": None,
         "evidence": {"text": "unrelated", "normalize_whitespace": False},
         "provenance": None, "excluded_token_id": None},
        {"name": "evidence_whitespace_normalized", "text": '"vendor name"',
         "finish_type": "stop", "matched": EOS_ID, "eos_id": EOS_ID,
         "completion_tokens": 1, "output_token_logprobs": [],
         "first_token_logprobs": [], "null_token_id": NULL_ID,
         "spec": text_spec, "source": None, "evidence": evidence_ws,
         "provenance": None, "excluded_token_id": None},
        {"name": "evidence_number_found", "text": "42",
         "finish_type": "stop", "matched": EOS_ID, "eos_id": EOS_ID,
         "completion_tokens": 1, "output_token_logprobs": [],
         "first_token_logprobs": [], "null_token_id": NULL_ID,
         "spec": plain_num, "source": None,
         "evidence": {"text": "total 42 due", "normalize_whitespace": False},
         "provenance": None, "excluded_token_id": None},
        # nullable=False: schema_disallows_null wins over scored scores.
        {"name": "nullable_false", "text": '"paid"',
         "finish_type": "stop", "matched": EOS_ID, "eos_id": EOS_ID,
         "completion_tokens": 1, "output_token_logprobs": [[-0.2, 600]],
         "first_token_logprobs": [[-0.7, 501]], "null_token_id": NULL_ID,
         "spec": {"type": "text", "nullable": False}, "source": None,
         "evidence": None, "provenance": None, "excluded_token_id": None},
        # p_null / p_excluded from the first-token scores (+ guards).
        {"name": "p_null_from_scores", "text": "paid",
         "finish_type": "stop", "matched": EOS_ID, "eos_id": EOS_ID,
         "completion_tokens": 1, "output_token_logprobs": [],
         "first_token_logprobs": [[-0.6931471805599453, 501], [-1.2, 502]],
         "null_token_id": NULL_ID,
         "spec": text_spec, "source": None, "evidence": None,
         "provenance": None, "excluded_token_id": None},
        {"name": "p_null_guard_throw", "text": "paid",
         "finish_type": "stop", "matched": EOS_ID, "eos_id": EOS_ID,
         "completion_tokens": 1, "output_token_logprobs": [],
         "first_token_logprobs": [[-1.0, 502]], "null_token_id": NULL_ID,
         "spec": text_spec, "source": None, "evidence": None,
         "provenance": None, "excluded_token_id": None},
        {"name": "p_null_positive_throw", "text": "paid",
         "finish_type": "stop", "matched": EOS_ID, "eos_id": EOS_ID,
         "completion_tokens": 1, "output_token_logprobs": [],
         "first_token_logprobs": [[0.5, 501]], "null_token_id": NULL_ID,
         "spec": text_spec, "source": None, "evidence": None,
         "provenance": None, "excluded_token_id": None},
        {"name": "p_excluded_pair", "text": "paid",
         "finish_type": "stop", "matched": EOS_ID, "eos_id": EOS_ID,
         "completion_tokens": 1, "output_token_logprobs": [],
         "first_token_logprobs": [[-0.1, 502], [-0.2, 501]],
         "null_token_id": NULL_ID,
         "spec": text_spec, "source": None, "evidence": None,
         "provenance": None, "excluded_token_id": FALSE_ID},
        {"name": "p_excluded_guard_throw", "text": "paid",
         "finish_type": "stop", "matched": EOS_ID, "eos_id": EOS_ID,
         "completion_tokens": 1, "output_token_logprobs": [],
         "first_token_logprobs": [[-0.1, 501]], "null_token_id": NULL_ID,
         "spec": text_spec, "source": None, "evidence": None,
         "provenance": None, "excluded_token_id": FALSE_ID},
        {"name": "confidence_guard_throw", "text": "paid",
         "finish_type": "stop", "matched": EOS_ID, "eos_id": EOS_ID,
         "completion_tokens": 1, "output_token_logprobs": [[2.0, 600]],
         "first_token_logprobs": [], "null_token_id": NULL_ID,
         "spec": text_spec, "source": None, "evidence": None,
         "provenance": None, "excluded_token_id": None},
        {"name": "valid_no_logprobs", "text": "paid",
         "finish_type": "stop", "matched": EOS_ID, "eos_id": EOS_ID,
         "completion_tokens": 1, "output_token_logprobs": [],
         "first_token_logprobs": [], "null_token_id": NULL_ID,
         "spec": text_spec, "source": None, "evidence": None,
         "provenance": None, "excluded_token_id": None},
        # Provenance number span + the source text-span fallbacks.
        {"name": "provenance_number_span", "text": "1234.57",
         "finish_type": "stop", "matched": EOS_ID, "eos_id": EOS_ID,
         "completion_tokens": 1, "output_token_logprobs": [],
         "first_token_logprobs": [], "null_token_id": NULL_ID,
         "spec": num_spec, "source": None, "evidence": None,
         "provenance": {"text": "total 1234.57 due",
                        "normalize_whitespace": False},
         "excluded_token_id": None},
        {"name": "source_text_span", "text": '"Invoice 42"',
         "finish_type": "stop", "matched": EOS_ID, "eos_id": EOS_ID,
         "completion_tokens": 1, "output_token_logprobs": [],
         "first_token_logprobs": [], "null_token_id": NULL_ID,
         "spec": text_spec, "source": "Vendor: Invoice 42 paid",
         "evidence": None, "provenance": None, "excluded_token_id": None},
        {"name": "source_text_multi", "text": '"Invoice 42"',
         "finish_type": "stop", "matched": EOS_ID, "eos_id": EOS_ID,
         "completion_tokens": 1, "output_token_logprobs": [],
         "first_token_logprobs": [], "null_token_id": NULL_ID,
         "spec": text_spec, "source": "Invoice 42 and Invoice 42",
         "evidence": None, "provenance": None, "excluded_token_id": None},
        {"name": "unicode_span", "text": '"Zürich 東京"',
         "finish_type": "stop", "matched": EOS_ID, "eos_id": EOS_ID,
         "completion_tokens": 1, "output_token_logprobs": [],
         "first_token_logprobs": [], "null_token_id": NULL_ID,
         "spec": text_spec, "source": "City Zürich 東京 now",
         "evidence": None, "provenance": None, "excluded_token_id": None},
        # "1e999" parses to inf (no exception): the :266-267 guard fires
        # -> value None, valid False (the C++ parse domain converges via
        # the same guard or the parse-failure catch).
        {"name": "nonfinite_token", "text": "1e999",
         "finish_type": "stop", "matched": EOS_ID, "eos_id": EOS_ID,
         "completion_tokens": 1, "output_token_logprobs": [],
         "first_token_logprobs": [], "null_token_id": NULL_ID,
         "spec": num_spec, "source": None, "evidence": None,
         "provenance": None, "excluded_token_id": None},
        # Non-str instructions + whitespace-normalized evidence: the schema
        # path ignores instructions (ar.schema text branch), so the
        # reference TypeError fires INSIDE span - allows_whitespace_-
        # normalization reads instructions (grounding.py:73) - and the
        # :293-294 except nulls value. Pins the port's span-catch
        # value-null parity (GEN-3b).
        {"name": "span_instructions_typeerror", "text": '"vendor name"',
         "finish_type": "stop", "matched": EOS_ID, "eos_id": EOS_ID,
         "completion_tokens": 1, "output_token_logprobs": [],
         "first_token_logprobs": [], "null_token_id": NULL_ID,
         "spec": {"type": "text", "instructions": 42}, "source": None,
         "evidence": evidence_ws,
         "provenance": None, "excluded_token_id": None},
        # Validator keyword pins (GEN-4 join fix): js_is_valid now
        # enforces the array/object keywords ar_schema emits -
        # minItems/maxItems/items and properties/required/
        # additionalProperties. The inventory minItems rejection is
        # pinned end-to-end by the stage-runners battery
        # (b_cap_dispatch_ordinary_inventory); these pin the rest
        # through scalar_result directly.
        {"name": "inventory_list_valid",
         "text": '[{"label": "x"}]',
         "finish_type": "stop", "matched": EOS_ID, "eos_id": EOS_ID,
         "completion_tokens": 1, "output_token_logprobs": [],
         "first_token_logprobs": [], "null_token_id": NULL_ID,
         "spec": {"type": "list", "_image_row_inventory": True,
                  "max_items": 3},
         "source": None, "evidence": None,
         "provenance": None, "excluded_token_id": None},
        {"name": "inventory_list_items_invalid",
         "text": '["ok"]',
         "finish_type": "stop", "matched": EOS_ID, "eos_id": EOS_ID,
         "completion_tokens": 1, "output_token_logprobs": [],
         "first_token_logprobs": [], "null_token_id": NULL_ID,
         "spec": {"type": "list", "_image_row_inventory": True,
                  "max_items": 3},
         "source": None, "evidence": None,
         "provenance": None, "excluded_token_id": None},
        {"name": "inventory_list_maxitems_invalid",
         "text": '[{"label": "a"}, {"label": "b"}, {"label": "c"}]',
         "finish_type": "stop", "matched": EOS_ID, "eos_id": EOS_ID,
         "completion_tokens": 1, "output_token_logprobs": [],
         "first_token_logprobs": [], "null_token_id": NULL_ID,
         "spec": {"type": "list", "_image_row_inventory": True,
                  "max_items": 1},
         "source": None, "evidence": None,
         "provenance": None, "excluded_token_id": None},
        {"name": "object_missing_required",
         "text": '{"a": "x"}',
         "finish_type": "stop", "matched": EOS_ID, "eos_id": EOS_ID,
         "completion_tokens": 1, "output_token_logprobs": [],
         "first_token_logprobs": [], "null_token_id": NULL_ID,
         "spec": obj_spec, "source": None, "evidence": None,
         "provenance": None, "excluded_token_id": None},
        {"name": "object_extra_key",
         "text": '{"a": "x", "b": 1.0, "c": 2}',
         "finish_type": "stop", "matched": EOS_ID, "eos_id": EOS_ID,
         "completion_tokens": 1, "output_token_logprobs": [],
         "first_token_logprobs": [], "null_token_id": NULL_ID,
         "spec": obj_spec, "source": None, "evidence": None,
         "provenance": None, "excluded_token_id": None},
        # properties recursion - the 6th keyword pin (advisory-caught
        # gap): a STRING child receiving a NUMBER is the one violation
        # class the object-normalize path cannot catch independently
        # (text children pass through untouched), so only properties
        # enforcement flips it. object_child_invalid (number child,
        # '{"a": "x", "b": "no"}') was green pre-fix via the normalize
        # ValueError path - validator-independent, not a properties pin.
        {"name": "object_string_child_invalid",
         "text": '{"a": 5, "b": 1.0}',
         "finish_type": "stop", "matched": EOS_ID, "eos_id": EOS_ID,
         "completion_tokens": 1, "output_token_logprobs": [],
         "first_token_logprobs": [], "null_token_id": NULL_ID,
         "spec": obj_spec, "source": None, "evidence": None,
         "provenance": None, "excluded_token_id": None},
    ]


def _replicate_assembly(ar, grounding, zs, case: dict) -> dict:
    """backend.py:229-382 scalar_result over record inputs. The tokenizer
    seam: a stub resolving ar.EOS / "null" to the fixed ids the records
    carry; decode() is unreachable (text-path records only - the
    output_ids path is decode-layer territory)."""
    meta_info = {
        "finish_reason": {"type": case["finish_type"], "matched": case["matched"]},
        "completion_tokens": case["completion_tokens"],
        "output_token_logprobs": case["output_token_logprobs"],
        "output_token_ids_logprobs": (
            [case["first_token_logprobs"]] if case["first_token_logprobs"] else []
        ),
    }
    result = {"meta_info": meta_info, "text": case["text"]}

    class _StubTokenizer:
        def convert_tokens_to_ids(self, token: str) -> int:
            return {ar.EOS: EOS_ID, "null": NULL_ID}[token]

        def decode(self, *args: Any, **kwargs: Any) -> str:
            raise AssertionError("decode() unreachable: text-path records only")

    evidence = (
        grounding.Source(case["evidence"]["text"],
                         normalize_whitespace=case["evidence"]["normalize_whitespace"])
        if case.get("evidence")
        else None
    )
    provenance = (
        grounding.Source(case["provenance"]["text"],
                         normalize_whitespace=case["provenance"]["normalize_whitespace"])
        if case.get("provenance")
        else None
    )
    return _scalar_result_replicated(
        ar, zs, result, case["spec"], _StubTokenizer(), case.get("source"),
        evidence, case.get("excluded_token_id"), provenance)


def _scalar_result_replicated(ar, zs, result, spec, tokenizer,
                              source=None, evidence=None,
                              excluded_token_id=None, provenance=None):
    """backend.py:239-382 verbatim (the reference body, `self` dropped;
    ar/zs passed instead of imported). Zero replication risk - house
    pattern (the _replicate_fallback_grammar precedent)."""
    from decimal import Decimal  # noqa: PLC0415
    from jsonschema import Draft202012Validator, ValidationError  # noqa: PLC0415

    meta = result.get("meta_info", {})
    finish = meta.get("finish_reason", {}) or {}
    eos = tokenizer.convert_tokens_to_ids(ar.EOS)
    complete = finish.get("type") == "stop" and finish.get("matched") == eos
    ids = result.get("output_ids")
    if ids is not None:
        ids = ids[:-1] if ids and ids[-1] == eos else ids
        raw = tokenizer.decode(
            ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
    else:
        raw = result.get("text", "")
        if complete and raw.endswith(ar.EOS):
            raw = raw[: -len(ar.EOS)]
    raw = raw.strip()
    value = None
    valid = False
    span = None
    failure_reason = None
    if complete:
        try:
            value = json.loads(
                raw, parse_constant=lambda s: (_ for _ in ()).throw(ValueError(s))
            )
            Draft202012Validator(ar.schema(spec)).validate(value)
            if isinstance(value, float) and (not math.isfinite(value)):
                raise ValueError("Nonfinite number")
            if value is not None and evidence is not None:
                literal = json.loads(raw, parse_float=Decimal, parse_int=Decimal)
                (found, span) = (
                    evidence.span(literal, spec=spec)
                    if getattr(evidence, "normalize_whitespace", False)
                    else evidence.span(literal)
                )
                if not found:
                    failure_reason = "not_in_source"
                    raise ValueError("AR extraction is not a literal source value")
            decimals = zs.allowed_decimals(spec) if spec["type"] == "number" else None
            if value is not None and decimals is not None:
                literal = json.loads(raw, parse_float=Decimal, parse_int=Decimal)
                value = ar.normalize_number(literal, spec)
                Draft202012Validator(ar.schema(spec)).validate(value)
            if value is not None and spec["type"] == "object":
                precise = json.loads(raw, parse_float=Decimal, parse_int=Decimal)
                value = {
                    name: ar.normalize_number(precise[name], child)
                    if child["type"] == "number"
                    else value[name]
                    for (name, child) in spec["properties"].items()
                }
                Draft202012Validator(ar.schema(spec)).validate(value)
            valid = True
        except (ValueError, TypeError, ValidationError):
            value = None
    prediction = {
        "value": value,
        "valid": valid,
        "complete": complete,
        "decoder": ar.VERSION,
        "tokens": int(meta.get("completion_tokens", 0)),
        "raw": raw,
        "span": span if valid else None,
    }
    if failure_reason is not None:
        prediction["failure_reason"] = failure_reason
    if valid and evidence is not None and (value is not None):
        prediction["grounding_method"] = "literal_source"
        if span is not None:
            prediction["span_method"] = "unique_literal_match"
        if (
            getattr(evidence, "normalize_whitespace", False)
            and isinstance(value, str)
            and (value not in evidence.text)
        ):
            prediction["grounding_method"] = "whitespace_normalized_source"
            if span is not None:
                prediction["span_method"] = "unique_whitespace_normalized_match"
    token_logprobs = meta.get("output_token_logprobs")
    null_scores = meta.get("output_token_ids_logprobs")
    if excluded_token_id is not None:
        score = (
            next(
                (
                    float(token[0])
                    for token in null_scores[0]
                    if token[1] == excluded_token_id
                ),
                None,
            )
            if null_scores
            else None
        )
        if score is None or math.isnan(score) or score > 1e-06:
            raise ValueError(
                "Transformers omitted a valid row-exclusion log probability"
            )
        prediction.update(
            p_excluded=math.exp(min(0.0, score)),
            p_excluded_method="ar_first_token_false_probability",
        )
    if not spec.get("nullable", True):
        prediction.update(p_null=0.0, p_null_method="schema_disallows_null")
    elif null_scores:
        null_id = tokenizer.convert_tokens_to_ids("null")
        score = next(
            (float(token[0]) for token in null_scores[0] if token[1] == null_id), None
        )
        if score is None or math.isnan(score) or score > 1e-06:
            raise ValueError("Transformers omitted a valid null-token log probability")
        prediction.update(
            p_null=math.exp(min(0.0, score)),
            p_null_method="ar_first_token_null_probability",
        )
    if valid and token_logprobs:
        log_probability = sum((float(token[0]) for token in token_logprobs))
        if not math.isfinite(log_probability) or log_probability > 1e-06:
            raise ValueError("Transformers returned invalid token log probabilities")
        prediction.update(
            confidence=math.exp(min(0.0, log_probability)),
            log_probability=log_probability,
            confidence_method="ar_sequence_probability",
        )
    elif not valid:
        prediction["confidence"] = 0.0
    if (
        valid
        and evidence is None
        and (provenance is not None)
        and (value is not None)
        and (spec["type"] == "number")
    ):
        literal = json.loads(raw, parse_float=Decimal, parse_int=Decimal)
        (found, literal_span) = provenance.span(literal)
        if found and literal_span is not None:
            prediction.update(span=literal_span, span_method="unique_literal_match")
    if valid and evidence is None and isinstance(value, str) and value and source:
        start = source.find(value)
        if start >= 0 and source.find(value, start + 1) < 0:
            prediction.update(
                span=[start, start + len(value)], span_method="unique_literal_match"
            )
    return prediction


# ---------------------------------------------------------------- GEN-4: stage runners

class _RunnerGuardError(Exception):
    """The runner-level omission guards (backend.py:1046-1065, pin 7):
    the reference's ClairInferenceError -> the port's std::runtime_error.
    guard: which sequential scan fired - the confidence scan over ALL
    predictions precedes the p_null scan (the reference's two any()
    scans); the messages embed no name, so iteration order is not
    observable."""

    def __init__(self, guard: str, message: str,
                 requests: list | None = None):
        super().__init__(message)
        self.guard = guard
        self.message = message
        # the partially captured decode requests: the guards fire only
        # after ALL tasks decoded+assembled (pin 7), so guard cases pin
        # the full request list too (the battery compares it).
        self.requests = requests or []


RUNNER_CONFIDENCE_GUARD = "Transformers omitted generation log probabilities"
RUNNER_PNULL_GUARD = "Transformers omitted null-token log probabilities"

# The surgery's synthetic encode vocab (backend.py:1124/1126-1128/:1139:
# the runner encodes exactly two texts per run - ar_extraction_instruction
# (the match subsequence) + the field's replacement instruction, chosen
# by the precomputed rule). Filler/prompt tokens stay below 900;
# instruction tokens at 910+.
EXTRACTION_IDS = [910, 911, 912]
COMPUTATION_IDS = [920, 921]
RECOVERY_IDS = [930, 931]


def _decode_facts(text: str, completion_tokens: int = 1,
                  output_logprobs: list | None = None,
                  first_logprobs: list | None = None,
                  finished_by_stop: bool = True,
                  matched_stop_token: int | None = EOS_ID) -> dict:
    """One scripted decode result: the six ar_answer_meta decode-fact
    fields (the runner overwrites eos_token_id/null_token_id from the
    seams itself - header GEN-4). matched_stop_token: an explicit int
    is passed through (-1 exercises the battery's LLAMA_TOKEN_NULL
    branch); the None default folds to EOS_ID, which the runner
    overwrites from the seams. finished_by_stop folds the reference's
    finish_reason.type == "stop" domain."""
    return {
        "text": text,
        "completion_tokens": completion_tokens,
        "finished_by_stop": finished_by_stop,
        "matched_stop_token": (EOS_ID if matched_stop_token is None
                               else matched_stop_token),
        "output_token_logprobs": output_logprobs or [],
        "first_token_logprobs": first_logprobs or [],
    }


def _runner_seams(ar, max_length: int) -> dict:
    """The seams fixture: the encode vocab (the three instruction texts
    the runner encodes) + the token_id table (the house stub ids) +
    max_length (the surgery length gate + the cap resolution input)."""
    return {
        "encode_vocab": {
            ar.EXTRACTION_INSTRUCTION: EXTRACTION_IDS,
            ar.COMPUTATION_INSTRUCTION: COMPUTATION_IDS,
            ar.RECOVERY_INSTRUCTION: RECOVERY_IDS,
        },
        "token_ids": {ar.EOS: EOS_ID, "null": NULL_ID, "false": FALSE_ID},
        "max_length": max_length,
    }


def stage_runner_records(ar) -> list[dict]:
    """GEN-4 runner battery (the GEN-4 plan's coverage matrix - the
    minimum record set). Decode is scripted per fixture (the reference's
    decode is model-bound; the decode entry itself is battery-verified
    with the model smoke). Repair records are machine-built executor
    shapes: stage a (server-executor.cpp:839-861), stage b flags
    (server-row-omission.cpp:778-779), stage c (server-executor.cpp:
    1003-1008). Surgery prompts embed the extraction-instruction
    subsequence (EXTRACTION_IDS) at fixture positions; stages b/c carry
    it in one record to pin the no-surgery path. Repair flags are inert
    on every stage (the runner reads none of them). The GEN-4 review
    added the hardened pins: F1 empty-container knowledge truthiness,
    F2 guard-after-full-assembly request capture, F3 stage-a media
    passthrough."""
    E = EXTRACTION_IDS
    return [
        # -- stage a surgery: exactly one match (computation + recovery) --
        {"name": "a_surgery_single_match_computation", "stage": "a",
         "record": {
             "fields": {"total": {"type": "number", "source_only": True}},
             "input": "Total 42.50 due",
             "_ar_source": True,
             "_ar_tasks": [["total", [10, 11] + E + [12, 13], None]],
             "_null_recovery": True,
             "_ar_prefix": None,
             "_ar_group_prefixes": [],
             "_ar_media_groups": [],
             "_null_recovery_fields": [
                 {"name": "total", "instruction": "computation"}],
         },
         "seams": _runner_seams(ar, 64),
         "decode_script": {
             "total": _decode_facts(
                 "42.50", completion_tokens=2,
                 output_logprobs=[[-0.4, 600], [-0.3, 601]],
                 first_logprobs=[[-0.6931471805599453, NULL_ID]]),
         }},
        # review F3 (pin 11): stage-a surgery passes the task's media
        # through to the decode request - a surviving task with media
        # pins the triple's third element on the surgery path
        {"name": "a_surgery_media_passthrough", "stage": "a",
         "record": {
             "fields": {"total": {"type": "number"}},
             "input": "Total 42.50 due",
             "_ar_source": True,
             "_ar_tasks": [["total", [10, 11] + E + [12, 13], {"page": 2}]],
             "_null_recovery": True,
             "_ar_prefix": None,
             "_ar_group_prefixes": [],
             "_ar_media_groups": [],
             "_null_recovery_fields": [
                 {"name": "total", "instruction": "computation"}],
         },
         "seams": _runner_seams(ar, 64),
         "decode_script": {
             "total": _decode_facts(
                 "42.50", completion_tokens=2,
                 output_logprobs=[[-0.4, 600], [-0.3, 601]],
                 first_logprobs=[[-0.6931471805599453, NULL_ID]]),
         }},
        # recovery rule + the ctx.source text-span fallback (the input
        # string reaches the scalar_result text-span path)
        {"name": "a_surgery_single_match_recovery_source_span", "stage": "a",
         "record": {
             "fields": {"vendor": {"type": "text"}},
             "input": "Vendor: Acme Corp paid",
             "_ar_tasks": [["vendor", [20, 21] + E + [22], None]],
             "_null_recovery": True,
             "_ar_prefix": None,
             "_ar_group_prefixes": [],
             "_ar_media_groups": [],
             "_null_recovery_fields": [
                 {"name": "vendor", "instruction": "recovery"}],
         },
         "seams": _runner_seams(ar, 64),
         "decode_script": {
             "vendor": _decode_facts(
                 '"Acme Corp"',
                 output_logprobs=[[-0.5, 600]],
                 first_logprobs=[[-0.6931471805599453, NULL_ID]]),
         }},
        # zero-match skip: a partial prefix (first-token equality only,
        # full-sequence equality fails) never matches (backend.py:1140-1146)
        {"name": "a_surgery_zero_match_skip", "stage": "a",
         "record": {
             "fields": {"total": {"type": "number"},
                        "vendor": {"type": "text"}},
             "input": "Total 7 due at Acme",
             "_ar_source": True,
             "_ar_tasks": [
                 ["total", [10] + E + [11], None],
                 ["vendor", [20, 21, 910, 911], None],
             ],
             "_null_recovery": True,
             "_ar_prefix": None,
             "_ar_group_prefixes": [],
             "_ar_media_groups": [],
             "_null_recovery_fields": [
                 {"name": "total", "instruction": "computation"},
                 {"name": "vendor", "instruction": "computation"}],
         },
         "seams": _runner_seams(ar, 64),
         "decode_script": {
             "total": _decode_facts(
                 "7",
                 output_logprobs=[[-0.4, 600]],
                 first_logprobs=[[-0.6931471805599453, NULL_ID]]),
         }},
        # many-match skip: two embeddings -> the task is skipped while
        # the exactly-one task proceeds
        {"name": "a_surgery_many_match_skip", "stage": "a",
         "record": {
             "fields": {"total": {"type": "number"},
                        "note": {"type": "text"}},
             "input": "Total 9 done",
             "_ar_source": True,
             "_ar_tasks": [
                 ["total", [10] + E + [11] + E + [12], None],
                 ["note", [20] + E + [21], None],
             ],
             "_null_recovery": True,
             "_ar_prefix": None,
             "_ar_group_prefixes": [],
             "_ar_media_groups": [],
             "_null_recovery_fields": [
                 {"name": "total", "instruction": "computation"},
                 {"name": "note", "instruction": "computation"}],
         },
         "seams": _runner_seams(ar, 64),
         "decode_script": {
             "note": _decode_facts(
                 '"done"',
                 output_logprobs=[[-0.5, 600]],
                 first_logprobs=[[-0.6931471805599453, NULL_ID]]),
         }},
        # length gate: the post-surgery prompt over seams.max_length is
        # skipped (backend.py:1149-1150); the short task survives
        {"name": "a_surgery_over_length_skip", "stage": "a",
         "record": {
             "fields": {"total": {"type": "number"},
                        "note": {"type": "text"}},
             "input": "Total 3 due",
             "_ar_source": True,
             "_ar_tasks": [
                 ["total", [10, 11, 12] + E + [13, 14, 15, 16, 17, 18, 19, 20],
                  None],
                 ["note", [30] + E + [31], None],
             ],
             "_null_recovery": True,
             "_ar_prefix": None,
             "_ar_group_prefixes": [],
             "_ar_media_groups": [],
             "_null_recovery_fields": [
                 {"name": "total", "instruction": "computation"},
                 {"name": "note", "instruction": "computation"}],
         },
         "seams": _runner_seams(ar, 12),
         "decode_script": {
             "note": _decode_facts(
                 '"ok"',
                 output_logprobs=[[-0.5, 600]],
                 first_logprobs=[[-0.6931471805599453, NULL_ID]]),
         }},
        # name-not-in-fields skip: a perfect single match does not save a
        # task absent from the field list (backend.py:1131-1132)
        {"name": "a_surgery_name_not_in_fields_skip", "stage": "a",
         "record": {
             "fields": {"total": {"type": "number"},
                        "vendor": {"type": "text"}},
             "input": "Vendor: Beta total 8",
             "_ar_source": True,
             "_ar_tasks": [
                 ["total", [10] + E + [11], None],
                 ["vendor", [20] + E + [21], None],
             ],
             "_null_recovery": True,
             "_ar_prefix": None,
             "_ar_group_prefixes": [],
             "_ar_media_groups": [],
             "_null_recovery_fields": [
                 {"name": "vendor", "instruction": "computation"}],
         },
         "seams": _runner_seams(ar, 64),
         "decode_script": {
             "vendor": _decode_facts(
                 '"Beta"',
                 output_logprobs=[[-0.5, 600]],
                 first_logprobs=[[-0.6931471805599453, NULL_ID]]),
         }},
        # zero survivors -> the empty answer map (backend.py:1092
        # `if repair["_ar_tasks"]:` - no decode at all)
        {"name": "a_surgery_all_skipped_empty_answers", "stage": "a",
         "record": {
             "fields": {"total": {"type": "number"},
                        "note": {"type": "text"}},
             "input": "Total 5 due",
             "_ar_source": True,
             "_ar_tasks": [
                 ["total", [10, 11, 12], None],
                 ["note", [20, 21, 22, 23, 24, 25, 26] + E + [27, 28, 29, 30, 31, 32],
                  None],
             ],
             "_null_recovery": True,
             "_ar_prefix": None,
             "_ar_group_prefixes": [],
             "_ar_media_groups": [],
             "_null_recovery_fields": [
                 {"name": "total", "instruction": "computation"},
                 {"name": "note", "instruction": "computation"}],
         },
         "seams": _runner_seams(ar, 12),
         "decode_script": {}},
        # duplicate task names: both decode (two requests, task order),
        # the answer map is last-wins (the reference's dict-comprehension
        # semantics; the differing retry_task_len makes it observable)
        {"name": "a_surgery_duplicate_names_last_wins", "stage": "a",
         "record": {
             "fields": {"total": {"type": "number"}},
             "input": "Total 6 due",
             "_ar_source": True,
             "_ar_tasks": [
                 ["total", [10] + E + [11], None],
                 ["total", [10, 12] + E + [11], None],
             ],
             "_null_recovery": True,
             "_ar_prefix": None,
             "_ar_group_prefixes": [],
             "_ar_media_groups": [],
             "_null_recovery_fields": [
                 {"name": "total", "instruction": "computation"}],
         },
         "seams": _runner_seams(ar, 64),
         "decode_script": {
             "total": _decode_facts(
                 "6", completion_tokens=3,
                 output_logprobs=[[-0.4, 600]],
                 first_logprobs=[[-0.6931471805599453, NULL_ID]]),
         }},
        # -- parameters: cap override + constraint grammar (stage b) ----
        {"name": "b_cap_override_and_constraint_grammar", "stage": "b",
         "record": {
             "fields": {"total": {"type": "number"},
                        "vendor": {"type": "text"}},
             "input": "Total 42 due at Vendor",
             "_ar_source": True,
             "_ar_max_output_tokens": 8,
             "_ar_constraints": {"total": {"ebnf": 'root = "42";'}},
             "_ar_tasks": [
                 ["total", [40, 41, 42], None],
                 ["vendor", [50, 51, 52], None],
             ],
             "_null_recovery": True,
             "_row_omission_recovery": True,
         },
         "seams": _runner_seams(ar, 4096),
         "decode_script": {
             "total": _decode_facts(
                 "42",
                 output_logprobs=[[-0.4, 600]],
                 first_logprobs=[[-0.6931471805599453, NULL_ID]]),
             "vendor": _decode_facts(
                 '"Vendor"',
                 output_logprobs=[[-0.5, 600]],
                 first_logprobs=[[-0.6931471805599453, NULL_ID]]),
         }},
        # cap dispatch: ordinary default 256 vs inventory output_limit
        # (backend.py:996-1000); the repair task ids pass through
        # unsurgeryed (stages b/c have no surgery)
        {"name": "b_cap_dispatch_ordinary_inventory", "stage": "b",
         "record": {
             "fields": {"note": {"type": "text"},
                        "items": {"type": "list", "_image_row_inventory": True,
                                  "max_items": 3}},
             "input": "Some hi note",
             "_ar_source": True,
             "_ar_tasks": [
                 ["note", [60, 61, 62], None],
                 ["items", [70, 71, 72, 73, 74, 75], None],
             ],
             "_null_recovery": True,
             "_row_omission_recovery": True,
         },
         "seams": _runner_seams(ar, 4096),
         "decode_script": {
             "note": _decode_facts(
                 '"hi"',
                 output_logprobs=[[-0.5, 600]],
                 first_logprobs=[[-0.6931471805599453, NULL_ID]]),
             "items": _decode_facts(
                 "[]",
                 output_logprobs=[[-0.3, 600]],
                 first_logprobs=[[-0.6931471805599453, NULL_ID]]),
         }},
        # -- assembly gating: the source-presence marker variants + the
        # applies gate (_ar_sources[name] hit, a null entry overriding a
        # non-null _ar_source, the _ar_source fallback, knowledge gate) --
        {"name": "b_assembly_marker_variants_and_gate", "stage": "b",
         "record": {
             "fields": {"total": {"type": "number", "source_only": True},
                        "vendor": {"type": "text"},
                        "cell": {"type": "text"},
                        "fact": {"type": "text", "knowledge": True}},
             "input": "Total 11 at Vendor for cell ok prior knowledge",
             "_ar_sources": {"total": True, "vendor": None},
             "_ar_source": True,
             "_ar_tasks": [
                 ["total", [110, 111, 112], None],
                 ["vendor", [120, 121, 122], None],
                 ["cell", [130, 131, 132], None],
                 ["fact", [140, 141, 142], None],
             ],
             "_null_recovery": True,
             "_row_omission_recovery": True,
         },
         "seams": _runner_seams(ar, 4096),
         "decode_script": {
             "total": _decode_facts(
                 "11",
                 output_logprobs=[[-0.4, 600]],
                 first_logprobs=[[-0.6931471805599453, NULL_ID]]),
             "vendor": _decode_facts(
                 '"Vendor"',
                 output_logprobs=[[-0.5, 600]],
                 first_logprobs=[[-0.6931471805599453, NULL_ID]]),
             "cell": _decode_facts(
                 '"ok"',
                 output_logprobs=[[-0.5, 600]],
                 first_logprobs=[[-0.6931471805599453, NULL_ID]]),
             "fact": _decode_facts(
                 '"prior"',
                 output_logprobs=[[-0.5, 600]],
                 first_logprobs=[[-0.6931471805599453, NULL_ID]]),
         }},
        # provenance matrix: media-null + knowledge-falsy ON (the run's
        # Source stands in for the marker), media-present OFF (the
        # applies gate is media-dependent too), knowledge-truthy OFF
        {"name": "b_assembly_provenance_matrix", "stage": "b",
         "record": {
             "fields": {"amount": {"type": "number"},
                        "qty": {"type": "number"},
                        "claim": {"type": "number", "knowledge": True}},
             "input": "amount 33 qty 44 claim 55",
             "_ar_sources": {"amount": True, "qty": True, "claim": True},
             "_ar_tasks": [
                 ["amount", [80, 81, 82], None],
                 ["qty", [90, 91, 92], {"page": 1}],
                 ["claim", [100, 101, 102], None],
             ],
             "_null_recovery": True,
             "_row_omission_recovery": True,
         },
         "seams": _runner_seams(ar, 4096),
         "decode_script": {
             "amount": _decode_facts(
                 "33",
                 output_logprobs=[[-0.4, 600]],
                 first_logprobs=[[-0.6931471805599453, NULL_ID]]),
             "qty": _decode_facts(
                 "44",
                 output_logprobs=[[-0.4, 600]],
                 first_logprobs=[[-0.6931471805599453, NULL_ID]]),
             "claim": _decode_facts(
                 "55",
                 output_logprobs=[[-0.4, 600]],
                 first_logprobs=[[-0.6931471805599453, NULL_ID]]),
         }},
        # review F1 (backend.py:1041 truthiness): knowledge [] is an
        # empty CONTAINER -> falsy -> provenance allowed. contracts.py
        # never type-checks "knowledge", so this shape is in-domain;
        # the port's pre-fix jtruthy said truthy (!is_null) and dropped
        # the provenance the reference sets.
        {"name": "b_knowledge_empty_container", "stage": "b",
         "record": {
             "fields": {"total": {"type": "number", "knowledge": []}},
             "input": "Total 42.50 due",
             "_ar_source": True,
             "_ar_tasks": [["total", [200, 201, 202], None]],
             "_null_recovery": True,
             "_row_omission_recovery": True,
         },
         "seams": _runner_seams(ar, 4096),
         "decode_script": {
             "total": _decode_facts(
                 "42.50", completion_tokens=2,
                 output_logprobs=[[-0.4, 600], [-0.3, 601]],
                 first_logprobs=[[-0.6931471805599453, NULL_ID]]),
         }},
        # row-gates membership: score ids null+false (gates non-empty),
        # excluded_token_id only for the member name (pin 3); the
        # non-member task keeps p_null alone
        {"name": "b_gates_excluded_token_membership", "stage": "b",
         "record": {
             "fields": {"total": {"type": "number"},
                        "vendor": {"type": "text"}},
             "input": "Total 5 at Vendor",
             "_ar_source": True,
             "_source_row_gates": ["vendor"],
             "_ar_tasks": [
                 ["total", [110, 111, 112], None],
                 ["vendor", [120, 121, 122], None],
             ],
             "_null_recovery": True,
             "_row_omission_recovery": True,
         },
         "seams": _runner_seams(ar, 4096),
         "decode_script": {
             "total": _decode_facts(
                 "5",
                 output_logprobs=[[-0.4, 600]],
                 first_logprobs=[[-0.6931471805599453, NULL_ID],
                                 [-1.2, FALSE_ID]]),
             "vendor": _decode_facts(
                 '"Vendor"',
                 output_logprobs=[[-0.5, 600]],
                 first_logprobs=[[-0.6931471805599453, NULL_ID],
                                 [-1.2, FALSE_ID]]),
         }},
        # -- stage c: identifier fallback - no surgery (the embedded
        # extraction subsequence passes through), repair flags inert ----
        {"name": "c_identifier_fallback_no_surgery", "stage": "c",
         "record": {
             "fields": {"vendor": {"type": "text"},
                        "total": {"type": "number"}},
             "input": "Vendor: Gamma total 8",
             "_ar_source": True,
             "_ar_tasks": [
                 ["vendor", [130, 131] + E + [132], None],
                 ["total", [140, 141] + E + [142, 143], None],
             ],
             "_ar_prefix": [],
             "_ar_group_prefixes": [],
             "_ar_media_groups": [],
             "_null_recovery": True,
         },
         "seams": _runner_seams(ar, 64),
         "decode_script": {
             "vendor": _decode_facts(
                 '"Gamma"',
                 output_logprobs=[[-0.5, 600]],
                 first_logprobs=[[-0.6931471805599453, NULL_ID]]),
             "total": _decode_facts(
                 "8",
                 output_logprobs=[[-0.4, 600]],
                 first_logprobs=[[-0.6931471805599453, NULL_ID]]),
         }},
        # -- the runner-level guards (backend.py:1046-1065) -------------
        # confidence missing: valid + empty output logprobs (nullable
        # False keeps p_null present, isolating the confidence scan)
        {"name": "guard_confidence_missing", "stage": "b",
         "record": {
             "fields": {"note": {"type": "text", "nullable": False}},
             "input": "Some note",
             "_ar_tasks": [["note", [150, 151, 152], None]],
             "_null_recovery": True,
             "_row_omission_recovery": True,
         },
         "seams": _runner_seams(ar, 4096),
         "decode_script": {
             "note": _decode_facts('"ok"'),
         }},
        # p_null missing: confidence present, nullable default + empty
        # first-token logprobs
        {"name": "guard_pnull_missing", "stage": "b",
         "record": {
             "fields": {"note": {"type": "text"}},
             "input": "Some note",
             "_ar_tasks": [["note", [160, 161, 162], None]],
             "_null_recovery": True,
             "_row_omission_recovery": True,
         },
         "seams": _runner_seams(ar, 4096),
         "decode_script": {
             "note": _decode_facts(
                 '"ok"', output_logprobs=[[-0.4, 600]]),
         }},
        # both absent -> the confidence guard fires first (the reference's
        # two sequential any() scans, pin 7)
        {"name": "guard_confidence_fires_before_pnull", "stage": "b",
         "record": {
             "fields": {"note": {"type": "text"}},
             "input": "Some note",
             "_ar_tasks": [["note", [170, 171, 172], None]],
             "_null_recovery": True,
             "_row_omission_recovery": True,
         },
         "seams": _runner_seams(ar, 4096),
         "decode_script": {
             "note": _decode_facts('"ok"'),
         }},
        # review F2 (pin 7's after-full-assembly half): task 1 trips the
        # confidence guard, task 2 decodes clean - the guards fire only
        # after EVERY task decoded+assembled, so the captured requests
        # (2, task order) pin it; an in-loop implementation would throw
        # before task 2's decode and capture only 1 request.
        {"name": "guard_fires_after_all_tasks_decoded", "stage": "b",
         "record": {
             "fields": {"note": {"type": "text", "nullable": False},
                        "total": {"type": "number"}},
             "input": "note ok, total 7",
             "_ar_tasks": [
                 ["note", [180, 181, 182], None],
                 ["total", [190, 191, 192], None],
             ],
             "_null_recovery": True,
             "_row_omission_recovery": True,
         },
         "seams": _runner_seams(ar, 4096),
         "decode_script": {
             "note": _decode_facts('"ok"'),
             "total": _decode_facts(
                 "7", output_logprobs=[[-0.4, 600]],
                 first_logprobs=[[-0.6931471805599453, NULL_ID]]),
         }},
    ]


def _jtruthy(value: Any) -> bool:
    """Python truthiness over the json domain - the reference's `not
    value` semantics (backend.py:1041): bool direct, number != 0,
    non-empty str, containers by SIZE (bool(value): [] / {} are falsy).
    Mirrors the port's shared json_value_truthy (server-image-rows.cpp);
    the review-found container branch (`is not None`) diverged on empty
    containers (F1)."""
    return bool(value)


def _replicate_stage_runner(ar, grounding, image_rows, zs, max_tokens: int,
                            case: dict) -> dict:
    """Replicates the GEN-4 runner contract (the header GEN-4 section;
    backend.py:957-1065 + :1123-1158): the stage a surgery over the
    precomputed rule field list, per-task parameter selection (cap via
    the GEN-2a helpers, constraint-or-fallback grammar, stops, score
    ids), the assembly ctx gating (one Source per run over
    record["input"], presence-marker evidence/provenance, row-gates
    membership), the scripted decode over the six ar_answer_meta
    decode-fact fields, the GEN-3 scalar_result assembly, the two
    omission guards, and the requery_answer envelope. The runner guards
    raise _RunnerGuardError (the caller records {guard, message}); any
    other exception is a fixture bug and propagates loudly.

    Provenance reading (pin 6): the reference passes the RESOLVED
    marker (backend.py:1038-1042 - a None marker yields provenance
    None), so the port's stand-in Source is presence-gated like
    evidence. The fixtures keep the literal pin reading (no presence
    check) observationally equivalent: no-marker records never reach
    the provenance number-span branch (text specs / invalid values)."""
    rec = case["record"]
    seams = case["seams"]
    script = case["decode_script"]
    stage = case["stage"]
    vocab = seams["encode_vocab"]
    token_ids = seams["token_ids"]
    max_length = seams["max_length"]

    def encode(text: str) -> list[int]:
        return vocab[text]  # a fixture bug is a loud KeyError

    # score token names -> vocab ids (backend.py:962-967; pin 2: the
    # "false" name joins only when the gates are a non-empty array)
    score_ids = [token_ids[name] for name in _replicate_score(rec)]
    eos_id = token_ids[ar.EOS]

    # the surgery rule map (stage a only): the executor precomputes the
    # rule (server-executor.cpp:844-861); the runner never re-derives it
    field_rules: dict[str, str] = {}
    if stage == "a":
        for entry in rec["_null_recovery_fields"]:
            field_rules[entry["name"]] = entry["instruction"]
    original = encode(ar.EXTRACTION_INSTRUCTION)

    # one Source per run - the encode-time construction
    # (backend.py:783-785) over record["input"]
    source = grounding.Source(rec["input"], normalize_whitespace=True)
    sources = rec.get("_ar_sources")
    row_gates = set(rec.get("_source_row_gates", ()))
    constraints = rec.get("_ar_constraints", {})

    requests: list[dict] = []
    answers: dict[str, dict] = {}
    for task in rec["_ar_tasks"]:
        name, ids, media = task[0], task[1], task[2]
        prompt = ids
        if stage == "a":
            if name not in field_rules:
                continue  # absent from the field list -> skip
            rule = field_rules[name]
            if rule == "computation":
                replacement = encode(ar.COMPUTATION_INSTRUCTION)
            elif rule == "recovery":
                replacement = encode(ar.RECOVERY_INSTRUCTION)
            else:
                # unknown rule -> the port's std::runtime_error contract
                # (header GEN-4); no fixture carries one
                raise RuntimeError(f"unknown instruction rule: {rule}")
            matches = [
                i for (i, token) in enumerate(ids)
                if token == original[0] and ids[i:i + len(original)] == original
            ]
            if len(matches) != 1:
                continue  # zero/many matches -> skip (backend.py:1145-1146)
            start = matches[0]
            prompt = ids[:start] + replacement + ids[start + len(original):]
            if len(prompt) > max_length:
                continue  # the length gate (backend.py:1149-1150)
        spec = rec["fields"][name]
        requests.append({
            "name": name,
            "prompt_tokens": prompt,
            "grammar": (constraints[name] if name in constraints
                        else {"json_schema": json.dumps(ar.schema(spec))}),
            "max_new_tokens": _replicate_cap(image_rows, rec, name,
                                             len(prompt), max_length,
                                             max_tokens),
            "stop_token_ids": [eos_id],
            "score_ids": score_ids,
            "media": media,
        })
        facts = script[name]  # a fixture bug is a loud KeyError
        result = {
            "meta_info": {
                "finish_reason": {
                    "type": "stop" if facts["finished_by_stop"] else "length",
                    "matched": (None if facts["matched_stop_token"] == -1
                                else facts["matched_stop_token"]),
                },
                "completion_tokens": facts["completion_tokens"],
                "output_token_logprobs": facts["output_token_logprobs"],
                "output_token_ids_logprobs": (
                    [facts["first_token_logprobs"]]
                    if facts["first_token_logprobs"] else []
                ),
            },
            "text": facts["text"],
        }

        class _StubTokenizer:
            def convert_tokens_to_ids(self, token: str) -> int:
                return {ar.EOS: eos_id, "null": token_ids["null"]}[token]

        # source presence (pin 6): _ar_sources[name] when the object
        # holds the name (a null entry wins over the fallback - the
        # reference's .get(name, default)), else _ar_source;
        # present-and-non-null = has-source
        if isinstance(sources, dict) and name in sources:
            marker = sources[name]
        else:
            marker = rec.get("_ar_source")
        has_source = marker is not None
        evidence = (source
                    if (grounding.applies(spec, media) and has_source)
                    else None)
        provenance = (source
                      if (has_source and media is None
                          and not _jtruthy(spec.get("knowledge")))
                      else None)
        excluded = (token_ids["false"] if name in row_gates else None)
        prediction = _scalar_result_replicated(
            ar, zs, result, spec, _StubTokenizer(), rec["input"],
            evidence, excluded, provenance)
        answers[name] = {
            "tokens": int(facts["completion_tokens"]),
            "retry_task_len": len(prompt),
            "prediction": prediction,
        }
    # the guards (backend.py:1046-1065 + pin 7): the confidence scan
    # over ALL predictions fires first, then the p_null scan; the
    # unused-row-proposal skip is structurally absent on recovery
    # repairs (header GEN-4)
    if any("confidence" not in answer["prediction"]
           for answer in answers.values()):
        raise _RunnerGuardError("confidence", RUNNER_CONFIDENCE_GUARD, requests)
    if any("p_null" not in answer["prediction"]
           for answer in answers.values()):
        raise _RunnerGuardError("p_null", RUNNER_PNULL_GUARD, requests)
    return {"requests": requests, "answers": answers}

# ---------------------------------------------------------------- main

def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate the GEN-1 goldens from the clairic_runtime reference."
    )
    parser.add_argument("--ref", type=Path,
                        default=Path("/tmp/clairic-ref/clairic_runtime"),
                        help="path to the clairic_runtime package directory")
    parser.add_argument("--out", type=Path, default=None,
                        help="golden output (default: ../goldens/server-extraction-generative.json)")
    args = parser.parse_args()

    ref_dir = args.ref.resolve()
    if not (ref_dir / "ar.py").is_file():
        parser.error(f"no ar.py under {ref_dir}")
    out = args.out or (HERE.parent / "goldens" / "server-extraction-generative.json")
    out.parent.mkdir(parents=True, exist_ok=True)

    ref = load_ref(ref_dir)
    grounding, image_rows, max_output_tokens, zs = load_ref_modules(ref_dir)
    rng = random.Random(FUZZ_SEED)
    skipped: list[str] = []

    def record(label: str, case: dict, result: dict) -> dict | None:
        if "skip" in result:
            skipped.append(f"{label}: {result['skip']}")
            return None
        merged = dict(case)
        merged.update(result)
        return merged

    normalize = []
    for spec in NORMALIZE_SPECS:
        for value in NORMALIZE_VALUES:
            case = record("normalize", {"value": value, "spec": spec},
                          run_oracle(ref.normalize_number, value, spec))
            if case:
                normalize.append(case)

    names = [c for c in (record("names", {"record": r}, run_oracle(ref.names, r))
                         for r in names_records()) if c]

    complete = []
    for r, name in complete_spec_records():
        case = record("complete_spec", {"record": r, "name": name},
                      run_oracle(ref.complete_spec, r, name))
        if case:
            complete.append(case)

    instruction = []
    for r, name, compact in instruction_records():
        case = record("instruction",
                      {"record": r, "name": name, "compact_lists": compact},
                      run_oracle(ref.instruction, r, name, compact_lists=compact))
        if case:
            instruction.append(case)

    typed = []
    for r in typed_records():
        case = record("typed_record", {"record": r}, run_oracle(ref.typed_record, r))
        if case:
            typed.append(case)

    fuzz = []
    for value, spec in fuzz_pairs(rng, 240):
        case = record("fuzz_normalize", {"value": value, "spec": spec},
                      run_oracle(ref.normalize_number, value, spec))
        if case:
            fuzz.append(case)

    routing = []
    for rec, state, label in routing_records():
        case = record("routing", {"record": rec, "state": state,
                                  "header": HEADER_PH, "footer": FOOTER_PH,
                                  "name": label},
                      run_oracle(_replicate_routing, ref, grounding, image_rows,
                                 rec, state))
        if case:
            routing.append(case)

    seam = []
    for rec, state, label, mode in seam_records():
        case = record("seam", {"record": rec, "state": state,
                               "header": HEADER_PH, "footer": FOOTER_PH,
                               "provider": mode, "name": label},
                      run_oracle(_replicate_seam, ref, grounding, image_rows,
                                 rec, state, mode))
        if case:
            seam.append(case)

    caps = []
    for rec, name, plen, mlen in cap_records():
        case = record("caps", {"record": rec, "name": name,
                               "prompt_len": plen, "max_length": mlen},
                      run_oracle(_replicate_cap, image_rows, rec, name, plen,
                                 mlen, max_output_tokens))
        if case:
            caps.append(case)

    score = [c for c in (record("score_ids", {"record": r},
                                run_oracle(_replicate_score, r))
                         for r in score_records()) if c]

    applies = [c for c in (record("applies_gate", {"spec": s},
                                  run_oracle(grounding.applies, s, None))
                           for s in applies_specs()) if c]

    grammar = []
    for spec in grammar_specs():
        case = record("grammar_fallback", {"spec": spec},
                      run_oracle(_replicate_fallback_grammar, ref, spec))
        if case:
            grammar.append(case)

    assembly = []
    for case_rec in assembly_records():
        case = record("answer_assembly", case_rec,
                      run_oracle(_replicate_assembly, ref, grounding, zs,
                                 case_rec))
        if case:
            assembly.append(case)

    stage_runners = []
    for case in stage_runner_records(ref):
        # the guard cases are expected pins (never skips); any other
        # exception is a fixture bug and must crash the generator loudly
        try:
            outcome = _replicate_stage_runner(ref, grounding, image_rows, zs,
                                              max_output_tokens, case)
        except _RunnerGuardError as error:
            case["error"] = {"guard": error.guard, "message": error.message}
            case["expected_requests"] = error.requests
        else:
            case["expected_requests"] = outcome["requests"]
            case["expected_answers"] = outcome["answers"]
        stage_runners.append(case)

    sections = {
        "normalize_number": normalize,
        "names": names,
        "complete_spec": complete,
        "instruction": instruction,
        "typed_record": typed,
        "fuzz_normalize": fuzz,
        "task_routing": routing,
        "provider_seam": seam,
        "caps": caps,
        "score_ids": score,
        "applies_gate": applies,
        "grammar_fallback": grammar,
        "answer_assembly": assembly,
        "stage_runners": stage_runners,
    }
    golden = {
        "meta": {
            "module": "server_extraction_generative",
            "reference": str(ref_dir / "ar.py"),
            "reference_sha256": sha256_file(ref_dir / "ar.py"),
            "image_rows_sha256": sha256_file(ref_dir / "image_rows.py"),
            "grounding_sha256": sha256_file(ref_dir / "grounding.py"),
            "backend_sha256": sha256_file(ref_dir / "backend.py"),
            "schema_sha256": sha256_file(ref_dir / "schema.py"),
            "domain": (
                "int64 magnitudes (<10^18); |decimals| <= 1000; "
                "schema-payload floats inside instruction dumps out of domain "
                "(image-rows byte contract); InvalidOperation/KeyError "
                "crash-equivalents and non-finite floats skipped, never "
                "recorded; Decimal instances unreachable; queries/gates arrays; "
                "GEN-3 assembly: stub ids EOS=500/null=501/false=502, "
                "text-path records only, int/absent decimals, no schema "
                "pattern (validator limit), double-exact float domain"
            ),
            "fuzz_seed": FUZZ_SEED,
            "python": platform.python_version(),
            "generated": date.today().isoformat(),
            "generator": "tests/heuristics/gen_server_extraction_generative.py",
            "consumer": "tests/test-server-extraction-generative.cpp",
        },
        "sections": sections,
    }
    out.write_text(json.dumps(golden, indent=1, ensure_ascii=False) + "\n")

    print(f"wrote {out}")
    for name, cases in sections.items():
        print(f"  {name}: {len(cases)}")
    if skipped:
        print(f"  skipped ({len(skipped)}):")
        for line in skipped:
            print(f"    {line}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
