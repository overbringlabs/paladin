#pragma once

// D7 ph1 dependency-closure port (ported from the reference runtime):
// clairic_runtime/ar.py schema() - the recursive JSON-schema builder the
// extraction contract compiles field specs with. row_omission gates retry
// children on it (schema == ar.schema(child_spec)); later instruction
// builders share it. The Python reference is the golden oracle:
// tests/heuristics/gen_ar_schema.py records outputs into
// tests/heuristics/ar-schema.json; tests/test-ar-schema.cpp replays.
//
// Verbatim semantics (reference ar.py:57-100):
// - inventory specs (image_rows.is_inventory) short-circuit to
//   inventory_schema BEFORE anything else - an inventory spec carrying
//   "type" too still returns the label-only array schema (pinned).
// - object: type ["object","null"] unless nullable is falsy, properties
//   recursed in insertion order, required = the property keys in that
//   same order, additionalProperties false.
// - boolean: type ["boolean","null"] unless nullable is falsy.
// - enum: values copied in order; null appended when nullable is truthy
//   and null is absent (Python `None not in values` - None equals only
//   None, so the is_null scan is exact).
// - everything else (text/number/date/list/estimate/unknown): kind =
//   string for "text", integer when the integer flag is truthy, number
//   otherwise - so "date"/"list"/unknown specs fall through to number
//   (pinned quirk, not a port bug). String kinds copy
//   minLength/maxLength/pattern/enum when present; numeric kinds copy
//   minimum/maximum/exclusiveMinimum/exclusiveMaximum/enum - in the
//   reference's key-list order, not the spec's.
// - membership (key presence) gates the constraint copies; truthiness
//   gates nullable/integer (json_value_truthy).
//
// Domain limits (documented, never recorded) - each unreachable behind
// the cited guard, applied to request fields before any record exists
// (backend.py:82 contracts.validate_public_fields, backend.py:91
// zs.validate_fields): non-object specs and missing/non-str "type" ->
// contracts.py:37-40 ("unknown field type"); missing "properties" on
// objects -> contracts.py:67-70; non-dict or wrong-type row children ->
// contracts.py:71-79; missing/empty "enum" -> contracts.py:62-66;
// max_items non-int/negative -> contracts.py:102-107 and lists.py:17-22
// (RejectRecord) - max_items typing is the contract layer's job, not
// schema()'s. The "_image_row_inventory" marker cannot arrive via user
// JSON (unknown options, contracts.py:41-43); image_rows.py:40 sets it
// on machine-built specs. schema() additionally runs on validated specs
// in grounding.py:401/408 and backend.py:790-797.

#include <optional>
#include <string>
#include <vector>

#include "json.h"

// Same-type alias redeclaration is legal when server-common.h is also included.
using json = common_json;

// schema(): the recursive builder. (reference: ar.schema(), ar.py:57-100.)
// the bound on caller-supplied schema nesting, shared by ar_schema() and the
// field validator that compiles the same specs (server-extraction.cpp)
static constexpr size_t AR_SCHEMA_MAX_DEPTH = 32;

json ar_schema(const json & spec);

// ---------------------------------------------------------------------------
// G3 phase-1 (GEN-1): the ar.py scalar/record surface. The Python reference
// is the golden oracle: tests/heuristics/gen_server_extraction_generative.py
// records reference outputs into tests/goldens/
// server-extraction-generative.json; tests/test-server-extraction-generative.cpp
// replays the battery (both pre-registered in tests/CMakeLists.txt - the
// module never touches the shared lists).
//
// Shared error/domain conventions (established by the image-rows port):
// - KeyError  -> common_json_error (the natural at() throw);
// - TypeError / AttributeError -> std::logic_error("ar: ... (reference ...)");
// - ValueError -> std::invalid_argument(exact reference message);
// - non-object intermediates in _meta.extraction_contract chains read as
//   missing (the reference's .get chain raises AttributeError there - out
//   of domain, the contract layer owns typing);
// - dumps byte contract (server-image-rows.h): compact = nlohmann dump() =
//   json.dumps(separators=(",",":")); default-separator dumps replicate
//   json.dumps(ensure_ascii=False) over the int/str/bool/null domain.
// ---------------------------------------------------------------------------

// ar.py:8-15 module constants (exact strings; instruction() consumes the
// boolean/knowledge/extraction set, GEN-2 routing + the null-recovery
// stages consume the rest).
constexpr const char * const ar_version = "parallel-ar-json-scalar-v1";
constexpr const char * const ar_eos = "<|im_end|>";
constexpr const char * const ar_extraction_instruction = "Extract the requested value from the supplied input, following the field instructions and scope.";
constexpr const char * const ar_media_evidence_instruction = "The attached images are the document pages and contain extraction evidence. Use all attached pages together with the accompanying text, following the field instructions and requested scope.";
constexpr const char * const ar_computation_instruction = "Answer the requested field using the supplied input and field instructions. Perform any required arithmetic, reasoning, normalization, or unit conversion. A computable answer is available even when it is not written literally in the source.";
constexpr const char * const ar_knowledge_instruction = "Answer the requested field using reliable prior knowledge and any relevant supplied input. This field explicitly permits knowledge: true. The answer does not need to appear in the document. Missing source evidence does not make a known factual answer unavailable. Return null only when neither reliable prior knowledge nor the input determines the answer. Follow the field instructions and scope.";
constexpr const char * const ar_recovery_instruction = "Answer the requested field using the supplied input and field instructions. Copy the matching source value exactly. Check labels, surrounding context and requested entity. Do not calculate, convert units, complete a name, or substitute a related field. Return the value if it is explicitly present; return null if it is absent.";
constexpr const char * const ar_boolean_instruction = " This field is a Boolean statement about the input. Evaluate its condition using the supplied evidence: return true when the condition is affirmed, false when the condition is explicitly negated, and null only when evidence does not determine whether it holds. The literal words true and false do not need to be printed.";

// normalize_number(): quantize a numeric answer to the spec's precision.
// decimals = 0 when spec["integer"] is truthy else spec.get("decimals");
// null value -> passthrough BEFORE the strict type read (the reference's
// `value is None or ...` short-circuit); non-number spec -> passthrough;
// bool under a number spec -> std::logic_error("A boolean is not a numeric
// answer") (reference TypeError); decimals absent/null -> passthrough
// (nonfinite float guard: std::invalid_argument("Nonfinite number"),
// unreachable via JSON parse_constant - kept as the reference guard); else
// Decimal(str(value)) quantized to 10^-decimals with ROUND_HALF_UP (ties
// away from zero; float inputs go through the CPython repr rules first -
// 2.675 quantizes to 2.68, not the binary 2.67499...) under prec =
// max(28, adjusted+decimals+2) -> int64 when decimals == 0 else double.
// Error contract: quantize precision overflow ->
// std::invalid_argument("Cannot represent numeric answer at the requested
// precision") (reference DecimalException -> ValueError); string values
// parse as decimals, inf/nan spellings -> ValueError("Nonfinite number"),
// other non-decimal strings -> std::logic_error (reference InvalidOperation,
// uncaught crash-equivalent, out of domain). Domain: int64 magnitudes (the
// reference's arbitrary-precision ints diverge - the battery stays below
// 10^18); |decimals| <= 1000; the reference's Decimal-instance branch is
// unreachable (paladin values are JSON scalars); nonfinite floats are
// unrepresentable via JSON (the guards stay as reference mirrors).
// (reference: ar.normalize_number(), ar.py:18-45.)
json ar_normalize_number(const json & value, const json & spec);

// names(): the AR-field names of a record - fields whose type is one of
// text/number/boolean/enum/object, plus inventory-flagged specs of any
// type (image_rows.is_inventory), in fields insertion order. KeyError
// domain: record["fields"] and spec["type"]. (reference: ar.names(),
// ar.py:48-54.)
std::vector<std::string> ar_names(const json & record);

// complete_spec(): a copy of record["fields"][name] with the parent-list
// instruction prefix applied when the field annotation carries a truthy
// "parent": "Parent list <parent>: <parent instructions>\nRequested
// element: <spec instructions> ("" defaults; str domain - non-str
// instructions -> std::logic_error (reference TypeError)). Error contract:
// parent truthy but the parent field missing/null/empty or not of type
// "list" -> std::invalid_argument("Missing parent list definition: <name>")
// (reference ValueError); record["fields"][name] missing ->
// common_json_error. (reference: ar.complete_spec(), ar.py:103-124.)
json ar_complete_spec(const json & record, const std::string & name);

// instruction(): the per-field task instruction string. image_rows
// passthrough first (inventory/proposal fields); then the complete_spec
// copy with the boolean append (type boolean, no parent, no truthy
// _physical_row_scope, name not in _source_row_gates), the numeric unit
// suffix (" Return the value in <unit>.", Python str() of the unit), and
// the intro (KNOWLEDGE_INSTRUCTION when spec["knowledge"] is truthy else
// EXTRACTION_INSTRUCTION + the fixed scalar tail); then one of: the
// compact list-item branch (parent + compact_lists + non-object type +
// not source-bound; schema dump compact, parent instructions from
// record["fields"][parent], annotation["index"] via Python str()), the
// object row branch (source_bound vs plain row_instruction variants +
// the default-separators properties dump), or the default scalar branch
// (_source_row_names display override). source_bound = truthy
// _physical_row_scope OR the parent field's annotation source_fields
// contains name. Byte contract: compact dumps = nlohmann dump(); property
// dumps = default separators over the int/str/bool/null domain (schema
// floats out of domain - image-rows contract). Error contract:
// annotation["index"] / record["fields"][parent] / spec["properties"]
// missing -> common_json_error; non-str instructions ->
// std::logic_error (reference TypeError). (reference: ar.instruction(),
// ar.py:127-204.)
std::string ar_instruction(const json & record, const std::string & name,
                           bool compact_lists = true);

// typed_record(): the routing-shaped record - std::nullopt (reference
// None) when no field survives. names() -> active set; list fields whose
// annotation queries (query_fields else source_fields else []) are
// non-empty and every query is active are omitted; surviving compute-type
// specs get type replaced by "number" (insertion position kept); result =
// record copy with fields replaced (key order preserved); when the record
// carries "answers", answers are filtered to the surviving field names in
// field order (record["answers"][n] KeyError domain: answers cover every
// field in-domain). Error contract: record["fields"] / spec["type"]
// missing -> common_json_error. (reference: ar.typed_record(),
// ar.py:207-228.)
std::optional<json> ar_typed_record(const json & record);
