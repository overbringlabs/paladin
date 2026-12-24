#pragma once

// D7 ph1 source_sums port (reference: clairic_runtime/source_sums.py, sha
// recorded in tests/heuristics/source-sums.json meta alongside the helper
// shas ar.py / grounding.py / model.py). The Python reference is the golden
// oracle: tests/heuristics/gen_source_sums.py records its outputs and
// tests/test-source-sums.cpp replays the battery against this port.
//
// Surface (reference line refs are to source_sums.py @ 176792d9...):
// - eligible() (59): the record gate - media, spec types, flags,
//   annotation parent, row gates, the grounding state/document-only
//   gates, the _SUM phrase scan and the _PROTECTED vocabulary scan.
// - source_candidates() (_source_candidates, 154): json null == None.
//   Span table over grounding.numbers, overlap/range/512 guards, the
//   +-64 context windows and _signed_readings (87) - the NUMERAL_RUN
//   windowed search, the 64-char prefix walk (currency-code windows
//   included), the date rule, the sign rule and the _AMOUNT_PREFIX
//   fullmatch with the accounting-paren open path.
// - grammar() (_grammar, 190): the double-json.dumps id literals.
// - prepare_task() (201): json null == None. Full task dict: prompt
//   (INSTRUCTION + displayed dumps), grammar, json schema, candidates,
//   field_spec, sha256 provenance (source + canonical field_spec).
// - validate_result() (258): the validation pipeline - provenance shas,
//   the CPython-compatible json scan (JSONDecodeError message strings +
//   nonfinite constants), the operand protocol, the exact Decimal sum
//   chain (dec_add; the reference localcontext prec formula is always
//   sufficient), ar.normalize_number via pn_normalize_number_decimal and
//   the jsonschema 4.16 bound/enum/type error strings.
//
// Documented domain limits (not gated; the battery stays inside):
// - jsonschema error contexts use single-line pprint.pformat (battery
//   schemas stay under 80 columns).
// - int values ride as ints up to uint64; beyond that (the reference's
//   bignum domain) they ride as doubles on the validate value path.
// - re.IGNORECASE folds ASCII + U+017F (probed); no other exotic folds.
// - a present non-string spec["instructions"] throws (the reference's
//   TypeError via grounding.state_only runs before the isinstance check).
// - common_json object key order is insertion order; comparisons are
//   structural, so dict ordering never gates a result.

#include <string>
#include <string_view>

#include "json.h"

namespace server_source_sums {

using json = common_json;

// source_sums.py eligible(record, name, has_media) (59)
bool eligible(const json & record, const std::string & name, bool has_media = false);

// source_sums.py _source_candidates(source) (154): json null == None
json source_candidates(std::string_view source);

// source_sums.py _grammar(candidates) (190)
std::string grammar(const json & candidates);

// source_sums.py prepare_task(record, name, has_media) (201): json null == None
json prepare_task(const json & record, const std::string & name, bool has_media = false);

// source_sums.py validate_result(task, raw_json, complete) (258)
json validate_result(const json & task, std::string_view raw_json, bool complete = true);

}  // namespace server_source_sums
