#pragma once

// Port of D7 ph2 S11e Cluster A table_rows (reference:
// clairic_runtime/table_rows.py, sha256 recorded in tests/goldens/
// table-rows.json meta alongside ar.py / html_rows.py / printed_numbers.py):
// delimited/HTML table-row extraction for extraction-contract list fields,
// the scoped-pairs and wrapped-description row builders, the per-row prompt
// spec builders and the assemble-side row selection/scoring.
//
// Surface (reference line refs @ the recorded sha):
//   TR_LOCAL_SCOPE_INPUT            - the local-scope instruction constant (11)
//   tr_column()                     - _column (16): casefold + strip non-word
//   tr_header_keys()                - _header_keys (20): qty -> quantity remap
//   tr_join_wrapped_descriptions()  - join_wrapped_descriptions (30)
//   tr_wrapped_rows()               - _wrapped_rows (54)
//   tr_source_row()                 - _source_row (91)
//   tr_html_candidates()            - _html_candidates (128)
//   tr_candidates()                 - candidates (157)
//   tr_scope_instruction()          - _scope_instruction (232)
//   tr_scoped_pairs()               - scoped_pairs (265)
//   tr_prepare()                    - prepare (330)
//   tr_membership_instructions()    - membership_instructions (375)
//   tr_row_spec()                   - row_spec (399)
//   tr_local_scope_context()        - local_scope_context (440)
//   tr_assemble()                   - assemble (454)
//
// Return shapes: reference lists -> json arrays; None -> std::nullopt;
// tuples -> std::pair. row.get("scope_instruction", "") and the dict
// spreads keep Python insertion order (common_json = ordered_json).
//
// Error contract (reference raises, the port re-raises as tr_error with the
// Python exception class name in type_name):
//   - zip(..., strict=True) length mismatch -> ValueError (tr_source_row,
//     tr_local_scope_context, tr_assemble; the candidates/scoped_pairs/
//     html call sites pre-check lengths, the direct battery entries do not).
//   - missing dict key -> KeyError (tr_source_row names/properties/spec
//     type, tr_prepare item properties, tr_scoped_pairs spec items,
//     tr_row_spec spec items, tr_assemble predictions[name]).
//   - re.* on a non-str instructions value -> TypeError (tr_prepare /
//     tr_scoped_pairs / tr_row_spec check spec.get("instructions", "")
//     presence + type before the first regex use).
//   - min() over an empty sequence -> ValueError (tr_assemble, the
//     non-eligibility p_null branch with zero queries).
//   - csv.Error is CAUGHT at every reference site (header: continue, body
//     and scoped_pairs: return None) - never escapes.
//   - The html_rows std::logic_error (unbalanced-markup AssertionError)
//     propagates out of tr_html_candidates/tr_candidates like the
//     reference's uncaught AssertionError.
//   - pn_error from printed_numbers.normalize is caught where the
//     reference catches (ValueError, TypeError, OverflowError,
//     ValidationError) -> the row is None; other exception classes
//     re-raise (the reference's KeyError from normalize would propagate).
//
// Validation layer: reference Draft202012Validator(ar.schema(spec)).
// is_valid(value) delegates to the shared pn_validate_schema (the
// server-printed-numbers port of printed_numbers.py:120 - the identical
// reference call; jsonschema 4.16 semantics probed: float-with-integer-
// value IS "integer", enum equality is numeric across int/float, bool is
// never "integer"). Not forked, not reimplemented.
//
// Conventions and documented limits:
// - Offsets/spans/len() are CODE POINT counts (Python str domain): the
//   source decodes once via the shared lenient utf8_decode; line splitting
//   uses the str.splitlines(keepends=True) boundary set (\n \r \r\n \v \f
//   \x1c \x1d \x1e NEL LS PS).
// - str.strip()/str.rstrip() use the generated uc_space set (== Python
//   str.isspace, probed full-domain).
// - str.casefold() uses the GENERATED per-codepoint folding table spliced
//   by tests/heuristics/gen_table_rows.py from CPython 3.10.13 (1490
//   mapped codepoints; the per-codepoint model is probe-verified - 0
//   mismatches over seeded concatenation fuzz).
// - re.IGNORECASE literal compares fold ASCII A-Z + U+017F (the committed
//   server-source-sums py_ci_fold precedent; no exotic folds).
// - The csv parse is the strict=True single-line CPython csv.reader
//   semantics, probe-pinned: quotechar only special at field start;
//   doubled quotes inside quotes; after a closing quote only the
//   delimiter, an end-of-input newline or EOF (anything else -> Error);
//   a newline (\n, or \r[\n]) with more input following -> Error; EOF
//   inside a quoted field -> Error. Newlines inside quoted fields are
//   absorbed (unreachable from splitlines lines anyway).
// - StopIteration from next(csv.reader(...)) is unreachable in this flow
//   (every parsed line contains the delimiter and is non-empty) - the
//   port raises tr_error("StopIteration") defensively.
// - Spec dicts are contract-validated upstream (contracts.py); non-dict
//   children, non-str spec keys and non-int max_items are documented
//   domain limits (the reference raises AttributeError/TypeError there).
// - int64 overflow in the assemble log_probability all-int sum and
//   exact int-vs-float min() ordering beyond 2^53 are limits (the
//   reference carries bignums/exact rationals); unreachable at model
//   logprob magnitudes.
// - json.dumps(row["line"], ensure_ascii=False) is transcribed exactly:
//   " and \\ escaped, control cps < 0x20 as \b \f \n \r \t or \u00xx
//   (lowercase hex), everything else literal (non-ASCII stays).

#include <cstddef>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "json.h"

// Same-type alias redeclaration is legal when server-common.h is included
// (server-ar-schema.h precedent).
using json = common_json;

// The reference's ValueError/TypeError/KeyError, tagged with the Python
// exception class name so golden error cases compare exactly (the
// pn_error pattern).
struct tr_error : std::invalid_argument {
    tr_error(std::string type_name, std::string message);
    std::string type_name;  // "ValueError" / "TypeError" / "KeyError" / "StopIteration"
};

extern const std::string TR_LOCAL_SCOPE_INPUT;

// _column(value) (16).
std::string tr_column(const std::string & value);

// _header_keys(cells, names) (20).
std::vector<std::string> tr_header_keys(const std::vector<std::string> & cells,
                                        const json & names);

// join_wrapped_descriptions(instructions) (30).
bool tr_join_wrapped_descriptions(const std::string & instructions);

// _wrapped_rows(rows, properties) (54): None -> nullopt.
std::optional<json> tr_wrapped_rows(const json & rows, const json & properties);

// _source_row(cells, keys, line, offset, properties, names) (91).
std::optional<json> tr_source_row(const std::vector<std::string> & cells,
                                  const std::vector<std::string> & keys,
                                  const std::string & line, size_t offset,
                                  const json & properties, const json & names);

// _html_candidates(source, properties, names) (128).
std::optional<json> tr_html_candidates(const std::string & source,
                                       const json & properties, const json & names);

// candidates(source, properties, wrapped) (157).
std::optional<json> tr_candidates(const std::string & source, const json & properties,
                                  bool wrapped = false);

// _scope_instruction(instructions) (232).
std::optional<std::string> tr_scope_instruction(const std::string & instructions);

// scoped_pairs(source, spec) (265).
std::optional<json> tr_scoped_pairs(const std::string & source, const json & spec);

// prepare(source, fields, has_media, allow_scoped_pairs) (330).
json tr_prepare(const std::string & source, const json & fields,
                bool has_media = false, bool allow_scoped_pairs = false);

// membership_instructions(instructions) (375).
std::string tr_membership_instructions(const std::string & instructions);

// row_spec(spec, row, eligibility) (399).
json tr_row_spec(const json & spec, const json & row, bool eligibility = false);

// local_scope_context(rows, queries, offset) (440): (inputs, names).
std::pair<json, json> tr_local_scope_context(const json & rows,
                                             const json & queries,
                                             size_t offset = 0);

// assemble(predictions, rows, queries, eligibility) (454).
json tr_assemble(const json & predictions, const json & rows,
                 const json & queries, bool eligibility = false);