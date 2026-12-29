#pragma once

// D7 ph1 dependency-closure port (ported from the reference runtime): the
// image_rows selection subset of clairic_runtime/image_rows.py - _words,
// _assignment, _select - the shared selection core that row_omission (and
// later the ph2 image/table cluster) replays against. The Python reference
// is the golden oracle: tests/heuristics/gen_image_rows_selection.py
// records its outputs into tests/heuristics/image-rows-selection.json;
// tests/test-image-rows-selection.cpp replays the battery against this
// port.
//
// Deliberate domain limits (the battery pins every in-domain case;
// L-20261215-03 checklist applied - every threshold below was probed
// against the reference, not derived by eye):
// - _words is exact for the pinned Unicode domain: ASCII + Latin-1 letters
//   (U+00C0-U+00D6, U+00D8-U+00F6, U+00F8-U+00FF; U+00D7 and U+00F7 are
//   separators on both sides) + the probed compatibility set: NBSP
//   (-> space), ordinals U+00AA/U+00BA (-> a/o), superscripts 2/3/1,
//   vulgar fractions 1/4-1/2-3/4 (U+2044 fraction slash = separator),
//   ligatures U+FB00-U+FB06 (-> ff/fi/fl/ffi/ffl/st/st), fullwidth forms
//   U+FF01-U+FF5E (-> ASCII). Probed out of domain, divergent by design:
//   micro sign U+00B5 (casefolds to Greek mu), U+1E9E, U+0130 (casefold
//   emits a combining dot), U+0149, U+0345, Ohm U+2126 / Angstrom U+212B
//   signs, combining marks, non-Latin scripts, CJK, emoji, and decomposed
//   base+mark sequences (NFKC recomposition is not modelled - precomposed
//   input only). Probe provenance: recorded in the golden meta
//   unicode_domain (gen_image_rows_selection.py:352-359); the battery
//   exercises the pinned set end-to-end.
// - _assignment is bit-exact: the e-maxx Hungarian shortest-augmenting-path
//   (MVVP) replayed with the reference's exact float operation order on
//   IEEE-754 doubles (the 1e9 far-column, 1e8 dummy-column and 10*|i-j|
//   match costs are exact in binary floating point; u/v/minimum updates
//   follow the reference line-for-line). Domain: rectangular matrices
//   with width >= count. width < count diverges by design - the reference
//   itself does not terminate there (delta stays +inf, next_column stays
//   0, p[0] != 0 so the augmentation never breaks), so the battery never
//   records it and the generator asserts the domain (assert at
//   gen_image_rows_selection.py:110-111; recorded in the golden meta
//   assignment_domain, gen_image_rows_selection.py:360-363).
// - _select: proposals are JSON objects by domain - the reference calls
//   .get on them (non-dict input raises AttributeError there); every
//   caller passes decoder-built dicts (backend.py:295-303 answer
//   literal; batch_completion.py:255-263 validates parsed proposals
//   before the _select call at batch_completion.py:264; image_rows.py:
//   278-280 passes decoder predictions; row_omission.py:59 passes
//   predictions whose keys are existence-gated at row_omission.py:
//   47-48), so the raise is unreachable and never recorded.
//   "valid" truthiness follows Python JSON
//   truthiness (false/null/0/0.0/""/[]/{} falsy, everything else truthy).
//   The reference tuple is (selected, conflicts); this port additionally
//   exposes the chosen row->column assignment the reference discards,
//   because row_omission's two `is` identity checks reduce to column/name
//   equality on it (no-aliasing reduction proven in server-row-omission.h).
// - Invalid UTF-8 input is out of domain: the HTTP boundary parses the
//   body as strict UTF-8 JSON (api.py:110 PredictRequest, FastAPI/
//   pydantic), so record strings are always decoded; the port's decoder
//   substitutes U+FFFD instead of crashing.
//
// D7 ph2 S11f Cluster B segment 3 extends the module to the full entry
// surface (prepare / instruction / shared_description_instruction /
// output_limit / assemble, image_rows.py:11-46 + 73-165 + 257-323): the
// reconciliation battery is tests/heuristics/gen_image_rows_reconciliation.py
// -> tests/goldens/image-rows-reconciliation.json ->
// tests/test-image-rows-reconciliation.cpp (the selection battery above
// and its golden are unchanged). Error contracts and domain limits for
// the new surface ride with each declaration below.

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "json.h"

// Same-type alias redeclaration is legal when server-common.h is also included.
using json = common_json;

// _words(): " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", value)
// .casefold())) over the pinned domain. (reference: image_rows._words(),
// image_rows.py:168-169.)
std::string image_rows_words(const std::string & value);

// _assignment(): MVVP shortest augmenting path, verbatim float order;
// empty matrix -> empty result. (reference: image_rows._assignment(),
// image_rows.py:172-211.)
std::vector<int> image_rows_assignment(const std::vector<std::vector<double>> & costs);

struct image_rows_selection {
    std::vector<json> selected; // tuple[0]: proposal copy per label, null on conflict
    std::vector<int> conflicts; // tuple[1]: conflicting row indices, ascending
    std::vector<int> chosen;    // port-only exposure: row -> column. The
                                // reference discards the assignment after
                                // deriving conflicts; row_omission's
                                // identity reduction consumes it. In the
                                // empty-text_keys passthrough branch this is
                                // positional (i -> i), documented there.
};

// _select(): cost matrix (word-boundary match 10*|position-index|, mismatch
// 1e9, plus len(labels) dummy columns at 1e8) -> assignment -> conflicts
// (column >= len(proposals) or cost >= 1e8); positional passthrough when
// text_keys is empty. (reference: image_rows._select(), image_rows.py:
// 214-254.)
image_rows_selection image_rows_select(const std::vector<std::string> & labels,
                                       const std::vector<json> & proposals,
                                       const std::vector<std::string> & text_keys);

// MAX_LIST_ITEMS (schema.py:16). The runtime does NOT validate max_items
// against it: contracts.py:101-106 and lists.py:18-22 enforce only
// nonnegative-int (the extraction cap); inventory_schema uses it as the
// default item budget. (reference probe: probe the reference,
// match runtime truth - no <=32 validation exists to port.)
inline constexpr int64_t image_rows_max_list_items = 32;

// Python truthiness over JSON values (false/null/0/0.0/""/[]/{} falsy,
// everything else truthy). Shared: ar_schema gates nullable/integer and
// row_omission gates valid/complete on the same semantics.
bool json_value_truthy(const json & v);

// is_inventory(): bool(spec.get("_image_row_inventory")). (reference:
// image_rows.is_inventory(), image_rows.py:55-56.)
bool image_rows_is_inventory(const json & spec);

// inventory_schema(): the label-only array schema; maxItems =
// spec.get("max_items", 32) + 1 with NO validation or clamping (the
// contract layer owns max_items typing upstream). (reference:
// image_rows.inventory_schema(), image_rows.py:59-70.)
json image_rows_inventory_schema(const json & spec);

// ---------------------------------------------------------------------------
// D7 ph2 S11f Cluster B segment 3: the full-entry surface.
// ---------------------------------------------------------------------------

// MAX_OUTPUT_TOKENS (clairic_runtime/__init__.py:4) and INVENTORY_OUTPUT_TOKENS
// (image_rows.py:10) - the output_limit budgets.
inline constexpr int64_t image_rows_max_output_tokens = 256;
inline constexpr int64_t image_rows_inventory_output_tokens = 2048;

// The schema callable the reference threads into instruction() /
// shared_description_instruction() (Callable[[dict], dict]); the batteries
// replay a deterministic stub - the production wiring is the executor
// layer's (S13), not this module's.
using image_rows_schema_fn = std::function<json(const json &)>;

// prepare (image_rows.py:17-46): the has_media-gated annotation pass.
// Mutates and returns the record. Per list field with an object-items
// spec, truthy query_fields, no source_fields and a _ROW_REQUEST
// instructions hit: nullable=True + _image_row_inventory=True on the spec,
// query_fields -> image_row_fields on the annotation, and per child
// (1-based index): nullable=False, _image_row_proposal=True, optional
// _share_image_row_description=True, and the "Item {index} of {name} ..."
// instructions.
// Error contract: missing _meta/extraction_contract/fields/fields keys ->
// common_json_error (the reference's KeyError); a missing child field ->
// common_json_error (record["fields"][child] dict KeyError); non-str
// instructions at the _ROW_REQUEST gate -> std::logic_error (the
// reference's re.search TypeError). Out of domain (the contract layer
// owns typing): a non-object spec/annotation reads as ineligible
// (skipped) and a non-array query_fields is skipped - the reference
// raises AttributeError/TypeError there; no crash equivalence recorded.
json image_rows_prepare(json record, bool has_media, bool share_description);

// instruction (image_rows.py:73-104): the per-field instruction string.
// Inventory field -> the array instruction with the compact-dumped
// inventory_schema + the default-separators {"label": LABEL} dumps;
// _image_row_proposal field -> the shared-description instruction when
// _share_image_row_description is truthy AND the shared variant resolves,
// else the row instruction with schema(spec) (compact) + spec["properties"]
// (default separators); neither -> None.
// Error contract: record["fields"][name] / spec["properties"] missing ->
// common_json_error (KeyError); non-str instructions -> std::logic_error
// (the reference's str-concat TypeError).
// Byte contract: the compact dumps are json.dumps(..., separators=(",",
// ":")) = the nlohmann v.dump(); the property dumps are json.dumps(...,
// ensure_ascii=False) with the DEFAULT separators (", ", ": ") - the
// port's py-dumps replicates them byte-for-byte over the int/str/bool/
// null domain (float rendering is out of domain for schema payloads).
std::optional<std::string> image_rows_instruction(const json & record,
                                                  const std::string & name,
                                                  const image_rows_schema_fn & schema);

// shared_description_instruction (image_rows.py:107-155): None unless the
// spec is a proposal, the annotation chain yields a non-empty str parent +
// an int (bool excluded) index >= 1, the spec's properties.description is
// a text-type cell with truthy instructions, and the spec instructions
// start with the "Item {index} of {parent} ..." ordinal. The resolved
// string carries schema(spec) (compact), the scope tail, the
// default-separators properties + {"description": description} dumps and
// the rstripped ordinal.
// Error contract: the same KeyError/str domains as instruction(); a
// non-object properties/description -> std::logic_error (the reference's
// AttributeError). Out of domain: non-object annotation-chain intermediates
// read as missing (the reference's .get chain raises AttributeError).
std::optional<std::string> image_rows_shared_description_instruction(
    const json & record, const std::string & name, const image_rows_schema_fn & schema);

// output_limit (image_rows.py:158-165): min(INVENTORY_OUTPUT_TOKENS if the
// field is an inventory else MAX_OUTPUT_TOKENS, max_input +
// MAX_OUTPUT_TOKENS - length). Error contract: record["fields"][name]
// missing -> common_json_error (KeyError).
int64_t image_rows_output_limit(const json & record, const std::string & name,
                                int64_t length, int64_t max_input);

// assemble (image_rows.py:257-323): the prediction-side answer builder.
// Per annotation with truthy image_row_fields: the inventory labels
// (row["label"] KeyError domain), the labels[:maximum] slice (Python
// slice semantics incl. negative maximum), _select against the child
// predictions, the operand-preserving complete/valid chain (Python `and`
// returns the first falsy OPERAND - the answer's valid/complete can be a
// non-bool leaked from a falsy inventory valid/complete value), the answer
// dict (key order verbatim), the log_probability sum with int-vs-float
// promotion + isfinite gate + exp(min(0.0, probability)) confidence
// update, and the failure_reason="source_row_alignment" append on
// conflicts.
// Error contract: record/annotation/prediction/spec key misses ->
// common_json_error (KeyError); a non-object spec/inventory, a truthy
// non-array inventory value or a non-array queries -> std::logic_error
// (the reference's AttributeError/TypeError). Out of domain: float
// rendering inside the probability sum (int/float JSON numbers only) and
// non-str labels.
json image_rows_assemble(const json & record, const json & predictions);
