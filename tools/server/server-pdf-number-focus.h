#pragma once

// D7 ph3 S11 Cluster C port of clairic_runtime/pdf_number_focus.py
// (86 lines; reference sha256 15640acc...043b5b1 recorded in
// tests/goldens/pdf-number-focus.json meta): the PDF number-detail
// prepare - the encode-time view swap that routes page-scoped literal
// number fields through a child encode over the PDF pages only.
//
// Surface (reference line refs @ the recorded sha):
//   pnf_view_id            - VIEW_ID (11), the image_view_key the child
//                            encode stamps (consumed by the executor layer;
//                            S13 cache keys).
//   pnf_page_scoped()      - _page_scoped (22-28): a _PAGE_SCOPE match
//                            (12-15: "page 1..4"/"page one..four"/
//                            "first..fourth page"/"1st..4th page", ci)
//                            whose prefix - the text BEFORE the match
//                            (codepoint slice) - carries no _EXCLUDED_SCOPE
//                            hit (16-19: not|ignore|exclude|excluding|
//                            except|without|rather than + [^.;:\n]*$).
//                            The isinstance guard (23): a non-str value is
//                            simply false (NO throw - differs from the
//                            identifier module, where re runs on it).
//   pnf_prepare()          - prepare (31-86), passthrough gates in
//                            reference order: disabled / no documents
//                            (38-39) -> nothing selected / no pdf pages /
//                            no transformed page (54-63) -> child encode
//                            (64-70: identifier_view=true,
//                            image_views=originals, image_view_key=VIEW_ID)
//                            -> scalar AR contract check (71-72) ->
//                            by_name set check (73-77) -> task swap,
//                            constraint/salt writes, record reset (78-85).
//
// Pixel primitive (S12a-verified, never re-derived):
//   focus      server_image_focus::focus_document (image_focus.py port,
//              defaults 1600000/2.0 - the reference calls it with no
//              keyword overrides, 59)
//
// Python object-identity reduction (the identifier header precedent):
//   `focus_document(page) is not page` (59): value equality over
//   (width, height, pixels). focus_document returns the input VALUE on
//   every abort path (mode, empty bbox, over-half-area crop, scale <= 1)
//   and a differently-sized bitmap on the resize path (fixtures keep
//   resizes dimension-changing), so value equality <=> object identity
//   on the pinned domain.
//
// Regex surface: _PAGE_SCOPE / _EXCLUDED_SCOPE build through the shared
// backtracking VM (server-regex-vm.h pb / vm_finditer / vm_search - the
// grounding/identifier precedent; \s+ = SPACE1 then SPACESTAR, [1-4] =
// CPCLASS, [^.;:\n]* = CPSTAR, $ = ANCHOR_E end-or-final-newline, ci =
// ASCII-lower fold). Spans are codepoint offsets (Python slice semantics).
// Domain limit: the ci fold is the committed VM precedent (ASCII-lower);
// both vocabularies are ASCII.
//
// Selection gates (42-51, Python and-order preserved): name in active
// tasks; spec.type == "number" (missing key / non-str -> false, no throw);
// spec.source_only IS True (bool identity - int 1 / str "true" are NOT
// selected); falsy knowledge (json_value_truthy); not grounding.state_only
// (server_grounding::state_only - type present by construction); the
// page-scope gate on spec.get("instructions", ""). A non-object spec
// throws only when the short-circuit reaches it (an inactive name never
// touches spec).
//
// Reuse (never re-derived):
//   EncodedRequest tuple + encode  itr_encoded / itr_encode_fn (shared
//                                  with the table_rows/identifier ports).
//   STUB CONTRACT EXTENSION (pdf-specific): the child encode returns
//   {"record", "tasks", "typed", "eos"} - prepare reads typed/eos for the
//   scalar AR contract check (71), which the table_rows/identifier
//   contracts omit (their prepare ignores the pair). The deterministic
//   stub (generator + battery, mirrored): one task per child field
//   ([name, [7, 8], {"stub_payload": name}]), _cache_salt
//   "stub-salt-<n>" over a per-run call counter, child typed=null,
//   child eos echoes the seed eos (scenario-set), scenario flags force
//   the violations (typed!=null / eos mismatch / dropped task).
//
// Error contract (reference raises, the port re-raises):
//   - child_typed not None or child_eos != eos (71-72) ->
//     pn_error("ValueError", "A literal PDF number view must retain the
//     scalar AR contract").
//   - set(by_name) != set(selected) (74-77) -> pn_error("ValueError",
//     "PDF number detail tasks differ from the selected public fields").
//   - missing record["_ar_constraints"] / child constraint / _cache_salt
//     (81-82) -> common_json_error (the reference's KeyError, the
//     identifier precedent); non-object field spec -> std::logic_error
//     (the reference's spec.get AttributeError, PORT_ERROR_MAP).
//   - non-str instructions reaching state_only (49): the reference's
//     _NULL_ABSENCE_GUARD.sub raises TypeError; the port inherits
//     server_grounding's throw-parity (grounding pins it at its layer;
//     the contract layer owns instructions typing upstream).
//
// Documented domain limits (the battery pins every in-domain case):
//   - request.documents (38) arrives as the caller-resolved has_documents
//     bool; len(request.images) (53) as image_count - PIL/pydantic
//     objects are not JSON-serialisable (the table_rows/identifier
//     precedent).
//   - record["_original_images"] (52) is caller-resolved (same
//     precedent): pnf_prepare takes the originals vector and slices
//     [image_count:] itself; the golden records never carry it.
//   - model_copy(update={"fields": selected}) (64): the port passes the
//     selected specs (request order) as the child fields json; the stub
//     reads only .fields.

#include <cstddef>
#include <string>
#include <vector>

#include "json.h"
#include "mtmd-vision.h"
#include "server-image-table-rows.h"

// Same-type alias redeclaration is legal when server-common.h is included.
using json = common_json;

namespace clair_vision {
struct rgb_bitmap;
}

// VIEW_ID (11): the child encode's image_view_key.
inline constexpr const char * pnf_view_id = "pdf-source-only-scalars-v1";

// _page_scoped(instructions) (22-28): non-str -> false (the isinstance
// guard); str -> any page-scope match with a clean prefix.
bool pnf_page_scoped(const json & instructions);

// prepare(request.fields, encoded, encode, enabled, image_count,
// has_documents, originals) (31-86). Passthrough returns the encoded
// tuple unchanged; otherwise the child encode runs over the selected
// fields, the seed tasks swap by name (unknown names keep their task),
// the selected constraints/salts land on the record and
// _ar_tasks/_ar_task_salts/_ar_prefix/_ar_group_prefixes are reset.
// originals = record["_original_images"] caller-resolved (the pdf pages
// are originals[image_count:]).
itr_encoded pnf_prepare(const json & request_fields, itr_encoded encoded,
                        const itr_encode_fn & encode, bool enabled,
                        size_t image_count, bool has_documents,
                        const std::vector<clair_vision::rgb_bitmap> & originals);