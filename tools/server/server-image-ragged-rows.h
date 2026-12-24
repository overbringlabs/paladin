#pragma once

// D7 ph2 S11f Cluster B port of clairic_runtime/image_ragged_rows.py
// (reference sha256 recorded in tests/goldens/image-ragged-rows.json meta):
// the ragged-table row-band detector (the sibling of image_table_rows for
// separator-sparse layouts), the eligibility gate over list specs, the
// per-row encode-time prepare orchestration and the assemble-side answer
// builder.
//
// Surface (reference line refs @ the recorded sha):
//   irr_ragged_rows              - RaggedRows dataclass (32-44)
//   irr_detect()                 - detect (47-90): None -> nullopt
//   irr_views()                  - RaggedRows.views (35-42)
//   irr_eligible()               - _eligible (93-133)
//   irr_row_fields()             - row_fields (136-165)
//   irr_prepare()                - prepare (168-258)
//   irr_assemble()               - assemble (270-350); _score (261-267) is
//                                  file-local
//
// Constants consumed by the executor layer (S13), transcribed verbatim:
//   irr_view_id / irr_target_gate / irr_target_row / irr_target_instruction
//
// Reuse (never re-derived):
//   mutual-exclusion table detect  itr_detect (server-image-table-rows.h -
//                                  reference calls image_table_rows.detect)
//   band runs                      itr_runs (the reference's _runs)
//   join_wrapped_descriptions      tr_join_wrapped_descriptions (server-
//                                  table-rows.h; reference: table_rows.*)
//   grayscale/crop/resize          clair_pix::to_grayscale,
//                                  server_image_patterns::crop_clamped,
//                                  mtmd::resize_pillow_rgb BICUBIC
//   sha256                         hash_sha256_hex (vendor::hash)
//   truthiness / max_items         json_value_truthy, image_rows_max_list_items
//   EncodedRequest tuple + encode  itr_encoded / itr_encode_fn (shared with
//                                  the table_rows port)
//
// The ragged prepare's encode options differ from table_rows': the stub
// sees physical_row_view=true, identifier_view=false, image_view_key
// "ragged-table-v1:(top, bottom):scale<scale>" and views = TWO entries -
// the full source image and the (possibly upscaled) row crop (the reference
// passes image_views=lambda: (image, view), 168-258 @ 208).
//
// Error contract (reference raises, the port re-raises):
//   - missing record/annotation/prediction/gate keys -> common_json_error
//     (the reference's KeyError from record["_meta"][...], predictions[gate],
//     previous[index], names[source], row_record["fields"][source],
//     copy["value"], annotation["ragged_row_max_items"]).
//   - assert len(row_tasks) == 2 (211) -> std::logic_error (the Cluster A
//     AssertionError propagation precedent).
//   - non-str instructions in _eligible/row_fields -> std::logic_error (the
//     reference's re.split TypeError; crash-equivalent, contract layer owns
//     instructions typing upstream). Non-object properties children ->
//     std::logic_error (the reference's child.get AttributeError).
//
// Documented domain limits (the battery pins every in-domain case):
//   - image.mode != "RGB" gate (50): rgb_bitmap is RGB by construction.
//   - scale: the reference annotates float but the backend pins int (backend
//     IMAGE_TABLE_ROW_SCALE = 2); the view-key interpolation renders "2",
//     never "2.0" - the port takes int scale (table_rows precedent).
//   - the negation-tail scanner (\b(?:not|never|\w+n['\u2019]t)(?:\s+\w+){0,2}
//     \s*$) is hand-written over the generated Unicode classes: the \s+/\w+
//     runs are maximal (shorter runs cannot reach \s*$ - a whitespace/word
//     char left behind rejects every continuation), so the greedy {0,2}
//     unrolls to the deterministic 2/1/0-rep check; the \w+ before n['\u2019]t
//     backtracks the maximal run length down to 1 (sre-faithful).
//   - ci fold: the committed py_ci_fold precedent (ASCII + U+017F); the
//     contraction quote class is exactly {U+0027, U+2019} (source hexdump).
//   - numpy float64 gates (0.9*height separator threshold, 1.2/1.3 height/
//     spacing ratios, the ink-mean gate) are reproduced operation-for-
//     operation; fixtures keep every threshold away from the boundary.

#include <cstddef>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "json.h"
#include "mtmd-vision.h"
#include "server-image-table-rows.h"

// Same-type alias redeclaration is legal when server-common.h is included.
using json = common_json;

namespace clair_vision {
struct rgb_bitmap;
}

inline constexpr const char * irr_view_id        = "ragged-table-v1";
inline constexpr const char * irr_target_gate    = "target_is_billed_item";
inline constexpr const char * irr_target_row     = "target_row";
inline constexpr const char * irr_target_instruction =
    "Image 1 is the complete source document. Image 2 isolates one physical "
    "row from image 1. Classify and read only the target row in image 2. Use "
    "image 1 to identify the table column labels. A column header is not a "
    "billed item. Do not select a neighboring row or count row positions. ";

// RaggedRows (32-44): the candidate row bands (top, bottom), inclusive of
// the separator-guarded run ends as produced by detect.
struct irr_ragged_rows {
    std::vector<std::pair<int, int>> rows;
};

// detect(image) (47-90): the ragged-table geometry heuristic. The table_rows
// detect must MISS (48-49: a clean table is never ragged); >= 2 separator-
// guarded bands with contiguous indices, one separator count, no ink past
// the last separator + 3, uniform heights (<= 1.2x) and tops spacing
// (<= 1.3x). None -> nullopt.
std::optional<irr_ragged_rows> irr_detect(const clair_vision::rgb_bitmap & image);

// RaggedRows.views(image) (35-42): per row band, the full-width crop
// (0, max(0, top - 3), width, min(height, bottom + 3)).
std::vector<clair_vision::rgb_bitmap>
irr_views(const clair_vision::rgb_bitmap & image, const irr_ragged_rows & plan);

// _eligible(spec) (93-133): the billed-item list gate - type list, object
// items with >= 3 text/number children (no knowledge), no wrapped
// descriptions, a _BILLED_SCOPE hit and no _FINANCIAL_SCOPE hit on the
// pre-Exclude scope; the Exclude-tail negation/financial exclusions apply.
bool irr_eligible(const json & spec);

// row_fields(spec) (136-165): the {gate, row} child field pair; the
// wrapped-description membership/readout clauses append when
// join_wrapped_descriptions hits. KeyError domain: spec["items"]["properties"]
// (the contract layer guarantees it for eligible specs).
json irr_row_fields(const json & spec);

// prepare(request.fields, encoded, encode, image_count, has_documents, image,
// scale) (168-258). Mirrors itr_prepare's caller-resolves-image contract
// (record["_original_images"][0] when present, else request.images[0] -
// the caller resolves; PIL objects are not JSON-serialisable).
itr_encoded irr_prepare(const json & request_fields, itr_encoded encoded,
                        const itr_encode_fn & encode, size_t image_count,
                        bool has_documents, const clair_vision::rgb_bitmap & image,
                        int scale = 2);

// assemble(record, predictions) (270-350).
json irr_assemble(const json & record, const json & predictions);
