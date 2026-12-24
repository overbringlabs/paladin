#pragma once

// D7 ph2 S11f Cluster B port of clairic_runtime/image_table_rows.py
// (reference sha256 recorded in tests/goldens/image-table-rows.json meta):
// geometric row-table detection over RGB images, the per-row view compositing,
// the encode-time prepare orchestration and the assemble-side answer builder.
//
// Surface (reference line refs @ the recorded sha):
//   itr_row_table                 - RowTable dataclass (16-19)
//   itr_runs()                    - _runs (44-49): pad(1,1) + diff + flatnonzero
//   itr_detect()                  - detect (52-110): None -> nullopt
//   itr_views()                   - RowTable.views (21-41)
//   itr_prepare()                 - prepare (113-190)
//   itr_assemble()                - assemble (193-225)
//
// Pixel primitives are the S12a-verified shared surfaces, never re-derived:
//   grayscale  clair_pix::to_grayscale (mtmd-vision-pixels.h, Pillow
//              Convert.c:39-42 L24 formula, pinned 1094/1094)
//   median     clair_pix::median_double (numpy.median semantics)
//   bicubic    mtmd::resize_pillow_rgb RESIZE_ALGO_BICUBIC (mtmd-resize.h,
//              Pillow-verified full-box case)
//   sha256     hash_sha256_hex (vendor::hash)
// The row-band / separator geometry itself is this module's port (the
// reference builds it directly on numpy; no clair_vision equivalent exists).
//
// Return shapes: reference tuples -> std::pair / itr_row_table; None ->
// std::nullopt; lists -> json arrays / std::vector. Dict insertion order is
// preserved (common_json ordered; the reference dicts keep Python order).
//
// Error contract (reference raises, the port re-raises):
//   - missing record/annotation/prediction keys -> common_json_error (the
//     reference's KeyError from record["_meta"][...], predictions[query],
//     request.fields[name], row_record["fields"][source]).
//   - assert len(row_tasks) == 1 (167) -> std::logic_error (the Cluster A
//     AssertionError propagation precedent).
//   - set(previous) - retained pop loop (176-179): Python set iteration
//     order is hash-randomised; every popped key is removed regardless of
//     order, so the final state is order-independent (the port pops in
//     previous-order). record["fields"].pop(child) has NO default there
//     (KeyError on a missing child - transcribed as at()-throw); the ragged
//     sibling uses pop(child, None) and is transcribed with the default.
//
// Documented domain limits (the battery pins every in-domain case):
//   - image.mode != "RGB" gate (53): rgb_bitmap is RGB by construction
//     (clair_vision::image_to_rgb guarantees the mode), so the gate is
//     structurally satisfied and not re-checked.
//   - request.images[0].to_pil() / record["_original_images"][0] image
//     resolution (129-130): the caller resolves the image per the reference
//     rule and passes it in (PIL objects are not JSON-serialisable; the
//     prepare port takes const rgb_bitmap &).
//   - scale (118): the reference annotates float but the default and the
//     backend pin are int (backend.py:419 IMAGE_TABLE_ROW_SCALE = 2); the
//     view-key interpolation str(scale) therefore renders "2", never
//     "2.0" - the port takes int scale (documented, battery-pinned).
//   - numpy float64 arithmetic is reproduced operation-for-operation
//     (int8/bool casts, 0.9*height, 1.2/1.3 gates, median halves); the
//     mean gate is an exact integer count / count division (bool sums are
//     exact in float64). Battery fixtures keep every threshold far from
//     the boundary; exact bignum/rationals beyond int64 are out of domain.
//   - prepare's encode callback is a parameter (the reference receives the
//     backend encode callable); the batteries replay it with the
//     deterministic stub documented at itr_encode_fn - the production
//     encode wiring is the executor layer's (S13), not this module's.

#include <cstddef>
#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "json.h"
#include "mtmd-vision.h"

// Same-type alias redeclaration is legal when server-common.h is included.
using json = common_json;

namespace clair_vision {
struct rgb_bitmap;
}

// RowTable (16-19): header (top, bottom) + body rows (top, bottom).
struct itr_row_table {
    std::pair<int, int>          header{0, 0};
    std::vector<std::pair<int, int>> rows;
};

// _runs(values) (44-49): values are the 0/1 domain (bool arrays and
// comparison results cast to int8 in the reference); returns the (start,
// end) pairs of the True runs, end-exclusive.
std::vector<std::pair<int, int>> itr_runs(const std::vector<int> & values);

// detect(image) (52-110): the row-table geometry heuristic. None -> nullopt.
std::optional<itr_row_table> itr_detect(const clair_vision::rgb_bitmap & image);

// RowTable.views(image) (21-41): per body row, a white canvas
// (width, header_h + row_h + 12) with the header crop pasted at (0, 0) and
// the row crop at (0, header_h + 12); crops clamp to the image bounds
// (max(0, t - 3) / min(height, b + 3), full width).
std::vector<clair_vision::rgb_bitmap> itr_views(const clair_vision::rgb_bitmap & image,
                                                const itr_row_table & table);

// The EncodedRequest 5-tuple (record, forecasts, tasks, typed, eos):
// prepare mutates record and tasks only; the rest pass through untouched
// (every reference prepare returns them verbatim).
struct itr_encoded {
    json record;
    json forecasts;
    json tasks; // [[name, ids, payload], ...] in order
    json typed;
    json eos;
};

// The encode callback, mirroring the reference's Callable[..., EncodedRequest]
// parameter (backend.py:822 passes self.encode). Battery contract (the
// generator's Python stub and the C++ test stub are identical):
//   options (the builder's view-flag keys + the two contract keys):
//     {"physical_row_view": bool, "identifier_view": bool,
//      [party_name_view/po_detail_view/pdf_spelling_view/
//       identifier_spelling_disabled: bool per builder],
//      "image_view_key": string|null,
//      "views": [{"width": int, "height": int, "sha256": hex}]|null}
//     (views null when the call passes no image_views lambda)
//   child return: {"record": {"fields": {...}, "_ar_constraints": {...},
//                  "_cache_salt": string}, "tasks": [[name, ids, payload], ...],
//                  "typed": null, "eos": null}
// The stub builds one task per field in insertion order with fixed ids
// ([7, 8]) and payload ({"stub_payload": name}); _cache_salt is
// "stub-salt-<n>" over a per-process call counter.
//
// The views channel (S3c): the third argument carries the RASTERS the call
// hands the child as its image_views (backend.py:544-550) - a pointer into
// storage outliving the synchronous call (the builder's local vector or the
// caller-resolved originals); nullptr models the reference's calls without
// an image_views lambda (the spelling-fallback child). The options "views"
// log stays the stub-visible fingerprint; the rasters never ride the json
// (the pixel_values deviation) - the production adapter consumes the
// pointer, the stubs ignore it.
using itr_encode_fn = std::function<json(const json & fields, const json & options,
                                         const std::vector<clair_vision::rgb_bitmap> * views)>;

// prepare(request.fields, encoded, encode, image_count, has_documents, image,
// scale) (113-190). image_count/has_documents mirror the len(request.images)
// != 1 / request.documents gates (127); image is the resolved source image
// (record["_original_images"][0] when present, else request.images[0].to_pil()
// - the caller resolves, see the domain limits above). Returns the encoded
// tuple unchanged on every passthrough branch.
itr_encoded itr_prepare(const json & request_fields, itr_encoded encoded,
                        const itr_encode_fn & encode, size_t image_count,
                        bool has_documents, const clair_vision::rgb_bitmap & image,
                        int scale = 2);

// assemble(record, predictions) (193-225).
json itr_assemble(const json & record, const json & predictions);
