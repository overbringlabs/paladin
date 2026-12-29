#pragma once

// D7 ph2 S11f Cluster B port of clairic_runtime/image_identifier.py
// (reference sha256 recorded in tests/goldens/image-identifier.json meta):
// the identifier field selector (the _ROLE/_EXCLUDED_ROLE regex gate), the
// detail/header/content band views over the S12a focus primitive, and the
// encode-time prepare orchestration.
//
// Surface (reference line refs @ the recorded sha):
//   iir_view_id                   - VIEW_ID (13), consumed by the executor
//                                   layer (S13 cache keys; matches
//                                   clair_vision::IMAGE_IDENTIFIER_VIEW_ID)
//   iir_fields()                  - fields (32-42)
//   iir_detail_view()             - detail_view (45-46)
//   iir_header_view()             - header_view (49-62): None -> nullopt
//   iir_views()                   - views (65-79)
//   iir_content_view()            - content_view (82-115): None -> nullopt
//   iir_content_views()           - content_views (118-132)
//   iir_prepare()                 - prepare (135-170)
//
// Pixel primitives are the S12a-verified shared surfaces, never re-derived:
//   focus      clair_vision::focus_document (image_focus.py port; the
//              abort/resize gates and the BICUBIC upscale live there)
//   crop       server_image_patterns::crop_clamped (the reference crop
//              sites are in-domain; the port clamps too)
//   bicubic    mtmd::resize_pillow_rgb RESIZE_ALGO_BICUBIC (mtmd-resize.h;
//              Pillow 12.3.0 resize() default == BICUBIC - the 64x64
//              background probe and every explicit resize site)
//   median     clair_pix::stat_median_rgb (Pillow ImageStat.median per band,
//              histogram upper-middle - the reference's background probe)
//   sha256     hash_sha256_hex (vendor::hash)
//   truthiness json_value_truthy (server-image-rows.h; the knowledge gate)
//
// Regex surface: _ROLE (14-17) and _EXCLUDED_ROLE (18-20) build through the
// shared backtracking VM (server-regex-vm.h pb / vm_finditer / vm_search -
// the grounding precedent; \s+ = SPACE1 then SPACESTAR, [^...]* = CPSTAR,
// $ = ANCHOR_E end-or-final-newline). Spans are codepoint offsets (Python
// slice semantics). Domain limit: the ci fold is the committed VM precedent
// (ASCII-lower); the reference's re.IGNORECASE folds full Unicode, but the
// role/exclusion vocabularies are ASCII and the battery corpus is ASCII.
//
// Python object-identity reductions (battery-documented):
//   - `focused is not image` (76) / `selected[0] is not image` (129): value
//     equality over (width, height, pixels). focus_document returns the
//     input VALUE on every abort path and a differently-sized bitmap on the
//     resize path (fixtures keep resizes dimension-changing), so value
//     equality <=> object identity on the pinned domain.
//   - `image is unfocused_image` (73, 154): pointer identity - the port
//     takes const rgb_bitmap * and compares addresses.
//
// Reuse (never re-derived):
//   EncodedRequest tuple + encode  itr_encoded / itr_encode_fn (shared with
//                                  the table_rows/ragged ports); the stub
//                                  options contract is the table_rows one
//                                  (identifier prepare passes
//                                  identifier_view=true + image_views, no
//                                  physical_row_view / image_view_key).
//
// Error contract (reference raises, the port re-raises):
//   - missing record keys -> common_json_error (the reference's KeyError
//     from record["_ar_constraints"], child["_ar_constraints"][name],
//     child["_cache_salt"] at 165-166).
//   - non-object field spec -> std::logic_error (the reference's spec.get
//     AttributeError, 35); non-string instructions -> std::logic_error (the
//     reference's re TypeError on None/number, 39; the contract layer owns
//     instructions typing upstream).
//
// Documented domain limits (the battery pins every in-domain case):
//   - image.mode != "RGB" gates (50, 85): rgb_bitmap is RGB by construction
//     (clair_vision::image_to_rgb guarantees the mode).
//   - prepare's image resolution (150-151: record["_original_images"][0]
//     when truthy, else request.images[0].to_pil()): the caller resolves and
//     passes the bitmap (PIL objects are not JSON-serialisable; the
//     table_rows/ragged precedent).
//   - math.ceil(h * 0.4) (59) and the float divisions (60, 107, 109) are
//     reproduced operation-for-operation (IEEE double, same order); int()
//     truncates toward zero (positive domain -> floor).
//   - the half-area gate (107) compares int * int > int * int / 2 with
//     Python true division (float RHS) - transcribed as double.

#include <cstddef>
#include <cstdint>
#include <optional>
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

inline constexpr const char * iir_view_id = "identifier-content-band-v2";

// fields(fields) (32-42): the selected identifier field names in request
// order. Gate: type == "text" and falsy knowledge; then the label rewrite
// ([_-]+ runs -> one space, 37) or the instructions string hits
// _requested_identifier (23-29: any _ROLE match whose prefix - the text
// BEFORE the match - carries no _EXCLUDED_ROLE hit).
std::vector<std::string> iir_fields(const json & fields);

// detail_view(image, max_pixels) (45-46): focus_document with max_scale 3.0.
clair_vision::rgb_bitmap iir_detail_view(const clair_vision::rgb_bitmap & image,
                                         int64_t max_pixels = 1600000);

// header_view(image, max_pixels) (49-62): None when the image is uniform
// against its top-left pixel; else the top-40% crop (max(1, ceil(h*0.4)))
// BICUBIC-resized by min(3, sqrt(max_pixels/area)) - no scale<=1 gate, so
// downscale and the max(1, ...) clamp are reachable.
std::optional<clair_vision::rgb_bitmap>
iir_header_view(const clair_vision::rgb_bitmap & image,
                int64_t max_pixels = 1600000);

// views(image, max_pixels, unfocused_image) (65-79): the identity branch
// (unfocused_image points AT the image and max_pixels == 1600000) skips
// detail_view; a resized focus returns (focused,); the identity path returns
// (image[, header]). unfocused_image nullptr models the reference default.
std::vector<clair_vision::rgb_bitmap>
iir_views(const clair_vision::rgb_bitmap & image, int64_t max_pixels = 1600000,
          const clair_vision::rgb_bitmap * unfocused_image = nullptr);

// content_view(image, max_pixels) (82-115): None on the dark-background
// (64x64-resize median < 160), empty-mask (contrast >= 32 over the
// background), half-area and scale <= 1 gates; else the padded (+24,
// clamped) content crop BICUBIC-resized by min(3, sqrt(max_pixels/area)).
std::optional<clair_vision::rgb_bitmap>
iir_content_view(const clair_vision::rgb_bitmap & image,
                 int64_t max_pixels = 1600000);

// content_views(image, max_pixels, unfocused_image) (118-132): views() plus
// the content band when views() stayed on the identity path.
std::vector<clair_vision::rgb_bitmap>
iir_content_views(const clair_vision::rgb_bitmap & image,
                  int64_t max_pixels = 1600000,
                  const clair_vision::rgb_bitmap * unfocused_image = nullptr);

// prepare(request.fields, encoded, encode, image_count, has_documents,
// image, unfocused_image) (135-170). Passthrough when nothing is selected,
// the image count != 1 or documents are present. Otherwise the child encode
// runs over the selected fields (identifier_view=true, views = the
// content_views entries), the seed tasks swap by name (last replacement
// wins; unknown names keep their task), the selected constraints/salts land
// on the record and _ar_tasks/_ar_task_salts/_ar_prefix/_ar_group_prefixes
// are reset. image is the caller-resolved source image (table_rows
// precedent); unfocused_image identity is pointer-based (the reference's
// `image is unfocused_image` closure branch, 154).
itr_encoded iir_prepare(const json & request_fields, itr_encoded encoded,
                        const itr_encode_fn & encode, size_t image_count,
                        bool has_documents,
                        const clair_vision::rgb_bitmap & image,
                        const clair_vision::rgb_bitmap * unfocused_image =
                            nullptr);
