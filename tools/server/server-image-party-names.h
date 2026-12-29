#pragma once

// D7 ph2 S11f Cluster B port of clairic_runtime/image_party_names.py
// (reference sha256 recorded in tests/goldens/image-party-names.json meta):
// the party-name field selector and the header-detail view composer.
//
// Surface (reference line refs @ the recorded sha):
//   ipn_fields()        - fields (21-34): the requested party-name selector
//   ipn_header_detail() - header_detail (37-64): None -> nullopt
//   ipn_views()         - views (67-70): (image[, detail])
//
// Constants consumed by the executor layer (S13), transcribed verbatim:
//   ipn_view_id / ipn_view_instruction
//
// Pixel primitives are the S12a-verified shared surfaces, never re-derived:
//   grayscale  clair_pix::to_grayscale (mtmd-vision-pixels.h, Pillow
//              Convert.c:39-42 L24 formula, pinned 1094/1094)
//   crop       server_image_patterns::crop_clamped (the reference crop sites
//              pre-clamp; the port clamps too - off-domain boxes degrade to
//              the intersection)
//   bicubic    mtmd::resize_pillow_rgb RESIZE_ALGO_BICUBIC (mtmd-resize.h,
//              Pillow-verified; Pillow 12.3.0 resize() default == BICUBIC)
//   runs       itr_runs (server-image-table-rows.h): the reference's
//              pad+diff+flatnonzero+reshape(-1,2) band finder is the same
//              _runs shape.
//
// Instruction patterns run through server_image_patterns (hand-written
// ci word-boundary scanners over the generated Unicode classes - the
// table_rows precedent). Domain limit: the ci fold is the committed
// py_ci_fold precedent (ASCII + U+017F); full Unicode case folding is out
// of domain (fixture-pinned, L-20261215-03 checklist).
//
// Error contract: fields() raises no exception outside the reference's
// domain (spec.get defaults; a non-str instructions value skips the field
// exactly like the reference's isinstance gate). header_detail assumes a
// non-empty image (getpixel((0,0)) at 38 - the validation layer owns image
// emptiness upstream); a 0-dimension bitmap returns nullopt instead of
// throwing (documented divergence, unreachable through the executor).

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "json.h"
#include "mtmd-vision.h"

// Same-type alias redeclaration is legal when server-common.h is included.
using json = common_json;

namespace clair_vision {
struct rgb_bitmap;
}

inline constexpr const char * ipn_view_id          = "party-name-header-lines-v1";
inline constexpr const char * ipn_view_instruction =
    " The first image is the complete document. The second image enlarges its "
    "first printed lines. Use both views of the same source to read the "
    "complete requested name; preserve every digit in the name.";

// fields(schema) (21-34): the schema keys whose instructions request a party
// name (a \bname\b hit + a _ROLE hit + no _OTHER_VALUE hit, all on the first
// sentence/clause - re.split("[.\n]", instructions, maxsplit=1)[0]).
std::vector<std::string> ipn_fields(const json & schema);

// header_detail(image, max_pixels=1600000) (37-64): the white-corner-gated
// first-ink-band block crop (24px margin), difference-bbox tightened, scaled
// by min(3.0, sqrt(max_pixels/area)) and BICUBIC-resized. None -> nullopt.
std::optional<clair_vision::rgb_bitmap>
ipn_header_detail(const clair_vision::rgb_bitmap & image,
                  int64_t max_pixels = 1600000);

// views(image, max_pixels=1600000) (67-70): (image,) or (image, detail).
std::vector<clair_vision::rgb_bitmap>
ipn_views(const clair_vision::rgb_bitmap & image, int64_t max_pixels = 1600000);
