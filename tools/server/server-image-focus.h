#pragma once

// D7 ph3 S11 Cluster C port of clairic_runtime/image_focus.py (reference
// sha256 d62c8aa2373b581ff645edfc2939aaa8bc974dfcd3491221f671030b4cacc168
// recorded in tests/goldens/image-focus.json meta): the scalar-preservation
// field pass (the backend.py:483 callsite appends COPY_INSTRUCTION to plain
// text scalar specs when FOCUS_SPARSE_IMAGES and images are present) and the
// non-white focus crop.
//
// Surface (reference line refs @ the recorded sha):
//   copy_instruction           - COPY_INSTRUCTION (5): the verbatim-copy
//                                suffix, byte-exact (leading space included)
//   preserve_scalar_fields()   - (8-18) per (name, spec): append
//                                COPY_INSTRUCTION to instructions when
//                                type == "text" (13) AND knowledge is falsy
//                                (14) AND instructions defaults-to-"" is a
//                                str (15); every other spec passes through
//                                unchanged (16). The reference builds
//                                {**spec, "instructions": spec.get(
//                                "instructions", "") + COPY_INSTRUCTION}
//                                (12: a NEW dict; the input spec is never
//                                mutated) and returns the SAME spec object
//                                on every passthrough.
//   focus_document()           - (21-48) non-white bbox crop + BICUBIC
//                                upscale; the S12a-verified pixel surface.
//
// Pixel primitive is the S12a-verified shared surface, never re-derived:
//   focus      clair_vision::focus_document (mtmd-vision-focus.cpp: the
//              ImageChops.difference-vs-white getbbox, the +24px clamped
//              margin, the >half-area abort, the scale <= 1 abort and the
//              BICUBIC resize to (max(1,int(w*scale)), max(1,int(h*scale)))
//              all live there; the vision-pipeline battery pins it at the
//              defaults, the identifier battery at max_scale 3.0)
//   truthiness json_value_truthy (server-image-rows.h; the knowledge gate)
//
// Domain limits (the battery pins every in-domain case):
//   - image.mode != "RGB" (24-25): rgb_bitmap is RGB by construction
//     (clair_vision::image_to_rgb guarantees the mode) - out of domain,
//     never re-checked.
//   - The reference's {**spec, ...} keeps an existing "instructions" key at
//     its original position and appends a missing one; the port copies the
//     json object and assigns - structurally identical (comparisons are
//     structural; json object order is key-sorted on both port sides).
//   - fields iteration is json-object order vs the reference's insertion
//     order: every (name, spec) pair is independent, so the output
//     key-value set is order-invariant.
//   - Passthrough identity: the reference returns the same spec object; the
//     port returns the same json value (structurally equal, never mutated).
//
// Error contract (reference raises, the port re-raises):
//   - non-object fields or non-object field spec -> std::logic_error (the
//     reference's .items()/spec.get AttributeError at 17/12). PORT_ERROR_MAP
//     precedent (image_identifier iir_fields): TypeError/AttributeError ->
//     logic_error.

#include <cstdint>
#include <string>

#include "json.h"
#include "mtmd-vision.h"

namespace server_image_focus {

using json = common_json;

// image_focus.py:5 - byte-exact (the generator reads the constant from the
// live reference and records sha256 in the golden meta; it is never
// transcribed from memory).
extern const std::string copy_instruction;

// preserve_scalar_fields(fields) (8-18).
json preserve_scalar_fields(const json & fields);

// focus_document(image, *, max_pixels=1600000, max_scale=2.0) (21-48) -
// delegates to the S12a-verified clair_vision::focus_document (defaults
// FOCUS_MAX_PIXELS / FOCUS_MAX_SCALE mirror image_focus.py:22).
clair_vision::rgb_bitmap focus_document(const clair_vision::rgb_bitmap & image,
                                        int64_t max_pixels =
                                            clair_vision::FOCUS_MAX_PIXELS,
                                        double max_scale =
                                            clair_vision::FOCUS_MAX_SCALE);

}  // namespace server_image_focus
