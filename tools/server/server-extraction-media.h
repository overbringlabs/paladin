#pragma once

// G5 media serving engine — scaffold contract (2026-12-17, orchestrator).
// The MEDIA task owns this file and evolves the surface inside the module;
// the phase-2 serving integration calls these entries. Today /v1/extraction
// validates media at the boundary (server-extraction.cpp:606-669, S12a
// contract) and then answers a structured NOT_SUPPORTED (server-context.cpp
// :6138-6143) — this engine replaces that flip.
//
// Responsibilities (reference pins: /tmp/clairic-ref/clairic_runtime/):
//  1. Image preparation: validated clair_vision::media items (boundary
//     contract mtmd-vision.h; the intake in server-extraction.cpp already
//     enforces G5 bounds — ≤4 images/pages, 4 MiB each, 8 MiB combined,
//     embedded only) -> orientation applied (server-orientation battery
//     green; rotation flags 0/90/180/270 per fixtures), resize semantics
//     pixel-exact (tools/mtmd/mtmd-resize.h, verified vs Pillow 12.3.0/13.0.0).
//  2. PDF preparation: server-documents parse + mtmd-vision-pdf raster
//     (vendored libpdfium.so, oracle pixel-exact, S12a batteries green —
//     the spec is documented in that file's header); page budget + ordering
//     per reference documents.py.
//  3. Prompt construction with media markers: marker positions follow the
//     reference layout (model.py / embedded.py / documents.py — where media tokens
//     sit relative to the state text). Output: marker positions (prompt
//     indices where embeddings inject) + per-item token accounting.
//  4. Embedding-extraction contract for the slot encode loop: the
//     mtmd_batch_get_output_embd pattern — server-context.cpp:905-1015 is
//     the chat-path precedent to CONSUME (read-only), not modify.
//  5. image_tokens accounting for the usage block: golden pins —
//     tests/goldens/boundary__cases__accept-images-4.json (usage.
//     image_tokens 256, output_tokens 0) and boundary__cases__accept-pdf-
//     4pages.json (image_tokens 5984, output_tokens 11, passes 11).
//     Derive the reference counting rule; the golden numbers are
//     oracle-measured checks, not the spec itself.
//
// Consumable read-only: tools/mtmd/mtmd-vision*.{h,cpp}, mtmd-vision-pdf.cpp,
// mtmd-resize.h, server-orientation.{h,cpp}, server-image-*.cpp (pattern
// precedents), src/models/{qwen3vl,clip}.cpp, vendor/stb, server-context.cpp
// :905-1015. If an mtmd/ or shared-file change is truly required: report it
// in the final message — do NOT edit.
// Rulings: paladin owns the wire wording; the reference python runtime is the
// semantic oracle. No iGPU runs; builds out-of-tree; never mutate the build
// tree or the upstream llama.cpp checkouts from a work step.

#include "json.h"
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "mtmd-vision.h" // clair_vision: validated media, rasters, orientation, focus, cache keys

namespace server_extraction_media {

using json = common_json;

// ---- prepare (backend.py:522-610 — the media block of encode()) ----

// Validated media in request order, split by kind. The intake merges both
// kinds into one vector for the aggregate byte gate (server-extraction.cpp:
// 615-657); the engine takes the split the reference keeps in request.images
// / request.documents (sources tuple, backend.py:524-527). Both empty = no
// sources: the reference skips keying and preparation entirely (:528).
struct prepare_input {
    const std::vector<clair_vision::media> & images;
    const std::vector<clair_vision::media> & documents;
    bool identifier_view   = false; // re-query view flag; only the key suffix is
                                    // consumed here (S3c wires the chains)
    bool po_detail_view    = false; // backend.py:553-559 focus params:
                                    // 800000 / 3.0 (identifier_spelling.py:15)
    bool pdf_spelling_view = false; // field-side flag (backend.py:481); the media
                                    // side is identical to the default path
    const std::string * view_key = nullptr; // extra ":view:<key>" suffix
                                            // (backend.py:541-543)
    // The image_views callable (backend.py:544-550): the child view encode
    // hands over its resolved source rasters (originals / row views /
    // party-name views); the decode list comes from here, the PDF-page
    // append is skipped (:587 `if image_views is None`), and the key still
    // digests the REQUEST media (sources :529-533). Null = the default
    // decode path.
    const std::vector<clair_vision::rgb_bitmap> * raster_source = nullptr;
};

// The reference PreparedImages (media_cache.py:18-25) minus the inert warmup
// salt. pixel_values/image_grid_thw encoding is the slot encode loop's job
// (INT-2; mtmd precedent server-context.cpp:905-1015) — the engine hands over
// rasters and digests; grid/token expansion lands at construction time
// (delta map R-20261217-01 §2B).
struct prepared_set {
    std::vector<clair_vision::rgb_bitmap> images;          // focused request
                                                           // images, then PDF
                                                           // pages (:588-591
                                                           // extends both lists)
    std::vector<clair_vision::rgb_bitmap> original_images; // pre-focus images +
                                                           // the same pages
    std::string source_digest;  // ImageCache.key(sources) — media_cache.py:41-50
    std::string image_key;      // source_digest + view suffixes (backend.py:
                                // 530-543)
    std::string payload_digest; // clair_media_digest = image_key — the caller
                                // passes source_digest=image_key (:594-601;
                                // media_payload :926-936)
};

// prepare: cache get on image_key → hit returns the stored set (move-to-end).
// Miss = decode (image_to_rgb — the api.py ClairImage.to_pil path: EXIF
// transpose, alpha-over-white, explicit rotation) → focus (FOCUS_SPARSE_IMAGES
// =True pinned, backend.py:411 → request images always focus; po_detail_view
// swaps params) → PDF pages (render_document_pages; per-document available =
// MAX_IMAGES − current image count, backend.py:587-591) → cache put.
// Cache size (media_cache.py:74-81): retained w·h·3 per deduplicated bitmap —
// a focused original collapses when focus is identity (dimension-equality
// proxy for the reference's `is` check; image_focus returns the input when
// scale ≤ 1), pages count once — plus the pixel-tensor term (MEDIA-2 grid
// rule; formula at the .cpp size block).
// Oversized entries are returned but not cached
// (media_cache.py:96-98). Thread safety: the module-level cache is mutex-
// guarded (the reference is single-concurrency; paladin slots may call
// concurrently).
// INT (serving-integration) wiring: the image_views callable is the
// raster_source field (backend.py:544-550, S3c). The identifier_view
// single-image unfocused shortcut (backend.py:556-576 — identity check
// against the ":default" entry) has no paladin port and needs none: it
// fires only when the default entry's focus was identity, and the child
// focus for that case runs the same pinned params over the same raster
// (identity again — the skip is a no-op); the po_detail children carry
// 3-4 images against the shortcut's len(request.images)==1 gate. The
// GEN-4 stage runners pass task media through as-is and never touch
// view chains.
bool prepare(const prepare_input & in, prepared_set & out, std::string & error);

// ---- MEDIA-2: grid rule + marker construction ----

// Render-pin provenance (delta map R-20261217-01 §2A): local jinja2 3.1.6
// render of chat_template.jinja (sha256 a4aee8afcf2e0711942cf848899be660
// 16f8d14a889ff9ede07bca099c28f715), apply_chat_template(messages=[{user:
// [{type:image}]×N + [{type:text,text:marker}]}], tokenize=False,
// add_generation_prompt=True, enable_thinking=False) — backend.py:619-632
// (marker = the literal "PARALLEL_AR_CONTENT_4A61DB", backend.py:618).
// Shapes re-verified through the real path as well: transformers 5.20.2
// apply_chat_template, stub fast tokenizer, tokenize=False, N=1..2.
// Rendered shapes (verified N=1..4): header = "<|im_start|>user\n" +
// N×"<|vision_start|><|image_pad|><|vision_end|>" contiguous, the marker
// follows the last block directly (header[boundary:] == ""); footer =
// "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n" — the delta
// map's footer sketch omitted the leading "<|im_end|>\n"; the render pins
// it. Text variant (state_tasks, backend.py:696-706): content = marker
// string → header "<|im_start|>user\n", same footer. Caller owns rendering
// (GEN-2a seam: server-extraction-generative.h:77-83); the GGUF vocab
// carries every special token (models/ggml-vocab-clairic.gguf
// strings-verified).
constexpr const char *const vision_terminator = "<|vision_end|>";
constexpr const char *const image_pad_token = "<|image_pad|>";

// preprocessor_config.json: patch_size 16, temporal_patch_size 2,
// merge_size 2; size {shortest_edge 65536, longest_edge 16777216} →
// factor = patch_size × merge_size = 32. image_grid: the processor's grid
// for one prepared raster (grid_t = 1 for images; tokens = grid_h ×
// grid_w // merge_size² — transformers replace_image_token, local
// transformers 5.20.2).
struct image_grid {
    int64_t grid_h = 0; // h_bar / patch_size
    int64_t grid_w = 0; // w_bar / patch_size
    int64_t tokens = 0; // grid_h × grid_w // merge_size²
    // S4-redo: the reference processor resamples every image to its
    // smart_resize bars (PIL BICUBIC) before the ViT; the serve side must
    // hand mtmd_bitmap_init the bars-sized raster, not the raw decode (the
    // S5 live probe caught the drift: a raw 32×32 patchified to 9 mtmd
    // tokens against the grid's 64).
    int64_t bars_h = 0; // h_bar - the processor's resize target height
    int64_t bars_w = 0; // w_bar - the processor's resize target width
};

// smart_resize (5.20.2's Qwen2VLImageProcessorFast is a lazy alias of the
// classic class — smart_resize.__module__ == image_processing_qwen2_vl —
// so the classic code IS what runs): factor rounding (Python round =
// half-to-even; factor 32 = 2^5 → the quotient is exact in double), branch
// conditions on the rounded bars
// (h_bar×w_bar vs longest/shortest_edge), the sqrt-beta floor/ceil paths,
// aspect guard > 200 → std::invalid_argument "absolute aspect ratio must
// be smaller than 200, got {ratio}" (CPython float repr — grounding's
// py_float_repr). Zero dimension is the reference's ZeroDivisionError
// domain — unreachable (decode validates ≥ 1 px). Verified end-to-end
// through the installed processor (repo config, transformers 5.20.2):
// 4×64×64 → pixel_values (1024, 1536), grid_thw (1, 16, 16)×4. Scratch
// pins: 64×64 → (16,16) 64 tokens; 100×70 → (grid_h 20, grid_w 14) 70
// tokens; 80×80 → (16,16) 64 (half-to-even + min-clamp). The processor
// resizes the raster to the grid dims — INT-2 note: embeddings come from
// the resized pixels, not the focus output.
image_grid smart_resize_grid(int64_t height, int64_t width);

// Grids in prepared_set.images order (request images focused, then PDF
// pages — the order encode_media feeds the processor, backend.py:588-591
// + :594-601).
std::vector<image_grid> prepared_grids(const prepared_set & prepared);

// backend.py:633-638: boundary = header.rfind(vision_terminator) +
// strlen; missing → std::invalid_argument("The image chat template is
// missing its vision terminator").
size_t media_vision_boundary(const std::string & header);

// backend.py:639-647 prefix_text: header[:boundary] with the i-th
// image_pad_token occurrence replaced by the token × grids[i].tokens
// (get_text_with_replacements replaces occurrences in order; the vision
// wrapper stays — replace_image_token returns bare token × count). The
// render pins one pad per image, so occurrences == grids.size() is the
// caller's invariant; a surplus occurrence is the reference's
// StopIteration domain → std::logic_error. Surplus grids are silently
// unused by the reference (iterator never drained) — same here. Caller
// tokenizes (add_special_tokens=False, no split_special_tokens).
std::string media_prefix_text(const std::string & header,
                              const std::vector<image_grid> & grids);

// backend.py:659-682 tails: per name (ar_names order), the tail TEXT —
// caller tokenizes (batch, add_special_tokens=False) and, when state is
// non-empty, appends source + footer ids (backend.py:684-685; GEN-2a
// seam: strings here, ids there). header[boundary:] + (evidence
// instruction + "\n\n" when state AND scoped) + ar.instruction(record,
// name, compact).rstrip() + separator: "\n\nAccompanying text:\n" scoped
// / "\n\nDocument:\n" unscoped when state, else footer. scoped_media =
// names with server_grounding::explicit_media_scope over fields
// (original_request.fields, backend.py:654-658).
struct media_tail_context {
    const json & record;     // ar.instruction source
    const json & fields;     // original_request.fields → scoped_media
    std::string_view state;  // request.state — "" falsy → footer branch
    std::string_view header; // caller-rendered image-template head
    std::string_view footer; // caller-rendered image-template tail
};
struct media_tail {
    std::string name;
    std::string tail_text;
};
std::vector<media_tail> media_tail_texts(const media_tail_context & ctx);

// backend.py:690-727 state variant: names in ar_names order whose name is
// state_only over fields OR state_only(record["fields"][name]) (unguarded
// record read — KeyError parity). Text per variant: text_header +
// ar.instruction(record, name, compact) + "\n\nDocument:\n" — NO rstrip
// (the image path rstrips; this branch does not — backend.py:711-718
// verbatim). Caller encodes each text (add_special_tokens=False) + source
// + text_footer_ids (backend.py:720-721), payload None, replacing the
// media task.
struct media_state_variant {
    std::string name;
    std::string task_text;
};
std::vector<media_state_variant> media_state_variant_tasks(
    const json & record, const json & fields, std::string_view text_header);

}  // namespace server_extraction_media