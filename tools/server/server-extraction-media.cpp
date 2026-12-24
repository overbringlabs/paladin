// G5 media serving engine — prepare entry (backend.py:522-610 media block).
// Contract + reference pins: server-extraction-media.h. The delta map
// (R-20261217-01). The pixel layer is S12a-green and consumed read-only
// (mtmd-vision.h); this file only orchestrates it.

#include "server-extraction-media.h"

#include "mtmd-vision.h"
#include "server-ar-schema.h"       // ar_names / ar_instruction / ar_media_evidence_instruction (global scope)
#include "server-grounding.h"       // explicit_media_scope, state_only, py_float_repr
#include "server-regex-vm.h"        // u32s, utf8_decode/utf8_encode (py_rstrip)
#include "server-unicode-classes.h" // uc_space (py_rstrip)

#include <algorithm>
#include <cmath>
#include <mutex>
#include <stdexcept>
#include <utility>

namespace server_extraction_media {

namespace {

// po_detail_view focus params (identifier_spelling.py:15 MANY_IMAGE_MAX_PIXELS;
// backend.py:553-559 max_scale 3.0).
constexpr int64_t PO_DETAIL_MAX_PIXELS = 800000;
constexpr double  PO_DETAIL_MAX_SCALE  = 3.0;

std::mutex & cache_mutex() {
    static std::mutex m;
    return m;
}

clair_vision::media_lru<prepared_set> & cache() {
    static clair_vision::media_lru<prepared_set> c;
    return c;
}

size_t raster_bytes(const clair_vision::rgb_bitmap & b) {
    return static_cast<size_t>(b.width) * static_cast<size_t>(b.height) * 3;
}

// Identity proxy for the reference's Python `is` dedupe (media_cache.py:78-81):
// focus returns the input object when scale <= 1 (image_focus.py) — under
// value semantics, dimension equality is the faithful cheap proxy (a focus
// transform crops to <= half the area, so dimensions change).
bool focus_identity(const clair_vision::rgb_bitmap & focused,
                    const clair_vision::rgb_bitmap & original) {
    return focused.width == original.width && focused.height == original.height;
}

}  // namespace

bool prepare(const prepare_input & in, prepared_set & out, std::string & error) {
    // Every exit path well-defined: a caller may reuse `out`; the reference's
    // prepared stays None on error / no-media, so nothing carries over.
    out = prepared_set{};
    // backend.py:528 — no sources: no cache key, nothing prepared.
    if (in.images.empty() && in.documents.empty()) {
        return true;
    }

    // sources tuple = (*request.images, *request.documents) (backend.py:524-527);
    // the key digests content_type + rotation + base64 per entry
    // (media_cache.py:41-50 — ported as media_cache_key, mtmd-vision.h:205-218).
    std::vector<clair_vision::cache_entry_key> keys;
    keys.reserve(in.images.size() + in.documents.size());
    for (const clair_vision::media & m : in.images) {
        keys.push_back({m.content_type, m.base64, m.rotation, m.rotation_set});
    }
    for (const clair_vision::media & m : in.documents) {
        keys.push_back({m.content_type, m.base64, m.rotation, m.rotation_set});
    }

    out.source_digest = clair_vision::media_cache_key(keys);
    // image_key suffixes (backend.py:530-543): ":identifier:"+VIEW_ID for the
    // identifier view, ":view:<key>" when a further view key applies; the
    // default path takes ":default" — both helpers cover that inside.
    out.image_key = in.view_key
        ? clair_vision::image_cache_view_key_with_view(out.source_digest, in.identifier_view, *in.view_key)
        : clair_vision::image_cache_view_key(out.source_digest, in.identifier_view);

    {
        std::lock_guard<std::mutex> lock(cache_mutex());
        if (const prepared_set * hit = cache().get(out.image_key)) {
            out = *hit; // get() moved the entry to end (media_cache.py:57-61)
            return true;
        }
    }

    // Decode request images (api.py ClairImage.to_pil path — EXIF transpose,
    // alpha-over-white, explicit rotation or orient_document). The
    // raster_source override (backend.py:544-550 image_views): the child
    // view encode hands over its resolved rasters; the key still digests
    // the request media above (:529-533).
    std::vector<clair_vision::rgb_bitmap> originals;
    if (in.raster_source != nullptr) {
        originals = *in.raster_source;
    } else {
        originals.reserve(in.images.size());
        for (const clair_vision::media & m : in.images) {
            clair_vision::rgb_bitmap img;
            if (!clair_vision::image_to_rgb(m.content_type, m.base64, m.rotation_set, m.rotation, img, error)) {
                return false;
            }
            originals.push_back(std::move(img));
        }
    }

    // Focus (backend.py:551-585). FOCUS_SPARSE_IMAGES=True is pinned, so the
    // branch always runs; the identifier_view unfocused shortcut (:556-576)
    // has no port and needs none (header contract — its fire condition makes
    // the skip a no-op).
    const int64_t max_pixels = in.po_detail_view ? PO_DETAIL_MAX_PIXELS : clair_vision::FOCUS_MAX_PIXELS;
    const double  max_scale  = in.po_detail_view ? PO_DETAIL_MAX_SCALE  : clair_vision::FOCUS_MAX_SCALE;
    std::vector<clair_vision::rgb_bitmap> images;
    images.reserve(originals.size());
    for (const clair_vision::rgb_bitmap & img : originals) {
        images.push_back(clair_vision::focus_document(img, max_pixels, max_scale));
    }

    // PDF pages (backend.py:587-591): per document, available = MAX_IMAGES −
    // the CURRENT image count (it grows with each document's pages); pages
    // join both lists — the same bitmap, counted once in the cache size.
    // The image_views path skips the append (:587).
    std::vector<clair_vision::rgb_bitmap> pages;
    if (in.raster_source == nullptr) {
        for (const clair_vision::media & doc : in.documents) {
            std::vector<clair_vision::rgb_bitmap> doc_pages;
            const int available = clair_vision::MAX_IMAGES - static_cast<int>(images.size());
            if (!clair_vision::render_document_pages(doc.base64, available, doc_pages, error)) {
                return false;
            }
            for (clair_vision::rgb_bitmap & p : doc_pages) {
                images.push_back(p);
                pages.push_back(p); // originals list carries the same pixels
            }
        }
    }

    // Cache size (media_cache.py:74-81): retained w·h·3 over the deduplicated
    // union + the pixel-tensor term (grid block below — MEDIA-2); fixtures
    // stay far under the 128 MiB / 8-entry bounds either way.
    size_t size = 0;
    for (size_t i = 0; i < originals.size(); ++i) {
        size += raster_bytes(images[i]);
        if (!focus_identity(images[i], originals[i])) {
            size += raster_bytes(originals[i]);
        }
    }
    for (const clair_vision::rgb_bitmap & p : pages) {
        size += raster_bytes(p);
    }

    // Pixel-tensor term (media_cache.py:70-79 formula; MEDIA-2 grid rule):
    // encode_media runs ONE processor call over the full prepared list
    // (backend.py:594-601 → model.py:349-373) — pixel_values is one tensor
    // of Σ(grid_h·grid_w) × 1536 elements (3 ch × temporal_patch 2 ×
    // patch 16 × patch 16 per grid cell): fp32 in media.media (×4 B) + the
    // payload's bf16 cast (backend.py:941-944 — a NEW tensor, ×2 B;
    // id-dedupe counts both), image_grid_thw = (N×3) int64 (×8 B; one id
    // across both mappings → counted once). mm_token_type_ids is stored as
    // a list (model.py:370 .tolist()) → hasattr(numel) false → never
    // counted. The ×1536 patch layout + (N,3) int64 grid verified
    // numerically against local torch/transformers 5.20.2 (64×64 →
    // (256,1536); 4-image batch → (1024,1536)).
    int64_t prod_sum = 0;
    for (const clair_vision::rgb_bitmap & img : images) {
        const image_grid g = smart_resize_grid(img.height, img.width);
        prod_sum += g.grid_h * g.grid_w;
    }
    size += static_cast<size_t>(prod_sum) * 9216 + // 1536 × (4 fp32 + 2 bf16)
            static_cast<size_t>(images.size()) * 24; // (N×3) int64 grid_thw

    out.images = std::move(images);
    out.original_images = std::move(originals);
    // backend.py:589-591 extends original_images with the same pages; the
    // size loop above counted them once (union dedupe mirrors the `is` check).
    out.original_images.reserve(out.original_images.size() + pages.size());
    for (clair_vision::rgb_bitmap & p : pages) {
        out.original_images.push_back(std::move(p));
    }
    // payload digest: the reference passes source_digest=image_key into
    // media_payload (:594-601), so clair_media_digest == image_key (:936).
    out.payload_digest = out.image_key;

    {
        std::lock_guard<std::mutex> lock(cache_mutex());
        // Oversized entries are returned uncached (media_cache.py:96-98);
        // put() mirrors that (false = not cached, entry still delivered).
        (void) cache().put(out.image_key, out, size);
    }
    return true;
}

// ---- MEDIA-2: grid rule + marker construction ----

// smart_resize (transformers 5.20.2 qwen2_vl fast processor — verified
// against the local source + the oracle pins): Python round() on floats is
// half-to-even — std::nearbyint under the default FE_TONEAREST mode is the
// same operation; factor 32 = 2^5 makes every quotient exact in double at
// raster scale, so ties resolve identically (80/32 = 2.5 → 2; 48/32 = 1.5
// → 2). height*width is an exact Python int product with one rounding at
// the division — identical here while the product stays ≤ 2^53 (decode's
// 4 MiB bound keeps it far below). Branch conditions compare the ROUNDED
// bars (h_bar×w_bar), per source.
image_grid smart_resize_grid(int64_t height, int64_t width) {
    constexpr int64_t patch = 16;             // preprocessor_config patch_size
    constexpr int64_t merge = 2;              // merge_size
    constexpr int64_t factor = patch * merge; // 32
    constexpr double max_pixels = 16777216.0; // size.longest_edge
    constexpr double min_pixels = 65536.0;    // size.shortest_edge
    // Aspect guard: the reference divides unconditionally — min == 0 is its
    // ZeroDivisionError domain, unreachable (decode validates ≥ 1 px); the
    // message carries the CPython float repr of max/min (grounding's
    // py_float_repr).
    const double ratio =
        static_cast<double>(std::max(height, width)) /
        static_cast<double>(std::min(height, width));
    if (ratio > 200.0) {
        throw std::invalid_argument("absolute aspect ratio must be smaller "
                                    "than 200, got " +
                                    server_grounding::py_float_repr(ratio));
    }
    auto round_by_factor = [factor](int64_t v) {
        return static_cast<int64_t>(std::nearbyint(
                   static_cast<double>(v) / static_cast<double>(factor))) *
               factor;
    };
    int64_t h_bar = round_by_factor(height);
    int64_t w_bar = round_by_factor(width);
    const double bars =
        static_cast<double>(h_bar) * static_cast<double>(w_bar);
    if (bars > max_pixels) {
        const double beta = std::sqrt(static_cast<double>(height) *
                                          static_cast<double>(width) /
                                          max_pixels);
        h_bar = std::max<int64_t>(
            factor,
            static_cast<int64_t>(std::floor(static_cast<double>(height) /
                                            beta /
                                            static_cast<double>(factor))) *
                factor);
        w_bar = std::max<int64_t>(
            factor,
            static_cast<int64_t>(std::floor(static_cast<double>(width) /
                                            beta /
                                            static_cast<double>(factor))) *
                factor);
    } else if (bars < min_pixels) {
        const double beta = std::sqrt(
            min_pixels /
            (static_cast<double>(height) * static_cast<double>(width)));
        h_bar = static_cast<int64_t>(
                    std::ceil(static_cast<double>(height) * beta /
                              static_cast<double>(factor))) *
                factor;
        w_bar = static_cast<int64_t>(
                    std::ceil(static_cast<double>(width) * beta /
                              static_cast<double>(factor))) *
                factor;
    }
    image_grid g;
    g.grid_h = h_bar / patch;
    g.grid_w = w_bar / patch;
    g.bars_h = h_bar;
    g.bars_w = w_bar;
    // replace_image_token: grid_t = 1 for images; tokens = prod // merge² —
    // prod is divisible by merge² (h_bar, w_bar are factor=32 multiples →
    // both grids even).
    g.tokens = (g.grid_h * g.grid_w) / (merge * merge);
    return g;
}

std::vector<image_grid> prepared_grids(const prepared_set & prepared) {
    std::vector<image_grid> out;
    out.reserve(prepared.images.size());
    for (const clair_vision::rgb_bitmap & img : prepared.images) {
        out.push_back(smart_resize_grid(img.height, img.width));
    }
    return out;
}

size_t media_vision_boundary(const std::string & header) {
    const size_t pos = header.rfind(vision_terminator);
    if (pos == std::string::npos) {
        throw std::invalid_argument(
            "The image chat template is missing its vision terminator");
    }
    return pos + std::char_traits<char>::length(vision_terminator);
}

std::string media_prefix_text(const std::string & header,
                              const std::vector<image_grid> & grids) {
    const size_t boundary = media_vision_boundary(header);
    const std::string head = header.substr(0, boundary);
    const std::string pad(image_pad_token);
    std::string out;
    size_t scan = 0;
    size_t occurrence = 0;
    while (true) {
        const size_t hit = head.find(image_pad_token, scan);
        if (hit == std::string::npos) {
            out.append(head, scan, std::string::npos);
            break;
        }
        out.append(head, scan, hit - scan);
        if (occurrence >= grids.size()) {
            // The reference's StopIteration domain (get_text_with_replacements
            // drains replacements per occurrence): more pads than grids. The
            // render pins one pad per image — caller's invariant.
            throw std::logic_error(
                "media_prefix_text: more image pads than prepared grids");
        }
        for (int64_t k = 0; k < grids[occurrence].tokens; ++k) {
            out += pad;
        }
        scan = hit + pad.size();
        ++occurrence;
    }
    return out;
}

namespace {
// instruction(...).rstrip() (backend.py:669): trailing Unicode whitespace —
// the full str.isspace() set via unicode_classes::uc_space (the
// py_strip_default predicate, receipt-totals shared surface). Trailing-
// only because the boolean instruction's LEADING space must survive
// (ar_boolean_instruction opens with " ").
std::string py_rstrip(std::string_view s) {
    server_regex_vm::u32s cps = server_regex_vm::utf8_decode(s);
    size_t end = cps.size();
    while (end > 0 && unicode_classes::uc_space(cps[end - 1])) {
        --end;
    }
    return server_regex_vm::utf8_encode(
        server_regex_vm::u32sv(cps.data(), end));
}
}  // namespace

std::vector<media_tail> media_tail_texts(const media_tail_context & ctx) {
    const bool state = !ctx.state.empty();
    // scoped_media = {name for (name, spec) in original_request.fields
    // .items() if grounding.explicit_media_scope(spec)} (backend.py:654-658)
    // — built over ALL fields before the names loop (set-comprehension
    // ordering: a throw on any spec fires first).
    std::vector<std::string> scoped;
    for (const auto & entry : ctx.fields.items()) {
        if (server_grounding::explicit_media_scope(entry.value())) {
            scoped.push_back(entry.key());
        }
    }
    const std::string header_str(ctx.header);
    const std::string tail_head =
        header_str.substr(media_vision_boundary(header_str));
    const std::vector<std::string> names = ar_names(ctx.record);
    std::vector<media_tail> out;
    out.reserve(names.size());
    for (const std::string & name : names) {
        const bool in_scoped =
            std::find(scoped.begin(), scoped.end(), name) != scoped.end();
        std::string text = tail_head;
        if (state && in_scoped) {
            text += ar_media_evidence_instruction;
            text += "\n\n";
        }
        // compact_lists=self.COMPACT_LIST_PROMPTS (True — backend.py:668;
        // ar_instruction's default mirrors it — the pin server-extraction-
        // generative.h:91 records as ar_compact_list_prompts = true.
        text += py_rstrip(ar_instruction(ctx.record, name));
        if (state) {
            text += in_scoped ? "\n\nAccompanying text:\n"
                              : "\n\nDocument:\n";
        } else {
            text.append(ctx.footer);
        }
        out.push_back(media_tail{name, std::move(text)});
    }
    return out;
}

std::vector<media_state_variant> media_state_variant_tasks(
    const json & record, const json & fields, std::string_view text_header) {
    // state_only_fields = {name for (name, spec) in original_request.fields
    // .items() if grounding.state_only(spec)} — built over ALL fields first
    // (the reference's set comprehension precedes the names loop; a strict
    // read on any spec fires there).
    std::vector<std::string> state_only_fields;
    for (const auto & entry : fields.items()) {
        if (server_grounding::state_only(entry.value())) {
            state_only_fields.push_back(entry.key());
        }
    }
    std::vector<media_state_variant> out;
    const std::vector<std::string> names = ar_names(record);
    for (const std::string & name : names) {
        // name in state_only_fields or grounding.state_only(record["fields"]
        // [name]) (backend.py:690-695) — the first operand short-circuits;
        // the record read is unguarded (KeyError parity, the house .at
        // idiom).
        const bool in_state_fields = std::find(
                                         state_only_fields.begin(),
                                         state_only_fields.end(), name) !=
                                     state_only_fields.end();
        const bool is_state =
            in_state_fields ||
            server_grounding::state_only(record.at("fields").at(name));
        if (!is_state) {
            continue;
        }
        // backend.py:711-718: text_header + instruction + "\n\nDocument:\n"
        // — NO rstrip (the image path rstrips; this branch does not).
        media_state_variant v;
        v.name = name;
        v.task_text =
            std::string(text_header) + ar_instruction(record, name) +
            "\n\nDocument:\n";
        out.push_back(std::move(v));
    }
    return out;
}

}  // namespace server_extraction_media
