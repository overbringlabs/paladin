// D7 ph2 S11f Cluster B image_identifier port - see
// server-image-identifier.h for the surface, error contract and documented
// limits. Reference: clairic_runtime/image_identifier.py @ sha256 in
// tests/goldens/image-identifier.json.

#include "server-image-identifier.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <unordered_map>
#include <vector>

#include "hash/hash.h"
#include "mtmd-resize.h"
#include "mtmd-vision-pixels.h"
#include "server-image-patterns.h"
#include "server-image-rows.h"
#include "server-regex-vm.h"

using server_regex_vm::cp_span;
using server_regex_vm::u32;
using server_regex_vm::u32s;
using server_regex_vm::u32sv;
using server_regex_vm::utf8_decode;
using server_regex_vm::vm_finditer;
using server_regex_vm::vm_node;
using server_regex_vm::vm_search;
using clair_vision::rgb_bitmap;

namespace {

// ---------------------------------------------------------------- regex progs
// _ROLE (14-17): \b(?:invoice|receipt|purchase order|order|tracking|
// reference|transaction|account|application)\s+(?:number|identifier|id|
// code)\b (ci). \s+ = SPACE1 then SPACESTAR (the grounding precedent: at
// least one, greedy).
const server_regex_vm::prog & role_program() {
    static const server_regex_vm::prog program = [] {
        server_regex_vm::pb b;
        std::vector<server_regex_vm::frag> first;
        for (const char * w : {"invoice", "receipt", "purchase order",
                               "order", "tracking", "reference",
                               "transaction", "account", "application"}) {
            first.push_back(b.lit(w, true));
        }
        std::vector<server_regex_vm::frag> second;
        for (const char * w : {"number", "identifier", "id", "code"}) {
            second.push_back(b.lit(w, true));
        }
        std::vector<server_regex_vm::frag> body;
        body.push_back(b.simple(vm_node::BB));
        body.push_back(b.anyof(std::move(first)));
        body.push_back(b.simple(vm_node::SPACE1));
        body.push_back(b.simple(vm_node::SPACESTAR));
        body.push_back(b.anyof(std::move(second)));
        body.push_back(b.simple(vm_node::BA));
        b.finish(b.seq(std::move(body)));
        return b.code;
    }();
    return program;
}

// _EXCLUDED_ROLE (18-20): \b(?:not|exclude|excluding|ignore|rather than)
// \b[^.;:\n]*$ (ci) - CPSTAR is the VM's negated-class star ([^...]*),
// ANCHOR_E the Python $ (end-or-final-newline).
const server_regex_vm::prog & excluded_program() {
    static const server_regex_vm::prog program = [] {
        server_regex_vm::pb b;
        std::vector<server_regex_vm::frag> words;
        for (const char * w : {"not", "exclude", "excluding", "ignore",
                               "rather than"}) {
            words.push_back(b.lit(w, true));
        }
        u32s cls;
        cls += U'.';
        cls += U';';
        cls += U':';
        cls += U'\n';
        std::vector<server_regex_vm::frag> body;
        body.push_back(b.simple(vm_node::BB));
        body.push_back(b.anyof(std::move(words)));
        body.push_back(b.simple(vm_node::BA));
        body.push_back(b.simple(vm_node::CPSTAR, std::move(cls)));
        body.push_back(b.simple(vm_node::ANCHOR_E));
        b.finish(b.seq(std::move(body)));
        return b.code;
    }();
    return program;
}

// (23-29) _requested_identifier: any _ROLE match whose prefix - the text
// BEFORE the match (codepoint slice) - carries no _EXCLUDED_ROLE hit.
bool requested_identifier(u32sv s) {
    for (const cp_span & m : vm_finditer(role_program(), s)) {
        if (!vm_search(excluded_program(), u32sv(s.data(), m.start))) {
            return true;
        }
    }
    return false;
}

// (37) re.sub("[_-]+", " ", name): every run of _/- collapses to one space.
u32s label_rewrite(u32sv name) {
    u32s out;
    out.reserve(name.size());
    size_t i = 0;
    while (i < name.size()) {
        if (name[i] == U'_' || name[i] == U'-') {
            while (i < name.size() && (name[i] == U'_' || name[i] == U'-')) {
                ++i;
            }
            out += U' ';
        } else {
            out += name[i];
            ++i;
        }
    }
    return out;
}

// ---------------------------------------------------------------- pixel tools

// Value equality over (width, height, pixels) - the documented reduction of
// the reference's PIL object identity (`focused is not image`, `selected[0]
// is not image`); see the header.
bool bitmap_eq(const rgb_bitmap & a, const rgb_bitmap & b) {
    return a.width == b.width && a.height == b.height && a.pixels == b.pixels;
}

// BICUBIC resize to an explicit target size (Pillow resize(size, BICUBIC)).
rgb_bitmap resize_bicubic_to(const rgb_bitmap & src, int out_w, int out_h) {
    rgb_bitmap dst;
    dst.width  = out_w;
    dst.height = out_h;
    dst.pixels.resize(static_cast<size_t>(out_w) * out_h * 3);
    mtmd::resize_pillow_rgb(src.pixels.data(), src.width, src.height,
                            dst.pixels.data(), out_w, out_h,
                            RESIZE_ALGO_BICUBIC);
    return dst;
}

}  // namespace

// ---------------------------------------------------------------- fields

std::vector<std::string> iir_fields(const json & fields) {
    std::vector<std::string> selected;
    for (auto it = fields.begin(); it != fields.end(); ++it) {
        const json & spec = it.value();
        if (!spec.is_object()) {
            throw std::logic_error(
                "image_identifier: field spec must be an object "
                "(reference: AttributeError)");
        }
        // (35) type gate: spec.get("type") != "text" - a missing key reads
        // None (skips), a non-string compares unequal (skips).
        if (!spec.contains("type") || !spec.at("type").is_string() ||
            spec.at("type").get<std::string>() != "text") {
            continue;
        }
        // (35) knowledge gate: truthy -> skip (json_value_truthy semantics).
        if (spec.contains("knowledge") &&
            json_value_truthy(spec.at("knowledge"))) {
            continue;
        }
        // (37-41) the label rewrite OR the instructions string hits.
        const u32s label = label_rewrite(utf8_decode(it.key()));
        u32s instructions;
        if (spec.contains("instructions")) {
            if (!spec.at("instructions").is_string()) {
                throw std::logic_error(
                    "image_identifier: instructions must be a string "
                    "(reference: TypeError)");
            }
            instructions =
                utf8_decode(spec.at("instructions").get<std::string>());
        }
        if (requested_identifier(label) || requested_identifier(instructions)) {
            selected.push_back(it.key());
        }
    }
    return selected;
}

// ---------------------------------------------------------------- views

rgb_bitmap iir_detail_view(const rgb_bitmap & image, int64_t max_pixels) {
    // (45-46) focus_document(image, max_pixels=max_pixels, max_scale=3.0).
    return clair_vision::focus_document(image, max_pixels, 3.0);
}

std::optional<rgb_bitmap> iir_header_view(const rgb_bitmap & image,
                                          int64_t max_pixels) {
    // (50-51) mode gate: rgb_bitmap is RGB by construction.
    // (52-58) uniform-vs-top-left-pixel gate: the difference image's bbox is
    // None exactly when every pixel equals pixel(0, 0).
    const uint8_t * px = image.pixels.data();
    bool uniform = true;
    for (size_t i = 3; i < image.pixels.size(); i += 3) {
        if (px[i] != px[0] || px[i + 1] != px[1] || px[i + 2] != px[2]) {
            uniform = false;
            break;
        }
    }
    if (uniform) {
        return std::nullopt;
    }
    // (59) the top-40% crop: max(1, ceil(h * 0.4)) - IEEE double product +
    // ceil, then the in-domain crop.
    const int header_h = std::max(
        1, static_cast<int>(std::ceil(static_cast<double>(image.height) * 0.4)));
    const rgb_bitmap header =
        server_image_patterns::crop_clamped(image, 0, 0, image.width, header_h);
    // (60) scale = min(3.0, sqrt(max_pixels / area)) - true division.
    const double area  = static_cast<double>(header.width) * header.height;
    const double scale = std::min(3.0, std::sqrt(static_cast<double>(max_pixels) / area));
    // (61-62) int() truncation + the max(1, ...) clamp, BICUBIC resize. No
    // scale <= 1 gate here: downscale is reachable.
    const int out_w = std::max(1, static_cast<int>(static_cast<double>(header.width) * scale));
    const int out_h = std::max(1, static_cast<int>(static_cast<double>(header.height) * scale));
    return resize_bicubic_to(header, out_w, out_h);
}

std::vector<rgb_bitmap> iir_views(const rgb_bitmap & image, int64_t max_pixels,
                                  const rgb_bitmap * unfocused_image) {
    // (71-75) focused: the identity branch (unfocused_image points AT the
    // image AND max_pixels == 1600000) skips detail_view; pointer identity
    // mirrors `image is unfocused_image`.
    const bool identity = unfocused_image != nullptr &&
                          unfocused_image == &image && max_pixels == 1600000;
    const rgb_bitmap focused =
        identity ? image : iir_detail_view(image, max_pixels);
    // (76-77) `focused is not image` by value (header reduction): a resized
    // focus returns the single-entry tuple.
    if (!bitmap_eq(focused, image)) {
        return { focused };
    }
    // (78-79) identity path: (image[, header]).
    std::vector<rgb_bitmap> out;
    out.push_back(image);
    if (const std::optional<rgb_bitmap> header = iir_header_view(image, max_pixels)) {
        out.push_back(*header);
    }
    return out;
}

std::optional<rgb_bitmap> iir_content_view(const rgb_bitmap & image,
                                           int64_t max_pixels) {
    // (85) mode gate: rgb_bitmap is RGB by construction.
    // (87) background = per-band median of the 64x64 resize (PIL resize()
    // default == BICUBIC; ImageStat.median == stat_median_rgb).
    rgb_bitmap probe;
    probe.width  = 64;
    probe.height = 64;
    probe.pixels.resize(64u * 64u * 3u);
    mtmd::resize_pillow_rgb(image.pixels.data(), image.width, image.height,
                            probe.pixels.data(), 64, 64, RESIZE_ALGO_BICUBIC);
    const std::array<int, 3> background = clair_pix::stat_median_rgb(probe);
    // (88-89) dark-background gate.
    const int min_bg = std::min({ background[0], background[1], background[2] });
    if (min_bg < 160) {
        return std::nullopt;
    }
    // (90-95) difference vs the uniform background, contrast = the
    // per-pixel channel max (lighter(lighter(c0, c1), c2)), mask = contrast
    // >= 32 ? 255 : 0. The bbox walk (96-98) is fused: getbbox right/bottom
    // are exclusive.
    int left = image.width, top = image.height, right = -1, bottom = -1;
    for (int y = 0; y < image.height; ++y) {
        for (int x = 0; x < image.width; ++x) {
            const size_t i = (static_cast<size_t>(y) * image.width + x) * 3;
            const int dr = std::abs(static_cast<int>(image.pixels[i])     - background[0]);
            const int dg = std::abs(static_cast<int>(image.pixels[i + 1]) - background[1]);
            const int db = std::abs(static_cast<int>(image.pixels[i + 2]) - background[2]);
            if (std::max({ dr, dg, db }) >= 32) {
                if (x < left)        left   = x;
                if (y < top)         top    = y;
                if (x + 1 > right)   right  = x + 1;
                if (y + 1 > bottom)  bottom = y + 1;
            }
        }
    }
    if (right < 0) {
        return std::nullopt; // mask fully zero -> getbbox None (97-98)
    }
    // (99-105) +24 padding, clamped to the image bounds.
    const int p_left   = std::max(0, left - 24);
    const int p_top    = std::max(0, top - 24);
    const int p_right  = std::min(image.width,  right + 24);
    const int p_bottom = std::min(image.height, bottom + 24);
    const int width    = p_right - p_left;
    const int height   = p_bottom - p_top;
    // (106-108) half-area gate - Python true division: int * int > (int *
    // int) / 2 with a float RHS (exact in double for the domain).
    if (static_cast<double>(width) * height >
        static_cast<double>(image.width) * image.height / 2.0) {
        return std::nullopt;
    }
    // (109-111) scale = min(3.0, sqrt(max_pixels / area)); <= 1 -> None.
    const double scale = std::min(
        3.0,
        std::sqrt(static_cast<double>(max_pixels) /
                  (static_cast<double>(width) * height)));
    if (scale <= 1.0) {
        return std::nullopt;
    }
    // (112-115) crop + BICUBIC resize with the int()/max(1, ...) clamp.
    const rgb_bitmap crop =
        server_image_patterns::crop_clamped(image, p_left, p_top, p_right, p_bottom);
    const int out_w = std::max(1, static_cast<int>(static_cast<double>(width) * scale));
    const int out_h = std::max(1, static_cast<int>(static_cast<double>(height) * scale));
    return resize_bicubic_to(crop, out_w, out_h);
}

std::vector<rgb_bitmap> iir_content_views(const rgb_bitmap & image,
                                          int64_t max_pixels,
                                          const rgb_bitmap * unfocused_image) {
    // (124-128) selected = views(...) - the unfocused-None and
    // unfocused-pointer branches are the same call (nullptr models None).
    std::vector<rgb_bitmap> selected = iir_views(image, max_pixels, unfocused_image);
    // (129-130) `selected[0] is not image` by value: the detail path returns
    // without the content band.
    if (!bitmap_eq(selected[0], image)) {
        return selected;
    }
    // (131-132) identity path: append the content band when produced.
    if (const std::optional<rgb_bitmap> content = iir_content_view(image, max_pixels)) {
        selected.push_back(*content);
    }
    return selected;
}

// ---------------------------------------------------------------- prepare

itr_encoded iir_prepare(const json & request_fields, itr_encoded encoded,
                        const itr_encode_fn & encode, size_t image_count,
                        bool has_documents, const rgb_bitmap & image,
                        const rgb_bitmap * unfocused_image) {
    // (142) selected = fields(request.fields).
    const std::vector<std::string> selected = iir_fields(request_fields);
    // (143-144) passthrough: nothing selected / not exactly one image /
    // documents present.
    if (selected.empty() || image_count != 1 || has_documents) {
        return encoded;
    }
    json & record = encoded.record;
    // (146-147) child fields: the selected specs in selected order (the
    // model_copy(update={"fields": ...}) stand-in).
    json child_fields = json::object();
    for (const std::string & name : selected) {
        child_fields[name] = request_fields.at(name); // present by construction
    }
    // (149-156) the image_views closure, pre-computed (the stub records the
    // entries): content_views over the caller-resolved image; the
    // `image is unfocused_image` branch (154) is pointer identity.
    const rgb_bitmap * eff_unfocused =
        (unfocused_image != nullptr && unfocused_image == &image)
            ? unfocused_image : nullptr;
    const std::vector<rgb_bitmap> views =
        iir_content_views(image, 1600000, eff_unfocused);
    json view_log = json::array();
    for (const rgb_bitmap & v : views) {
        json entry = json::object();
        entry["width"]  = v.width;
        entry["height"] = v.height;
        entry["sha256"] = hash_sha256_hex(v.pixels.data(), v.pixels.size());
        view_log.push_back(std::move(entry));
    }
    // (158-160) encode(child_request, identifier_view=True,
    // image_views=...): the stub options carry the table_rows contract's
    // four keys (physical_row_view/image_view_key at their defaults).
    json options = json::object();
    options["physical_row_view"] = false;
    options["identifier_view"]   = true;
    options["image_view_key"]    = json(nullptr);
    options["views"]             = std::move(view_log);
    const json child_encoded = encode(child_fields, options, &views);
    const json & replacements = child_encoded.at("tasks");
    const json & child_record = child_encoded.at("record");
    // (161-162) by_name (a dict comprehension: the LAST replacement wins on
    // duplicate names) + the seed-task swap (unknown names keep their task).
    std::unordered_map<std::string, size_t> by_name;
    for (size_t i = 0; i < replacements.size(); ++i) {
        by_name[replacements[i].at(0).get<std::string>()] = i;
    }
    json out_tasks = json::array();
    for (const json & task : encoded.tasks) {
        const auto it = by_name.find(task.at(0).get<std::string>());
        out_tasks.push_back(it != by_name.end() ? replacements[it->second] : task);
    }
    // (163-166) salts copy + the per-selected constraint/salt writes.
    json salts = record.contains("_ar_task_salts")
                     ? record.at("_ar_task_salts")
                     : json::object();
    json & constraints            = record.at("_ar_constraints");      // KeyError (165)
    const json & child_constraints = child_record.at("_ar_constraints"); // KeyError (165)
    const json & salt              = child_record.at("_cache_salt");      // KeyError (166)
    for (const std::string & name : selected) {
        constraints[name] = child_constraints.at(name); // KeyError (165)
        salts[name]       = salt;
    }
    // (167-169) record.update(_ar_tasks, _ar_task_salts, _ar_prefix=[],
    // _ar_group_prefixes=[]).
    record["_ar_tasks"]          = out_tasks;
    record["_ar_task_salts"]     = salts;
    record["_ar_prefix"]         = json::array();
    record["_ar_group_prefixes"] = json::array();
    // (170) return (record, forecasts, tasks, typed, eos).
    encoded.tasks = out_tasks;
    return encoded;
}
