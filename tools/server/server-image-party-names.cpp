// D7 ph2 S11f Cluster B image_party_names port - see
// server-image-party-names.h for the surface, error contract and documented
// limits. Reference: clairic_runtime/image_party_names.py @ sha256 in
// tests/goldens/image-party-names.json.

#include "server-image-party-names.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "mtmd-resize.h"
#include "mtmd-vision-pixels.h"
#include "server-image-patterns.h"
#include "server-image-rows.h"
#include "server-image-table-rows.h"

using server_image_patterns::ci_folded;
using server_image_patterns::ci_word_search;
using server_image_patterns::crop_clamped;
using server_image_patterns::split_first;
using server_image_patterns::u32s;
using server_regex_vm::utf8_decode;
using clair_vision::rgb_bitmap;

namespace {

// _ROLE (10-13): \b(?:seller|merchant|vendor|customer|bill[- ]?to|recipient|
// payee|payer|guest|organization|business|company|legal)\b ci. The
// bill[- ]?to alternative expands to the three literal spans the ci word
// scanner matches (the \b guards wrap the whole alternation, so the inner
// separator is plain literal text).
const std::vector<u32s> & role_words() {
    static const std::vector<u32s> words = [] {
        std::vector<u32s> w;
        for (const char * s : {
                 "seller", "merchant", "vendor", "customer", "billto", "bill-to",
                 "bill to", "recipient", "payee", "payer", "guest", "organization",
                 "business", "company", "legal"}) {
            w.push_back(ci_folded(u32s(utf8_decode(s))));
        }
        return w;
    }();
    return words;
}

// _OTHER_VALUE (14-15): \b(?:address|number|identifier|code|date|row|label|
// amount)\b ci.
const std::vector<u32s> & other_value_words() {
    static const std::vector<u32s> words = [] {
        std::vector<u32s> w;
        for (const char * s : {"address", "number", "identifier", "code", "date",
                               "row", "label", "amount"}) {
            w.push_back(ci_folded(u32s(utf8_decode(s))));
        }
        return w;
    }();
    return words;
}

// \bname\b ci (31).
const std::vector<u32s> & name_words() {
    static const std::vector<u32s> words = { ci_folded(u32s(utf8_decode("name"))) };
    return words;
}

// ImageChops.difference(block, white).getbbox() (46-48): the bounding box of
// the pixels that differ from white (any channel), exclusive right/bottom;
// nullopt when every pixel is white (PIL getbbox -> None).
std::optional<std::array<int, 4>> non_white_bbox(const rgb_bitmap & block) {
    int min_x = block.width, min_y = block.height, max_x = -1, max_y = -1;
    for (int y = 0; y < block.height; ++y) {
        for (int x = 0; x < block.width; ++x) {
            const size_t i = (static_cast<size_t>(y) * block.width + x) * 3;
            if (block.pixels[i] != 255 || block.pixels[i + 1] != 255 ||
                block.pixels[i + 2] != 255) {
                min_x = std::min(min_x, x);
                min_y = std::min(min_y, y);
                max_x = std::max(max_x, x);
                max_y = std::max(max_y, y);
            }
        }
    }
    if (max_x < 0) {
        return std::nullopt;
    }
    return std::array<int, 4>{min_x, min_y, max_x + 1, max_y + 1};
}

}  // namespace

std::vector<std::string> ipn_fields(const json & schema) {
    std::vector<std::string> selected;
    for (auto it = schema.begin(); it != schema.end(); ++it) {
        const json & spec = it.value();
        // (24-28) skip: type != "text" / knowledge truthy / non-str instructions.
        if (!spec.contains("type") || !spec.at("type").is_string() ||
            spec.at("type").get<std::string>() != "text") {
            continue;
        }
        if (spec.contains("knowledge") && json_value_truthy(spec.at("knowledge"))) {
            continue;
        }
        const json instructions_v =
            spec.contains("instructions") ? spec.at("instructions") : json("");
        if (!instructions_v.is_string()) {
            continue;
        }
        // (29) requested = re.split("[.\n]", instructions, maxsplit=1)[0]
        const u32s instructions = utf8_decode(instructions_v.get<std::string>());
        const u32s requested   = split_first(instructions, U".\n")[0];
        // (30-33) \bname\b + _ROLE + not _OTHER_VALUE, all on `requested`.
        if (!ci_word_search(requested, name_words())) {
            continue;
        }
        if (!ci_word_search(requested, role_words())) {
            continue;
        }
        if (ci_word_search(requested, other_value_words())) {
            continue;
        }
        selected.push_back(it.key());
    }
    return selected;
}

std::optional<rgb_bitmap> ipn_header_detail(const rgb_bitmap & image,
                                            int64_t max_pixels) {
    // (38) mode gate: rgb_bitmap is RGB by construction (documented limit);
    // the corner pixel must be white.
    if (image.width <= 0 || image.height <= 0) {
        return std::nullopt; // getpixel((0,0)) domain: non-empty image
    }
    if (image.pixels[0] != 255 || image.pixels[1] != 255 || image.pixels[2] != 255) {
        return std::nullopt;
    }
    // (40-42) ink = convert("L") < 200; np.mean(ink) > 0.22 -> None. The mean
    // of a bool array is an exact integer count / count in float64.
    const clair_pix::gray_image grey = clair_pix::to_grayscale(image);
    const size_t total = static_cast<size_t>(grey.width) * grey.height;
    size_t below = 0;
    for (uint8_t g : grey.pixels) {
        if (g < 200) {
            ++below;
        }
    }
    if (static_cast<double>(below) / static_cast<double>(total) > 0.22) {
        return std::nullopt;
    }
    // (43) bands = _runs(ink.any(axis=1))[:6] - the reference's pad+diff+
    // flatnonzero+reshape(-1,2) is itr_runs' shape.
    std::vector<int> row_any(grey.height, 0);
    for (int y = 0; y < grey.height; ++y) {
        for (int x = 0; x < image.width; ++x) {
            if (grey.pixels[static_cast<size_t>(y) * image.width + x] < 200) {
                row_any[y] = 1;
                break;
            }
        }
    }
    std::vector<std::pair<int, int>> bands = itr_runs(row_any);
    if (bands.size() > 6) {
        bands.resize(6);
    }
    // (44-45) no bands / any band height outside [8, 32] -> None.
    if (bands.empty()) {
        return std::nullopt;
    }
    for (const auto & [top, bottom] : bands) {
        const int height = bottom - top;
        if (height < 8 || height > 32) {
            return std::nullopt;
        }
    }
    // (46-47) the band block, 24px margins clamped to the image.
    const int top    = std::max(0, bands.front().first - 24);
    const int bottom = std::min(image.height, bands.back().second + 24);
    rgb_bitmap block = crop_clamped(image, 0, top, image.width, bottom);
    // (48) difference-with-white bbox; None -> None.
    const std::optional<std::array<int, 4>> bounds = non_white_bbox(block);
    if (!bounds) {
        return std::nullopt;
    }
    // (49) horizontal tighten, 24px margins clamped to the block.
    const int left  = std::max(0, (*bounds)[0] - 24);
    const int right = std::min(block.width, (*bounds)[2] + 24);
    block = crop_clamped(block, left, 0, right, block.height);
    // (50-52) scale = min(3.0, sqrt(max_pixels/area)); int() truncation;
    // BICUBIC resize to the explicit size.
    const double scale = std::min(
        3.0, std::sqrt(static_cast<double>(max_pixels) /
                       static_cast<double>(static_cast<int64_t>(block.width) * block.height)));
    const int out_w = std::max(1, static_cast<int>(static_cast<double>(block.width) * scale));
    const int out_h = std::max(1, static_cast<int>(static_cast<double>(block.height) * scale));
    rgb_bitmap out;
    out.width  = out_w;
    out.height = out_h;
    out.pixels.resize(static_cast<size_t>(out_w) * out_h * 3);
    mtmd::resize_pillow_rgb(block.pixels.data(), block.width, block.height,
                            out.pixels.data(), out_w, out_h, RESIZE_ALGO_BICUBIC);
    return out;
}

std::vector<rgb_bitmap> ipn_views(const rgb_bitmap & image, int64_t max_pixels) {
    // (68-70) (image, detail) when the detail exists, else (image,).
    const std::optional<rgb_bitmap> detail = ipn_header_detail(image, max_pixels);
    std::vector<rgb_bitmap> out;
    out.push_back(image);
    if (detail) {
        out.push_back(*detail);
    }
    return out;
}
