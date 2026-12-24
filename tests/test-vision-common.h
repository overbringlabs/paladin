#pragma once

// S12a vision front-end batteries — shared helpers.
//
// Golden files record paths relative to paladin/tests/ (generator convention);
// every battery resolves them against the golden file's own directory so the
// executable location and ctest working directory stay irrelevant.
//
// Pixel decoding goes through the library's own decoders (stb for PNG/JPEG,
// vendored libwebp for WebP) — PNG payloads are lossless so decoded bytes are
// decoder-independent; JPEG raster comparisons are pinned via tags/dims only
// (stb IDCT vs libjpeg-turbo divergence, golden provenance "limits").

#include "json.h"
#include "hash/hash.h"

#include "mtmd-vision.h"
#include "mtmd-vision-pixels.h"

#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using json = common_json;

namespace vision_test {

inline std::string read_file_bytes(const std::string & path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        std::cerr << "vision-test: cannot open " << path << "\n";
        std::exit(2);
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

inline std::string dir_name(const std::string & p) {
    const auto pos = p.find_last_of('/');
    return pos == std::string::npos ? std::string(".") : p.substr(0, pos);
}

// tests/ root = dirname(dirname(golden_path)) — goldens live in tests/goldens/.
inline std::string tests_root(const std::string & golden_path) {
    return dir_name(dir_name(golden_path));
}

inline std::string resolve(const std::string & root, const std::string & rel) {
    if (!rel.empty() && rel[0] == '/') {
        return rel;
    }
    return root + "/" + rel;
}

inline std::string sha256_hex(const std::string & s) {
    return hash_sha256_hex(s.data(), s.size());
}

inline std::string sha256_file(const std::string & path) {
    return sha256_hex(read_file_bytes(path));
}

inline std::string sha256_rgb(const clair_vision::rgb_bitmap & b) {
    return hash_sha256_hex(b.pixels.data(), b.pixels.size());
}

inline std::string ctype_from_ext(const std::string & path) {
    const auto dot = path.find_last_of('.');
    const std::string ext = dot == std::string::npos ? "" : path.substr(dot + 1);
    if (ext == "png")                return "image/png";
    if (ext == "jpg" || ext == "jpeg") return "image/jpeg";
    if (ext == "webp")               return "image/webp";
    return "";
}

inline std::string b64_of_file(const std::string & root, const std::string & rel) {
    const std::string data = read_file_bytes(resolve(root, rel));
    return clair_vision::b64_encode(reinterpret_cast<const uint8_t *>(data.data()), data.size());
}

inline std::string b64_of_abs(const std::string & abs_path) {
    const std::string data = read_file_bytes(abs_path);
    return clair_vision::b64_encode(reinterpret_cast<const uint8_t *>(data.data()), data.size());
}

// Decode a payload to RGB (alpha composited over white — identity for opaque
// inputs). Exits the process on decode failure: a golden input that no longer
// decodes is fixture drift, not a battery result.
inline clair_vision::rgb_bitmap load_rgb(const std::string & root, const std::string & rel,
                                         const std::string & ctype = "") {
    const std::string data = read_file_bytes(resolve(root, rel));
    const std::string ct = ctype.empty() ? ctype_from_ext(rel) : ctype;
    int w = 0, h = 0;
    std::vector<uint8_t> rgba;
    std::string fmt;
    if (!clair_vision::decode_image_rgba(ct, reinterpret_cast<const uint8_t *>(data.data()),
                                         data.size(), w, h, rgba, fmt)) {
        std::cerr << "vision-test: decode failed: " << rel << "\n";
        std::exit(2);
    }
    clair_vision::rgb_bitmap out;
    clair_pix::alpha_over_white(rgba.data(), w, h, out);
    return out;
}

// Mode-"L" PNG inputs (otsu/cc/thumbnail/l24-expected): stb expands gray to
// r=g=b=gray, so the R channel is the gray value.
inline clair_pix::gray_image load_gray(const std::string & root, const std::string & rel) {
    const std::string data = read_file_bytes(resolve(root, rel));
    const std::string ct = ctype_from_ext(rel);
    int w = 0, h = 0;
    std::vector<uint8_t> rgba;
    std::string fmt;
    if (!clair_vision::decode_image_rgba(ct, reinterpret_cast<const uint8_t *>(data.data()),
                                         data.size(), w, h, rgba, fmt)) {
        std::cerr << "vision-test: decode failed: " << rel << "\n";
        std::exit(2);
    }
    clair_pix::gray_image g;
    g.width = w;
    g.height = h;
    g.pixels.resize(static_cast<size_t>(w) * h);
    for (size_t i = 0; i < g.pixels.size(); ++i) {
        g.pixels[i] = rgba[4 * i];
    }
    return g;
}

}  // namespace vision_test