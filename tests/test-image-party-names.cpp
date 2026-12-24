// D7 ph2 S11f Cluster B golden replay for the image_party_names port
// (tools/server/server-image-party-names).
//
// Replays the battery recorded by the Python reference oracle:
//   python3 tests/heuristics/gen_image_party_names.py --ref <clairic_runtime dir>
// writes tests/goldens/image-party-names.json (fields/header_detail/views +
// seeded differential fuzz); every case here deep-compares port output
// against the recorded reference output.
//
// Image fixtures are base64 PNGs in the golden; decoding goes through the
// library's own stb PNG path (lossless) + alpha-over-white (identity for the
// opaque RGB fixtures), and every image case re-checks the recorded raw-RGB
// sha256 (fixture drift gate, the vision-battery pattern). The detail-view
// sha256 pins the BICUBIC resize bit-for-bit against Pillow.
//
// usage: test-image-party-names <goldens.json> [filter-regex]

#include "testing.h"

#include "server-image-party-names.h"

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
using clair_vision::rgb_bitmap;

namespace {

std::string read_file(const char * path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        std::cerr << "test-image-party-names: cannot open goldens: " << path << "\n";
        std::exit(2);
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

std::string clip(const std::string & s, size_t max_len = 60) {
    return s.size() <= max_len ? s : s.substr(0, max_len) + "...";
}

// Type-strict deep equality (the test-table-rows.cpp contract).
bool strict_eq(const json & a, const json & b) {
    if (a.is_boolean() != b.is_boolean()) {
        return false;
    }
    if (a.is_boolean()) {
        return a.get<bool>() == b.get<bool>();
    }
    if (a.is_number()) {
        if (!b.is_number()) {
            return false;
        }
        if (a.is_number_integer() != b.is_number_integer()) {
            return false;
        }
        return a.is_number_integer() ? a.get<int64_t>() == b.get<int64_t>()
                                     : a.get<double>() == b.get<double>();
    }
    if (a.is_string()) {
        return b.is_string() && a.get<std::string>() == b.get<std::string>();
    }
    if (a.is_array()) {
        if (!b.is_array() || a.size() != b.size()) {
            return false;
        }
        for (size_t i = 0; i < a.size(); ++i) {
            if (!strict_eq(a[i], b[i])) {
                return false;
            }
        }
        return true;
    }
    if (a.is_object()) {
        if (!b.is_object() || a.size() != b.size()) {
            return false;
        }
        for (auto it = a.begin(); it != a.end(); ++it) {
            if (!b.contains(it.key())) {
                return false;
            }
            if (!strict_eq(it.value(), b.at(it.key()))) {
                return false;
            }
        }
        return true;
    }
    return a.is_null() && b.is_null();
}

void check_eq(testing & t, const std::string & name, const json & got, const json & want) {
    ++t.assertions;
    if (strict_eq(got, want)) {
        return;
    }
    ++t.failures;
    t.out << t.indent() << "JSON MISMATCH : " << name << "\n";
    t.out << t.indent() << "  got :  " << clip(got.dump_safe(), 400) << "\n";
    t.out << t.indent() << "  want: " << clip(want.dump_safe(), 400) << "\n";
}

// base64 PNG -> rgb_bitmap through the library decoders (the vision-battery
// path; fixtures are opaque RGB PNGs, so alpha-over-white is the identity).
rgb_bitmap load_rgb_b64(const std::string & b64) {
    std::vector<uint8_t> data;
    if (!clair_vision::strict_b64_decode(b64, data)) {
        std::cerr << "test-image-party-names: golden base64 failed strict decode\n";
        std::exit(2);
    }
    int w = 0, h = 0;
    std::vector<uint8_t> rgba;
    std::string fmt;
    if (!clair_vision::decode_image_rgba("image/png", data.data(), data.size(), w, h,
                                         rgba, fmt)) {
        std::cerr << "test-image-party-names: golden PNG decode failed\n";
        std::exit(2);
    }
    rgb_bitmap out;
    clair_pix::alpha_over_white(rgba.data(), w, h, out);
    return out;
}

std::string sha256_rgb(const rgb_bitmap & b) {
    return hash_sha256_hex(b.pixels.data(), b.pixels.size());
}

json view_json(const rgb_bitmap & v) {
    json out = json::object();
    out["width"]  = v.width;
    out["height"] = v.height;
    out["sha256"] = sha256_rgb(v);
    return out;
}

json fields_to_json(const std::vector<std::string> & names) {
    json out = json::array();
    for (const std::string & n : names) {
        out.push_back(json(n));
    }
    return out;
}

// ---------------------------------------------------------------- sections

void test_fields(testing & t, const json & goldens, const char * section,
                 const char * name_key) {
    const json & cases = goldens.at(section);
    for (size_t i = 0; i < cases.size(); ++i) {
        const json & c = cases[i];
        const std::string name =
            std::string(section) + "/" + c.at(name_key).dump_safe();
        check_eq(t, name, fields_to_json(ipn_fields(c.at("schema"))), c.at("expected"));
    }
}

void test_header_detail(testing & t, const json & goldens, const char * section) {
    const json & cases = goldens.at(section);
    for (size_t i = 0; i < cases.size(); ++i) {
        const json & c = cases[i];
        const std::string name =
            std::string(section) + "/" +
            (c.contains("name") ? c.at("name").get<std::string>()
                                : std::to_string(c.at("index").get<int64_t>()));
        const rgb_bitmap img = load_rgb_b64(c.at("input_b64").get<std::string>());
        check_eq(t, name + ":input sha256", json(sha256_rgb(img)), c.at("input_sha256"));
        const int64_t max_pixels = c.contains("max_pixels")
                                       ? c.at("max_pixels").get<int64_t>()
                                       : 1600000;
        const std::optional<rgb_bitmap> detail = ipn_header_detail(img, max_pixels);
        json got;
        if (detail) {
            got = view_json(*detail);
        } else {
            got = json(nullptr);
        }
        check_eq(t, name, got, c.at("expected"));
    }
}

void test_views(testing & t, const json & goldens) {
    const json & cases = goldens.at("views");
    for (size_t i = 0; i < cases.size(); ++i) {
        const json & c = cases[i];
        const std::string name = "views/" + c.at("name").get<std::string>();
        const rgb_bitmap img = load_rgb_b64(c.at("input_b64").get<std::string>());
        const std::vector<rgb_bitmap> views = ipn_views(img);
        json got = json::array();
        for (const rgb_bitmap & v : views) {
            got.push_back(view_json(v));
        }
        check_eq(t, name, got, c.at("expected"));
    }
}

}  // namespace

int main(int argc, char ** argv) {
    testing t;

    const char * verbose = getenv("LLAMA_TEST_VERBOSE");
    if (verbose) {
        t.verbose = std::string(verbose) == "1";
    }

    if (argc < 2) {
        std::cerr << "usage: test-image-party-names <goldens.json> [filter-regex]\n"
                  << "goldens: tests/goldens/image-party-names.json "
                     "(regenerate: tests/heuristics/gen_image_party_names.py)\n";
        return 2;
    }
    if (argc > 2) {
        t.set_filter(argv[2]);
    }

    const json goldens = json::parse(read_file(argv[1]));

    t.test("fields",              [&](testing &) { test_fields(t, goldens, "fields", "name"); });
    t.test("header_detail",       [&](testing &) { test_header_detail(t, goldens, "header_detail"); });
    t.test("views",               [&](testing &) { test_views(t, goldens); });
    t.test("fuzz_fields",         [&](testing &) { test_fields(t, goldens, "fuzz_fields", "index"); });
    t.test("fuzz_header_detail",  [&](testing &) { test_header_detail(t, goldens, "fuzz_header_detail"); });

    return t.summary();
}
