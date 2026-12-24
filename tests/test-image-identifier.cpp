// D7 ph2 S11f Cluster B golden replay for the image_identifier port
// (tools/server/server-image-identifier).
//
// Replays the battery recorded by the Python reference oracle:
//   python3 tests/heuristics/gen_image_identifier.py --ref <clairic_runtime dir>
// writes tests/goldens/image-identifier.json (fields/detail_view/header_view/
// views/content_view/content_views/prepare + seeded differential fuzz);
// every case here deep-compares port output against the recorded reference
// output, type-strictly.
//
// Image fixtures are base64 PNGs in the golden; decoding goes through the
// library's own stb PNG path (lossless) + alpha-over-white (identity for the
// opaque RGB fixtures), and every produced view re-checks its recorded
// raw-RGB sha256 (fixture/output drift gate, the vision-battery pattern).
//
// The Python object-identity dance is replayed as documented in the module
// header: `image is unfocused_image` is pointer identity (the "self" marker
// passes &image itself; "other" decodes the recorded second fixture), and
// `focused is not image` / `selected[0] is not image` are value comparisons
// inside the port. The prepare section replays the deterministic stub encode
// documented in server-image-table-rows.h (the identifier prepare passes
// identifier_view=true + the content_views entries as views).
//
// usage: test-image-identifier <goldens.json> [filter-regex]

#include "testing.h"

#include "server-image-identifier.h"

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
        std::cerr << "test-image-identifier: cannot open goldens: " << path << "\n";
        std::exit(2);
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

std::string clip(const std::string & s, size_t max_len = 60) {
    return s.size() <= max_len ? s : s.substr(0, max_len) + "...";
}

// Type-strict deep equality (the test-image-table-rows.cpp contract): numbers
// compare int-vs-int / float-vs-float only; bool is its own type; objects
// compare by key membership (Python dict equality ignores order).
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
        std::cerr << "test-image-identifier: golden base64 failed strict decode\n";
        std::exit(2);
    }
    int w = 0, h = 0;
    std::vector<uint8_t> rgba;
    std::string fmt;
    if (!clair_vision::decode_image_rgba("image/png", data.data(), data.size(), w, h, rgba, fmt)) {
        std::cerr << "test-image-identifier: golden PNG decode failed\n";
        std::exit(2);
    }
    rgb_bitmap out;
    clair_pix::alpha_over_white(rgba.data(), w, h, out);
    return out;
}

// Optional base64 (the golden records null for "no image" slots).
rgb_bitmap load_rgb_b64_opt(const json & v) {
    if (v.is_null()) {
        return rgb_bitmap();
    }
    return load_rgb_b64(v.get<std::string>());
}

json view_entry(const rgb_bitmap & b) {
    json entry = json::object();
    entry["width"]  = b.width;
    entry["height"] = b.height;
    entry["sha256"] = hash_sha256_hex(b.pixels.data(), b.pixels.size());
    return entry;
}

json opt_view_entry(const std::optional<rgb_bitmap> & b) {
    if (!b) {
        return json(nullptr);
    }
    return view_entry(*b);
}

json views_json(const std::vector<rgb_bitmap> & views) {
    json out = json::array();
    for (const rgb_bitmap & v : views) {
        out.push_back(view_entry(v));
    }
    return out;
}

json names_json(const std::vector<std::string> & names) {
    json out = json::array();
    for (const std::string & n : names) {
        out.push_back(json(n));
    }
    return out;
}

// The unfocused-image resolution shared by views/content_views/prepare: the
// golden records the marker ("self"/"other"/null) + the second fixture's
// base64. "self" must be the SAME object as the image (pointer identity -
// the reference's `image is unfocused_image`), so the caller passes &image;
// "other" decodes the recorded fixture.
const rgb_bitmap * unfocused_ptr(const json & c, const rgb_bitmap & image,
                                 rgb_bitmap & other_slot) {
    if (!c.contains("unfocused") || c.at("unfocused").is_null()) {
        return nullptr;
    }
    const std::string marker = c.at("unfocused").get<std::string>();
    if (marker == "self") {
        return &image;
    }
    if (marker == "other") {
        other_slot = load_rgb_b64(c.at("unfocused_b64").get<std::string>());
        return &other_slot;
    }
    return nullptr;
}

// ---------------------------------------------------------------- stub encode
// The deterministic stub both batteries replay (server-image-table-rows.h
// contract): one task per field in insertion order, fixed ids [7, 8],
// payload {"stub_payload": name}, _cache_salt over a per-run call counter.

struct stub_state {
    int  salts = 0;
    json calls = json::array();
};

json stub_encode(const json & fields, const json & options,
                 [[maybe_unused]] const std::vector<clair_vision::rgb_bitmap> * views,
                 stub_state & st) {
    ++st.salts;
    json call = json::object();
    call["fields"]            = fields;
    call["physical_row_view"] = options.at("physical_row_view");
    call["identifier_view"]   = options.at("identifier_view");
    call["image_view_key"]    = options.at("image_view_key");
    call["views"]             = options.at("views");
    st.calls.push_back(call);

    json child_fields      = json::object();
    json child_constraints = json::object();
    json tasks             = json::array();
    for (auto it = fields.begin(); it != fields.end(); ++it) {
        const std::string & name = it.key();
        json sf = json::object();
        sf["stub_field"] = name;
        child_fields[name] = std::move(sf);
        json sc = json::object();
        sc["stub_constraint"] = name;
        child_constraints[name] = std::move(sc);
        json task = json::array();
        task.push_back(json(name));
        json ids = json::array();
        ids.push_back(7);
        ids.push_back(8);
        task.push_back(std::move(ids));
        json pl = json::object();
        pl["stub_payload"] = name;
        task.push_back(std::move(pl));
        tasks.push_back(std::move(task));
    }
    json child_record = json::object();
    child_record["fields"]          = std::move(child_fields);
    child_record["_ar_constraints"] = std::move(child_constraints);
    child_record["_cache_salt"]     = "stub-salt-" + std::to_string(st.salts);
    json out = json::object();
    out["record"] = std::move(child_record);
    out["tasks"]  = std::move(tasks);
    return out;
}

// ---------------------------------------------------------------- sections

void test_fields_section(testing & t, const json & goldens, const char * section) {
    const json & cases = goldens.at(section);
    for (size_t i = 0; i < cases.size(); ++i) {
        const json & c = cases[i];
        const std::string name = std::string(section) + "/" +
            (c.contains("name") ? c.at("name").get<std::string>() : std::to_string(i));
        check_eq(t, name, names_json(iir_fields(c.at("fields"))), c.at("expected"));
    }
}

void test_detail_view_section(testing & t, const json & goldens) {
    const json & cases = goldens.at("detail_view");
    for (size_t i = 0; i < cases.size(); ++i) {
        const json & c = cases[i];
        const std::string name = "detail_view/" + c.at("name").get<std::string>();
        const rgb_bitmap img = load_rgb_b64(c.at("image_b64").get<std::string>());
        const rgb_bitmap out =
            iir_detail_view(img, c.at("max_pixels").get<int64_t>());
        check_eq(t, name, view_entry(out), c.at("expected"));
    }
}

void test_header_view_section(testing & t, const json & goldens) {
    const json & cases = goldens.at("header_view");
    for (size_t i = 0; i < cases.size(); ++i) {
        const json & c = cases[i];
        const std::string name = "header_view/" + c.at("name").get<std::string>();
        const rgb_bitmap img = load_rgb_b64(c.at("image_b64").get<std::string>());
        const std::optional<rgb_bitmap> out =
            iir_header_view(img, c.at("max_pixels").get<int64_t>());
        check_eq(t, name, opt_view_entry(out), c.at("expected"));
    }
}

void test_views_section(testing & t, const json & goldens, const char * section,
                        bool content_mode) {
    const json & cases = goldens.at(section);
    for (size_t i = 0; i < cases.size(); ++i) {
        const json & c = cases[i];
        const std::string name = std::string(section) + "/" +
            (c.contains("name") ? c.at("name").get<std::string>() : std::to_string(i));
        const rgb_bitmap img = load_rgb_b64(c.at("image_b64").get<std::string>());
        rgb_bitmap other;
        const rgb_bitmap * unfocused = unfocused_ptr(c, img, other);
        // fuzz_views records no max_pixels (the generator uses the default).
        const int64_t max_pixels = c.contains("max_pixels")
                                       ? c.at("max_pixels").get<int64_t>()
                                       : 1600000;
        const std::vector<rgb_bitmap> out = content_mode
            ? iir_content_views(img, max_pixels, unfocused)
            : iir_views(img, max_pixels, unfocused);
        check_eq(t, name, views_json(out), c.at("expected"));
    }
}

void test_content_view_section(testing & t, const json & goldens) {
    const json & cases = goldens.at("content_view");
    for (size_t i = 0; i < cases.size(); ++i) {
        const json & c = cases[i];
        const std::string name = "content_view/" + c.at("name").get<std::string>();
        const rgb_bitmap img = load_rgb_b64(c.at("image_b64").get<std::string>());
        const std::optional<rgb_bitmap> out =
            iir_content_view(img, c.at("max_pixels").get<int64_t>());
        check_eq(t, name, opt_view_entry(out), c.at("expected"));
    }
}

void test_content_views_section(testing & t, const json & goldens) {
    const json & cases = goldens.at("content_views");
    for (size_t i = 0; i < cases.size(); ++i) {
        const json & c = cases[i];
        const std::string name = "content_views/" + c.at("name").get<std::string>();
        const rgb_bitmap img = load_rgb_b64(c.at("image_b64").get<std::string>());
        rgb_bitmap other;
        const rgb_bitmap * unfocused = unfocused_ptr(c, img, other);
        const std::vector<rgb_bitmap> out =
            iir_content_views(img, c.at("max_pixels").get<int64_t>(), unfocused);
        check_eq(t, name, views_json(out), c.at("expected"));
    }
}

void test_prepare_section(testing & t, const json & goldens) {
    const json & cases = goldens.at("prepare");
    for (size_t i = 0; i < cases.size(); ++i) {
        const json & c = cases[i];
        const std::string name = "prepare/" + c.at("name").get<std::string>();
        // image_b64 may be null (the zero-images passthrough never touches
        // the image); the default-constructed bitmap stands in.
        const rgb_bitmap img = load_rgb_b64_opt(c.at("image_b64"));
        rgb_bitmap other;
        const rgb_bitmap * unfocused = unfocused_ptr(c, img, other);
        itr_encoded encoded;
        encoded.record    = c.at("record");
        encoded.forecasts = json(nullptr);
        encoded.tasks     = c.at("seed_tasks");
        encoded.typed     = json(nullptr);
        encoded.eos       = json(nullptr);
        stub_state st;
        itr_encode_fn fn = [&st](const json & fields, const json & options,
                                 const std::vector<clair_vision::rgb_bitmap> * views) {
            return stub_encode(fields, options, views, st);
        };
        const itr_encoded out = iir_prepare(
            c.at("request_fields"), std::move(encoded), fn,
            (size_t) c.at("image_count").get<int64_t>(),
            c.at("has_documents").get<bool>(), img, unfocused);
        check_eq(t, name + ":record", out.record, c.at("expected_record"));
        check_eq(t, name + ":tasks", out.tasks, c.at("expected_tasks"));
        check_eq(t, name + ":call_log", st.calls, c.at("call_log"));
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
        std::cerr << "usage: test-image-identifier <goldens.json> [filter-regex]\n";
        return 2;
    }
    if (argc > 2) {
        t.set_filter(argv[2]);
    }

    const json goldens = json::parse(read_file(argv[1]));

    t.test("fields",        [&](testing &) { test_fields_section(t, goldens, "fields"); });
    t.test("detail_view",   [&](testing &) { test_detail_view_section(t, goldens); });
    t.test("header_view",   [&](testing &) { test_header_view_section(t, goldens); });
    t.test("views",         [&](testing &) { test_views_section(t, goldens, "views", false); });
    t.test("content_view",  [&](testing &) { test_content_view_section(t, goldens); });
    t.test("content_views", [&](testing &) { test_content_views_section(t, goldens); });
    t.test("prepare",       [&](testing &) { test_prepare_section(t, goldens); });
    t.test("fuzz_fields",   [&](testing &) { test_fields_section(t, goldens, "fuzz_fields"); });
    t.test("fuzz_views",    [&](testing &) { test_views_section(t, goldens, "fuzz_views", true); });

    return t.summary();
}
