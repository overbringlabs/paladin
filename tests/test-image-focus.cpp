// D7 ph3 S11 Cluster C golden replay for the image_focus port
// (tools/server/server-image-focus).
//
// Replays the battery recorded by the Python reference oracle:
//   python3 tests/heuristics/gen_image_focus.py --ref <clairic_runtime dir>
// writes tests/goldens/image-focus.json (copy_instruction/preserve/
// preserve_errors/focus/focus_fuzz); every case here deep-compares port
// output against the recorded reference output, type-strictly.
//
// The S12a oracle-pinned focus section of tests/goldens/vision-pipeline.json
// (8 default-param cases, Pillow 13.0.0 oracle) replays through the SERVER
// surface here for pixel-exact resize confirmation (the delegation contract:
// server_image_focus::focus_document == clair_vision::focus_document).
//
// Inline PNG fixtures decode through the library's own stb PNG path
// (lossless) + alpha-over-white (identity for the opaque RGB fixtures);
// every produced bitmap re-checks its recorded raw-RGB sha256 (the
// fixture/output drift gate, the vision-battery pattern).
//
// The reference's object identity (`out is im`, passthrough spec identity)
// is replayed as documented in the module header: value equality over
// (width, height, pixels) on the pinned domain.
//
// usage: test-image-focus <goldens.json> [filter-regex]

#include "testing.h"

#include "server-image-focus.h"

#include "test-vision-common.h"

#include <stdexcept>

using json = common_json;
using clair_vision::rgb_bitmap;

namespace {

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

void check_eq(testing & t, const std::string & name, const json & got,
              const json & want) {
    ++t.assertions;
    if (strict_eq(got, want)) {
        return;
    }
    ++t.failures;
    t.out << t.indent() << "JSON MISMATCH : " << name << "\n";
    t.out << t.indent() << "  got :  " << clip(got.dump_safe(), 400) << "\n";
    t.out << t.indent() << "  want: " << clip(want.dump_safe(), 400) << "\n";
}

void check_true(testing & t, const std::string & name, bool ok) {
    ++t.assertions;
    if (ok) {
        return;
    }
    ++t.failures;
    t.out << t.indent() << "ASSERTION FAILED : " << name << "\n";
}

void check_int(testing & t, const std::string & name, int64_t got,
               int64_t want) {
    ++t.assertions;
    if (got == want) {
        return;
    }
    ++t.failures;
    t.out << t.indent() << "INT MISMATCH : " << name << " got " << got
          << " want " << want << "\n";
}

void check_str(testing & t, const std::string & name, const std::string & got,
               const std::string & want) {
    ++t.assertions;
    if (got == want) {
        return;
    }
    ++t.failures;
    t.out << t.indent() << "STRING MISMATCH : " << name << "\n  got :  "
          << clip(got, 200) << "\n  want: " << clip(want, 200) << "\n";
}

// base64 PNG -> rgb_bitmap through the library decoders (the vision-battery
// path; fixtures are opaque RGB PNGs, so alpha-over-white is the identity).
rgb_bitmap load_rgb_b64(const std::string & b64) {
    std::vector<uint8_t> data;
    if (!clair_vision::strict_b64_decode(b64, data)) {
        std::cerr << "test-image-focus: golden base64 failed strict decode\n";
        std::exit(2);
    }
    int w = 0, h = 0;
    std::vector<uint8_t> rgba;
    std::string fmt;
    if (!clair_vision::decode_image_rgba("image/png", data.data(), data.size(),
                                         w, h, rgba, fmt)) {
        std::cerr << "test-image-focus: golden PNG decode failed\n";
        std::exit(2);
    }
    rgb_bitmap out;
    clair_pix::alpha_over_white(rgba.data(), w, h, out);
    return out;
}

// ---------------------------------------------------------------- sections

void test_copy_instruction(testing & t, const json & goldens) {
    const json & ci = goldens.at("copy_instruction");
    const std::string & port = server_image_focus::copy_instruction;
    check_str(t, "copy_instruction: byte-exact", port,
              ci.at("value").get<std::string>());
    check_str(t, "copy_instruction: sha256",
              hash_sha256_hex(port.data(), port.size()),
              ci.at("sha256").get<std::string>());
    check_int(t, "copy_instruction: length", (int64_t) port.size(),
              ci.at("length").get<int64_t>());
}

void test_preserve(testing & t, const json & goldens, const char * section) {
    const json & cases = goldens.at(section);
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        const std::string name = c.at("name").get<std::string>();
        const json fields = c.at("fields");
        json input = fields;  // deep copy: the port must never mutate it
        const json out = server_image_focus::preserve_scalar_fields(input);
        check_eq(t, name + ": output", out, c.at("expected"));
        check_eq(t, name + ": input unmutated", input, fields);
    }
}

void test_preserve_errors(testing & t, const json & goldens) {
    const json & cases = goldens.at("preserve_errors");
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        const std::string name = c.at("name").get<std::string>();
        // The golden records the reference's AttributeError; the port
        // re-raises as std::logic_error (PORT_ERROR_MAP precedent).
        check_str(t, name + ": golden error class",
                  c.at("error").get<std::string>(), "AttributeError");
        bool threw = false;
        try {
            server_image_focus::preserve_scalar_fields(c.at("fields"));
        } catch (const std::logic_error &) {
            threw = true;
        } catch (...) {
            ++t.assertions;
            ++t.failures;
            t.out << t.indent() << "WRONG EXCEPTION : " << name
                  << " (expected std::logic_error)\n";
            continue;
        }
        check_true(t, name + ": logic_error raised", threw);
    }
}

void test_focus(testing & t, const json & goldens, const char * section) {
    const json & cases = goldens.at(section);
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        const std::string name = c.at("name").get<std::string>();
        const rgb_bitmap img = load_rgb_b64(c.at("input_b64").get<std::string>());
        const json & params = c.at("params");
        const rgb_bitmap out =
            params.is_null()
                ? server_image_focus::focus_document(img)
                : server_image_focus::focus_document(
                      img, params.at("max_pixels").get<int64_t>(),
                      params.at("max_scale").get<double>());
        const json & expect = c.at("expect");
        check_int(t, name + ": out width", out.width,
                  expect.at("width").get<int64_t>());
        check_int(t, name + ": out height", out.height,
                  expect.at("height").get<int64_t>());
        check_str(t, name + ": out rgb sha256",
                  vision_test::sha256_rgb(out),
                  expect.at("sha256").get<std::string>());
        // The reference's `out is im` identity, replayed as value equality
        // over the input bitmap (module-header reduction).
        if (c.at("unchanged").get<bool>()) {
            check_int(t, name + ": unchanged dims", out.width, img.width);
            check_int(t, name + ": unchanged height", out.height, img.height);
            check_str(t, name + ": unchanged pixels",
                      vision_test::sha256_rgb(out), vision_test::sha256_rgb(img));
        }
    }
}

// The S12a oracle-pinned vision-pipeline focus section through the server
// surface (pixel-exact resize confirmation across the delegation).
void test_vision_focus(testing & t, const std::string & golden_path) {
    const std::string root = vision_test::tests_root(golden_path);
    const json vp = json::parse(
        vision_test::read_file_bytes(root + "/goldens/vision-pipeline.json"));
    const json & cases = vp.at("focus");
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        const std::string name = std::string("vision/") +
                                 c.at("case").get<std::string>();
        const rgb_bitmap rgb =
            vision_test::load_rgb(root, c.at("input").at("path").get<std::string>());
        const rgb_bitmap out = server_image_focus::focus_document(rgb);
        const json & dims = c.at("expect_dims");
        check_int(t, name + ": out width", out.width, dims.at(0).get<int64_t>());
        check_int(t, name + ": out height", out.height, dims.at(1).get<int64_t>());
        check_str(t, name + ": out rgb sha256", vision_test::sha256_rgb(out),
                  c.at("expect_sha256").get<std::string>());
        if (c.contains("expect") && c.at("expect").is_object()) {
            const rgb_bitmap want = vision_test::load_rgb(
                root, c.at("expect").at("path").get<std::string>());
            check_true(t, name + ": pixels exact", want.pixels == out.pixels);
        }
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
        std::cerr << "usage: test-image-focus <goldens.json> [filter-regex]\n";
        return 2;
    }
    if (argc > 2) {
        t.set_filter(argv[2]);
    }

    const std::string golden_path = argv[1];
    const json goldens =
        json::parse(vision_test::read_file_bytes(golden_path));

    t.test("copy_instruction",
           [&](testing &) { test_copy_instruction(t, goldens); });
    t.test("preserve",
           [&](testing &) { test_preserve(t, goldens, "preserve"); });
    t.test("preserve_errors",
           [&](testing &) { test_preserve_errors(t, goldens); });
    t.test("focus", [&](testing &) { test_focus(t, goldens, "focus"); });
    t.test("focus_fuzz",
           [&](testing &) { test_focus(t, goldens, "focus_fuzz"); });
    t.test("vision_focus",
           [&](testing &) { test_vision_focus(t, golden_path); });

    return t.summary();
}
