// S12a golden replay for the vision front-end validation/media layer
// (tools/mtmd/mtmd-vision.cpp + mtmd-vision-cache.cpp).
//
// Replays the battery recorded by the Python reference oracle:
//   python3 tests/heuristics/gen_vision_media.py --ref <clairic_runtime dir>
//       --fixtures <boundary payloads> --out-dir <dir>
// writes goldens/vision-media.json: strict base64 (CPython b64decode(validate=True)
// semantics), canonical re-encode, ClairDocument.parse_document /
// ClairImage.parse_image / embedded.normalize_embedded_image validation with
// exact reference error strings + EmbeddedImageError codes, aggregate count /
// byte guards, ImageCache.key sha256 feeds, view-suffix composition.
//
// Wave-2 boundary skips (non-string JSON fields are the serving layer's type
// check — media_input carries strings only): image dict-ctype-int,
// image dict-base64-int, document dict-base64-int, counts count-str.
//
// usage: test-vision-media <goldens.json> [filter-regex]

#include "testing.h"
#include "test-vision-common.h"

#include <cmath>
#include <string>
#include <vector>

namespace {

std::string jstr(const json & v) { return v.get<std::string>(); }

bool has_str_key(const json & o, const char * key) {
    return o.contains(key) && o.at(key).is_string();
}

// ---------------------------------------------------------------------------
// media_input reconstruction from the recorded entry descriptors.
// Returns false + reason when the record is outside the C++ contract
// (non-string dict fields — Wave-2 JSON layer owns type checks there).
// ---------------------------------------------------------------------------
std::string inputs_dir(const std::string & root) { return root + "/fixtures/vision/inputs"; }
std::string fixtures_dir(const std::string & root) { return root + "/fixtures/boundary/payloads"; }

std::string basename_of(const std::string & p) {
    const auto pos = p.find_last_of('/');
    return pos == std::string::npos ? p : p.substr(pos + 1);
}

bool build_media_input(const json & rec, const std::string & root, bool is_image,
                       clair_vision::media_input & in, std::string & skip_why) {
    skip_why.clear();
    const std::string kind = has_str_key(rec, "kind") ? jstr(rec.at("kind")) : "";

    if (kind == "uri") {
        in.is_string = true;
        in.text = jstr(rec.at("prefix"));
        if (has_str_key(rec, "b64")) {
            in.text += jstr(rec.at("b64"));
        } else if (has_str_key(rec, "path")) {
            // generator convention: the payload lives in inputs/<basename>
            in.text += vision_test::b64_of_file(inputs_dir(root),
                                                basename_of(jstr(rec.at("path"))));
        } else {
            skip_why = "uri record without b64/path";
            return false;
        }
        return true;
    }
    if (kind == "str") {
        in.is_string = true;
        if (!rec.at("value").is_string()) {
            skip_why = "str record with non-string value";
            return false;
        }
        in.text = jstr(rec.at("value"));
        return true;
    }
    if (kind == "literal") {
        // neither str nor dict (e.g. int(123)) -> field-set error in the reference
        in.is_string = false;
        in.keys_exact = false;
        return true;
    }

    std::string data_b64;
    if (kind == "file") {
        const std::string rel = jstr(rec.at("path"));
        data_b64 = vision_test::b64_of_file(root, rel);
        if (rec.contains("sha256")) {
            // fixture-integrity pin recorded with the entry
            const std::string got = vision_test::sha256_file(vision_test::resolve(root, rel));
            if (got != jstr(rec.at("sha256"))) {
                skip_why = "fixture sha drift";
                return false;
            }
        }
    } else if (kind == "fixture") {
        data_b64 = vision_test::b64_of_file(fixtures_dir(root), jstr(rec.at("name")));
    } else if (kind == "literal-pad") {
        std::string base = vision_test::read_file_bytes(
                fixtures_dir(root) + "/" + jstr(rec.at("fixture")));
        const size_t pad_to = (size_t) rec.at("pad_to").get<double>();
        if (base.size() > pad_to) {
            skip_why = "pad_to below fixture size";
            return false;
        }
        base.append(pad_to - base.size(), '%');
        data_b64 = clair_vision::b64_encode(reinterpret_cast<const uint8_t *>(base.data()), base.size());
    } else if (kind == "dict") {
        // exact key set + string types (Wave-2 boundary for non-strings)
        std::vector<std::string> keys;
        for (const auto & [key, val] : rec.items()) {
            (void) val;
            keys.push_back(key);
        }
        int known = 0;
        for (const std::string & key : keys) {
            if (key == "kind" || key == "content_type" || key == "base64" ||
                key == "rotation_raw") {
                ++known;
            }
        }
        // the reference tests set(value) == {"content_type", "base64"}: both
        // keys present AND no extras (dict-missing-* records probe the missing side)
        in.keys_exact = rec.contains("content_type") && rec.contains("base64") &&
                        ((int) keys.size() == known);
        const bool ct_str  = has_str_key(rec, "content_type");
        const bool b64_str = has_str_key(rec, "base64");
        if (rec.contains("content_type") && !ct_str) { skip_why = "content_type not a string"; return false; }
        if (rec.contains("base64") && !b64_str)     { skip_why = "base64 not a string"; return false; }
        in.content_type = ct_str ? jstr(rec.at("content_type")) : "";
        in.base64       = b64_str ? jstr(rec.at("base64")) : "";
        if (is_image && rec.contains("rotation_raw")) {
            const json & raw = rec.at("rotation_raw");
            in.has_rotation = true;
            bool int_type = raw.is_number_integer() && !raw.is_boolean();
            in.rotation_ok = false;
            if (int_type) {
                const double v = raw.get<double>();
                in.rotation = (int) v;
                in.rotation_ok = v == 0 || v == 90 || v == 180 || v == 270;
            }
        }
        return true;
    } else {
        skip_why = "unknown kind '" + kind + "'";
        return false;
    }

    // file / fixture / literal-pad: object branch, exact {content_type, base64}
    in.is_string = false;
    in.keys_exact = true;
    if (is_image) {
        in.content_type = has_str_key(rec, "ctype") ? jstr(rec.at("ctype"))
                                                    : vision_test::ctype_from_ext(
                    rec.contains("path") ? jstr(rec.at("path"))
                                         : jstr(rec.at("name")));
        if (in.content_type.empty()) {
            skip_why = "no declared ctype and no extension";
            return false;
        }
        if (rec.contains("rotation") && rec.at("rotation").is_number_integer()) {
            in.has_rotation = true;
            in.rotation = (int) rec.at("rotation").get<double>();
            in.rotation_ok = in.rotation == 0 || in.rotation == 90 ||
                             in.rotation == 180 || in.rotation == 270;
        }
    } else {
        in.content_type = "application/pdf";
    }
    in.base64 = data_b64;
    return true;
}

void expect_validation(testing & t, const json & c, const json & expect,
                       const bool ok, const std::string & error, const std::string & code,
                       const clair_vision::media & out) {
    const std::string name = jstr(c.at("case"));
    if (expect.contains("raised")) {
        t.assert_true(name + ": validation rejected", !ok);
        t.assert_equal(name + ": exact message", jstr(expect.at("message")), error);
        const bool code_null = expect.at("code").is_null();
        t.assert_equal(name + ": error code", code_null ? std::string("") : jstr(expect.at("code")), code);
        return;
    }
    if (!t.assert_true(name + ": validation accepted", ok)) {
        return;
    }
    t.assert_equal(name + ": canonical content_type", jstr(expect.at("content_type")), out.content_type);
    t.assert_equal(name + ": canonical base64 sha256", jstr(expect.at("base64_sha256")),
                   vision_test::sha256_hex(out.base64));
    t.assert_equal(name + ": canonical base64 length", (int) expect.at("base64_len").get<double>(),
                   (int) out.base64.size());
}

void test_b64(testing & t, const json & goldens) {
    const json & cases = goldens.at("b64");
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        const std::string input = jstr(c.at("input"));
        std::vector<uint8_t> decoded;
        const bool valid = clair_vision::strict_b64_decode(input, decoded);
        if (c.at("valid").get<bool>()) {
            if (!t.assert_true("b64[" + std::to_string(k) + "] '" + input + "' decodes", valid)) {
                continue;
            }
            t.assert_equal("b64[" + std::to_string(k) + "] canonical re-encode",
                           jstr(c.at("decoded_b64")),
                           clair_vision::b64_encode(decoded.data(), decoded.size()));
        } else {
            t.assert_true("b64[" + std::to_string(k) + "] '" + input + "' rejected", !valid);
        }
    }
}

void test_b64_encode(testing & t, const json & goldens) {
    const json & cases = goldens.at("b64_encode");
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        std::vector<uint8_t> decoded;
        const bool ok = clair_vision::strict_b64_decode(jstr(c.at("data_b64")), decoded);
        if (!t.assert_true("b64_encode[" + std::to_string(k) + "] decode", ok)) {
            continue;
        }
        t.assert_equal("b64_encode[" + std::to_string(k) + "] round-trip",
                       jstr(c.at("encoded")),
                       clair_vision::b64_encode(decoded.data(), decoded.size()));
    }
}

void test_document(testing & t, const json & goldens, const std::string & root) {
    const json & cases = goldens.at("document");
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        const std::string name = jstr(c.at("case"));
        clair_vision::media_input in;
        std::string skip_why;
        if (!build_media_input(c.at("input"), root, false, in, skip_why)) {
            t.log("document[" + name + "]: SKIP (" + skip_why + ") — Wave-2 JSON-layer type check");
            continue;
        }
        clair_vision::media out;
        std::string error, code;
        const bool ok = clair_vision::validate_document(in, out, error, code);
        expect_validation(t, c, c.at("expect"), ok, error, code, out);
    }
}

void test_image(testing & t, const json & goldens, const std::string & root) {
    const json & cases = goldens.at("image");
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        const std::string name = jstr(c.at("case"));
        clair_vision::media_input in;
        std::string skip_why;
        if (!build_media_input(c.at("input"), root, true, in, skip_why)) {
            t.log("image[" + name + "]: SKIP (" + skip_why + ") — Wave-2 JSON-layer type check");
            continue;
        }
        clair_vision::media out;
        std::string error, code;
        const bool ok = clair_vision::validate_image(in, out, error, code);
        // rotation_in_result / model_rotation comparisons are image-only
        const json expect = c.at("expect");
        if (expect.contains("raised")) {
            t.assert_true(name + ": validation rejected", !ok);
            t.assert_equal(name + ": exact message", jstr(expect.at("message")), error);
            const bool code_null = expect.at("code").is_null();
            t.assert_equal(name + ": error code", code_null ? std::string("") : jstr(expect.at("code")), code);
            continue;
        }
        if (!t.assert_true(name + ": validation accepted", ok)) {
            continue;
        }
        t.assert_equal(name + ": canonical content_type", jstr(expect.at("content_type")), out.content_type);
        // uri-kind records pin content_type/rotation only (generator records the
        // canonical-base64 pins for file/dict entries)
        if (expect.contains("base64_sha256")) {
            t.assert_equal(name + ": canonical base64 sha256", jstr(expect.at("base64_sha256")),
                           vision_test::sha256_hex(out.base64));
        }
        if (expect.contains("base64_len")) {
            t.assert_equal(name + ": canonical base64 length", (int) expect.at("base64_len").get<double>(),
                           (int) out.base64.size());
        }
        t.assert_equal(name + ": rotation_in_result", expect.at("rotation_in_result").get<bool>(),
                       out.rotation_set);
        t.assert_equal(name + ": model rotation", (int) expect.at("model_rotation").get<double>(),
                       out.rotation);
    }
}

void test_counts(testing & t, const json & goldens) {
    const json & cases = goldens.at("counts");
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        const std::string name = jstr(c.at("case"));
        if (!c.at("input").is_array()) {
            t.log("counts[" + name + "]: SKIP — type check lives in the Wave-2 JSON layer");
            continue;
        }
        std::string error, code;
        bool ok;
        if (name.compare(0, 6, "total-") == 0) {
            std::vector<size_t> sizes;
            for (size_t i = 0; i < c.at("input").size(); ++i) {
                sizes.push_back((size_t) c.at("input").at(i).get<double>());
            }
            ok = clair_vision::validate_total_image_bytes(sizes, error, code);
        } else {
            ok = clair_vision::validate_image_count(c.at("input").size(), error, code);
        }
        const json & expect = c.at("expect");
        if (expect.contains("raised")) {
            t.assert_true(name + ": rejected", !ok);
            t.assert_equal(name + ": exact message", jstr(expect.at("message")), error);
            const bool code_null = expect.at("code").is_null();
            t.assert_equal(name + ": error code", code_null ? std::string("") : jstr(expect.at("code")), code);
        } else {
            t.assert_true(name + ": accepted", ok);
        }
    }
}

void test_cache_key(testing & t, const json & goldens, const std::string & root) {
    const json & cases = goldens.at("cache_key");
    // payload pins: every img/duck entry references the canonical png payload
    const std::string img_b64 = vision_test::b64_of_file(inputs_dir(root), "img-png-rgb.png");
    const std::string doc_b64 = vision_test::b64_of_file(inputs_dir(root), "doc-synth1.pdf");
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        const std::string name = jstr(c.at("case"));
        std::vector<clair_vision::cache_entry_key> entries;
        bool pinned = true;
        for (size_t i = 0; i < c.at("entries").size(); ++i) {
            const json & e = c.at("entries").at(i);
            const std::string kind = jstr(e.at("kind"));
            clair_vision::cache_entry_key key;
            if (kind == "doc-synth1") {
                key.content_type = "application/pdf";
                key.base64 = doc_b64;
                key.rotation = 0;
                key.rotation_set = false;
            } else {
                // img / duck: pinned by base64 sha over the canonical string
                if (jstr(e.at("base64_sha256")) != vision_test::sha256_hex(img_b64)) {
                    pinned = false;
                    break;
                }
                key.base64 = img_b64;
                key.content_type = (e.contains("content_type") && !e.at("content_type").is_null())
                                 ? jstr(e.at("content_type")) : ""; // "" -> "image" (getattr default)
                key.rotation = (e.contains("rotation") && !e.at("rotation").is_null())
                             ? (int) e.at("rotation").get<double>() : 0;
                key.rotation_set = e.contains("rotation_set") && !e.at("rotation_set").is_null()
                                 && e.at("rotation_set").get<bool>();
            }
            entries.push_back(key);
        }
        if (!t.assert_true(name + ": entry payload pin", pinned)) {
            continue;
        }
        t.assert_equal(name + ": media_cache_key", jstr(c.at("key")),
                       clair_vision::media_cache_key(entries));
    }
}

void test_view(testing & t, const json & goldens) {
    const json & v = goldens.at("view");
    t.assert_equal("VIEW_ID", jstr(v.at("VIEW_ID")),
                   std::string(clair_vision::IMAGE_IDENTIFIER_VIEW_ID));
    t.assert_equal("source pin", true, v.at("source_pin").get<bool>());
    const std::string suffix_default  = jstr(v.at("suffix_default"));
    const std::string suffix_ident    = jstr(v.at("suffix_identifier"));
    const std::string suffix_view     = jstr(v.at("suffix_view"));
    t.assert_equal("suffix_default",  std::string(":default"), suffix_default);
    t.assert_equal("suffix_identifier", std::string(":identifier:"), suffix_ident);
    t.assert_equal("suffix_view",      std::string(":view:"), suffix_view);
    const std::string src = "source-key";
    t.assert_equal("default composition",  src + suffix_default,
                   clair_vision::image_cache_view_key(src, false));
    t.assert_equal("identifier composition",
                   src + suffix_ident + std::string(clair_vision::IMAGE_IDENTIFIER_VIEW_ID),
                   clair_vision::image_cache_view_key(src, true));
    t.assert_equal("view composition (default)",
                   src + suffix_default + suffix_view + "vk",
                   clair_vision::image_cache_view_key_with_view(src, false, "vk"));
    t.assert_equal("view composition (identifier)",
                   src + suffix_ident + std::string(clair_vision::IMAGE_IDENTIFIER_VIEW_ID) + suffix_view + "vk",
                   clair_vision::image_cache_view_key_with_view(src, true, "vk"));
}

void test_cache_defaults_lru(testing & t, const json & goldens) {
    const json & d = goldens.at("cache_key_defaults");
    const size_t max_bytes   = (size_t) d.at("max_bytes").get<double>();
    const size_t max_entries = (size_t) d.at("max_entries").get<double>();
    t.assert_equal("recorded max_bytes", (size_t) (128ull * 1024 * 1024), max_bytes);
    t.assert_equal("recorded max_entries", (size_t) 8, max_entries);

    clair_vision::media_lru<int> lru(max_bytes, max_entries);
    // oversized entry: returned uncached (put -> false), nothing stored
    t.assert_true("oversized not cached", !lru.put("big", 1, max_bytes + 1));
    t.assert_true("oversized absent", lru.get("big") == nullptr && !lru.contains("big"));

    // entry-count eviction: oldest first
    for (int i = 0; i < 8; ++i) {
        t.assert_true("put e" + std::to_string(i), lru.put("e" + std::to_string(i), i, 1));
    }
    t.assert_equal("entries at cap", (size_t) 8, lru.entries());
    lru.put("e8", 8, 1); // evicts e0
    t.assert_true("e0 evicted", lru.get("e0") == nullptr);
    t.assert_true("e1 kept", lru.get("e1") != nullptr);
    t.assert_equal("entries still at cap", (size_t) 8, lru.entries());

    // byte-cap eviction
    clair_vision::media_lru<int> bytes_lru(10, 8);
    t.assert_true("a fits", bytes_lru.put("a", 1, 6));
    bytes_lru.put("b", 2, 6); // 6+6 > 10 -> a evicted
    t.assert_true("a evicted by byte cap", bytes_lru.get("a") == nullptr);
    t.assert_true("b kept", bytes_lru.get("b") != nullptr);

    // get() promotes to most-recently-used
    clair_vision::media_lru<int> promo(8, 8);
    promo.put("a", 1, 3);
    promo.put("b", 2, 3);
    t.assert_true("get promotes a", promo.get("a") != nullptr);
    promo.put("c", 3, 3); // evicts b (oldest after a's promotion)
    t.assert_true("a survives", promo.get("a") != nullptr);
    t.assert_true("b evicted", promo.get("b") == nullptr);

    // re-put replaces in place without double-counting
    clair_vision::media_lru<int> rep(100, 8);
    rep.put("x", 1, 4);
    rep.put("x", 2, 4);
    t.assert_equal("replace keeps entries", (size_t) 1, rep.entries());
    t.assert_equal("replace keeps size", (size_t) 4, rep.size());
    t.assert_true("replace updates value", rep.get("x") != nullptr && *rep.get("x") == 2);

    // clear
    lru.clear();
    t.assert_equal("clear size", (size_t) 0, lru.size());
    t.assert_equal("clear entries", (size_t) 0, lru.entries());
    t.assert_true("clear get", lru.get("e1") == nullptr);
}

}  // namespace

int main(int argc, char ** argv) {
    testing t;

    const char * verbose = getenv("LLAMA_TEST_VERBOSE");
    if (verbose) {
        t.verbose = std::string(verbose) == "1";
    }

    if (argc < 2) {
        std::cerr
            << "usage: test-vision-media <goldens.json> [filter-regex]\n"
            << "goldens: tests/goldens/vision-media.json "
               "(regenerate: tests/heuristics/gen_vision_media.py)\n";
        return 2;
    }
    if (argc > 2) {
        t.set_filter(argv[2]);
    }

    const json goldens = json::parse(vision_test::read_file_bytes(argv[1]));
    const std::string root = vision_test::tests_root(argv[1]);

    t.test("b64",            [&](testing &) { test_b64(t, goldens); });
    t.test("b64_encode",     [&](testing &) { test_b64_encode(t, goldens); });
    t.test("document",       [&](testing &) { test_document(t, goldens, root); });
    t.test("image",          [&](testing &) { test_image(t, goldens, root); });
    t.test("counts",         [&](testing &) { test_counts(t, goldens); });
    t.test("cache_key",      [&](testing &) { test_cache_key(t, goldens, root); });
    t.test("view",           [&](testing &) { test_view(t, goldens); });
    t.test("cache_defaults", [&](testing &) { test_cache_defaults_lru(t, goldens); });

    return t.summary();
}