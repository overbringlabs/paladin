// D7 ph3 S11 Cluster C golden replay for the media cache port
// (tools/server/server-media-cache).
//
// The reference (clairic_runtime/media_cache.py) imports stdlib-only, so
// tests/heuristics/gen_media_cache.py runs it directly on local python3.10
// and records the whole surface: the key() digests over source unions, the
// put/get/find/clear scenario sequences (LRU order, duplicate keys,
// identity dedup, byte caps, oversized entries, zero-cap, pixel_values
// replacement gates) and the uuid-hex format/uniqueness. This battery
// replays the recorded battery through the SERVER surface.
//
// Strictness: every json comparison goes through strict_json_eq - type-
// strict (int 0 vs 0.0 vs false vs null never compare equal), recursive
// through arrays/objects. Bitmap identity is by pointer: the golden names
// bitmaps per scenario and the replay maps names to shared_ptr instances,
// so a returned-images name match IS an identity match (the reference's
// `images[0] is source_images[0]` contract, backend.py:577-578).
//
// usage: test-media-cache <goldens.json> [filter-regex]

#include "testing.h"

#include "server-media-cache.h"

#include "test-vision-common.h"
#include <algorithm>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <vector>

using json = common_json;
using clair_vision::rgb_bitmap;
using bitmap_ptr = std::shared_ptr<rgb_bitmap>;
using bitmap_map = std::map<std::string, bitmap_ptr>;

namespace {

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
          << got << "\n  want: " << want << "\n";
}

void check_bool(testing & t, const std::string & name, bool got, bool want) {
    ++t.assertions;
    if (got == want) {
        return;
    }
    ++t.failures;
    t.out << t.indent() << "BOOL MISMATCH : " << name << " got "
          << (got ? "true" : "false") << " want "
          << (want ? "true" : "false") << "\n";
}

// Type-strict json equality: the reference's value domain mixes int/float/
// bool/str/null, and nlohmann's operator== would call int 0 == 0.0 true -
// strict_eq's type-strictness convention (Cluster B) applies to every
// answer comparison here.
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

void check_json(testing & t, const std::string & name, const json & got,
               const json & want) {
    ++t.assertions;
    if (strict_eq(got, want)) {
        return;
    }
    ++t.failures;
    t.out << t.indent() << "JSON MISMATCH : " << name << "\n  got :  "
          << got.dump() << "\n  want: " << want.dump() << "\n";
}

// The golden's hex32_pattern ("^[0-9a-f]{32}$") implemented directly.
bool is_hex32(const std::string & s) {
    if (s.size() != 32) {
        return false;
    }
    for (const char c : s) {
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) {
            return false;
        }
    }
    return true;
}

bitmap_ptr make_bitmap(int width, int height) {
    auto b = std::make_shared<rgb_bitmap>();
    b->width  = width;
    b->height = height;
    b->pixels.assign(static_cast<size_t>(width) * height * 3, 0);
    return b;
}

std::string name_of(const bitmap_map & bitmaps, const bitmap_ptr & p) {
    for (const auto & kv : bitmaps) {
        if (kv.second.get() == p.get()) {
            return kv.first;
        }
    }
    return "<unknown>";
}

std::vector<bitmap_ptr> bitmap_list(const bitmap_map & bitmaps,
                                    const json & names) {
    std::vector<bitmap_ptr> out;
    for (const json & n : names) {
        out.push_back(bitmaps.at(n.get<std::string>()));
    }
    return out;
}

std::vector<std::string> names_of(const bitmap_map & bitmaps,
                                  const std::optional<
                                      std::vector<bitmap_ptr>> & images) {
    if (!images.has_value()) {
        return {};
    }
    std::vector<std::string> out;
    for (const auto & p : *images) {
        out.push_back(name_of(bitmaps, p));
    }
    return out;
}

std::vector<std::string> entry_keys(
    const server_media_cache::image_cache & cache) {
    std::vector<std::string> out;
    for (const auto & kv : cache.entries) {
        out.push_back(kv.first);
    }
    return out;
}

void check_entries(testing & t, const std::string & prefix,
                   const server_media_cache::image_cache & cache,
                   const json & want_entries) {
    const std::vector<std::string> keys = entry_keys(cache);
    check_int(t, prefix + " entries length", static_cast<int64_t>(keys.size()),
              static_cast<int64_t>(want_entries.size()));
    const size_t n = std::min(keys.size(), want_entries.size());
    for (size_t i = 0; i < n; ++i) {
        check_str(t, prefix + " entries[" + std::to_string(i) + "]", keys[i],
                  want_entries.at(i).get<std::string>());
    }
}

server_media_cache::encoded_media media_from_json(const json & input) {
    server_media_cache::encoded_media m;
    for (const json & v : input.at("ids")) {
        m.ids.push_back(v.get<int64_t>());
    }
    if (!input.at("media").is_null()) {
        m.media = input.at("media");
    }
    m.expansion = input.at("expansion").get<int64_t>();
    return m;
}

// optional<json> vs a golden value (null <-> nullopt).
void check_optional_json(testing & t, const std::string & name,
                         const std::optional<json> & got, const json & want) {
    if (!got.has_value()) {
        check_json(t, name, json(nullptr), want);
        return;
    }
    check_json(t, name, *got, want);
}

void test_key(testing & t, const json & goldens) {
    const json & cases = goldens.at("key");
    for (const json & c : cases) {
        const std::string name = c.at("name").get<std::string>();
        std::vector<server_media_cache::cache_source> sources;
        for (const json & s : c.at("sources")) {
            server_media_cache::cache_source src;
            src.base64           = s.at("base64").get<std::string>();
            src.content_type    = s.at("content_type").get<std::string>();
            src.rotation        = s.at("rotation").get<int64_t>();
            src.rotation_explicit = s.at("rotation_explicit").get<bool>();
            sources.push_back(src);
        }
        check_str(t, name, server_media_cache::image_cache::key(sources),
                  c.at("key").get<std::string>());
    }
}

void replay_put(testing & t, const std::string & prefix,
                server_media_cache::image_cache & cache,
                const bitmap_map & bitmaps, const json & op) {
    const std::string key = op.at("key").get<std::string>();
    const json & expect   = op.at("expect");

    std::optional<std::vector<bitmap_ptr>> source;
    if (!op.at("source_images").is_null()) {
        source = bitmap_list(bitmaps, op.at("source_images"));
    }
    const server_media_cache::encoded_media media =
        media_from_json(op.at("media_input"));
    std::vector<json> payload;
    for (const json & p : op.at("payload")) {
        payload.push_back(p);
    }

    const server_media_cache::entry returned =
        cache.put(key, bitmap_list(bitmaps, op.at("images")), media, payload,
                  source);

    check_bool(t, prefix + " salt_hex32", is_hex32(returned->salt),
               expect.at("salt_hex32").get<bool>());

    check_int(t, prefix + " size", returned->size,
              expect.at("size").get<int64_t>());
    check_bool(t, prefix + " cached",
               std::any_of(cache.entries.begin(), cache.entries.end(),
                           [&](const auto & kv) { return kv.first == key; }),
               expect.at("cached").get<bool>());
    check_entries(t, prefix, cache, expect.at("entries"));
    check_int(t, prefix + " cache_size", cache.size,
              expect.at("cache_size").get<int64_t>());

    // Returned images: name match through pointer identity.
    const std::vector<std::string> got_images = names_of(bitmaps,
        std::optional<std::vector<bitmap_ptr>>(returned->images));
    const json & want_images = expect.at("returned_images");
    check_int(t, prefix + " returned_images length",
              static_cast<int64_t>(got_images.size()),
              static_cast<int64_t>(want_images.size()));
    for (size_t i = 0; i < std::min(got_images.size(), want_images.size());
         ++i) {
        check_str(t, prefix + " returned_images[" + std::to_string(i) + "]",
                  got_images[i], want_images.at(i).get<std::string>());
    }
    check_optional_json(t, prefix + " returned_source_images",
                        json(names_of(bitmaps, returned->source_images)),
                        expect.at("returned_source_images"));
    check_optional_json(t, prefix + " returned_media", returned->media.media,
                        expect.at("returned_media"));
    json got_ids = json::array();
    for (const int64_t id : returned->media.ids) {
        got_ids.push_back(id);
    }
    check_json(t, prefix + " returned_ids", got_ids,
               expect.at("returned_ids"));
    check_int(t, prefix + " returned_expansion", returned->media.expansion,
              expect.at("returned_expansion").get<int64_t>());
    json got_payload = json::array();
    for (const json & p : returned->payload) {
        got_payload.push_back(p);
    }
    check_json(t, prefix + " returned_payload", got_payload,
               expect.at("returned_payload"));

    // The caller's media object is not mutated (the reference's copy.copy
    // at 85; the port passes by value).
    check_optional_json(t, prefix + " input_media_after", media.media,
                        expect.at("input_media_after"));
}

void replay_get(testing & t, const std::string & prefix,
                server_media_cache::image_cache & cache,
                const bitmap_map & bitmaps, const json & op) {
    const std::string key = op.at("key").get<std::string>();
    const json & expect   = op.at("expect");

    // Capture the stored pointer BEFORE get (move_to_end rebuilds the
    // vector but must hand out the same entry object).
    server_media_cache::entry stored;
    for (const auto & kv : cache.entries) {
        if (kv.first == key) {
            stored = kv.second;
            break;
        }
    }

    const server_media_cache::entry got = cache.get(key);
    const bool hit = got != nullptr;
    check_bool(t, prefix + " hit", hit, expect.at("hit").get<bool>());
    check_entries(t, prefix, cache, expect.at("entries"));
    check_int(t, prefix + " cache_size", cache.size,
              expect.at("cache_size").get<int64_t>());
    if (hit) {
        // Identity: get() returns the stored entry, not a copy.
        check_bool(t, prefix + " stored identity",
                   stored.get() == got.get(), true);
        const std::vector<std::string> got_images = names_of(
            bitmaps, std::optional<std::vector<bitmap_ptr>>(got->images));
        const json & want_images = expect.at("returned_images");
        check_int(t, prefix + " returned_images length",
                  static_cast<int64_t>(got_images.size()),
                  static_cast<int64_t>(want_images.size()));
        for (size_t i = 0;
             i < std::min(got_images.size(), want_images.size()); ++i) {
            check_str(t, prefix + " returned_images[" + std::to_string(i) +
                             "]",
                      got_images[i], want_images.at(i).get<std::string>());
        }
    } else {
        check_json(t, prefix + " returned_images", json(nullptr),
                   expect.at("returned_images"));
    }
}

void replay_find(testing & t, const std::string & prefix,
                 server_media_cache::image_cache & cache, const json & op) {
    const std::string key = op.at("key").get<std::string>();
    const json & expect   = op.at("expect");
    const server_media_cache::entry got = cache.find(key);
    check_bool(t, prefix + " hit", got != nullptr,
               expect.at("hit").get<bool>());
    // find must NOT touch the LRU order.
    check_entries(t, prefix, cache, expect.at("entries"));
    check_int(t, prefix + " cache_size", cache.size,
              expect.at("cache_size").get<int64_t>());
}

void test_scenarios(testing & t, const json & goldens) {
    const json & scenarios = goldens.at("scenarios");
    for (const json & scenario : scenarios) {
        const std::string name = scenario.at("name").get<std::string>();
        bitmap_map bitmaps;
        for (auto it = scenario.at("bitmaps").begin();
             it != scenario.at("bitmaps").end(); ++it) {
            bitmaps[it.key()] = make_bitmap(it.value().at(0).get<int>(),
                                            it.value().at(1).get<int>());
        }
        server_media_cache::image_cache cache;
        cache.max_bytes   = scenario.at("max_bytes").get<int64_t>();
        cache.max_entries = scenario.at("max_entries").get<int64_t>();

        for (const json & op : scenario.at("ops")) {
            const std::string op_name = op.at("op").get<std::string>();
            const std::string key =
                op.contains("key") ? op.at("key").get<std::string>()
                                   : std::string();
            const std::string prefix =
                name + "/" + op_name + (key.empty() ? "" : ":" + key);
            if (op_name == "put") {
                replay_put(t, prefix, cache, bitmaps, op);
            } else if (op_name == "get") {
                replay_get(t, prefix, cache, bitmaps, op);
            } else if (op_name == "find") {
                replay_find(t, prefix, cache, op);
            } else if (op_name == "clear") {
                cache.clear();
                check_entries(t, prefix, cache, op.at("expect").at("entries"));
                check_int(t, prefix + " cache_size", cache.size,
                          op.at("expect").at("cache_size").get<int64_t>());
            } else {
                ++t.assertions;
                ++t.failures;
                t.out << t.indent() << "UNKNOWN OP : " << op_name << "\n";
            }
        }
    }
}

void test_format(testing & t, const json & goldens) {
    const json & fmt = goldens.at("format");
    check_str(t, "format pattern", fmt.at("hex32_pattern").get<std::string>(),
              "^[0-9a-f]{32}$");

    const int namespaces_n =
        fmt.at("namespace_instances").get<int>();
    std::vector<std::string> namespaces;
    for (int i = 0; i < namespaces_n; ++i) {
        const server_media_cache::image_cache cache;
        namespaces.push_back(cache.cache_namespace);
    }
    bool all_hex32 = true;
    for (const std::string & n : namespaces) {
        all_hex32 = all_hex32 && is_hex32(n);
    }
    check_bool(t, "format namespace_all_hex32", all_hex32,
               fmt.at("namespace_all_hex32").get<bool>());
    check_bool(t, "format namespace_unique",
               std::set<std::string>(namespaces.begin(), namespaces.end()).
                   size() == namespaces.size(),
               fmt.at("namespace_unique").get<bool>());

    const int salts_n = fmt.at("salt_entries").get<int>();
    server_media_cache::image_cache cache;
    const bitmap_ptr tiny = make_bitmap(1, 1);
    std::vector<std::string> salts;
    for (int i = 0; i < salts_n; ++i) {
        server_media_cache::encoded_media media;
        media.ids   = {1};
        media.media = json::object();
        const server_media_cache::entry e = cache.put(
            "k" + std::to_string(i), {tiny}, media,
            {json::object()});
        salts.push_back(e->salt);
    }
    bool salts_hex32 = true;
    for (const std::string & s : salts) {
        salts_hex32 = salts_hex32 && is_hex32(s);
    }
    check_bool(t, "format salt_all_hex32", salts_hex32,
               fmt.at("salt_all_hex32").get<bool>());
    check_bool(t, "format salt_unique",
               std::set<std::string>(salts.begin(), salts.end()).size() ==
                   salts.size(),
               fmt.at("salt_unique").get<bool>());
}

}  // namespace

int main(int argc, char ** argv) {
    testing t;

    const char * verbose = getenv("LLAMA_TEST_VERBOSE");
    if (verbose) {
        t.verbose = std::string(verbose) == "1";
    }

    if (argc < 2) {
        std::cerr << "usage: test-media-cache <goldens.json> [filter-regex]\n";
        return 2;
    }
    if (argc > 2) {
        t.set_filter(argv[2]);
    }

    const std::string golden_path = argv[1];
    const json goldens = json::parse(vision_test::read_file_bytes(golden_path));
    t.test("media-cache/key", [&](testing &) { test_key(t, goldens); });
    t.test("media-cache/scenarios",
           [&](testing &) { test_scenarios(t, goldens); });
    t.test("media-cache/format", [&](testing &) { test_format(t, goldens); });

    return t.summary();
}