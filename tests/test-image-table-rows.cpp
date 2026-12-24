// D7 ph2 S11f Cluster B golden replay for the image_table_rows port
// (tools/server/server-image-table-rows).
//
// Replays the battery recorded by the Python reference oracle:
//   python3 tests/heuristics/gen_image_table_rows.py --ref <clairic_runtime dir>
// writes tests/goldens/image-table-rows.json (runs/detect/views/assemble/
// prepare + seeded differential fuzz); every case here deep-compares port
// output against the recorded reference output, type-strictly (Python
// int-vs-float distinctions are part of the contract: p_null/log_probability
// products stay int when all operands are int).
//
// Image fixtures are base64 PNGs in the golden; decoding goes through the
// library's own stb PNG path (lossless) + alpha-over-white (identity for the
// opaque RGB fixtures), and every case re-checks the recorded raw-RGB sha256
// (fixture drift gate, the vision-battery pattern). The prepare section
// replays the deterministic stub encode documented in the module header.
//
// usage: test-image-table-rows <goldens.json> [filter-regex]

#include "testing.h"

#include "server-image-table-rows.h"

#include "hash/hash.h"
#include "mtmd-vision.h"
#include "mtmd-vision-pixels.h"

#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

using json = common_json;
using clair_vision::rgb_bitmap;

namespace {

std::string read_file(const char * path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        std::cerr << "test-image-table-rows: cannot open goldens: " << path << "\n";
        std::exit(2);
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

std::string clip(const std::string & s, size_t max_len = 60) {
    return s.size() <= max_len ? s : s.substr(0, max_len) + "...";
}

// Type-strict deep equality (the test-table-rows.cpp contract): numbers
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
        std::cerr << "test-image-table-rows: golden base64 failed strict decode\n";
        std::exit(2);
    }
    int w = 0, h = 0;
    std::vector<uint8_t> rgba;
    std::string fmt;
    if (!clair_vision::decode_image_rgba("image/png", data.data(), data.size(), w, h, rgba, fmt)) {
        std::cerr << "test-image-table-rows: golden PNG decode failed\n";
        std::exit(2);
    }
    rgb_bitmap out;
    clair_pix::alpha_over_white(rgba.data(), w, h, out);
    return out;
}

std::string sha256_rgb(const rgb_bitmap & b) {
    return hash_sha256_hex(b.pixels.data(), b.pixels.size());
}

json runs_to_json(const std::vector<std::pair<int, int>> & runs) {
    json out = json::array();
    for (const auto & [a, b] : runs) {
        json pair = json::array();
        pair.push_back(a);
        pair.push_back(b);
        out.push_back(pair);
    }
    return out;
}

json vector_to_json(const std::vector<int> & v) {
    json out = json::array();
    for (int x : v) {
        out.push_back(x);
    }
    return out;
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

void test_runs_section(testing & t, const json & goldens, const char * section) {
    const json & cases = goldens.at(section);
    for (size_t i = 0; i < cases.size(); ++i) {
        const json & c = cases[i];
        std::vector<int> values = c.at("input").get<std::vector<int>>();
        const json got = runs_to_json(itr_runs(values));
        check_eq(t, std::string(section) + "[" + std::to_string(i) + "]", got, c.at("expected"));
    }
}

void test_detect_section(testing & t, const json & goldens, const char * section) {
    const json & cases = goldens.at(section);
    for (size_t i = 0; i < cases.size(); ++i) {
        const json & c = cases[i];
        const std::string name = std::string(section) + "/" + c.at("name").get<std::string>();
        const rgb_bitmap img = load_rgb_b64(c.at("input_b64").get<std::string>());
        // fixture drift gate: decoded raw RGB must hash to the recorded sha
        check_eq(t, name + ":input sha256", json(sha256_rgb(img)), c.at("input_sha256"));
        check_eq(t, name + ":dims", json(img.width), c.at("width"));
        check_eq(t, name + ":dims", json(img.height), c.at("height"));
        const std::optional<itr_row_table> table = itr_detect(img);
        json got;
        if (!table) {
            got = json(nullptr);
        } else {
            got = json::object();
            json header = json::array();
            header.push_back(table->header.first);
            header.push_back(table->header.second);
            got["header"] = std::move(header);
            json rows = json::array();
            for (const auto & [top, bottom] : table->rows) {
                json row = json::array();
                row.push_back(top);
                row.push_back(bottom);
                rows.push_back(std::move(row));
            }
            got["rows"] = std::move(rows);
        }
        check_eq(t, name, got, c.at("expected"));
    }
}

void test_views_section(testing & t, const json & goldens) {
    const json & cases = goldens.at("views");
    for (size_t i = 0; i < cases.size(); ++i) {
        const json & c = cases[i];
        const rgb_bitmap img = load_rgb_b64(c.at("input_b64").get<std::string>());
        const std::optional<itr_row_table> table = itr_detect(img);
        ++t.assertions;
        if (!table) {
            ++t.failures;
            t.out << t.indent() << "views case " << i << ": detect returned None\n";
            continue;
        }
        // sanity: the recorded header/rows match the port's detect
        json header = json::array();
        header.push_back(table->header.first);
        header.push_back(table->header.second);
        check_eq(t, "views:" + std::to_string(i) + ":header", header, c.at("header"));
        json rows = json::array();
        for (const auto & [top, bottom] : table->rows) {
            json row = json::array();
            row.push_back(top);
            row.push_back(bottom);
            rows.push_back(std::move(row));
        }
        check_eq(t, "views:" + std::to_string(i) + ":rows", rows, c.at("rows"));
        const std::vector<rgb_bitmap> views = itr_views(img, *table);
        check_eq(t, "views:" + std::to_string(i) + ":count", json((int) views.size()),
                 c.at("expected").size());
        for (size_t v = 0; v < views.size() && v < c.at("expected").size(); ++v) {
            json got = json::object();
            got["width"]  = views[v].width;
            got["height"] = views[v].height;
            got["sha256"] = sha256_rgb(views[v]);
            check_eq(t, "views:" + std::to_string(i) + ":view[" + std::to_string(v) + "]",
                     got, c.at("expected")[v]);
        }
    }
}

void test_assemble_section(testing & t, const json & goldens, const char * section) {
    const json & cases = goldens.at(section);
    for (size_t i = 0; i < cases.size(); ++i) {
        const json & c = cases[i];
        const json got = itr_assemble(c.at("record"), c.at("predictions"));
        check_eq(t, std::string(section) + "[" + std::to_string(i) + " " +
                        (c.contains("name") ? c.at("name").get<std::string>() : std::to_string(i)) + "]",
                 got, c.at("expected"));
    }
}

void test_prepare_section(testing & t, const json & goldens) {
    const json & cases = goldens.at("prepare");
    for (size_t i = 0; i < cases.size(); ++i) {
        const json & c = cases[i];
        const std::string name = "prepare/" + c.at("name").get<std::string>();
        const rgb_bitmap img = load_rgb_b64(c.at("image_b64").get<std::string>());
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
        const itr_encoded out = itr_prepare(
            c.at("request_fields"), std::move(encoded), fn,
            (size_t) c.at("image_count").get<int64_t>(),
            c.at("has_documents").get<bool>(), img,
            (int) c.at("scale").get<int64_t>());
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
        std::cerr << "usage: test-image-table-rows <goldens.json> [filter-regex]\n"
                  << "goldens: tests/goldens/image-table-rows.json "
                     "(regenerate: tests/heuristics/gen_image_table_rows.py)\n";
        return 2;
    }
    if (argc > 2) {
        t.set_filter(argv[2]);
    }

    const json goldens = json::parse(read_file(argv[1]));

    t.test("runs",           [&](testing &) { test_runs_section(t, goldens, "runs"); });
    t.test("detect",         [&](testing &) { test_detect_section(t, goldens, "detect"); });
    t.test("views",          [&](testing &) { test_views_section(t, goldens); });
    t.test("assemble",       [&](testing &) { test_assemble_section(t, goldens, "assemble"); });
    t.test("prepare",        [&](testing &) { test_prepare_section(t, goldens); });
    t.test("fuzz_runs",      [&](testing &) { test_runs_section(t, goldens, "fuzz_runs"); });
    t.test("fuzz_assemble",  [&](testing &) { test_assemble_section(t, goldens, "fuzz_assemble"); });

    return t.summary();
}
