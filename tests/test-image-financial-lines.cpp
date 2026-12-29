// D7 ph2 S11f Cluster B segment 3 golden replay for the image_financial_lines
// port (tools/server/server-image-financial-lines).
//
// Replays the battery recorded by the Python reference oracle:
//   python3 tests/heuristics/gen_image_financial_lines.py --ref <clairic_runtime dir>
// writes tests/goldens/image-financial-lines.json (role/scope/parse/bands/
// prepare/assemble + seeded differential fuzz); every case here deep-compares
// port output against the recorded reference output, type-strictly (the
// test-image-table-rows.cpp contract: Python int-vs-float distinctions are
// part of the contract).
//
// Error domains: cases whose reference run raised record expected_error
// (the Python exception name) + expected_error_port (the port's
// crash-equivalent token, PORT_ERROR_MAP in the generator: identity for
// KeyError/ValueError/TypeError, std::logic_error for the reference's
// StopIteration). The port re-raises the KeyError family as
// common_json_error, the parse/score-gate ValueError/TypeError as pn_error
// (type_name verbatim), and the two documented crash domains as
// std::logic_error. Catch order matters: pn_error derives from
// std::invalid_argument, which IS a std::logic_error.
//
// Image fixtures are base64 PNGs in the golden; decoding goes through the
// library's own stb PNG path (lossless) + alpha-over-white (identity for the
// opaque RGB fixtures), and every bands case re-checks the recorded raw-RGB
// sha256 (fixture drift gate, the vision-battery pattern). The prepare
// section replays the deterministic stub encode documented in
// server-image-table-rows.h (the financial-line row calls pass
// image_views = (view,): the call log records ONE view entry per row encode
// - the 2x bicubic row crop - and null views for the gate encodes).
//
// usage: test-image-financial-lines <goldens.json> [filter-regex]

#include "testing.h"

#include "server-image-financial-lines.h"
#include "server-printed-numbers.h"

#include "hash/hash.h"
#include "mtmd-vision.h"
#include "mtmd-vision-pixels.h"

#include <cstdlib>
#include <fstream>
#include <functional>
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
        std::cerr << "test-image-financial-lines: cannot open goldens: " << path << "\n";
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

// ------------------------------------------------------------- error domains
// The port's crash-equivalent tokens (the generator's PORT_ERROR_MAP).
// pn_error : std::invalid_argument IS-A std::logic_error - catch order
// below is load-bearing.
struct run_result {
    bool        threw = false;
    std::string token;
    json        got;
};

template <typename F>
run_result run_catch(F && fn) {
    run_result r;
    try {
        r.got = fn();
    } catch (const common_json_error &) {
        r.threw = true;
        r.token = "KeyError";
    } catch (const pn_error & err) {
        r.threw = true;
        r.token = err.type_name;
    } catch (const std::logic_error &) {
        r.threw = true;
        r.token = "logic_error";
    }
    return r;
}

// One golden case: expected_error_port present -> the port must raise with
// exactly that token; otherwise deep-compare the returned value.
void check_case(testing & t, const std::string & name, const json & c,
                const std::function<json()> & fn) {
    const run_result r = run_catch(fn);
    if (c.contains("expected_error_port")) {
        ++t.assertions;
        const std::string want = c.at("expected_error_port").get<std::string>();
        if (!r.threw || r.token != want) {
            ++t.failures;
            t.out << t.indent() << "ERROR MISMATCH : " << name << "\n";
            t.out << t.indent() << "  got : " << (r.threw ? r.token : std::string("(no exception)"))
                  << "\n  want: " << want << "\n";
        }
        return;
    }
    check_eq(t, name,
             r.threw ? json(std::string("<throw ") + r.token + ">") : r.got,
             c.at("expected"));
}

// ------------------------------------------------------------ image fixtures
// base64 PNG -> rgb_bitmap through the library decoders (the vision-battery
// path; fixtures are opaque RGB PNGs, so alpha-over-white is the identity).
rgb_bitmap load_rgb_b64(const std::string & b64) {
    std::vector<uint8_t> data;
    if (!clair_vision::strict_b64_decode(b64, data)) {
        std::cerr << "test-image-financial-lines: golden base64 failed strict decode\n";
        std::exit(2);
    }
    int w = 0, h = 0;
    std::vector<uint8_t> rgba;
    std::string fmt;
    if (!clair_vision::decode_image_rgba("image/png", data.data(), data.size(), w, h, rgba, fmt)) {
        std::cerr << "test-image-financial-lines: golden PNG decode failed\n";
        std::exit(2);
    }
    rgb_bitmap out;
    clair_pix::alpha_over_white(rgba.data(), w, h, out);
    return out;
}

std::string sha256_rgb(const rgb_bitmap & b) {
    return hash_sha256_hex(b.pixels.data(), b.pixels.size());
}

json rows_to_json(const std::vector<std::pair<int, int>> & rows) {
    json out = json::array();
    for (const auto & [a, b] : rows) {
        json pair = json::array();
        pair.push_back(a);
        pair.push_back(b);
        out.push_back(pair);
    }
    return out;
}

// ---------------------------------------------------------------- stub encode
// The deterministic stub both Cluster B batteries replay (server-image-
// table-rows.h contract): one task per field in insertion order, fixed ids
// [7, 8], payload {"stub_payload": name}, _cache_salt over a per-run call
// counter. The financial-line row encodes pass one view entry (the 2x
// bicubic row crop); the gate encodes pass null views.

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

void test_role_section(testing & t, const json & goldens, const char * section) {
    const json & cases = goldens.at(section);
    for (size_t i = 0; i < cases.size(); ++i) {
        const json & c = cases[i];
        const std::string name = std::string(section) + "/" +
            (c.contains("name") ? c.at("name").get<std::string>() : std::to_string(i));
        check_case(t, name, c, [&]() { return json(ifl_role(c.at("input").get<std::string>())); });
    }
}

void test_scope_section(testing & t, const json & goldens, const char * section) {
    const json & cases = goldens.at(section);
    for (size_t i = 0; i < cases.size(); ++i) {
        const json & c = cases[i];
        const std::string name = std::string(section) + "/" +
            (c.contains("name") ? c.at("name").get<std::string>() : std::to_string(i));
        check_case(t, name, c, [&]() {
            const std::optional<std::string> kind = ifl_scope(c.at("input"));
            return kind ? json(*kind) : json(nullptr);
        });
    }
}

void test_parse_section(testing & t, const json & goldens, const char * section) {
    const json & cases = goldens.at(section);
    for (size_t i = 0; i < cases.size(); ++i) {
        const json & c = cases[i];
        const std::string name = std::string(section) + "/" +
            (c.contains("name") ? c.at("name").get<std::string>() : std::to_string(i));
        check_case(t, name, c, [&]() {
            const auto parsed = ifl_parse(c.at("input"));
            if (!parsed) {
                return json(nullptr);
            }
            json out = json::array();
            out.push_back(json(parsed->first));
            out.push_back(parsed->second);
            return out;
        });
    }
}

void test_bands_section(testing & t, const json & goldens) {
    const json & cases = goldens.at("bands");
    for (size_t i = 0; i < cases.size(); ++i) {
        const json & c = cases[i];
        const std::string name = "bands/" + c.at("name").get<std::string>();
        const rgb_bitmap img = load_rgb_b64(c.at("input_b64").get<std::string>());
        // fixture drift gate: decoded raw RGB must hash to the recorded sha
        check_eq(t, name + ":input sha256", json(sha256_rgb(img)), c.at("input_sha256"));
        check_eq(t, name + ":dims", json(img.width), c.at("width"));
        check_eq(t, name + ":dims", json(img.height), c.at("height"));
        const std::optional<std::vector<std::pair<int, int>>> rows = ifl_bands(img);
        json got;
        if (!rows) {
            got = json(nullptr);
        } else {
            got = rows_to_json(*rows);
        }
        check_eq(t, name, got, c.at("expected"));
    }
}

void test_prepare_section(testing & t, const json & goldens, const char * section) {
    const json & cases = goldens.at(section);
    for (size_t i = 0; i < cases.size(); ++i) {
        const json & c = cases[i];
        const std::string name = std::string(section) + "/" + c.at("name").get<std::string>();
        // The image is resolved once per case (the passthrough branches never
        // read it; prepare fixtures record no per-case sha).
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
        run_result r = run_catch([&]() -> json {
            const itr_encoded out = ifl_prepare(
                c.at("request_fields"), std::move(encoded), fn,
                (size_t) c.at("image_count").get<int64_t>(),
                c.at("has_documents").get<bool>(), img);
            json got = json::object();
            got["record"]   = out.record;
            got["tasks"]    = out.tasks;
            got["call_log"] = st.calls;
            return got;
        });
        if (c.contains("expected_error_port")) {
            ++t.assertions;
            const std::string want = c.at("expected_error_port").get<std::string>();
            if (!r.threw || r.token != want) {
                ++t.failures;
                t.out << t.indent() << "ERROR MISMATCH : " << name << "\n";
                t.out << t.indent() << "  got : "
                      << (r.threw ? r.token : std::string("(no exception)"))
                      << "\n  want: " << want << "\n";
            }
            continue;
        }
        ++t.assertions;
        if (r.threw) {
            ++t.failures;
            t.out << t.indent() << "UNEXPECTED THROW : " << name << " : " << r.token << "\n";
            continue;
        }
        const json & got = r.got;
        check_eq(t, name + ":record", got.at("record"), c.at("expected_record"));
        check_eq(t, name + ":tasks", got.at("tasks"), c.at("expected_tasks"));
        check_eq(t, name + ":call_log", got.at("call_log"), c.at("call_log"));
    }
}

void test_assemble_section(testing & t, const json & goldens, const char * section) {
    const json & cases = goldens.at(section);
    for (size_t i = 0; i < cases.size(); ++i) {
        const json & c = cases[i];
        const std::string name = std::string(section) + "/" +
            (c.contains("name") ? c.at("name").get<std::string>() : std::to_string(i));
        // curated cases hold record/predictions at the top level; the fuzz
        // cases nest them under "input".
        const bool nested = c.contains("input");
        check_case(t, name, c, [&]() {
            return ifl_assemble(nested ? c.at("input").at("record") : c.at("record"),
                                nested ? c.at("input").at("predictions")
                                       : c.at("predictions"));
        });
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
        std::cerr << "usage: test-image-financial-lines <goldens.json> [filter-regex]\n";
        return 2;
    }
    if (argc > 2) {
        t.set_filter(argv[2]);
    }

    const json goldens = json::parse(read_file(argv[1]));

    t.test("role",          [&](testing &) { test_role_section(t, goldens, "role"); });
    t.test("scope",         [&](testing &) { test_scope_section(t, goldens, "scope"); });
    t.test("parse",         [&](testing &) { test_parse_section(t, goldens, "parse"); });
    t.test("bands",         [&](testing &) { test_bands_section(t, goldens); });
    t.test("prepare",       [&](testing &) { test_prepare_section(t, goldens, "prepare"); });
    t.test("assemble",      [&](testing &) { test_assemble_section(t, goldens, "assemble"); });
    t.test("fuzz_role",     [&](testing &) { test_role_section(t, goldens, "fuzz_role"); });
    t.test("fuzz_scope",    [&](testing &) { test_scope_section(t, goldens, "fuzz_scope"); });
    t.test("fuzz_parse",    [&](testing &) { test_parse_section(t, goldens, "fuzz_parse"); });
    t.test("fuzz_assemble", [&](testing &) { test_assemble_section(t, goldens, "fuzz_assemble"); });

    return t.summary();
}