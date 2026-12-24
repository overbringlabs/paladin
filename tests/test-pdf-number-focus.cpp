// D7 ph3 S11 Cluster C golden battery for the pdf_number_focus port
// (tools/server/server-pdf-number-focus).
//
// The reference (clairic_runtime/pdf_number_focus.py) imports stdlib + the
// package's own grounding/image_focus (both pure), so
// tests/heuristics/gen_pdf_number_focus.py runs it directly on local
// python3.10 and records the whole surface: the _page_scoped corpus
// (page-scope matches gated on clean prefixes, Python $ semantics) and
// the prepare orchestration replayed with the deterministic stub encode
// (the table_rows/identifier contract EXTENDED with typed/eos + violation
// flags for the two ValueError paths and the dropped-task set mismatch).
//
// Fixtures are lossless RGB PNGs in the golden; decoding goes through the
// library decoders (the vision-battery path), so the battery's bitmaps
// carry pixels identical to the generator's PIL arrays - the focus
// transform gate and the view descriptors agree across languages. The
// fixtures are opaque RGB, so alpha-over-white is the identity.
//
// Strictness: strict_eq type-strict deep equality (the test-image-table-rows
// contract) on every returned record/tasks/passthrough/call_log; raise
// cases compare the port token (run_catch; pn_error before logic_error -
// catch order is load-bearing) + the exact message for ValueError.
//
#include "testing.h"

#include "server-pdf-number-focus.h"

#include "server-printed-numbers.h"
#include "test-vision-common.h"
#include <iostream>
#include <string>
#include <vector>

using json = common_json;
using clair_vision::rgb_bitmap;

namespace {

std::string clip(const std::string & s, size_t max_len = 60) {
    return s.size() <= max_len ? s : s.substr(0, max_len) + "...";
}

// Type-strict deep equality (the test-image-table-rows.cpp contract):
// numbers compare int-vs-int / float-vs-float only; bool is its own type;
// objects compare by key membership (Python dict equality ignores order).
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

void check_bool(testing & t, const std::string & name, bool got, bool want) {
    ++t.assertions;
    if (got == want) {
        return;
    }
    ++t.failures;
    t.out << t.indent() << "BOOL MISMATCH : " << name << " got "
          << (got ? "true" : "false") << " want " << (want ? "true" : "false")
          << "\n";
}

// base64 PNG -> rgb_bitmap through the library decoders (the identifier
// battery's path; the generator's fixtures are opaque RGB PNGs).
rgb_bitmap load_rgb_b64(const std::string & b64) {
    std::vector<uint8_t> data;
    if (!clair_vision::strict_b64_decode(b64, data)) {
        std::cerr << "test-pdf-number-focus: golden base64 failed strict decode\n";
        std::exit(2);
    }
    int w = 0, h = 0;
    std::vector<uint8_t> rgba;
    std::string fmt;
    if (!clair_vision::decode_image_rgba("image/png", data.data(), data.size(),
                                         w, h, rgba, fmt)) {
        std::cerr << "test-pdf-number-focus: golden PNG decode failed\n";
        std::exit(2);
    }
    rgb_bitmap out;
    clair_pix::alpha_over_white(rgba.data(), w, h, out);
    return out;
}

// ------------------------------------------------------------- error domains
// The port's crash-equivalent tokens (the generator's PORT_ERROR_MAP):
// pn_error : std::invalid_argument IS-A std::logic_error - catch order
// below is load-bearing.
struct run_result {
    bool        threw = false;
    std::string token;
    std::string message;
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
        r.message = err.what();
    } catch (const std::logic_error & err) {
        r.threw = true;
        r.token = "logic_error";
        (void) err;
    }
    return r;
}

// ---------------------------------------------------------------- stub encode
// The deterministic stub both sides replay (generator contract in the
// docstring; EXTENDED: the child return carries typed/eos for the scalar
// AR contract check + the scenario violation flags).
struct stub_state {
    int                salts = 0;
    std::vector<json>  calls;
    std::string        violation;   // "" | "typed" | "eos" | "drop_task"
    json               echo_eos = json(nullptr);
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
    if (st.violation == "drop_task" && !tasks.empty()) {
        json trimmed = json::array();
        for (size_t i = 0; i + 1 < tasks.size(); ++i) {
            trimmed.push_back(tasks[i]);
        }
        tasks = std::move(trimmed);
    }
    json child_record = json::object();
    child_record["fields"]          = std::move(child_fields);
    child_record["_ar_constraints"] = std::move(child_constraints);
    child_record["_cache_salt"] =
        "stub-salt-" + std::to_string(st.salts);
    json typed = json(nullptr);
    if (st.violation == "typed") {
        typed = json(0);
    }
    json eos = st.echo_eos;
    if (st.violation == "eos") {
        eos = json("wrong-eos");
    }
    json out = json::object();
    out["record"] = std::move(child_record);
    out["tasks"]  = std::move(tasks);
    out["typed"]  = std::move(typed);
    out["eos"]    = std::move(eos);
    return out;
}

// ---------------------------------------------------------------- sections

void test_page_scope_section(testing & t, const json & goldens) {
    const json & cases = goldens.at("page_scope");
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases[k];
        const std::string name =
            "page-scope/" + c.at("name").get<std::string>();
        check_bool(t, name, pnf_page_scoped(c.at("value")),
                   c.at("expected").get<bool>());
    }
}

void test_prepare_section(testing & t, const json & goldens) {
    const json & cases = goldens.at("prepare");
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases[k];
        const std::string name =
            "prepare/" + c.at("name").get<std::string>();

        // The caller-resolved originals (record["_original_images"]; the
        // golden's record never carries them).
        std::vector<rgb_bitmap> originals;
        for (const json & v : c.at("originals_b64")) {
            originals.push_back(load_rgb_b64(v.get<std::string>()));
        }

        itr_encoded encoded;
        encoded.record    = c.at("record");
        encoded.forecasts = c.at("seed_forecasts");
        encoded.tasks     = c.at("seed_tasks");
        encoded.typed     = c.at("seed_typed");
        encoded.eos       = c.at("seed_eos");

        stub_state st;
        st.violation = c.at("stub_violation").is_null()
                           ? std::string()
                           : c.at("stub_violation").get<std::string>();
        st.echo_eos = c.at("seed_eos");
        itr_encode_fn fn = [&st](const json & fields, const json & options,
                                 const std::vector<clair_vision::rgb_bitmap> * views) {
            return stub_encode(fields, options, views, st);
        };

        const run_result r = run_catch([&]() -> json {
            const itr_encoded out = pnf_prepare(
                c.at("request_fields"), encoded, fn,
                c.at("enabled").get<bool>(),
                static_cast<size_t>(c.at("image_count").get<int64_t>()),
                c.at("has_documents").get<bool>(), originals);
            json bundle = json::object();
            bundle["record"]     = out.record;
            bundle["tasks"]      = out.tasks;
            bundle["forecasts"]  = out.forecasts;
            bundle["typed"]      = out.typed;
            bundle["eos"]        = out.eos;
            return bundle;
        });

        if (c.contains("expected_error_port")) {
            const std::string want_port =
                c.at("expected_error_port").get<std::string>();
            ++t.assertions;
            if (!r.threw || r.token != want_port) {
                ++t.failures;
                t.out << t.indent() << "RAISE MISMATCH : " << name << "\n";
                t.out << t.indent() << "  got :  threw=" << (r.threw ? "true" : "false")
                      << " token=" << r.token << "\n";
                t.out << t.indent() << "  want: threw=true token=" << want_port
                      << "\n";
                continue;
            }
            if (c.contains("expected_error_message")) {
                check_eq(t, name + ":message", json(r.message),
                         c.at("expected_error_message"));
            }
            continue;
        }

        if (r.threw) {
            ++t.failures;
            t.out << t.indent() << "UNEXPECTED RAISE : " << name << " token="
                  << r.token << " message=" << clip(r.message, 120) << "\n";
            continue;
        }
        check_eq(t, name + ":record", r.got.at("record"),
                 c.at("expected_record"));
        check_eq(t, name + ":tasks", r.got.at("tasks"),
                 c.at("expected_tasks"));
        check_eq(t, name + ":forecasts", r.got.at("forecasts"),
                 c.at("expected_forecasts"));
        check_eq(t, name + ":typed", r.got.at("typed"),
                 c.at("expected_typed"));
        check_eq(t, name + ":eos", r.got.at("eos"), c.at("expected_eos"));
        check_eq(t, name + ":call_log", json(st.calls), c.at("call_log"));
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
        std::cerr
            << "usage: test-pdf-number-focus <goldens.json> [filter-regex]\n";
        return 2;
    }
    if (argc > 2) {
        t.set_filter(argv[2]);
    }

    const json goldens =
        json::parse(vision_test::read_file_bytes(argv[1]));

    t.test("pdf-number-focus/page-scope",
           [&](testing &) { test_page_scope_section(t, goldens); });
    t.test("pdf-number-focus/prepare",
           [&](testing &) { test_prepare_section(t, goldens); });

    return t.summary();
}