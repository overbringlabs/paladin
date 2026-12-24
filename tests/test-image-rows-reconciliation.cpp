// D7 ph2 S11f Cluster B segment-4 reconciliation golden replay for the
// image_rows full-entry surface port (tools/server/server-image-rows).
//
//   python3 tests/heuristics/gen_image_rows_reconciliation.py --ref
//       <clairic_runtime dir>
// writes tests/goldens/image-rows-reconciliation.json (prepare /
// instruction / shared_description_instruction / output_limit / assemble
// against the d20135d6d0 surface + seeded output_limit fuzz); every case
// deep-compares port output against the recorded reference output.
// The selection battery (test-image-rows-selection.cpp + its golden)
// covers _words/_assignment/_select and stays byte-identical - this file
// adds no duplication.
//
// usage: test-image-rows-reconciliation <goldens.json> [filter-regex]

#include "testing.h"

#include "server-image-rows.h"

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iostream>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

std::string read_file(const char * path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        std::cerr << "test-image-rows-reconciliation: cannot open goldens: "
                  << path << "\n";
        std::exit(2);
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

std::string clip(const std::string & s, size_t max_len = 60) {
    return s.size() <= max_len ? s : s.substr(0, max_len) + "...";
}

// Type-strict deep equality (the test-image-financial-lines.cpp contract):
// numbers compare int-vs-int / float-vs-float only (the operand-leak
// cases pin int 0 / None / False distinctly); bool is its own type;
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
    t.out << t.indent() << "  want:  " << clip(want.dump_safe(), 400) << "\n";
}

// ------------------------------------------------------------- error domains
// The port's crash-equivalent tokens (the generator's PORT_ERROR_MAP):
// common_json_error is the reference's KeyError; the reference's
// TypeError/AttributeError crash boundaries land as std::logic_error.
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
            t.out << t.indent()
                  << "  got : " << (r.threw ? r.token : std::string("(no exception)"))
                  << "\n  want: " << want << "\n";
        }
        return;
    }
    check_eq(t, name,
             r.threw ? json(std::string("<throw ") + r.token + ">") : r.got,
             c.at("expected"));
}

// ------------------------------------------------------------- schema stub
// The deterministic schema callable the generator threads into
// instruction()/shared_description_instruction(): {"stub_schema": true,
// "spec_keys": sorted keys}. Case spec keys are ASCII (golden meta
// stub_schema note): std::sort on std::string is byte-wise = codepoint
// order, and the nlohmann ordered_map dump preserves insertion order, so
// the compact dumps stay byte-identical between the two sides.
json stub_schema(const json & spec) {
    std::vector<std::string> keys;
    for (auto it = spec.begin(); it != spec.end(); ++it) {
        keys.push_back(it.key());
    }
    std::sort(keys.begin(), keys.end());
    json out = json::object();
    out["stub_schema"] = true;
    out["spec_keys"] = std::move(keys);
    return out;
}

// ------------------------------------------------------------- sections

// prepare-shaped cases: {"record", "has_media", "share_description",
// "expected" | "expected_error_port"}.
void test_prepare_section(testing & t, const json & goldens,
                          const char * section) {
    const json & cases = goldens.at("sections").at(section);
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        const std::string name =
            std::string(section) + "[" + std::to_string(k) + "] " +
            clip(c.at("name").get<std::string>(), 40);
        check_case(t, name, c, [&]() -> json {
            json record = c.at("record"); // deep copy: prepare mutates
            return image_rows_prepare(std::move(record),
                                      c.at("has_media").get<bool>(),
                                      c.at("share_description").get<bool>());
        });
    }
}

// instruction-shaped cases: {"record", "field", "expected" | token}.
void test_instruction_section(testing & t, const json & goldens,
                              const char * section) {
    const json & cases = goldens.at("sections").at(section);
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        const std::string name =
            std::string(section) + "[" + std::to_string(k) + "] " +
            clip(c.at("name").get<std::string>(), 40);
        check_case(t, name, c, [&]() -> json {
            const std::optional<std::string> r = image_rows_instruction(
                c.at("record"), c.at("field").get<std::string>(), stub_schema);
            return r ? json(*r) : json(nullptr);
        });
    }
}

// shared-shaped cases: {"record", "field", "expected" | token}.
void test_shared_section(testing & t, const json & goldens,
                         const char * section) {
    const json & cases = goldens.at("sections").at(section);
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        const std::string name =
            std::string(section) + "[" + std::to_string(k) + "] " +
            clip(c.at("name").get<std::string>(), 40);
        check_case(t, name, c, [&]() -> json {
            const std::optional<std::string> r =
                image_rows_shared_description_instruction(
                    c.at("record"), c.at("field").get<std::string>(),
                    stub_schema);
            return r ? json(*r) : json(nullptr);
        });
    }
}

// output_limit-shaped cases: {"record", "field", "length", "max_input",
// "expected" | token}.
void test_output_limit_section(testing & t, const json & goldens,
                               const char * section) {
    const json & cases = goldens.at("sections").at(section);
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        const std::string name =
            std::string(section) + "[" + std::to_string(k) + "] " +
            clip(c.at("name").get<std::string>(), 40);
        check_case(t, name, c, [&]() -> json {
            return json(image_rows_output_limit(
                c.at("record"), c.at("field").get<std::string>(),
                c.at("length").get<int64_t>(), c.at("max_input").get<int64_t>()));
        });
    }
}

// assemble-shaped cases: {"record", "predictions", "expected" | token}.
void test_assemble_section(testing & t, const json & goldens,
                           const char * section) {
    const json & cases = goldens.at("sections").at(section);
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        const std::string name =
            std::string(section) + "[" + std::to_string(k) + "] " +
            clip(c.at("name").get<std::string>(), 40);
        check_case(t, name, c,
                   [&]() -> json {
                       return image_rows_assemble(c.at("record"),
                                                  c.at("predictions"));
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
        std::cerr << "usage: test-image-rows-reconciliation <goldens.json> "
                     "[filter-regex]\n"
                  << "goldens: tests/goldens/image-rows-reconciliation.json "
                     "(regenerate: "
                     "tests/heuristics/gen_image_rows_reconciliation.py)\n";
        return 2;
    }
    if (argc > 2) {
        t.set_filter(argv[2]);
    }

    const json goldens = json::parse(read_file(argv[1]));

    t.test("prepare",                [&](testing &) { test_prepare_section(t, goldens, "prepare"); });
    t.test("instruction",            [&](testing &) { test_instruction_section(t, goldens, "instruction"); });
    t.test("shared",                 [&](testing &) { test_shared_section(t, goldens, "shared"); });
    t.test("output_limit",           [&](testing &) { test_output_limit_section(t, goldens, "output_limit"); });
    t.test("assemble",               [&](testing &) { test_assemble_section(t, goldens, "assemble"); });
    t.test("spec_child_type_nonstr", [&](testing &) { test_assemble_section(t, goldens, "spec_child_type_nonstr"); });
    t.test("fuzz_output_limit",      [&](testing &) { test_output_limit_section(t, goldens, "fuzz_output_limit"); });

    return t.summary();
}
