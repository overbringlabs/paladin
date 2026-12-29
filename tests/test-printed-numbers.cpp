// D7 ph1 golden replay for the printed_numbers port
// (tools/server/server-printed-numbers).
//
// Replays the battery recorded by the Python reference oracle:
//   python3 tests/heuristics/gen_printed_numbers.py --ref <clairic_runtime dir>
// writes tests/heuristics/printed-numbers.json (literal/property/lists
// matrices, the normalize + normalize_number pipelines, the prepare
// injection battery, the row contract, the predictions post-pass and a
// seeded differential fuzz); every case here deep-compares port output
// against the recorded reference output, including the reference
// exception class and message for error cases (ValidationError records
// the class alone - jsonschema's message text is implementation detail),
// and pins the int/float/bool/null type of every value via kind signatures
// so a 42 vs 42.0 drift fails even though numeric == would pass.
//
// usage: test-printed-numbers <goldens.json> [filter-regex]

#include "testing.h"

#include "server-printed-numbers.h"

#include <cstdlib>
#include <fstream>
#include <functional>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

std::string read_file(const char * path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        std::cerr << "test-printed-numbers: cannot open goldens: " << path << "\n";
        std::exit(2);
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

std::string clip(const std::string & s, size_t max_len = 60) {
    return s.size() <= max_len ? s : s.substr(0, max_len) + "...";
}

void check_eq(testing & t, const std::string & name, const json & got, const json & want) {
    ++t.assertions;
    if (got == want) {
        return;
    }
    ++t.failures;
    t.out << t.indent() << "JSON MISMATCH : " << name << "\n";
    t.out << t.indent() << "  got :  " << clip(got.dump_safe(), 400) << "\n";
    t.out << t.indent() << "  want: " << clip(want.dump_safe(), 400) << "\n";
}

// Python-side type signature (the generator records kind_sig of every
// expected value); the mirror below walks the port's json tree.
json kind_sig(const json & v) {
    if (v.is_null()) {
        return json("null");
    }
    if (v.is_boolean()) {
        return json("bool");
    }
    if (v.is_number_integer()) {
        return json("int");
    }
    if (v.is_number_float()) {
        return json("float");
    }
    if (v.is_string()) {
        return json("str");
    }
    if (v.is_array()) {
        json a = json::array();
        for (const auto & e : v) {
            a.push_back(kind_sig(e));
        }
        return a;
    }
    if (v.is_object()) {
        json o = json::object();
        for (const auto & entry : v.items()) {
            o[entry.key()] = kind_sig(entry.value());
        }
        return o;
    }
    return json("other");
}

void check_kinds(testing & t, const std::string & name, const json & got,
                 const json & want_kinds) {
    if (!want_kinds.is_null()) {  // an absent kind record is null
        check_eq(t, name + " kinds", kind_sig(got), want_kinds);
    }
}

json key_list(const json & obj) {
    json keys = json::array();
    for (const auto & entry : obj.items()) {
        keys.push_back(json(entry.key()));
    }
    return keys;
}

// One recorded case: "error_type" (with optional "error_message") expects
// the reference exception (class + message); otherwise the recorded value
// is expected. A plain std::exception where pn_error was expected (or vice
// versa) is a failure - the crash-equivalent paths are documented and
// never recorded.
void run_case(testing & t, const std::string & name, const json & c,
              const std::function<json()> & fn) {
    if (c.contains("error_type")) {
        ++t.assertions;
        const std::string want_type = c.at("error_type").get<std::string>();
        const bool has_msg = c.contains("error_message");
        const std::string want_msg =
            has_msg ? c.at("error_message").get<std::string>() : std::string();
        try {
            const json got = fn();
            ++t.failures;
            t.out << t.indent() << "EXPECTED ERROR : " << name << "\n";
            t.out << t.indent() << "  got : " << clip(got.dump_safe(), 300) << "\n";
            t.out << t.indent() << "  want: " << want_type
                  << (has_msg ? ": " + clip(want_msg, 300) : std::string()) << "\n";
        } catch (const pn_error & e) {
            if (e.type_name != want_type || (has_msg && std::string(e.what()) != want_msg)) {
                ++t.failures;
                t.out << t.indent() << "ERROR MISMATCH : " << name << "\n";
                t.out << t.indent() << "  got : " << e.type_name << ": "
                      << clip(e.what(), 300) << "\n";
                t.out << t.indent() << "  want: " << want_type
                      << (has_msg ? ": " + clip(want_msg, 300) : " (no message)") << "\n";
            }
        } catch (const std::exception & e) {
            ++t.failures;
            t.out << t.indent() << "WRONG EXCEPTION : " << name
                  << " threw non-pn_error: " << clip(e.what(), 300) << "\n";
        }
    } else {
        try {
            check_eq(t, name, fn(), c.at("expected"));
        } catch (const std::exception & e) {
            ++t.assertions;
            ++t.failures;
            t.out << t.indent() << "UNEXPECTED EXCEPTION : " << name << ": "
                  << clip(e.what(), 300) << "\n";
        }
    }
}

// kind pin on the success path (error cases carry no expected value).
template <typename Fn>
void check_success_kinds(testing & t, const std::string & name, const json & c,
                         Fn && fn) {
    if (!c.contains("error_type") && c.contains("expected_kinds")) {
        try {
            check_kinds(t, name, fn(), c.at("expected_kinds"));
        } catch (const std::exception & e) {
            ++t.assertions;
            ++t.failures;
            t.out << t.indent() << "KIND EXCEPTION : " << name << ": "
                  << clip(e.what(), 300) << "\n";
        }
    }
}

// ---------------------------------------------------------------- sections

void test_literal(testing & t, const json & goldens) {
    const json & cases = goldens.at("sections").at("literal");
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        const std::string name =
            "literal[" + std::to_string(k) + "] " +
            clip(c.at("spec").dump_safe(), 60);
        run_case(t, name, c,
                 [&]() -> json { return json(pn_literal(c.at("spec"))); });
        check_success_kinds(t, name, c,
                            [&]() -> json { return json(pn_literal(c.at("spec"))); });
    }
}

void test_payment_property(testing & t, const json & goldens) {
    const json & cases = goldens.at("sections").at("payment_property");
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        const std::string name =
            "payment_property[" + std::to_string(k) + "] " +
            clip(c.at("spec").dump_safe(), 60);
        // the port signals the reference's None with the empty string;
        // a property name is never empty.
        const auto fn = [&]() -> json {
            const std::string prop = pn_payment_property(c.at("spec"));
            return prop.empty() ? json() : json(prop);
        };
        run_case(t, name, c, fn);
        check_success_kinds(t, name, c, fn);
    }
}

void test_payment_lists(testing & t, const json & goldens) {
    const json & cases = goldens.at("sections").at("payment_lists");
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        const std::string name =
            "payment_lists[" + std::to_string(k) + "] " +
            clip(c.at("fields").dump_safe(), 60);
        const auto fn = [&]() -> json {
            json got = json::array();
            for (const auto & s : pn_payment_lists(c.at("fields"))) {
                got.push_back(json(s));
            }
            return got;
        };
        run_case(t, name, c, fn);
        check_success_kinds(t, name, c, fn);
    }
}

void test_value_pipeline(testing & t, const json & goldens, const char * section,
                         bool via_ar) {
    const json & cases = goldens.at("sections").at(section);
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        const std::string name =
            std::string(section) + "[" + std::to_string(k) + "] " +
            clip(c.at("value").dump_safe(), 30) + " " +
            clip(c.at("spec").dump_safe(), 30);
        const auto fn = [&]() -> json {
            return via_ar ? pn_normalize_number(c.at("value"), c.at("spec"))
                          : pn_normalize(c.at("value"), c.at("spec"));
        };
        run_case(t, name, c, fn);
        check_success_kinds(t, name, c, fn);
    }
}

void test_prepare(testing & t, const json & goldens) {
    const json & cases = goldens.at("sections").at("prepare");
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        const std::string name =
            "prepare[" + std::to_string(k) + "] " +
            clip(c.at("fields").dump_safe(), 60);
        const auto pr = pn_prepare(c.at("fields"), c.at("payment_rows"));
        check_eq(t, name + " fields", pr.first, c.at("expected_fields"));
        check_kinds(t, name + " fields", pr.first, c.at("expected_fields_kinds"));
        check_eq(t, name + " contracts", pr.second, c.at("expected_contracts"));
        check_kinds(t, name + " contracts", pr.second,
                    c.at("expected_contracts_kinds"));
    }
}

void test_normalize_row(testing & t, const json & goldens) {
    const json & cases = goldens.at("sections").at("normalize_row");
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        const std::string name =
            "normalize_row[" + std::to_string(k) + "] " +
            clip(c.at("name").get<std::string>(), 30);
        const auto fn = [&]() -> json {
            return pn_normalize_row(c.at("raw"), c.at("contract"),
                                    c.at("record"),
                                    c.at("name").get<std::string>());
        };
        run_case(t, name, c, fn);
        check_success_kinds(t, name, c, fn);
    }
}

void test_predictions(testing & t, const json & goldens) {
    const json & cases = goldens.at("sections").at("predictions");
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        const std::string name =
            "predictions[" + std::to_string(k) + "] " +
            clip(c.at("record").dump_safe(), 60);
        const json got =
            pn_normalize_predictions(c.at("record"), c.at("predictions"));
        check_eq(t, name, got, c.at("expected"));
        check_kinds(t, name, got, c.at("expected_kinds"));
        // update() key order: existing keys replaced in place, missing
        // keys appended - pinned against the reference's dict order.
        check_eq(t, name + " keys", key_list(got), c.at("expected_keys"));
    }
}

void test_fuzz(testing & t, const json & goldens) {
    const json & cases = goldens.at("sections").at("fuzz");
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        const std::string name = c.at("name").get<std::string>();
        const auto pr = pn_prepare(c.at("fields"), c.at("payment_rows"));
        check_eq(t, name + " fields", pr.first, c.at("expected_fields"));
        check_kinds(t, name + " fields", pr.first, c.at("expected_fields_kinds"));
        check_eq(t, name + " contracts", pr.second, c.at("expected_contracts"));
        check_kinds(t, name + " contracts", pr.second,
                    c.at("expected_contracts_kinds"));
        const json got =
            pn_normalize_predictions(c.at("record"), c.at("predictions"));
        check_eq(t, name + " predictions", got, c.at("expected"));
        check_kinds(t, name + " predictions", got, c.at("expected_kinds"));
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
        std::cerr << "usage: test-printed-numbers <goldens.json> [filter-regex]\n"
                  << "goldens: tests/heuristics/printed-numbers.json "
                     "(regenerate: tests/heuristics/gen_printed_numbers.py)\n";
        return 2;
    }
    if (argc > 2) {
        t.set_filter(argv[2]);
    }

    const json goldens = json::parse(read_file(argv[1]));

    t.test("literal",          [&](testing &) { test_literal(t, goldens); });
    t.test("payment_property", [&](testing &) { test_payment_property(t, goldens); });
    t.test("payment_lists",    [&](testing &) { test_payment_lists(t, goldens); });
    t.test("normalize",        [&](testing &) { test_value_pipeline(t, goldens, "normalize", false); });
    t.test("normalize_number", [&](testing &) { test_value_pipeline(t, goldens, "normalize_number", true); });
    t.test("prepare",          [&](testing &) { test_prepare(t, goldens); });
    t.test("normalize_row",    [&](testing &) { test_normalize_row(t, goldens); });
    t.test("predictions",      [&](testing &) { test_predictions(t, goldens); });
    t.test("fuzz",             [&](testing &) { test_fuzz(t, goldens); });

    return t.summary();
}
