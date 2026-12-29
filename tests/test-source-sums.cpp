// D7 ph1 golden replay for the source_sums port
// (tools/server/server-source-sums).
//
// Replays the battery recorded by the Python reference oracle:
//   python3 tests/heuristics/gen_source_sums.py --ref <clairic_runtime dir>
// writes tests/heuristics/source-sums.json (structured gates + candidate
// scans + grammar/prepare/validate matrices + seeded fuzz); every case
// deep-compares port output against the recorded reference output. JSON
// comparisons are type-strict (Python int vs float distinctions pin the
// normalize value types the == operator would otherwise fold).
//
// usage: test-source-sums <goldens.json> [filter-regex]

#include "testing.h"

#include "server-source-sums.h"

#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

// Same-type alias redeclaration is legal when server-common.h is also included.
using json = common_json;

namespace {

std::string read_file(const char * path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        std::cerr << "test-source-sums: cannot open goldens: " << path << "\n";
        std::exit(2);
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

std::string clip(const std::string & s, size_t max_len = 60) {
    return s.size() <= max_len ? s : s.substr(0, max_len) + "...";
}

std::string case_name(const json & c, size_t k, const char * section) {
    std::string name = std::string(section) + "[" + std::to_string(k) + "] ";
    if (c.contains("name") && c.at("name").is_string()) {
        name += c.at("name").get<std::string>();
    } else {
        name += clip(c.contains("record") ? c.at("record").dump_safe()
                                          : c.at("input").dump_safe(),
                     60);
    }
    return name;
}

// Type-strict deep equality: common_json's == folds int/float (nlohmann
// numeric promotion); Python's json distinguishes 17 from 17.0 and the
// normalize value types are part of the contract.
bool strict_eq(const json & a, const json & b) {
    if (a.is_null() != b.is_null() || a.is_boolean() != b.is_boolean() ||
        a.is_string() != b.is_string() || a.is_object() != b.is_object() ||
        a.is_array() != b.is_array()) {
        return false;
    }
    if (a.is_number()) {
        if (!b.is_number() || a.is_number_integer() != b.is_number_integer() ||
            a.is_number_float() != b.is_number_float()) {
            return false;
        }
    }
    if (a.is_object()) {
        if (a.size() != b.size()) {
            return false;
        }
        for (const auto & [key, val] : a.items()) {
            if (!b.contains(key) || !strict_eq(val, b.at(key))) {
                return false;
            }
        }
        return true;
    }
    if (a.is_array()) {
        if (a.size() != b.size()) {
            return false;
        }
        for (size_t i = 0; i < a.size(); ++i) {
            if (!strict_eq(a.at(i), b.at(i))) {
                return false;
            }
        }
        return true;
    }
    return a == b;
}

void check_eq(testing & t, const std::string & name, const json & got, const json & want) {
    ++t.assertions;
    if (strict_eq(got, want)) {
        return;
    }
    ++t.failures;
    t.out << t.indent() << "JSON MISMATCH : " << name << "\n";
    t.out << t.indent() << "  got :  " << clip(got.dump_safe(), 400) << "\n";
    t.out << t.indent() << "  want:  " << clip(want.dump_safe(), 400) << "\n";
}

void check_bool(testing & t, const std::string & name, bool got, const json & want) {
    ++t.assertions;
    if (got == (want.is_boolean() && want.get<bool>())) {
        return;
    }
    ++t.failures;
    t.out << t.indent() << "BOOL MISMATCH : " << name << " got=" << got
          << " want=" << want.dump_safe() << "\n";
}

void check_str(testing & t, const std::string & name, const std::string & got,
               const std::string & want) {
    ++t.assertions;
    if (got == want) {
        return;
    }
    ++t.failures;
    t.out << t.indent() << "STRING MISMATCH : " << name << "\n";
    t.out << t.indent() << "  got :  " << clip(got, 400) << "\n";
    t.out << t.indent() << "  want:  " << clip(want, 400) << "\n";
}

// {"record", "has_media", "expected": bool}
void test_eligible_section(testing & t, const json & goldens, const char * section) {
    const json & cases = goldens.at("sections").at(section);
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        check_bool(t, case_name(c, k, section),
                   server_source_sums::eligible(c.at("record"), "amount",
                                                c.at("has_media").get<bool>()),
                   c.at("expected"));
    }
}

// {"input", "expected": list | null}
void test_candidates_section(testing & t, const json & goldens, const char * section) {
    const json & cases = goldens.at("sections").at(section);
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        check_eq(t, case_name(c, k, section),
                 server_source_sums::source_candidates(c.at("input").get<std::string>()),
                 c.at("expected"));
    }
}

// {"ids": [str], "expected": str} - the generator feeds bare id lists.
void test_grammar_section(testing & t, const json & goldens) {
    const json & cases = goldens.at("sections").at("grammar");
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        json candidates = json::array();
        for (const auto & id : c.at("ids")) {
            json item = json::object();
            item["id"] = id;
            candidates.push_back(item);
        }
        check_str(t, case_name(c, k, "grammar"),
                  server_source_sums::grammar(candidates),
                  c.at("expected").get<std::string>());
    }
}

// {"record", "field", "has_media", "expected": task | null}
void test_prepare_section(testing & t, const json & goldens, const char * section) {
    const json & cases = goldens.at("sections").at(section);
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        check_eq(t, case_name(c, k, section),
                 server_source_sums::prepare_task(c.at("record"),
                                                  c.at("field").get<std::string>(),
                                                  c.at("has_media").get<bool>()),
                 c.at("expected"));
    }
}

// {"task", "raw", "complete", "expected"}
void test_validate_section(testing & t, const json & goldens, const char * section) {
    const json & cases = goldens.at("sections").at(section);
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        check_eq(t, case_name(c, k, section),
                 server_source_sums::validate_result(c.at("task"),
                                                     c.at("raw").get<std::string>(),
                                                     c.at("complete").get<bool>()),
                 c.at("expected"));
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
        std::cerr << "usage: test-source-sums <goldens.json> [filter-regex]\n"
                  << "goldens: tests/heuristics/source-sums.json "
                     "(regenerate: tests/heuristics/gen_source_sums.py)\n";
        return 2;
    }
    if (argc > 2) {
        t.set_filter(argv[2]);
    }

    const json goldens = json::parse(read_file(argv[1]));

    t.test("eligible",           [&](testing &) { test_eligible_section(t, goldens, "eligible"); });
    t.test("candidates",         [&](testing &) { test_candidates_section(t, goldens, "candidates"); });
    t.test("grammar",            [&](testing &) { test_grammar_section(t, goldens); });
    t.test("prepare",            [&](testing &) { test_prepare_section(t, goldens, "prepare"); });
    t.test("validate",           [&](testing &) { test_validate_section(t, goldens, "validate"); });
    t.test("fuzz_sources",       [&](testing &) { test_candidates_section(t, goldens, "fuzz_sources"); });
    t.test("fuzz_prepare",       [&](testing &) { test_prepare_section(t, goldens, "fuzz_prepare"); });
    t.test("fuzz_json",          [&](testing &) { test_validate_section(t, goldens, "fuzz_json"); });
    t.test("fuzz_instructions",  [&](testing &) { test_eligible_section(t, goldens, "fuzz_instructions"); });

    return t.summary();
}
