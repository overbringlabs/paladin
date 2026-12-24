// D7 ph2 S11e Cluster A golden replay for the html_rows port
// (tools/server/server-html-rows).
//
// Replays the battery recorded by the Python reference oracle:
//   python3 tests/heuristics/gen_html_rows.py --ref <clairic_runtime dir>
// writes tests/goldens/html-rows.json (fixture corpus states + targeted
// synthetics + entity edges + tokenizer edges + seeded differential fuzz);
// every case here deep-compares port output against the recorded reference
// output. Cases recorded {"raised": "AssertionError"} must throw
// std::logic_error from the port (the reference AssertionError analogs the
// reference tables() does not catch).
//
// usage: test-html-rows <goldens.json> [filter-regex]

#include "testing.h"

#include "server-html-rows.h"

#include <cstdlib>
#include <fstream>
#include <iostream>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>

namespace {

std::string read_file(const char * path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        std::cerr << "test-html-rows: cannot open goldens: " << path << "\n";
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

// tables() sections: {"input": str, "expected": json | null} or
// {"input": str, "raised": "AssertionError"}.
void test_tables_section(testing & t, const json & goldens, const char * section) {
    const json & cases = goldens.at("sections").at(section);
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        const std::string name =
            std::string(section) + "[" + std::to_string(k) + "] " +
            clip(c.at("input").get<std::string>());
        if (c.contains("raised")) {
            ++t.assertions;
            try {
                html_rows_tables(c.at("input").get<std::string>());
                ++t.failures;
                t.out << t.indent() << "EXPECTED std::logic_error (" <<
                    c.at("raised").get<std::string>() << ") : " << name << "\n";
            } catch (const std::logic_error &) {
                // expected
            } catch (const std::exception & e) {
                ++t.failures;
                t.out << t.indent() << "WRONG EXCEPTION : " << name << " : " << e.what() << "\n";
            }
            continue;
        }
        std::optional<json> got = html_rows_tables(c.at("input").get<std::string>());
        check_eq(t, name, got ? *got : json(nullptr), c.at("expected"));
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
        std::cerr << "usage: test-html-rows <goldens.json> [filter-regex]\n"
                  << "goldens: tests/goldens/html-rows.json "
                     "(regenerate: tests/heuristics/gen_html_rows.py)\n";
        return 2;
    }
    if (argc > 2) {
        t.set_filter(argv[2]);
    }

    const json goldens = json::parse(read_file(argv[1]));

    t.test("table_shapes",     [&](testing &) { test_tables_section(t, goldens, "table_shapes"); });
    t.test("entity_edges",     [&](testing &) { test_tables_section(t, goldens, "entity_edges"); });
    t.test("tokenizer_edges",  [&](testing &) { test_tables_section(t, goldens, "tokenizer_edges"); });
    t.test("fixture_states",   [&](testing &) { test_tables_section(t, goldens, "fixture_states"); });
    t.test("fuzz_soup",        [&](testing &) { test_tables_section(t, goldens, "fuzz_soup"); });

    return t.summary();
}