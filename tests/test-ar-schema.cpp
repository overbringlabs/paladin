// D7 ph1 dependency-closure golden replay for the ar_schema port
// (tools/server/server-ar-schema).
//
// Replays the battery recorded by the Python reference oracle:
//   python3 tests/heuristics/gen_ar_schema.py --ref <clairic_runtime dir>
// writes tests/heuristics/ar-schema.json (branch matrix + seeded random
// spec trees); every case here deep-compares port output against the
// recorded reference output.
//
// usage: test-ar-schema <goldens.json> [filter-regex]

#include "testing.h"

#include "server-ar-schema.h"

#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

namespace {

std::string read_file(const char * path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        std::cerr << "test-ar-schema: cannot open goldens: " << path << "\n";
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
    t.out << t.indent() << "  want:  " << clip(want.dump_safe(), 400) << "\n";
}

// schema-shaped sections: {"spec": obj, "expected": obj}.
void test_schema_section(testing & t, const json & goldens, const char * section) {
    const json & cases = goldens.at("sections").at(section);
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        const std::string name = std::string(section) + "[" + std::to_string(k) + "] " +
                                 clip(c.at("spec").dump_safe(), 60);
        check_eq(t, name, ar_schema(c.at("spec")), c.at("expected"));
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
        std::cerr << "usage: test-ar-schema <goldens.json> [filter-regex]\n"
                  << "goldens: tests/heuristics/ar-schema.json "
                     "(regenerate: tests/heuristics/gen_ar_schema.py)\n";
        return 2;
    }
    if (argc > 2) {
        t.set_filter(argv[2]);
    }

    const json goldens = json::parse(read_file(argv[1]));

    t.test("schema",      [&](testing &) { test_schema_section(t, goldens, "schema"); });
    t.test("fuzz_schema", [&](testing &) { test_schema_section(t, goldens, "fuzz_schema"); });

    return t.summary();
}
