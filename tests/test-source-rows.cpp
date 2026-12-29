// D7 ph1 golden replay for the source_rows port (tools/server/server-source-rows).
//
// Replays the battery recorded by the Python reference oracle:
//   python3 tests/heuristics/gen_source_rows.py --ref <clairic_runtime dir>
// writes tests/heuristics/source-rows.json (fixture corpus states + targeted
// synthetics + seeded differential fuzz); every case here deep-compares
// port output against the recorded reference output.
//
// usage: test-source-rows <goldens.json> [filter-regex]

#include "testing.h"

#include "server-source-rows.h"

#include <cstdlib>
#include <fstream>
#include <iostream>
#include <optional>
#include <sstream>
#include <string>

namespace {

std::string read_file(const char * path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        std::cerr << "test-source-rows: cannot open goldens: " << path << "\n";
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

std::string item_name_cb(const std::string & parent, int index) {
    return source_rows_list_item_name(parent, index);
}

// table_rows sections: {"input": str, "expected": int | null}.
void test_table_section(testing & t, const json & goldens, const char * section) {
    const json & cases = goldens.at("sections").at(section);
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        const std::string name =
            std::string(section) + "[" + std::to_string(k) + "] " +
            clip(c.at("input").get<std::string>());
        std::optional<int> got = source_rows_table_rows(c.at("input").get<std::string>());
        check_eq(t, name, got ? json(*got) : json(nullptr), c.at("expected"));
    }
}

void test_list_bounds(testing & t, const json & goldens) {
    const json & cases = goldens.at("sections").at("list_bounds");
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        const std::string name =
            "list_bounds[" + std::to_string(k) + "] " +
            clip(c.at("input").get<std::string>(), 40) +
            (c.at("has_images").get<bool>() ? " images" : "");
        json got = source_rows_list_bounds(c.at("input").get<std::string>(),
                                           c.at("fields"), c.at("has_images").get<bool>());
        check_eq(t, name, got, c.at("expected"));
    }
}

void test_bounded(testing & t, const json & goldens) {
    const json & cases = goldens.at("sections").at("bounded");
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        const std::string name =
            "bounded[" + std::to_string(k) + "] " + clip(c.at("bounds").dump(), 40);
        json got = source_rows_bounded_predictions(c.at("predictions"), c.at("fields"),
                                                   c.at("bounds"), item_name_cb);
        check_eq(t, name, got, c.at("expected"));
    }
}

void test_item_name(testing & t, const json & goldens) {
    const json & cases = goldens.at("sections").at("item_name");
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        const std::string parent = c.at("parent").get<std::string>();
        const std::string name = "item_name[" + std::to_string(k) + "] len=" +
                                 std::to_string(parent.size()) + " index=" +
                                 std::to_string(c.at("index").get<int>());
        std::string got = source_rows_list_item_name(parent, c.at("index").get<int>());
        check_eq(t, name, json(got), c.at("expected"));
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
        std::cerr << "usage: test-source-rows <goldens.json> [filter-regex]\n"
                  << "goldens: tests/heuristics/source-rows.json "
                     "(regenerate: tests/heuristics/gen_source_rows.py)\n";
        return 2;
    }
    if (argc > 2) {
        t.set_filter(argv[2]);
    }

    const json goldens = json::parse(read_file(argv[1]));

    t.test("table_html",       [&](testing &) { test_table_section(t, goldens, "table_html"); });
    t.test("table_delimited",  [&](testing &) { test_table_section(t, goldens, "table_delimited"); });
    t.test("fixture_states",   [&](testing &) { test_table_section(t, goldens, "fixture_states"); });
    t.test("list_bounds",      [&](testing &) { test_list_bounds(t, goldens); });
    t.test("bounded",          [&](testing &) { test_bounded(t, goldens); });
    t.test("item_name",        [&](testing &) { test_item_name(t, goldens); });
    t.test("fuzz_html",        [&](testing &) { test_table_section(t, goldens, "fuzz_html"); });
    t.test("fuzz_csv",         [&](testing &) { test_table_section(t, goldens, "fuzz_csv"); });

    return t.summary();
}
