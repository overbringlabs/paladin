// D7 ph1 dependency-closure golden replay for the image_rows selection port
// (tools/server/server-image-rows).
//
// Replays the battery recorded by the Python reference oracle:
//   python3 tests/heuristics/gen_image_rows_selection.py --ref <clairic_runtime dir>
// writes tests/heuristics/image-rows-selection.json (pinned-Unicode-domain
// word sweep + MVVP cost-matrix battery + _select shape matrix + seeded
// differential fuzz); every case here deep-compares port output against the
// recorded reference output.
//
// usage: test-image-rows-selection <goldens.json> [filter-regex]

#include "testing.h"

#include "server-image-rows.h"

#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace {

std::string read_file(const char * path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        std::cerr << "test-image-rows-selection: cannot open goldens: " << path << "\n";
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

// words-shaped sections: {"input": str, "expected": str}.
void test_words_section(testing & t, const json & goldens, const char * section) {
    const json & cases = goldens.at("sections").at(section);
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        const std::string name = std::string(section) + "[" + std::to_string(k) + "] " +
                                 clip(c.at("input").dump_safe(), 40);
        check_eq(t, name, json(image_rows_words(c.at("input").get<std::string>())),
                 c.at("expected"));
    }
}

// assignment-shaped sections: {"costs": [[num]], "expected": [int]}.
void test_assignment_section(testing & t, const json & goldens, const char * section) {
    const json & cases = goldens.at("sections").at(section);
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        std::vector<std::vector<double>> costs;
        for (const json & row : c.at("costs")) {
            std::vector<double> r;
            for (const json & x : row) {
                r.push_back(x.get<double>());
            }
            costs.push_back(std::move(r));
        }
        const std::string name = std::string(section) + "[" + std::to_string(k) + "] " +
                                 clip(c.at("costs").dump_safe(), 50);
        json got = json::array();
        for (const int v : image_rows_assignment(costs)) {
            got.push_back(v);
        }
        check_eq(t, name, got, c.at("expected"));
    }
}

// select-shaped sections: {"labels", "proposals", "text_keys",
// "expected_selected", "expected_conflicts"}.
void test_select_section(testing & t, const json & goldens, const char * section) {
    const json & cases = goldens.at("sections").at(section);
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        std::vector<std::string> labels;
        for (const json & x : c.at("labels")) {
            labels.push_back(x.get<std::string>());
        }
        std::vector<json> proposals;
        for (const json & x : c.at("proposals")) {
            proposals.push_back(x);
        }
        std::vector<std::string> text_keys;
        for (const json & x : c.at("text_keys")) {
            text_keys.push_back(x.get<std::string>());
        }
        const image_rows_selection sel = image_rows_select(labels, proposals, text_keys);
        const std::string name = std::string(section) + "[" + std::to_string(k) + "] " +
                                 clip(c.at("labels").dump_safe(), 40);
        json got_selected = json::array();
        for (const json & s : sel.selected) {
            got_selected.push_back(s);
        }
        json got_conflicts = json::array();
        for (const int idx : sel.conflicts) {
            got_conflicts.push_back(idx);
        }
        check_eq(t, name + " selected", got_selected, c.at("expected_selected"));
        check_eq(t, name + " conflicts", got_conflicts, c.at("expected_conflicts"));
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
        std::cerr << "usage: test-image-rows-selection <goldens.json> [filter-regex]\n"
                  << "goldens: tests/heuristics/image-rows-selection.json "
                     "(regenerate: tests/heuristics/gen_image_rows_selection.py)\n";
        return 2;
    }
    if (argc > 2) {
        t.set_filter(argv[2]);
    }

    const json goldens = json::parse(read_file(argv[1]));

    t.test("words",           [&](testing &) { test_words_section(t, goldens, "words"); });
    t.test("assignment",      [&](testing &) { test_assignment_section(t, goldens, "assignment"); });
    t.test("select",          [&](testing &) { test_select_section(t, goldens, "select"); });
    t.test("fuzz_words",      [&](testing &) { test_words_section(t, goldens, "fuzz_words"); });
    t.test("fuzz_assignment", [&](testing &) { test_assignment_section(t, goldens, "fuzz_assignment"); });
    t.test("fuzz_select",     [&](testing &) { test_select_section(t, goldens, "fuzz_select"); });

    return t.summary();
}
