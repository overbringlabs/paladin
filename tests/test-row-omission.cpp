// D7 ph1 golden replay for the row_omission port
// (tools/server/server-row-omission).
//
// Replays the battery recorded by the Python reference oracle:
//   python3 tests/heuristics/gen_row_omission.py --ref <clairic_runtime dir>
// writes tests/heuristics/row-omission.json (structured guard matrix +
// seeded fuzz); every case deep-compares port output against the recorded
// reference output. Merge cases re-run the port's prepare first, exactly
// like the caller does.
//
// usage: test-row-omission <goldens.json> [filter-regex]

#include "testing.h"

#include "server-row-omission.h"

#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

namespace {

std::string read_file(const char * path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        std::cerr << "test-row-omission: cannot open goldens: " << path << "\n";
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
        name += clip(c.at("record").dump_safe(), 60);
    }
    return name;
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

// prepare-shaped: {"record", "predictions", "expected": null | {repair, contexts}}
void test_prepare_section(testing & t, const json & goldens, const char * section) {
    const json & cases = goldens.at("sections").at(section);
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        const std::string name = case_name(c, k, section);
        const std::optional<row_omission_plan> plan =
            row_omission_prepare(c.at("record"), c.at("predictions"));
        json got;
        if (plan.has_value()) {
            got = json::object();
            got["repair"] = plan->repair;
            got["contexts"] = plan->contexts;
        } else {
            got = json(nullptr);
        }
        check_eq(t, name, got, c.at("expected"));
    }
}

// merge-shaped: {"record", "predictions", "alternatives",
//                "expected_result", "expected_evidence"}
void test_merge_section(testing & t, const json & goldens, const char * section) {
    const json & cases = goldens.at("sections").at(section);
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        const std::string name = case_name(c, k, section);
        const std::optional<row_omission_plan> plan =
            row_omission_prepare(c.at("record"), c.at("predictions"));
        ++t.assertions;
        if (!plan.has_value()) {
            ++t.failures;
            t.out << t.indent() << "PLAN MISSING (generator asserted one) : " << name << "\n";
            continue;
        }
        const std::pair<json, json> out =
            row_omission_merge(c.at("record"), c.at("predictions"),
                               c.at("alternatives"), *plan);
        check_eq(t, name + " / result", out.first, c.at("expected_result"));
        check_eq(t, name + " / evidence", out.second, c.at("expected_evidence"));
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
        std::cerr << "usage: test-row-omission <goldens.json> [filter-regex]\n"
                  << "goldens: tests/heuristics/row-omission.json "
                     "(regenerate: tests/heuristics/gen_row_omission.py)\n";
        return 2;
    }
    if (argc > 2) {
        t.set_filter(argv[2]);
    }

    const json goldens = json::parse(read_file(argv[1]));

    t.test("prepare",      [&](testing &) { test_prepare_section(t, goldens, "prepare"); });
    t.test("merge",        [&](testing &) { test_merge_section(t, goldens, "merge"); });
    t.test("fuzz_prepare", [&](testing &) { test_prepare_section(t, goldens, "fuzz_prepare"); });
    t.test("fuzz_merge",   [&](testing &) { test_merge_section(t, goldens, "fuzz_merge"); });

    return t.summary();
}
