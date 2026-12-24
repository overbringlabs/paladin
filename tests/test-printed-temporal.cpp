// D7 ph1 golden replay for the printed_temporal port
// (tools/server/server-printed-temporal).
//
// Replays the battery recorded by the Python reference oracle:
//   python3 tests/heuristics/gen_printed_temporal.py --ref <clairic_runtime dir>
// writes tests/heuristics/printed-temporal.json (guard/format matrices +
// calendar-generated month sweep + seeded differential fuzz); every case
// here deep-compares port output against the recorded reference output,
// including the reference exception class and message for error cases.
//
// usage: test-printed-temporal <goldens.json> [filter-regex]

#include "testing.h"

#include "server-printed-temporal.h"

#include <cstdlib>
#include <fstream>
#include <functional>
#include <iostream>
#include <sstream>
#include <string>

namespace {

std::string read_file(const char * path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        std::cerr << "test-printed-temporal: cannot open goldens: " << path << "\n";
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

// One recorded case: "error_type"/"error_message" fields expect the
// reference exception (class + message); otherwise the recorded value is
// expected. A plain std::exception where temporal_error was expected (or
// vice versa) is a failure - the crash-equivalent paths are documented and
// never recorded.
void run_case(testing & t, const std::string & name, const json & c,
              const std::function<json()> & fn) {
    if (c.contains("error_type")) {
        ++t.assertions;
        const std::string want_type = c.at("error_type").get<std::string>();
        const std::string want_msg = c.at("error_message").get<std::string>();
        try {
            const json got = fn();
            ++t.failures;
            t.out << t.indent() << "EXPECTED ERROR : " << name << "\n";
            t.out << t.indent() << "  got : " << clip(got.dump_safe(), 300) << "\n";
            t.out << t.indent() << "  want: " << want_type << ": "
                  << clip(want_msg, 300) << "\n";
        } catch (const temporal_error & e) {
            if (e.type_name != want_type || std::string(e.what()) != want_msg) {
                ++t.failures;
                t.out << t.indent() << "ERROR MISMATCH : " << name << "\n";
                t.out << t.indent() << "  got : " << e.type_name << ": "
                      << clip(e.what(), 300) << "\n";
                t.out << t.indent() << "  want: " << want_type << ": "
                      << clip(want_msg, 300) << "\n";
            }
        } catch (const std::exception & e) {
            ++t.failures;
            t.out << t.indent() << "WRONG EXCEPTION : " << name
                  << " threw non-temporal_error: " << clip(e.what(), 300) << "\n";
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

// clock/day-shaped sections: {"input": str, "expected" | "error_*"}.
void test_str_section(testing & t, const json & goldens, const char * section,
                      bool is_clock) {
    const json & cases = goldens.at("sections").at(section);
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        const std::string name =
            std::string(section) + "[" + std::to_string(k) + "] " +
            clip(c.at("input").get<std::string>());
        run_case(t, name, c, [&]() -> json {
            const std::string s = c.at("input").get<std::string>();
            return is_clock ? json(printed_temporal_clock(s))
                            : json(printed_temporal_day(s));
        });
    }
}

// normalize-shaped sections: {"value": json, "kind": str, ...}.
void test_normalize_section(testing & t, const json & goldens, const char * section) {
    const json & cases = goldens.at("sections").at(section);
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        const std::string name =
            std::string(section) + "[" + std::to_string(k) + "] " +
            clip(c.at("value").dump_safe(), 30) + " as " +
            c.at("kind").get<std::string>();
        run_case(t, name, c,
                 [&]() { return printed_temporal_normalize(c.at("value"),
                                                           c.at("kind").get<std::string>()); });
    }
}

void test_explicit_section(testing & t, const json & goldens, const char * section) {
    const json & cases = goldens.at("sections").at(section);
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        const std::string name =
            std::string(section) + "[" + std::to_string(k) + "] " +
            clip(c.at("fields").dump_safe(), 60);
        check_eq(t, name, printed_temporal_explicit_fields(c.at("fields")),
                 c.at("expected"));
    }
}

void test_prepare_section(testing & t, const json & goldens, const char * section) {
    const json & cases = goldens.at("sections").at(section);
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        const std::string name =
            std::string(section) + "[" + std::to_string(k) + "] " +
            clip(c.at("fields").dump_safe(), 60);
        const auto pr = printed_temporal_prepare(c.at("fields"));
        check_eq(t, name + " fields", pr.first, c.at("expected_fields"));
        check_eq(t, name + " kinds", pr.second, c.at("expected_kinds"));
    }
}

// compose-shaped sections: the real explicit_fields -> prepare chain, with
// the recorded intermediate pinned as its own assertion.
void test_compose_section(testing & t, const json & goldens, const char * section) {
    const json & cases = goldens.at("sections").at(section);
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        const std::string name =
            std::string(section) + "[" + std::to_string(k) + "] " +
            clip(c.at("fields").dump_safe(), 60);
        const json e1 = printed_temporal_explicit_fields(c.at("fields"));
        check_eq(t, name + " explicit", e1, c.at("expected_explicit"));
        const auto pr = printed_temporal_prepare(e1);
        check_eq(t, name + " fields", pr.first, c.at("expected_fields"));
        check_eq(t, name + " kinds", pr.second, c.at("expected_kinds"));
    }
}

void test_np_section(testing & t, const json & goldens, const char * section) {
    const json & cases = goldens.at("sections").at(section);
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        const std::string name =
            std::string(section) + "[" + std::to_string(k) + "] " +
            clip(c.at("record").at("input").get<std::string>(), 40);
        check_eq(t, name, printed_temporal_normalize_predictions(c.at("record"),
                                                                 c.at("predictions")),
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
        std::cerr << "usage: test-printed-temporal <goldens.json> [filter-regex]\n"
                  << "goldens: tests/heuristics/printed-temporal.json "
                     "(regenerate: tests/heuristics/gen_printed_temporal.py)\n";
        return 2;
    }
    if (argc > 2) {
        t.set_filter(argv[2]);
    }

    const json goldens = json::parse(read_file(argv[1]));

    t.test("explicit_fields",       [&](testing &) { test_explicit_section(t, goldens, "explicit_fields"); });
    t.test("clock",                 [&](testing &) { test_str_section(t, goldens, "clock", true); });
    t.test("day",                   [&](testing &) { test_str_section(t, goldens, "day", false); });
    t.test("normalize",             [&](testing &) { test_normalize_section(t, goldens, "normalize"); });
    t.test("prepare",               [&](testing &) { test_prepare_section(t, goldens, "prepare"); });
    t.test("compose",               [&](testing &) { test_compose_section(t, goldens, "compose"); });
    t.test("normalize_predictions", [&](testing &) { test_np_section(t, goldens, "normalize_predictions"); });
    t.test("fuzz_clock",            [&](testing &) { test_str_section(t, goldens, "fuzz_clock", true); });
    t.test("fuzz_day",              [&](testing &) { test_str_section(t, goldens, "fuzz_day", false); });
    t.test("fuzz_datetime",         [&](testing &) { test_normalize_section(t, goldens, "fuzz_datetime"); });
    t.test("fuzz_fields",           [&](testing &) { test_compose_section(t, goldens, "fuzz_fields"); });

    return t.summary();
}
