// D7 ph1 golden replay for the source_dates port (tools/server/server-source-dates).
//
// Replays the battery recorded by the Python reference oracle:
//   python3 tests/heuristics/gen_source_dates.py --ref <clairic_runtime dir>
// writes tests/heuristics/source-dates.json (fixture corpus states + targeted
// synthetics + eligible/annotate/merge cases); every case here deep-compares
// port output against the recorded reference output.
//
// usage: test-source-dates <goldens.json> [filter-regex]

#include "testing.h"

#include "server-source-dates.h"

#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

std::string read_file(const char * path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        std::cerr << "test-source-dates: cannot open goldens: " << path << "\n";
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
    t.out << t.indent() << "  got :  " << clip(got.dump(), 400) << "\n";
    t.out << t.indent() << "  want: " << clip(want.dump(), 400) << "\n";
}

// Runs fn, expecting std::invalid_argument; returns what(), or a marker when
// the call did not throw / threw something else.
template <typename F>
std::string catch_invalid_argument(F && fn) {
    try {
        fn();
    } catch (const std::invalid_argument & e) {
        return e.what();
    } catch (...) {
        return "<unexpected exception type>";
    }
    return "<no throw>";
}

std::vector<std::string> name_list(const json & names_json) {
    std::vector<std::string> names;
    for (const auto & name : names_json) {
        names.push_back(name.get<std::string>());
    }
    return names;
}

void test_surface(testing & t, const json & goldens) {
    const json & cases = goldens.at("sections").at("surface");
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        const std::string name =
            "surface[" + std::to_string(k) + "] " +
            clip(c.at("input").get<std::string>()) +
            (c.at("numeric_order").is_string()
                 ? " order=" + c.at("numeric_order").get<std::string>()
                 : "");
        std::optional<std::string> order;
        if (c.at("numeric_order").is_string()) {
            order = c.at("numeric_order").get<std::string>();
        }
        source_date_source ds(c.at("input").get<std::string>(), order);
        const json & expected = c.at("expected");
        check_eq(t, name + " report", ds.report(), expected.at("report"));
        check_eq(t, name + " constraint(nullable)", ds.constraint(true),
                 expected.at("constraint_nullable"));
        const json & want_nn = expected.at("constraint_nonnullable");
        if (want_nn.contains("error")) {
            check_eq(t, name + " constraint(nonnullable) error",
                     json(catch_invalid_argument([&] { ds.constraint(false); })),
                     want_nn.at("error"));
        } else {
            check_eq(t, name + " constraint(nonnullable)", ds.constraint(false), want_nn);
        }
    }
}

void test_order_error(testing & t, const json & goldens) {
    const json & cases = goldens.at("sections").at("order_error");
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        const std::string name =
            "order_error[" + std::to_string(k) + "] " +
            c.at("numeric_order").get<std::string>();
        const std::string got = catch_invalid_argument([&] {
            source_date_source ds(c.at("input").get<std::string>(),
                                  c.at("numeric_order").get<std::string>());
        });
        check_eq(t, name, json(got), c.at("expected_error"));
    }
}

void test_eligible(testing & t, const json & goldens) {
    const json & cases = goldens.at("sections").at("eligible");
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        const std::string name =
            "eligible[" + std::to_string(k) + "] " + clip(c.at("spec").dump());
        check_eq(t, name, json(source_dates_eligible(c.at("spec"))), c.at("expected"));
    }
}

void test_annotate(testing & t, const json & goldens) {
    const json & cases = goldens.at("sections").at("annotate");
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        const std::string name =
            "annotate[" + std::to_string(k) + "] " +
            clip(c.at("state").get<std::string>(), 50);
        source_date_source ds(c.at("state").get<std::string>());
        check_eq(t, name, ds.annotate_predictions(c.at("predictions"),
                                                  name_list(c.at("names"))),
                 c.at("expected"));
    }
}

void test_merge(testing & t, const json & goldens) {
    const json & cases = goldens.at("sections").at("merge");
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        const std::string name =
            "merge[" + std::to_string(k) + "] " +
            clip(c.at("state").get<std::string>(), 50);
        source_date_source ds(c.at("state").get<std::string>());
        check_eq(t, name, ds.merge_predictions(c.at("original"), c.at("alternatives"),
                                               name_list(c.at("names"))),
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
        std::cerr << "usage: test-source-dates <goldens.json> [filter-regex]\n"
                  << "goldens: tests/heuristics/source-dates.json "
                     "(regenerate: tests/heuristics/gen_source_dates.py)\n";
        return 2;
    }
    if (argc > 2) {
        t.set_filter(argv[2]);
    }

    const json goldens = json::parse(read_file(argv[1]));

    t.test("surface",     [&](testing &) { test_surface(t, goldens); });
    t.test("order_error", [&](testing &) { test_order_error(t, goldens); });
    t.test("eligible",    [&](testing &) { test_eligible(t, goldens); });
    t.test("annotate",    [&](testing &) { test_annotate(t, goldens); });
    t.test("merge",       [&](testing &) { test_merge(t, goldens); });

    return t.summary();
}
