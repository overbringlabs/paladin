// D7 ph1 golden replay for the receipt_totals port
// (tools/server/server-receipt-totals + the ruling-(a′) dependency leaf
// tools/server/server-receipt-hybrid-inventory).
//
// Replays the battery recorded by the Python reference oracle:
//   python3 tests/heuristics/gen_receipt_totals.py --ref <clairic_runtime dir>
// writes tests/heuristics/receipt-totals.json (canonical/eligible/prepare +
// geometry + blocks/compatible + supports + validate/validate_hybrid +
// scores/inventory/coverage/legacy_from + seeded fuzz); every case
// deep-compares port output against the recorded reference output. JSON
// comparisons are type-strict (Python int vs float distinctions the ==
// operator would otherwise fold).
//
// usage: test-receipt-totals <goldens.json> [filter-regex]

#include "testing.h"

#include "server-receipt-hybrid-inventory.h"
#include "server-receipt-totals.h"

#include <array>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>

// Same-type alias redeclaration is legal when server-common.h is also included.
using json = common_json;

namespace {

std::string read_file(const char * path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        std::cerr << "test-receipt-totals: cannot open goldens: " << path << "\n";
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
        return name + c.at("name").get<std::string>();
    }
    for (const char * key : {"record", "source", "task", "packet", "value",
                             "decisions"}) {
        if (c.contains(key)) {
            return name + clip(c.at(key).dump_safe(), 60);
        }
    }
    return name + clip(c.dump_safe(), 60);
}

// Type-strict deep equality: common_json's == folds int/float (nlohmann
// numeric promotion); Python's json distinguishes 14 from 14.0 and the
// operand value types are part of the contract.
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

void check_bool(testing & t, const std::string & name, bool got,
                const json & want) {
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

json spans_json(const std::vector<std::array<int64_t, 2>> & spans) {
    json out = json::array();
    for (const auto & span : spans) {
        json pair = json::array();
        pair.push_back(span[0]);
        pair.push_back(span[1]);
        out.push_back(pair);
    }
    return out;
}

// {"value" | "make": inf|ninf|nan, "expected": str | "expected_error": str}
void test_canonical_section(testing & t, const json & goldens,
                            const char * section) {
    const json & cases = goldens.at("sections").at(section);
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        const std::string name = case_name(c, k, section);
        json value;
        if (c.contains("make")) {
            const std::string made = c.at("make").get<std::string>();
            value = json::object();
            if (made == "inf") {
                value["f"] = std::numeric_limits<double>::infinity();
            } else if (made == "ninf") {
                value["f"] = -std::numeric_limits<double>::infinity();
            } else {
                value["f"] = std::numeric_limits<double>::quiet_NaN();
            }
        } else {
            value = c.at("value");
        }
        if (c.contains("expected_error")) {
            ++t.assertions;
            bool threw = false;
            std::string message;
            try {
                server_receipt_totals::canonical(value);
            } catch (const std::exception & e) {
                threw = true;
                message = e.what();
            }
            const std::string want =
                c.at("expected_error").get<std::string>();
            if (threw && message == want) {
                continue;
            }
            ++t.failures;
            t.out << t.indent() << "ERROR MISMATCH : " << name << "\n";
            t.out << t.indent() << "  threw: " << (threw ? "yes" : "no")
                  << " got : " << clip(message, 200) << "\n";
            t.out << t.indent() << "  want: " << clip(want, 200) << "\n";
        } else {
            std::string got;
            try {
                got = server_receipt_totals::canonical(value);
            } catch (const std::exception & e) {
                got = std::string("<THREW> ") + e.what();
            }
            check_str(t, name, got, c.at("expected").get<std::string>());
        }
    }
}

// {"record", "field", "has_media", "expected": bool}
void test_eligible_section(testing & t, const json & goldens,
                           const char * section) {
    const json & cases = goldens.at("sections").at(section);
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        check_bool(t, case_name(c, k, section),
                   server_receipt_totals::eligible(c.at("record"),
                                                  c.at("field").get<std::string>(),
                                                  c.at("has_media").get<bool>()),
                   c.at("expected"));
    }
}

// {"record", "field", "has_media", "expected": packet | null}
void test_prepare_section(testing & t, const json & goldens,
                          const char * section) {
    const json & cases = goldens.at("sections").at(section);
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        check_eq(t, case_name(c, k, section),
                 server_receipt_totals::prepare_task(c.at("record"),
                                                    c.at("field").get<std::string>(),
                                                    c.at("has_media").get<bool>()),
                 c.at("expected"));
    }
}

// {"source", "expected": [[start, end], ...]}
void test_paragraphs_section(testing & t, const json & goldens,
                             const char * section) {
    const json & cases = goldens.at("sections").at(section);
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        check_eq(t, case_name(c, k, section),
                 spans_json(server_receipt_totals::rt_paragraphs(
                     c.at("source").get<std::string>())),
                 c.at("expected"));
    }
}

void test_metadata_section(testing & t, const json & goldens,
                           const char * section) {
    const json & cases = goldens.at("sections").at(section);
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        check_eq(t, case_name(c, k, section),
                 spans_json(server_receipt_totals::rt_metadata_spans(
                     c.at("source").get<std::string>())),
                 c.at("expected"));
    }
}

// {"task", "paragraphs": [[s, e], ...] | null, "expected": blocks | null}
void test_blocks_section(testing & t, const json & goldens,
                         const char * section) {
    const json & cases = goldens.at("sections").at(section);
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        std::optional<std::vector<std::array<int64_t, 2>>> paragraphs;
        if (c.contains("paragraphs") && !c.at("paragraphs").is_null()) {
            paragraphs = std::vector<std::array<int64_t, 2>>();
            for (const auto & pair : c.at("paragraphs")) {
                paragraphs->push_back(
                    {pair.at(0).get<int64_t>(), pair.at(1).get<int64_t>()});
            }
        }
        check_eq(t, case_name(c, k, section),
                 server_receipt_totals::rt_blocks(
                     c.at("task"), paragraphs ? &*paragraphs : nullptr),
                 c.at("expected"));
    }
}

// {"task", "blocks", "expected": bool}
void test_compatible_section(testing & t, const json & goldens,
                             const char * section) {
    const json & cases = goldens.at("sections").at(section);
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        check_bool(t, case_name(c, k, section),
                   server_receipt_totals::rt_compatible_currencies(
                       c.at("task"), c.at("blocks")),
                   c.at("expected"));
    }
}

// {"packet": packet | null, "primary", "expected": bool | null}
void test_supports_section(testing & t, const json & goldens,
                           const char * section) {
    const json & cases = goldens.at("sections").at(section);
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        check_eq(t, case_name(c, k, section),
                 server_receipt_totals::supports_sum(c.at("packet"),
                                                    c.at("primary")),
                 c.at("expected"));
    }
}

// {"packet": packet | null, "decisions", "expected": result |
//  "expected_error": str (the null-packet AttributeError mirror)}
// Hybrid-kind packets dispatch through server_receipt_totals::validate_result
// to the leaf, so this one player covers both modules' validate surfaces.
void test_validate_section(testing & t, const json & goldens,
                           const char * section) {
    const json & cases = goldens.at("sections").at(section);
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        const std::string name = case_name(c, k, section);
        if (c.contains("expected_error")) {
            ++t.assertions;
            bool threw = false;
            std::string message;
            try {
                server_receipt_totals::validate_result(c.at("packet"),
                                                      c.at("decisions"));
            } catch (const std::exception & e) {
                threw = true;
                message = e.what();
            }
            const std::string want =
                c.at("expected_error").get<std::string>();
            if (threw && message == want) {
                continue;
            }
            ++t.failures;
            t.out << t.indent() << "ERROR MISMATCH : " << name << "\n";
            t.out << t.indent() << "  threw: " << (threw ? "yes" : "no")
                  << " got : " << clip(message, 200) << "\n";
            t.out << t.indent() << "  want: " << clip(want, 200) << "\n";
            continue;
        }
        check_eq(t, name,
                 server_receipt_totals::validate_result(c.at("packet"),
                                                       c.at("decisions")),
                 c.at("expected"));
    }
}

// {"decisions", "expected_ids": [str], "expected": scores | null}
void test_scores_section(testing & t, const json & goldens) {
    const json & cases = goldens.at("sections").at("scores");
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        std::vector<std::string> ids;
        for (const auto & id : c.at("expected_ids")) {
            ids.push_back(id.get<std::string>());
        }
        check_eq(t, case_name(c, k, "scores"),
                 server_receipt_totals::rt_selection_scores(
                     c.at("decisions"), ids),
                 c.at("expected"));
    }
}

// {"task", "expected": {paragraphs, unresolved, unresolved_coverage}}
void test_inventory_section(testing & t, const json & goldens) {
    const json & cases = goldens.at("sections").at("inventory");
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        check_eq(t, case_name(c, k, "inventory"),
                 server_receipt_hybrid_inventory::inventory(c.at("task")),
                 c.at("expected"));
    }
}

// {"source", "start", "end", "monetary", "expected": [...]}
void test_coverage_section(testing & t, const json & goldens) {
    const json & cases = goldens.at("sections").at("coverage");
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        check_eq(t, case_name(c, k, "coverage"),
                 server_receipt_hybrid_inventory::unresolved_record_coverage(
                     c.at("source").get<std::string>(),
                     c.at("start").get<int64_t>(),
                     c.at("end").get<int64_t>(), c.at("monetary")),
                 c.at("expected"));
    }
}

// {"task", "expected": legacy packet | null}
void test_legacy_section(testing & t, const json & goldens) {
    const json & cases = goldens.at("sections").at("legacy_from");
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        check_eq(t, case_name(c, k, "legacy_from"),
                 server_receipt_totals::rt_from_sum_task_legacy(
                     c.at("task")),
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
        std::cerr
            << "usage: test-receipt-totals <goldens.json> [filter-regex]\n"
            << "goldens: tests/heuristics/receipt-totals.json "
               "(regenerate: tests/heuristics/gen_receipt_totals.py)\n";
        return 2;
    }
    if (argc > 2) {
        t.set_filter(argv[2]);
    }

    const json goldens = json::parse(read_file(argv[1]));

    t.test("canonical",       [&](testing &) { test_canonical_section(t, goldens, "canonical"); });
    t.test("eligible",        [&](testing &) { test_eligible_section(t, goldens, "eligible"); });
    t.test("prepare",         [&](testing &) { test_prepare_section(t, goldens, "prepare"); });
    t.test("paragraphs",      [&](testing &) { test_paragraphs_section(t, goldens, "paragraphs"); });
    t.test("metadata_spans",  [&](testing &) { test_metadata_section(t, goldens, "metadata_spans"); });
    t.test("blocks",          [&](testing &) { test_blocks_section(t, goldens, "blocks"); });
    t.test("compatible",      [&](testing &) { test_compatible_section(t, goldens, "compatible"); });
    t.test("supports",        [&](testing &) { test_supports_section(t, goldens, "supports"); });
    t.test("validate",        [&](testing &) { test_validate_section(t, goldens, "validate"); });
    t.test("validate_hybrid", [&](testing &) { test_validate_section(t, goldens, "validate_hybrid"); });
    t.test("scores",          [&](testing &) { test_scores_section(t, goldens); });
    t.test("inventory",       [&](testing &) { test_inventory_section(t, goldens); });
    t.test("coverage",        [&](testing &) { test_coverage_section(t, goldens); });
    t.test("legacy_from",     [&](testing &) { test_legacy_section(t, goldens); });
    t.test("fuzz_eligible",   [&](testing &) { test_eligible_section(t, goldens, "fuzz_eligible"); });
    t.test("fuzz_prepare",    [&](testing &) { test_prepare_section(t, goldens, "fuzz_prepare"); });
    t.test("fuzz_blocks",     [&](testing &) { test_blocks_section(t, goldens, "fuzz_blocks"); });
    t.test("fuzz_compatible", [&](testing &) { test_compatible_section(t, goldens, "fuzz_compatible"); });
    t.test("fuzz_validate",   [&](testing &) { test_validate_section(t, goldens, "fuzz_validate"); });

    return t.summary();
}