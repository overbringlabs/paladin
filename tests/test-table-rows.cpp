// D7 ph2 S11e Cluster A golden replay for the table_rows port
// (tools/server/server-table-rows).
//
// Replays the battery recorded by the Python reference oracle:
//   python3 tests/heuristics/gen_table_rows.py --ref <clairic_runtime dir>
// writes tests/goldens/table-rows.json (targeted sections per reference
// function + seeded differential fuzz); every case here deep-compares port
// output against the recorded reference output.
//
// Comparison is type-strict: the reference contract distinguishes Python
// int from float (integer normalization pins int, log_probability sums stay
// int when all addends are int, min() preserves the first element's type),
// so json 2 never equals json 2.0 and bools are never numbers.
//
// Cases recorded {"raised": <py exception class>, "detail": str(e)} must
// throw tr_error with the same type_name and message; the html_rows
// AssertionError analog (unbalanced markup) surfaces as std::logic_error.
//
// usage: test-table-rows <goldens.json> [filter-regex]

#include "testing.h"

#include "server-table-rows.h"

#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

std::string read_file(const char * path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        std::cerr << "test-table-rows: cannot open goldens: " << path << "\n";
        std::exit(2);
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

std::string clip(const std::string & s, size_t max_len = 60) {
    return s.size() <= max_len ? s : s.substr(0, max_len) + "...";
}

// Type-strict deep equality (Python semantics for the recorded domain):
// numbers compare int-vs-int / float-vs-float only; bool is its own type;
// objects compare by key membership (Python dict equality ignores order).
bool strict_eq(const json & a, const json & b) {
    if (a.is_boolean() != b.is_boolean()) {
        return false;
    }
    if (a.is_boolean()) {
        return a.get<bool>() == b.get<bool>();
    }
    if (a.is_number()) {
        if (!b.is_number()) {
            return false;
        }
        if (a.is_number_integer() != b.is_number_integer()) {
            return false;
        }
        return a.is_number_integer() ? a.get<int64_t>() == b.get<int64_t>()
                                     : a.get<double>() == b.get<double>();
    }
    if (a.is_string()) {
        return b.is_string() && a.get<std::string>() == b.get<std::string>();
    }
    if (a.is_array()) {
        if (!b.is_array() || a.size() != b.size()) {
            return false;
        }
        for (size_t i = 0; i < a.size(); ++i) {
            if (!strict_eq(a[i], b[i])) {
                return false;
            }
        }
        return true;
    }
    if (a.is_object()) {
        if (!b.is_object() || a.size() != b.size()) {
            return false;
        }
        for (auto it = a.begin(); it != a.end(); ++it) {
            if (!b.contains(it.key())) {
                return false;
            }
            if (!strict_eq(it.value(), b.at(it.key()))) {
                return false;
            }
        }
        return true;
    }
    return a.is_null() && b.is_null();
}

void check_eq(testing & t, const std::string & name, const json & got, const json & want) {
    ++t.assertions;
    if (strict_eq(got, want)) {
        return;
    }
    ++t.failures;
    t.out << t.indent() << "JSON MISMATCH : " << name << "\n";
    t.out << t.indent() << "  got :  " << clip(got.dump_safe(), 400) << "\n";
    t.out << t.indent() << "  want: " << clip(want.dump_safe(), 400) << "\n";
}

// One recorded case -> the port call named by "fn" (1:1 with the reference
// table_rows functions; see the surface table in server-table-rows.h).
json dispatch(const json & c) {
    const std::string fn = c.at("fn").get<std::string>();
    const json & in = c.at("input");
    if (fn == "column") {
        return tr_column(in.at("value").get<std::string>());
    }
    if (fn == "header_keys") {
        std::vector<std::string> cells =
            in.at("cells").get<std::vector<std::string>>();
        return tr_header_keys(cells, in.at("names"));
    }
    if (fn == "join_wrapped") {
        return tr_join_wrapped_descriptions(in.at("instructions").get<std::string>());
    }
    if (fn == "candidates") {
        std::optional<json> r = tr_candidates(
            in.at("source").get<std::string>(), in.at("properties"),
            in.at("wrapped").get<bool>());
        return r ? *r : json(nullptr);
    }
    if (fn == "source_row") {
        std::optional<json> r = tr_source_row(
            in.at("cells").get<std::vector<std::string>>(),
            in.at("keys").get<std::vector<std::string>>(),
            in.at("line").get<std::string>(), in.at("offset").get<size_t>(),
            in.at("properties"), in.at("names"));
        return r ? *r : json(nullptr);
    }
    if (fn == "wrapped_rows") {
        std::optional<json> r =
            tr_wrapped_rows(in.at("rows"), in.at("properties"));
        return r ? *r : json(nullptr);
    }
    if (fn == "scope_instruction") {
        std::optional<std::string> r =
            tr_scope_instruction(in.at("instructions").get<std::string>());
        return r ? json(*r) : json(nullptr);
    }
    if (fn == "scoped_pairs") {
        std::optional<json> r = tr_scoped_pairs(
            in.at("source").get<std::string>(), in.at("spec"));
        return r ? *r : json(nullptr);
    }
    if (fn == "prepare") {
        return tr_prepare(in.at("source").get<std::string>(), in.at("fields"),
                          in.at("has_media").get<bool>(),
                          in.at("allow_scoped_pairs").get<bool>());
    }
    if (fn == "membership") {
        return tr_membership_instructions(
            in.at("instructions").get<std::string>());
    }
    if (fn == "row_spec") {
        return tr_row_spec(in.at("spec"), in.at("row"),
                           in.at("eligibility").get<bool>());
    }
    if (fn == "local_scope") {
        std::pair<json, json> p = tr_local_scope_context(
            in.at("rows"), in.at("queries"), in.at("offset").get<size_t>());
        json out = json::object();
        out["inputs"] = p.first;
        out["names"] = p.second;
        return out;
    }
    if (fn == "assemble") {
        return tr_assemble(in.at("predictions"), in.at("rows"),
                           in.at("queries"), in.at("eligibility").get<bool>());
    }
    throw std::runtime_error("test-table-rows: unknown fn: " + fn);
}

void test_section(testing & t, const json & goldens, const char * section) {
    const json & cases = goldens.at("sections").at(section);
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        const std::string name =
            std::string(section) + "[" + std::to_string(k) + "] " +
            clip(c.at("fn").get<std::string>() + " " + c.at("input").dump_safe(), 120);
        if (c.contains("raised")) {
            ++t.assertions;
            const std::string raised = c.at("raised").get<std::string>();
            const std::string detail = c.at("detail").get<std::string>();
            try {
                dispatch(c);
                ++t.failures;
                t.out << t.indent() << "EXPECTED " << raised << " (" << detail
                      << ") : " << name << "\n";
            } catch (const tr_error & e) {
                if (e.type_name != raised) {
                    ++t.failures;
                    t.out << t.indent() << "WRONG RAISE TYPE : " << name << " : got "
                          << e.type_name << " want " << raised << " : " << e.what()
                          << "\n";
                } else if (e.what() != detail) {
                    ++t.failures;
                    t.out << t.indent() << "RAISE DETAIL : " << name << "\n";
                    t.out << t.indent() << "  got :  " << clip(e.what(), 200) << "\n";
                    t.out << t.indent() << "  want: " << clip(detail, 200) << "\n";
                }
            } catch (const std::logic_error &) {
                // the html_rows AssertionError analog (unbalanced markup)
                if (raised != "AssertionError") {
                    ++t.failures;
                    t.out << t.indent() << "std::logic_error where " << raised
                          << " expected : " << name << "\n";
                }
            } catch (const std::exception & e) {
                ++t.failures;
                t.out << t.indent() << "WRONG EXCEPTION : " << name << " : "
                      << e.what() << "\n";
            }
            continue;
        }
        check_eq(t, name, dispatch(c), c.at("expected"));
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
        std::cerr << "usage: test-table-rows <goldens.json> [filter-regex]\n"
                  << "goldens: tests/goldens/table-rows.json "
                     "(regenerate: tests/heuristics/gen_table_rows.py)\n";
        return 2;
    }
    if (argc > 2) {
        t.set_filter(argv[2]);
    }

    const json goldens = json::parse(read_file(argv[1]));

    static const char * const sections[] = {
        "column", "header_keys", "join_wrapped", "candidates_delimited",
        "candidates_html", "source_row", "wrapped_rows", "scope_instruction",
        "scoped_pairs", "prepare", "membership", "row_spec", "local_scope",
        "assemble", "fuzz_soup",
    };
    for (const char * section : sections) {
        t.test(section, [&](testing &) { test_section(t, goldens, section); });
    }

    return t.summary();
}