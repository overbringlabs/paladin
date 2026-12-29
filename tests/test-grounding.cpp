// D7 ph1 golden replay for the grounding port
// (tools/server/server-grounding).
//
// Replays the battery recorded by the Python reference oracle:
//   python3 tests/heuristics/gen_grounding.py --ref <clairic_runtime dir>
// writes tests/heuristics/grounding.json (hand-built corners over the
// instruction-gate, numeral-convention, numeral-values, numbers and
// Source-constraint domains + seeded differential fuzz); every case here
// deep-compares port output against the recorded reference output.
//
// Error cases: the reference raises KeyError (missing spec["type"]) or
// TypeError (non-string instructions); the port throws a json error in
// both cases. The test requires throw-parity per recorded case - the
// exception messages differ across languages and are provenance-only in
// the golden (error_type / error_message).
//
// Decimal values compare by numeric equality (dec_eq) against the
// canonical digit-string+exponent recording; "value_str"/"value_strs"
// carry the reference str() for provenance and are never compared
// (unnormalized values can print trailing zeros).
//
// usage: test-grounding <goldens.json> [filter-regex]

#include "testing.h"

#include "server-grounding.h"

#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using json = common_json;

namespace {

std::string read_file(const char * path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        std::cerr << "test-grounding: cannot open goldens: " << path << "\n";
        std::exit(2);
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

std::string clip(const std::string & s, size_t max_len = 60) {
    return s.size() <= max_len ? s : s.substr(0, max_len) + "...";
}

std::string case_name(const char * section, size_t k) {
    return std::string(section) + "[" + std::to_string(k) + "] ";
}

server_grounding::dec dec_from_json(const json & c) {
    server_grounding::dec d;
    d.digits = c.at("digits").get<std::string>();
    d.exp = c.at("exp").get<int64_t>();
    d.neg = c.at("neg").get<bool>();
    return d;
}

// Gate cases: {"spec": {...}, "<gate>" | "error_<gate>": ...}. The
// error branch requires throw parity (see header comment); the value
// branch deep-compares the boolean.
void run_gate(testing & t, const std::string & name, const json & spec,
              const json & recorded, bool (*fn)(const json &)) {
    if (recorded.is_object() && recorded.contains("error_type")) {
        ++t.assertions;
        bool threw = false;
        try {
            fn(spec);
        } catch (const std::exception &) {
            threw = true;
        }
        if (!threw) {
            ++t.failures;
            t.out << t.indent() << "MISMATCH : " << name << " expected throw ("
                  << recorded.at("error_type").get<std::string>()
                  << "), port returned\n";
        }
        return;
    }
    const bool want = recorded.get<bool>();
    ++t.assertions;
    bool threw = false;
    bool got = false;
    std::string err;
    try {
        got = fn(spec);
    } catch (const std::exception & e) {
        threw = true;
        err = e.what();
    }
    if (threw || got != want) {
        ++t.failures;
        t.out << t.indent() << "MISMATCH : " << name
              << (threw ? " unexpected throw: " + err
                        : " got " + std::string(got ? "true" : "false") +
                              " want " + std::string(want ? "true" : "false"))
              << "\n";
    }
}

void test_gate_section(testing & t, const json & goldens, const char * section,
                       bool (*fn)(const json &)) {
    const json & cases = goldens.at("sections").at(section);
    const std::string err_key = std::string("error_") + section;
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        const std::string name = case_name(section, k) +
                                 clip(c.at("spec").dump_safe(), 40);
        const json & recorded = c.contains(err_key) ? c.at(err_key) : c.at(section);
        run_gate(t, name, c.at("spec"), recorded, fn);
    }
}

// fuzz_gates carries both gates in one case.
void test_fuzz_gates_section(testing & t, const json & goldens) {
    const json & cases = goldens.at("sections").at("fuzz_gates");
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        const std::string name = case_name("fuzz_gates", k) +
                                 clip(c.at("spec").dump_safe(), 40);
        const json & spec = c.at("spec");
        const json & so = c.contains("error_state_only") ? c.at("error_state_only")
                                                         : c.at("state_only");
        run_gate(t, name + " state_only", spec, so, server_grounding::state_only);
        const json & doc = c.contains("error_document_only")
                              ? c.at("error_document_only")
                              : c.at("document_only");
        run_gate(t, name + " document_only", spec, doc, server_grounding::document_only);
    }
}

// numeral_convention: {"text": str, "expected": "eu"|"us"|null}.
void test_convention_section(testing & t, const json & goldens, const char * section) {
    const json & cases = goldens.at("sections").at(section);
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        const std::string name = case_name(section, k) +
                                 clip(c.at("text").get<std::string>());
        const std::string text = c.at("text").get<std::string>();
        const char * got = server_grounding::numeral_convention(text);
        const json & want = c.at("expected");
        ++t.assertions;
        bool ok;
        if (want.is_null()) {
            ok = (got == nullptr);
        } else {
            const std::string want_s = want.get<std::string>();
            ok = (got != nullptr && want_s == got);
        }
        if (!ok) {
            ++t.failures;
            t.out << t.indent() << "MISMATCH : " << name << " got "
                  << (got ? got : "None") << " want " << want.dump_safe() << "\n";
        }
    }
}

// numeral_values: {"printed", "convention", "expected": [canon...]}.
void test_values_section(testing & t, const json & goldens, const char * section) {
    const json & cases = goldens.at("sections").at(section);
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        const std::string name = case_name(section, k) +
                                 clip(c.at("printed").get<std::string>()) + " / " +
                                 (c.at("convention").is_null()
                                      ? std::string("None")
                                      : c.at("convention").get<std::string>());
        const std::string printed = c.at("printed").get<std::string>();
        std::string conv_s;
        const char * conv = nullptr;
        if (!c.at("convention").is_null()) {
            conv_s = c.at("convention").get<std::string>();
            conv = conv_s.c_str();
        }
        const std::vector<server_grounding::dec> got =
            server_grounding::numeral_values(printed, conv);
        const json & want = c.at("expected");
        ++t.assertions;
        if (got.size() != want.size()) {
            ++t.failures;
            t.out << t.indent() << "MISMATCH : " << name << " got " << got.size()
                  << " values, want " << want.size() << "\n";
            continue;
        }
        for (size_t i = 0; i < got.size(); ++i) {
            ++t.assertions;
            if (!server_grounding::dec_eq(got[i], dec_from_json(want.at(i)))) {
                ++t.failures;
                t.out << t.indent() << "MISMATCH : " << name << " value[" << i
                      << "] got " << server_grounding::dec_str(got[i]) << " want "
                      << want.at(i).dump_safe() << "\n";
            }
        }
    }
}

// numbers / fuzz_numbers: {"source", "expected": [entries]} | error case.
void test_numbers_section(testing & t, const json & goldens, const char * section) {
    const json & cases = goldens.at("sections").at(section);
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        const std::string name = case_name(section, k) +
                                 clip(c.at("source").get<std::string>());
        const std::string source = c.at("source").get<std::string>();
        if (c.contains("error_type")) {
            // Reference raised (e.g. the int->str digit-limit ValueError):
            // throw parity.
            ++t.assertions;
            bool threw = false;
            try {
                server_grounding::grounding_numbers(source);
            } catch (const std::exception &) {
                threw = true;
            }
            if (!threw) {
                ++t.failures;
                t.out << t.indent() << "MISMATCH : " << name << " expected throw ("
                      << c.at("error_type").get<std::string>()
                      << "), port returned\n";
            }
            continue;
        }
        std::vector<server_grounding::number_entry> got;
        ++t.assertions;
        try {
            got = server_grounding::grounding_numbers(source);
        } catch (const std::exception & e) {
            ++t.failures;
            t.out << t.indent() << "MISMATCH : " << name
                  << " unexpected throw: " << e.what() << "\n";
            continue;
        }
        const json & want = c.at("expected");
        if (got.size() != want.size()) {
            ++t.failures;
            t.out << t.indent() << "MISMATCH : " << name << " got " << got.size()
                  << " entries, want " << want.size() << "\n";
            continue;
        }
        for (size_t i = 0; i < got.size(); ++i) {
            const json & we = want.at(i);
            ++t.assertions;
            if (!server_grounding::dec_eq(got[i].value, dec_from_json(we.at("value")))) {
                ++t.failures;
                t.out << t.indent() << "MISMATCH : " << name << " entry[" << i
                      << "] value got " << server_grounding::dec_str(got[i].value)
                      << " want " << we.at("value").dump_safe() << " (reference str "
                      << we.at("value_str").get<std::string>() << ")\n";
            }
            const json & wspans = we.at("spans");
            ++t.assertions;
            if (got[i].spans.size() != wspans.size()) {
                ++t.failures;
                t.out << t.indent() << "MISMATCH : " << name << " entry[" << i
                      << "] got " << got[i].spans.size() << " spans, want "
                      << wspans.size() << "\n";
                continue;
            }
            for (size_t j = 0; j < wspans.size(); ++j) {
                ++t.assertions;
                const int64_t ws = wspans.at(j).at(0).get<int64_t>();
                const int64_t wend = wspans.at(j).at(1).get<int64_t>();
                if (got[i].spans[j].start != ws || got[i].spans[j].end != wend) {
                    ++t.failures;
                    t.out << t.indent() << "MISMATCH : " << name << " entry[" << i
                          << "] span[" << j << "] got (" << got[i].spans[j].start
                          << ", " << got[i].spans[j].end << ") want (" << ws
                          << ", " << wend << ")\n";
                }
            }
        }
    }
}

// source / fuzz_source: {"text", "normalize", "spec", "result":
// {"ebnf" | "json_schema": str}} | error case (throw parity; messages
// are provenance-only, per the header convention).
void test_source_section(testing & t, const json & goldens, const char * section) {
    const json & cases = goldens.at("sections").at(section);
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        const std::string name = case_name(section, k) +
                                 clip(c.at("spec").dump_safe(), 48);
        const std::string text = c.at("text").get<std::string>();
        const bool normalize = c.at("normalize").get<bool>();
        const json & spec = c.at("spec");
        if (c.contains("error_type")) {
            ++t.assertions;
            bool threw = false;
            try {
                server_grounding::Source src(text, normalize);
                (void) src.constraint(spec);
            } catch (const std::exception &) {
                threw = true;
            }
            if (!threw) {
                ++t.failures;
                t.out << t.indent() << "MISMATCH : " << name
                      << " expected throw ("
                      << c.at("error_type").get<std::string>()
                      << "), port returned\n";
            }
            continue;
        }
        ++t.assertions;
        bool got_ebnf = false;
        std::string got;
        try {
            server_grounding::Source src(text, normalize);
            const json res = src.constraint(spec);
            if (res.contains("ebnf")) {
                got_ebnf = true;
                got = res.at("ebnf").get<std::string>();
            } else {
                got = res.at("json_schema").get<std::string>();
            }
        } catch (const std::exception & e) {
            ++t.failures;
            t.out << t.indent() << "MISMATCH : " << name
                  << " unexpected throw: " << e.what() << "\n";
            continue;
        }
        const json & want = c.at("result");
        const bool want_ebnf = want.contains("ebnf");
        const std::string want_val =
            want.at(want_ebnf ? "ebnf" : "json_schema").get<std::string>();
        if (got_ebnf != want_ebnf || got != want_val) {
            ++t.failures;
            t.out << t.indent() << "MISMATCH : " << name
                  << (got_ebnf != want_ebnf
                          ? " wrong key (" + std::string(got_ebnf ? "ebnf"
                                                                  : "json_schema") +
                                " vs " + (want_ebnf ? "ebnf" : "json_schema") + ")"
                          : " value")
                  << " got [" << clip(got, 120) << "] (len " << got.size()
                  << ") want [" << clip(want_val, 120) << "] (len "
                  << want_val.size() << ")\n";
        }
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
        std::cerr << "usage: test-grounding <goldens.json> [filter-regex]\n"
                  << "goldens: tests/heuristics/grounding.json "
                     "(regenerate: tests/heuristics/gen_grounding.py)\n";
        return 2;
    }
    if (argc > 2) {
        t.set_filter(argv[2]);
    }

    const json goldens = json::parse(read_file(argv[1]));

    t.test("state_only",         [&](testing &) { test_gate_section(t, goldens, "state_only", server_grounding::state_only); });
    t.test("document_only",      [&](testing &) { test_gate_section(t, goldens, "document_only", server_grounding::document_only); });
    t.test("numeral_convention", [&](testing &) { test_convention_section(t, goldens, "numeral_convention"); });
    t.test("numeral_values",     [&](testing &) { test_values_section(t, goldens, "numeral_values"); });
    t.test("numbers",            [&](testing &) { test_numbers_section(t, goldens, "numbers"); });
    t.test("fuzz_numbers",       [&](testing &) { test_numbers_section(t, goldens, "fuzz_numbers"); });
    t.test("fuzz_convention",    [&](testing &) { test_convention_section(t, goldens, "fuzz_convention"); });
    t.test("fuzz_gates",         [&](testing &) { test_fuzz_gates_section(t, goldens); });
    t.test("source",          [&](testing &) { test_source_section(t, goldens, "source"); });
    t.test("fuzz_source",     [&](testing &) { test_source_section(t, goldens, "fuzz_source"); });

    return t.summary();
}
