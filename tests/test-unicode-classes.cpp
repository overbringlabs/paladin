// Golden replay for the shared Unicode classification utility
// (tools/server/server-unicode-classes).
//
// The table is generated, never hand-scoped (L-20261215-03 rule 1):
//   python3 tests/heuristics/gen_unicode_classes.py
// probes CPython for every codepoint 0x0000-0x10FFFF (str.isspace, re \d +
// int() value, re \w, str.isdigit, unicodedata.category == "Sc",
// str.isalpha, chr(cp).upper()),
// range-compresses the runs, and writes
// tools/server/server-unicode-classes-data.inc (compiled into the utility)
// plus tests/heuristics/unicode-classes.json (meta + recorded ranges +
// the sparse upper map + the differential battery). This test pins the
// compiled utility against BOTH sides of that chain:
//   ranges  - the recorded table's structural invariants (sorted, disjoint,
//             domain, flag implications probed from CPython).
//   battery - every range boundary + seeded samples + ASCII/upper corners:
//             the utility's predicates vs the recorded Python probe results.
//   sweep   - the full domain: the utility (binary search over the compiled
//             .inc ranges) vs an independent flat table built from the
//             recorded golden ranges (different algorithm, different data
//             source - compiled table == recorded table everywhere), and
//             the same completeness proof for the sparse upper map.
//
// usage: test-unicode-classes <goldens.json> [filter-regex]

#include "testing.h"

#include "server-unicode-classes.h"

#include "json.h"

// Same-type alias redeclaration is legal when server-common.h is also included.
using json = common_json;

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

constexpr uint32_t CP_MAX = 0x10FFFF;

std::string read_file(const char * path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        std::cerr << "test-unicode-classes: cannot open goldens: " << path << "\n";
        std::exit(2);
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

void check_eq(testing & t, const std::string & name, const json & got, const json & want) {
    ++t.assertions;
    if (got == want) {
        return;
    }
    ++t.failures;
    t.out << t.indent() << "MISMATCH : " << name << "\n";
    t.out << t.indent() << "  got : " << got.dump_safe() << "\n";
    t.out << t.indent() << "  want: " << want.dump_safe() << "\n";
}

// The recorded ranges as the utility's flag bits.
struct range_row {
    uint32_t lo;
    uint32_t hi;
    uint8_t flags;
    uint8_t nd0;
};

std::vector<range_row> load_ranges(const json & goldens) {
    std::vector<range_row> rows;
    for (const auto & e : goldens.at("ranges")) {
        rows.push_back({static_cast<uint32_t>(e[0].get<int64_t>()),
                        static_cast<uint32_t>(e[1].get<int64_t>()),
                        static_cast<uint8_t>(e[2].get<int64_t>()),
                        static_cast<uint8_t>(e[3].get<int64_t>())});
    }
    return rows;
}

// The recorded sparse upper map (cp -> upper-mapped codepoints).
struct upper_row {
    uint32_t cp;
    std::vector<uint32_t> cps;
};

std::vector<upper_row> load_upper(const json & goldens) {
    std::vector<upper_row> rows;
    for (const auto & e : goldens.at("upper_map")) {
        upper_row row;
        row.cp = static_cast<uint32_t>(e[0].get<int64_t>());
        for (const auto & c : e[1]) {
            row.cps.push_back(static_cast<uint32_t>(c.get<int64_t>()));
        }
        rows.push_back(std::move(row));
    }
    return rows;
}

void test_ranges(testing & t, const std::vector<range_row> & rows) {
    // sorted, disjoint, inside the domain
    bool order_ok = true;
    bool domain_ok = true;
    for (size_t i = 0; i < rows.size(); ++i) {
        if (rows[i].lo > rows[i].hi || rows[i].hi > CP_MAX) {
            domain_ok = false;
        }
        if (i > 0 && rows[i].lo <= rows[i - 1].hi) {
            order_ok = false;
        }
    }
    check_eq(t, "ranges sorted+disjoint", json(order_ok), json(true));
    check_eq(t, "ranges in domain", json(domain_ok), json(true));
    // flag domain + the probed implications: F_DIGIT implies F_WORD and
    // F_ISDIGIT (\d == Nd, Nd is alnum/isdigit - probed, 0 mismatches);
    // F_SPACE never co-occurs with F_WORD/F_DIGIT and F_SCUR never
    // co-occurs with any other class (categories are disjoint - probed).
    bool flags_ok = true;
    for (const auto & r : rows) {
        if (r.flags > 63 || (r.flags & 2) && r.nd0 > 9) {
            flags_ok = false;
        }
        if ((r.flags & 2) && (r.flags & 4) == 0) {
            flags_ok = false;
        }
        if ((r.flags & 2) && (r.flags & 8) == 0) {
            flags_ok = false;
        }
        if ((r.flags & 1) && (r.flags & 6) != 0) {
            flags_ok = false;
        }
        if ((r.flags & 16) && (r.flags & 7) != 0) {
            flags_ok = false;
        }
        if ((r.flags & 32) && (r.flags & 4) == 0) {
            flags_ok = false;  // isalpha implies \w (isalpha -> isalnum -> word)
        }
        if ((r.flags & 32) && ((r.flags & 2) || (r.flags & 8) || (r.flags & 16))) {
            flags_ok = false;  // L* is disjoint from Nd / digit-property / Sc
        }
    }
    check_eq(t, "ranges flags implications", json(flags_ok), json(true));
}

void test_battery(testing & t, const json & goldens) {
    const json & cases = goldens.at("battery");
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        const uint32_t cp = static_cast<uint32_t>(c.at("cp").get<int64_t>());
        const std::string name =
            "battery[" + std::to_string(k) + "] U+" +
            (cp <= 0xFFFF ? "0000" : "") + std::to_string(cp);
        // one assertion per predicate; the value check rides with digit
        check_eq(t, name + " space", json(unicode_classes::uc_space(cp)),
                 c.at("space"));
        check_eq(t, name + " word", json(unicode_classes::uc_word(cp)),
                 c.at("word"));
        check_eq(t, name + " digit", json(unicode_classes::uc_digit(cp)),
                 c.at("digit"));
        check_eq(t, name + " isdigit", json(unicode_classes::uc_isdigit(cp)),
                 c.at("isdigit"));
        check_eq(t, name + " scur", json(unicode_classes::uc_scur(cp)),
                 c.at("scur"));
        check_eq(t, name + " alpha", json(unicode_classes::uc_alpha(cp)),
                 c.at("alpha"));
        const uint32_t *up_cps = nullptr;
        size_t up_len = 0;
        const bool up_mapped = unicode_classes::uc_upper_map(cp, up_cps, up_len);
        const json & want_up = c.at("upper");
        if (want_up.is_null()) {
            check_eq(t, name + " upper", json(up_mapped), json(false));
        } else {
            std::vector<int64_t> got_up(up_cps,
                                        up_cps + (up_mapped ? up_len : 0));
            check_eq(t, name + " upper", json(got_up), want_up);
        }
        if (c.at("digit").get<bool>()) {
            check_eq(t, name + " nd_value",
                     json(static_cast<int64_t>(unicode_classes::uc_nd_value(cp))),
                     c.at("nd_value"));
        }
    }
}

void test_sweep(testing & t, const std::vector<range_row> & rows) {
    // An independent lookup: a flat per-codepoint table built from the
    // RECORDED ranges (the .inc data the utility compiles is a different
    // artifact - equality over the full domain is the completeness proof).
    std::vector<uint8_t> flat(CP_MAX + 1, 0);
    for (const auto & r : rows) {
        for (uint32_t cp = r.lo; cp <= r.hi; ++cp) {
            flat[cp] |= r.flags;
        }
    }
    size_t mismatches = 0;
    std::string first;
    for (uint32_t cp = 0; cp <= CP_MAX && mismatches < 64; ++cp) {
        const uint8_t want = flat[cp];
        uint8_t got = 0;
        if (unicode_classes::uc_space(cp)) {
            got |= 1;
        }
        if (unicode_classes::uc_word(cp)) {
            got |= 4;
        }
        if (unicode_classes::uc_digit(cp)) {
            got |= 2;
        }
        if (unicode_classes::uc_isdigit(cp)) {
            got |= 8;
        }
        if (unicode_classes::uc_scur(cp)) {
            got |= 16;
        }
        if (unicode_classes::uc_alpha(cp)) {
            got |= 32;
        }
        if (got != want) {
            ++mismatches;
            if (first.empty()) {
                first = "U+" + std::to_string(cp) + " got " +
                        std::to_string(got) + " want " + std::to_string(want);
            }
        }
        if (want & 2) {
            const uint32_t v = unicode_classes::uc_nd_value(cp);
            if (v > 9) {
                ++mismatches;
                if (first.empty()) {
                    first = "U+" + std::to_string(cp) + " nd_value " +
                            std::to_string(v);
                }
            }
        }
    }
    check_eq(t, "sweep full domain", json(static_cast<int64_t>(mismatches)),
             json(static_cast<int64_t>(0)));
    if (mismatches != 0) {
        t.out << t.indent() << "  first mismatch: " << first << "\n";
    }
}

void test_upper_sweep(testing & t, const std::vector<upper_row> & rows) {
    // Same completeness proof as the range sweep, for the sparse upper map:
    // a flat per-codepoint map built from the RECORDED entries vs the
    // compiled .inc table over the full domain.
    std::unordered_map<uint32_t, std::vector<uint32_t>> flat;
    flat.reserve(rows.size() * 2);
    for (const auto & r : rows) {
        flat[r.cp] = r.cps;
    }
    size_t mismatches = 0;
    std::string first;
    for (uint32_t cp = 0; cp <= CP_MAX && mismatches < 64; ++cp) {
        const uint32_t *got_cps = nullptr;
        size_t got_len = 0;
        const bool got_mapped = unicode_classes::uc_upper_map(cp, got_cps, got_len);
        const auto want = flat.find(cp);
        bool ok;
        if (want == flat.end()) {
            ok = !got_mapped;
        } else {
            ok = got_mapped && got_len == want->second.size() &&
                 std::equal(want->second.begin(), want->second.end(), got_cps);
        }
        if (!ok) {
            ++mismatches;
            if (first.empty()) {
                first = "U+" + std::to_string(cp) +
                        (got_mapped ? " mapped len " + std::to_string(got_len)
                                    : std::string(" identity"));
            }
        }
    }
    check_eq(t, "upper sweep full domain", json(static_cast<int64_t>(mismatches)),
             json(static_cast<int64_t>(0)));
    if (mismatches != 0) {
        t.out << t.indent() << "  first mismatch: " << first << "\n";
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
        std::cerr << "usage: test-unicode-classes <goldens.json> [filter-regex]\n"
                  << "goldens: tests/heuristics/unicode-classes.json "
                     "(regenerate: tests/heuristics/gen_unicode_classes.py)\n";
        return 2;
    }
    if (argc > 2) {
        t.set_filter(argv[2]);
    }

    const json goldens = json::parse(read_file(argv[1]));
    const std::vector<range_row> rows = load_ranges(goldens);
    const std::vector<upper_row> up_rows = load_upper(goldens);

    t.test("ranges",      [&](testing &) { test_ranges(t, rows); });
    t.test("battery",     [&](testing &) { test_battery(t, goldens); });
    t.test("sweep",       [&](testing &) { test_sweep(t, rows); });
    t.test("upper_sweep", [&](testing &) { test_upper_sweep(t, up_rows); });

    return t.summary();
}
