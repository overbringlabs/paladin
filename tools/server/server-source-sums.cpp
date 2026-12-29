// D7 ph1 port of clairic_runtime/source_sums.py (reference sha in the
// battery meta). See server-source-sums.h for the surface contract and the
// documented domain limits. Line refs are to source_sums.py as recorded in
// tests/heuristics/source-sums.json meta.

#include "server-source-sums.h"

#include "server-ar-schema.h"
#include "server-grounding.h"
#include "server-image-rows.h"
#include "server-printed-numbers.h"
#include "server-regex-vm.h"
#include "server-unicode-classes.h"

#include "hash/hash.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace server_source_sums {

namespace {

using server_grounding::dec;
using server_regex_vm::cp_span;
using server_regex_vm::u32;
using server_regex_vm::u32s;
using server_regex_vm::u32sv;

// source_sums.py:13-14
constexpr int64_t k_max_source_candidates = 512;
constexpr int64_t k_max_operands = 32;

// source_sums.py:46 INSTRUCTION (970 chars, no parentheses - raw literal safe)
constexpr const char * k_instruction =
    R"(Select the printed numeric source occurrences that are operands of the requested sum. Follow the field instructions to identify the requested entities, rows, scope and inclusions. Return exactly one compact JSON array of candidate IDs in their source order. Include every matching occurrence once, even when different occurrences have equal amounts. Select the final amount for each requested record; do not also select its component amounts when those components are already included in that final amount. Exclude unrelated amounts, dates, identifiers and aggregate totals outside the requested scope. Do not calculate the sum, invent an amount, deduplicate equal source occurrences or reuse an ID. The original document is reproduced verbatim below; candidate contexts are source excerpts. Return null if no requested operands are present or the operand scope cannot be determined. A printed zero or negative amount is present. End immediately after the array or null.)";

// validate_result's except-Exception carrier: str(error) becomes the result.
struct py_error : std::runtime_error {
    explicit py_error(std::string msg) : std::runtime_error(std::move(msg)) {}
};

// ------------------------------------------------------------- py helpers

// re.IGNORECASE fold: ASCII + U+017F (probed; header-documented limit).
u32 py_ci_fold(u32 cp) {
    if (cp >= U'A' && cp <= U'Z') {
        return cp + 32;
    }
    if (cp == 0x017f) {
        return U's';
    }
    return cp;
}

// str.upper() fold for the prefix walk/normalization: ASCII + U+017F. The
// currency-code windows and the normalized prefix are ASCII in the port
// (windows only match when every char folds to A-Z), so the exotic upper()
// expansions (U+212A, fullwidth) are unreachable - documented limit.
u32 py_upper_cp(u32 cp) {
    if (cp >= U'a' && cp <= U'z') {
        return cp - 32;
    }
    if (cp == 0x017f) {
        return U'S';
    }
    return cp;
}

// str.isalnum(): re \w minus '_' (the generator's probed equivalence:
// \w == isalnum-or-underscore, 0 mismatches over the full domain).
bool is_alnum_cp(u32 cp) {
    return unicode_classes::uc_word(cp) && cp != U'_';
}

// strip(" \t.;,") membership (source_sums.py:144).
bool is_strip_char(u32 cp) {
    return cp == U' ' || cp == U'\t' || cp == U'.' || cp == U';' || cp == U',';
}

// Python str repr of a byte string: quote preference, escapes, \xNN for
// the non-printables. UTF-8 bytes >= 0x80 pass through (printable
// approximation; battery strings are ASCII).
std::string py_repr_str(std::string_view s) {
    const bool has_single = s.find('\'') != std::string_view::npos;
    const bool has_double = s.find('"') != std::string_view::npos;
    const char quote = (has_single && !has_double) ? '"' : '\'';
    std::string out;
    out.reserve(s.size() + 2);
    out += quote;
    for (unsigned char ch : s) {
        if (ch == (unsigned char)quote || ch == '\\') {
            out += '\\';
            out += (char)ch;
        } else if (ch == '\n') {
            out += "\\n";
        } else if (ch == '\r') {
            out += "\\r";
        } else if (ch == '\t') {
            out += "\\t";
        } else if (ch < 0x20 || ch == 0x7f) {
            char buf[8];
            std::snprintf(buf, sizeof(buf), "\\x%02x", ch);
            out += buf;
        } else {
            out += (char)ch;
        }
    }
    out += quote;
    return out;
}

std::string py_pformat(const json & v);

std::string py_repr_value(const json & v) {
    if (v.is_null()) {
        return "None";
    }
    if (v.is_boolean()) {
        return v.get<bool>() ? "True" : "False";
    }
    if (v.is_number_integer()) {
        return std::to_string(v.get<int64_t>());
    }
    if (v.is_number_float()) {
        return server_grounding::py_float_repr(v.get<double>());
    }
    if (v.is_string()) {
        return py_repr_str(v.get<std::string>());
    }
    return py_pformat(v);
}

// pprint.pformat subset: single line, dict keys sorted (battery schemas
// stay under 80 columns - header-documented).
std::string py_pformat(const json & v) {
    if (v.is_object()) {
        std::vector<std::string> keys;
        for (const auto & [key, val] : v.items()) {
            (void)val;
            keys.push_back(key);
        }
        std::sort(keys.begin(), keys.end());
        std::string out = "{";
        for (size_t i = 0; i < keys.size(); ++i) {
            if (i) {
                out += ", ";
            }
            out += py_repr_str(keys[i]) + ": " + py_pformat(v.at(keys[i]));
        }
        out += "}";
        return out;
    }
    if (v.is_array()) {
        std::string out = "[";
        for (size_t i = 0; i < v.size(); ++i) {
            if (i) {
                out += ", ";
            }
            out += py_pformat(v.at(i));
        }
        out += "]";
        return out;
    }
    return py_repr_value(v);
}

// json.dumps string escaping. ensure_ascii: cp < 0x20 -> \uXXXX (named
// shortcuts), 0x7f and cp > 0x7e -> \uXXXX (+ surrogate pairs), else
// verbatim except " and \. !ensure_ascii: only " \ and cp < 0x20 escaped.
std::string py_json_escape_str(std::string_view s, bool ensure_ascii) {
    const u32s cps = server_regex_vm::utf8_decode(s);
    std::string out = "\"";
    for (u32 cp : cps) {
        switch (cp) {
            case U'"': out += "\\\""; continue;
            case U'\\': out += "\\\\"; continue;
            case U'\b': out += "\\b"; continue;
            case U'\f': out += "\\f"; continue;
            case U'\n': out += "\\n"; continue;
            case U'\r': out += "\\r"; continue;
            case U'\t': out += "\\t"; continue;
            default: break;
        }
        bool escaped = false;
        if (cp < 0x20) {
            char buf[8];
            std::snprintf(buf, sizeof(buf), "\\u%04x", cp);
            out += buf;
            escaped = true;
        } else if (ensure_ascii && (cp == 0x7f || cp > 0x7e)) {
            if (cp <= 0xffff) {
                char buf[8];
                std::snprintf(buf, sizeof(buf), "\\u%04x", cp);
                out += buf;
            } else {
                const u32 v = cp - 0x10000;
                const u32 hi = 0xd800 + (v >> 10);
                const u32 lo = 0xdc00 + (v & 0x3ff);
                char buf[16];
                std::snprintf(buf, sizeof(buf), "\\u%04x\\u%04x", hi, lo);
                out += buf;
            }
            escaped = true;
        }
        if (!escaped) {
            out += server_regex_vm::utf8_encode(u32sv(&cp, 1));
        }
    }
    out += "\"";
    return out;
}

// json.dumps(value, ensure_ascii=False, separators=(",", ":")) - compact,
// insertion-order objects (reference: prompt candidate display, 237).
std::string py_dumps_compact(const json & v) {
    if (v.is_null()) {
        return "null";
    }
    if (v.is_boolean()) {
        return v.get<bool>() ? "true" : "false";
    }
    if (v.is_number_integer()) {
        return std::to_string(v.get<int64_t>());
    }
    if (v.is_number_float()) {
        return server_grounding::py_float_repr(v.get<double>());
    }
    if (v.is_string()) {
        return py_json_escape_str(v.get<std::string>(), false);
    }
    if (v.is_array()) {
        std::string out = "[";
        for (size_t i = 0; i < v.size(); ++i) {
            if (i) {
                out += ",";
            }
            out += py_dumps_compact(v.at(i));
        }
        out += "]";
        return out;
    }
    std::string out = "{";
    bool first = true;
    for (const auto & [key, val] : v.items()) {
        if (!first) {
            out += ",";
        }
        first = false;
        out += py_json_escape_str(key, false) + ":" + py_dumps_compact(val);
    }
    out += "}";
    return out;
}

// source_sums.py:49-56 canonical(): json.dumps(sort_keys=True,
// ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode().
std::string py_canonical(const json & v) {
    if (v.is_null()) {
        return "null";
    }
    if (v.is_boolean()) {
        return v.get<bool>() ? "true" : "false";
    }
    if (v.is_number_integer()) {
        return std::to_string(v.get<int64_t>());
    }
    if (v.is_number_float()) {
        const double d = v.get<double>();
        if (std::isnan(d) || std::isinf(d)) {
            // allow_nan=False: ValueError, str() is the message.
            throw py_error("Out of range float values are not JSON compliant");
        }
        return server_grounding::py_float_repr(d);
    }
    if (v.is_string()) {
        return py_json_escape_str(v.get<std::string>(), false);
    }
    if (v.is_array()) {
        std::string out = "[";
        for (size_t i = 0; i < v.size(); ++i) {
            if (i) {
                out += ",";
            }
            out += py_canonical(v.at(i));
        }
        out += "]";
        return out;
    }
    std::vector<std::string> keys;
    for (const auto & [key, val] : v.items()) {
        (void)val;
        keys.push_back(key);
    }
    std::sort(keys.begin(), keys.end());
    std::string out = "{";
    for (size_t i = 0; i < keys.size(); ++i) {
        if (i) {
            out += ",";
        }
        out += py_json_escape_str(keys[i], false) + ":" + py_canonical(v.at(keys[i]));
    }
    out += "}";
    return out;
}

std::string sha256_hex(std::string_view bytes) {
    return hash_sha256_hex(bytes.data(), bytes.size());
}

std::string cp_slice_str(const u32s & cps, size_t start, size_t end) {
    return server_regex_vm::utf8_encode(u32sv(cps.data() + start, end - start));
}

// ------------------------------------------------------------- scanners

// _CURRENCY_CODES (source_sums.py:20-42) membership of the 3-char window.
bool currency_code_window(const u32s & window) {
    if (window.size() != 3) {
        return false;
    }
    static const std::set<std::u32string> codes = {
        U"USD", U"EUR", U"GBP", U"JPY", U"CNY", U"INR", U"AUD", U"CAD",
        U"CHF", U"HKD", U"NZD", U"SGD", U"SEK", U"NOK", U"DKK", U"KRW",
        U"BRL", U"MXN", U"ZAR",
    };
    return codes.count(window) > 0;
}

// _AMOUNT_PREFIX (source_sums.py:43-45) fullmatch groups. The scanner is
// deterministic: open/ws/sign runs are forced by disjoint character
// classes; for the currency group the None branch cannot rescue a failed
// [A-Z]{3} branch (the remainder then starts with an A-Z char the `after`
// class rejects), so "$" / 3-upper / None is tried once, in order.
struct amount_prefix_match {
    bool matched = false;
    bool has_open = false;     // open group: "(" participated
    std::string before;        // "" | "+" | "-" (never None: [+-]? always participates)
    bool has_currency = false; // currency group participated
    std::string currency;      // "$" or three A-Z
    std::string after;         // "" | "+" | "-"
};

bool amount_prefix_fullmatch(const std::string & norm, amount_prefix_match & m) {
    const size_t n = norm.size();
    size_t p = 0;
    auto ws = [&] {
        while (p < n && (norm[p] == ' ' || norm[p] == '\t')) {
            ++p;
        }
    };
    if (p < n && norm[p] == '(') {
        m.has_open = true;
        ++p;
    }
    ws();
    if (p < n && (norm[p] == '+' || norm[p] == '-')) {
        m.before = norm[p];
        ++p;
    }
    ws();
    if (p < n && norm[p] == '$') {
        m.has_currency = true;
        m.currency = "$";
        ++p;
    } else if (p + 3 <= n && norm[p] >= 'A' && norm[p] <= 'Z' && norm[p + 1] >= 'A' &&
               norm[p + 1] <= 'Z' && norm[p + 2] >= 'A' && norm[p + 2] <= 'Z') {
        m.has_currency = true;
        m.currency = norm.substr(p, 3);
        p += 3;
    }
    ws();
    if (p < n && (norm[p] == '+' || norm[p] == '-')) {
        m.after = norm[p];
        ++p;
    }
    ws();
    m.matched = (p == n);
    return m.matched;
}

// _signed_readings date rule (111-113): re.match(r"\d{4}-\d{2}-\d{2}(?!\d)",
// source[left:]) - \d is the Nd class (probed == re \d).
bool date_rule_match(const u32s & s, size_t left) {
    size_t i = left;
    auto digits = [&](int count) {
        for (int d = 0; d < count; ++d) {
            if (i >= s.size() || !unicode_classes::uc_digit(s[i])) {
                return false;
            }
            ++i;
        }
        return true;
    };
    if (!digits(4)) {
        return false;
    }
    if (i >= s.size() || s[i] != U'-') {
        return false;
    }
    ++i;
    if (!digits(2)) {
        return false;
    }
    if (i >= s.size() || s[i] != U'-') {
        return false;
    }
    ++i;
    if (!digits(2)) {
        return false;
    }
    return i >= s.size() || !unicode_classes::uc_digit(s[i]);
}

// _SUM.search (source_sums.py:15, 82): ^\s*(?:the\s+)?sum\s+of\b IGNORECASE.
// ^ anchors at the string start (no MULTILINE); the greedy \s*/\s+ runs
// have no recoverable backtracks (the group tails start with non-space
// chars); the optional "the" group is tried first, then skipped.
bool ci_lit(const u32s & s, size_t p, u32sv lit) {
    if (p + lit.size() > s.size()) {
        return false;
    }
    for (size_t k = 0; k < lit.size(); ++k) {
        if (py_ci_fold(s[p + k]) != py_ci_fold(lit[k])) {
            return false;
        }
    }
    return true;
}

bool sum_phrase_search(const u32s & s) {
    size_t i = 0;
    while (i < s.size() && unicode_classes::uc_space(s[i])) {
        ++i;
    }
    for (int attempt = 0; attempt < 2; ++attempt) {
        size_t p = i;
        if (attempt == 0) {
            if (!ci_lit(s, p, U"the")) {
                continue;
            }
            p += 3;
            size_t q = p;
            while (q < s.size() && unicode_classes::uc_space(s[q])) {
                ++q;
            }
            if (q == p) {
                continue; // \s+ needs at least one
            }
            p = q;
        }
        if (!ci_lit(s, p, U"sum")) {
            continue;
        }
        p += 3;
        size_t q = p;
        while (q < s.size() && unicode_classes::uc_space(s[q])) {
            ++q;
        }
        if (q == p) {
            continue;
        }
        p = q;
        if (!ci_lit(s, p, U"of")) {
            continue;
        }
        p += 2;
        // \b after "of": the previous char 'f' is \w -> boundary iff at end
        // or the next char is not \w.
        if (p < s.size() && unicode_classes::uc_word(s[p])) {
            continue;
        }
        return true;
    }
    return false;
}

// _PROTECTED.search (source_sums.py:16-19, 83): unanchored
// \b(?:...)\b IGNORECASE. Every alternative starts and ends with a word
// char, so the leading \b at p means p == 0 or !\w(s[p-1]), and the
// trailing \b at q means q == end or !\w(s[q]). Alternatives are tried in
// order; the copy/copies/copied overlap resolves through the closing \b
// ("copies" fails "copy" there, then matches).
bool protected_search(const u32s & s) {
    static const std::vector<u32s> words = {
        U"not",  U"never", U"no",       U"without", U"don't", U"avoid",
        U"unless", U"if",  U"copy",     U"copies",  U"copied", U"printed",
        U"verbatim", U"literal", U"quoted", U"label", U"named", U"called",
    };
    for (size_t p = 0; p < s.size(); ++p) {
        if (p > 0 && unicode_classes::uc_word(s[p - 1])) {
            continue; // no \b before the alternation
        }
        for (const auto & w : words) {
            if (!ci_lit(s, p, u32sv(w.data(), w.size()))) {
                continue;
            }
            const size_t q = p + w.size();
            if (q < s.size() && unicode_classes::uc_word(s[q])) {
                continue; // no \b after
            }
            return true;
        }
    }
    return false;
}

// ------------------------------------------------------- signed readings

// {value.copy_abs().copy_negate() if negative else value.copy_abs()
// for value in values} (148-151): the set dedups by numeric equality;
// insertion order is unobservable (len == 1 gate + sorted(str) options).
std::vector<dec> transform_values(const std::vector<dec> & values, bool negative) {
    std::vector<dec> out;
    for (const dec & v : values) {
        dec r = v;
        r.neg = negative; // copy_abs() clears; copy_negate() iff negative
        bool seen = false;
        for (const dec & x : out) {
            if (server_grounding::dec_eq(x, r)) {
                seen = true;
                break;
            }
        }
        if (!seen) {
            out.push_back(r);
        }
    }
    return out;
}

// _signed_readings (source_sums.py:87-151).
std::vector<dec> signed_readings(const u32s & s, size_t start, size_t end,
                                 const std::vector<dec> & values) {
    std::vector<dec> out;
    const std::optional<cp_span> numeral =
        server_grounding::numeral_run_search(u32sv(s.data(), s.size()), start, end);
    if (!numeral) {
        return out;
    }
    const size_t left = numeral->start;

    // Prefix walk (96-108): " \t(+-\u2212" + Sc chars, or 3-char currency
    // windows whose upper() is a code and whose 4th-back char is not alnum
    // (or the window starts at 3). The Python negative-index wrap is
    // unreachable: windows shorter than 3 never match a code, and the
    // `and` short-circuits before source[prefix_start - 4].
    size_t prefix_start = left;
    const size_t limit = left > 64 ? left - 64 : 0;
    while (prefix_start > limit) {
        const u32 ch = s[prefix_start - 1];
        if (ch == U' ' || ch == U'\t' || ch == U'(' || ch == U'+' || ch == U'-' ||
            ch == 0x2212 || unicode_classes::uc_scur(ch)) {
            --prefix_start;
        } else {
            const size_t ws = prefix_start > 3 ? prefix_start - 3 : 0;
            u32s window;
            for (size_t k = ws; k < prefix_start; ++k) {
                window += py_upper_cp(s[k]);
            }
            if (currency_code_window(window) &&
                (prefix_start == 3 || !is_alnum_cp(s[prefix_start - 4]))) {
                prefix_start -= 3;
            } else {
                break;
            }
        }
    }
    const size_t prefix_len = left - prefix_start;

    // first = prefix_start + len(prefix) - len(prefix.lstrip()) (110):
    // index of the first non-whitespace char in the prefix (left when the
    // prefix is all whitespace).
    size_t first_off = 0;
    while (first_off < prefix_len && unicode_classes::uc_space(s[prefix_start + first_off])) {
        ++first_off;
    }
    const size_t first = prefix_start + first_off;

    // stripped prefix (111/121): both ends, Unicode whitespace.
    size_t a = prefix_start;
    size_t b = left;
    while (a < b && unicode_classes::uc_space(s[a])) {
        ++a;
    }
    while (b > a && unicode_classes::uc_space(s[b - 1])) {
        --b;
    }
    const u32s stripped(s.data() + a, b - a);

    // Date rule (111-114): "-"-only stripped prefix + ISO date at the
    // numeral -> all readings positive.
    if ((stripped == U"-" || stripped == U"\u2212") && date_rule_match(s, left)) {
        return transform_values(values, false);
    }
    // Sign rule (115-123): an alnum-adjacent +/- in the prefix.
    if (first < left && (s[first] == U'+' || s[first] == U'-' || s[first] == 0x2212) &&
        first > 0 && is_alnum_cp(s[first - 1])) {
        if (stripped == U"+" || stripped == U"-" || stripped == U"\u2212") {
            return transform_values(values, false);
        }
        return out; // empty set
    }

    // Normalization (124-133): Sc -> "$", U+2212 -> "-", char.upper(),
    // then lstrip (Unicode whitespace).
    u32s normalized;
    normalized.reserve(prefix_len);
    for (size_t k = prefix_start; k < left; ++k) {
        const u32 ch = s[k];
        if (unicode_classes::uc_scur(ch)) {
            normalized += U'$';
        } else if (ch == 0x2212) {
            normalized += U'-';
        } else {
            normalized += py_upper_cp(ch);
        }
    }
    size_t ns = 0;
    while (ns < normalized.size() && unicode_classes::uc_space(normalized[ns])) {
        ++ns;
    }
    // The normalized prefix is ASCII in the port (window chars fold to
    // A-Z or are rejected; walk chars are ASCII + the two mapped above).
    const std::string norm_str = cp_slice_str(normalized, ns, normalized.size());
    amount_prefix_match m;
    if (!amount_prefix_fullmatch(norm_str, m)) {
        return out;
    }
    if (!m.before.empty() && !m.after.empty()) {
        return out; // (135): both signs present
    }
    const std::string explicit_sign = !m.before.empty() ? m.before : m.after;
    bool negative = explicit_sign == "-";

    if (m.has_open) {
        // Accounting-paren open path (139-147): after = source[end:] (or
        // shifted one left when the char before end is ")"); closing =
        // re.match("[ \t]*\)"); explicit sign or no closing -> empty.
        const size_t after_start = (end > 0 && s[end - 1] == U')') ? end - 1 : end;
        size_t k = after_start;
        while (k < s.size() && (s[k] == U' ' || s[k] == U'\t')) {
            ++k;
        }
        const bool has_closing = k < s.size() && s[k] == U')';
        if (!has_closing || !explicit_sign.empty()) {
            return out;
        }
        // rest = after[closing.end():].split("\n", 1)[0].strip(" \t.;,")
        size_t rest_a = k + 1;
        size_t rest_b = rest_a;
        while (rest_b < s.size() && s[rest_b] != U'\n') {
            ++rest_b;
        }
        while (rest_a < rest_b && is_strip_char(s[rest_a])) {
            ++rest_a;
        }
        while (rest_b > rest_a && is_strip_char(s[rest_b - 1])) {
            --rest_b;
        }
        const bool rest_empty = rest_a >= rest_b;
        // numeral[0] contains "." or ","?
        bool numeral_has_sep = false;
        for (size_t q = numeral->start; q < numeral->end; ++q) {
            if (s[q] == U'.' || s[q] == U',') {
                numeral_has_sep = true;
                break;
            }
        }
        negative = m.has_currency || numeral_has_sep || rest_empty;
    }
    return transform_values(values, negative);
}

}  // namespace

// _source_candidates (source_sums.py:154-187): json null == None.
json source_candidates(std::string_view source) {
    const u32s cps = server_regex_vm::utf8_decode(source);
    const std::vector<server_grounding::number_entry> entries =
        server_grounding::grounding_numbers(source);

    // readings: span -> values (set dedup by numeric equality, first-seen
    // insertion order; the span map iterates in sorted-tuple order).
    std::map<std::pair<int, int>, std::vector<dec>> readings;
    for (const auto & entry : entries) {
        for (const auto & span : entry.spans) {
            std::vector<dec> & vec = readings[{span.start, span.end}];
            bool seen = false;
            for (const dec & v : vec) {
                if (server_grounding::dec_eq(v, entry.value)) {
                    seen = true;
                    break;
                }
            }
            if (!seen) {
                vec.push_back(entry.value);
            }
        }
    }
    if (readings.empty() ||
        static_cast<int64_t>(readings.size()) > k_max_source_candidates) {
        return json(nullptr);
    }

    json out = json::array();
    int previous_end = 0;
    int index = 0;
    for (const auto & [span_key, values] : readings) {
        const int start = span_key.first;
        const int end = span_key.second;
        if (start < previous_end ||
            !(0 <= start && start < end && end <= static_cast<int>(cps.size()))) {
            return json(nullptr);
        }
        previous_end = end;

        // Line bounds with Python rfind/find semantics (168-171).
        int line_start = 0;
        for (int i = start - 1; i >= 0; --i) {
            if (cps[i] == U'\n') {
                line_start = i + 1;
                break;
            }
        }
        int line_end = static_cast<int>(cps.size());
        for (int i = end; i < static_cast<int>(cps.size()); ++i) {
            if (cps[i] == U'\n') {
                line_end = i;
                break;
            }
        }
        const int context_start = std::max(line_start, start - 64);
        const int context_end = std::min(line_end, end + 64);

        std::vector<dec> vals =
            signed_readings(cps, static_cast<size_t>(start), static_cast<size_t>(end), values);

        json cand = json::object();
        cand["id"] = std::string("N") + std::to_string(index);
        json span_arr = json::array();
        span_arr.push_back(start);
        span_arr.push_back(end);
        cand["span"] = span_arr;
        cand["printed"] = cp_slice_str(cps, static_cast<size_t>(start), static_cast<size_t>(end));
        if (vals.size() == 1) {
            cand["decimal"] = server_grounding::dec_str(vals[0]);
        } else {
            cand["decimal"] = json(nullptr);
        }
        std::vector<std::string> opts;
        for (const dec & v : vals) {
            opts.push_back(server_grounding::dec_str(v));
        }
        std::sort(opts.begin(), opts.end());
        json opt_arr = json::array();
        for (const auto & o : opts) {
            opt_arr.push_back(o);
        }
        cand["decimal_options"] = opt_arr;
        cand["context"] = cp_slice_str(cps, static_cast<size_t>(context_start),
                                       static_cast<size_t>(context_end));
        out.push_back(cand);
        ++index;
    }
    return out;
}

// _grammar (source_sums.py:190-198).
std::string grammar(const json & candidates) {
    std::string out = "root ::= \"null\" | \"[\" p0 \"]\"";
    const size_t n = candidates.size();
    for (size_t i = 0; i < n; ++i) {
        const std::string id = candidates.at(i).at("id").get<std::string>();
        // json.dumps(json.dumps(id)): the inner dumps escapes non-ASCII,
        // the outer escapes the inner quotes/backslashes again.
        const std::string literal =
            py_json_escape_str(py_json_escape_str(id, true), true);
        std::string line = "p" + std::to_string(i) + " ::= " + literal;
        if (i + 1 < n) {
            line += " | " + literal + " \",\" p" + std::to_string(i + 1) +
                    " | p" + std::to_string(i + 1);
        }
        out += "\n" + line;
    }
    return out;
}

// eligible (source_sums.py:59-84). The reference's crash paths on malformed
// records (non-mapping .get chains, missing fields/name) throw
// std::logic_error mirrors; the shipped pipeline validates these inputs.
namespace {

const json & chain_step(const json & obj, const char * key) {
    static const json empty = json::object();
    if (!obj.is_object()) {
        throw std::logic_error("source_sums: reference AttributeError (non-mapping .get chain)");
    }
    if (!obj.contains(key)) {
        return empty;
    }
    const json & v = obj.at(key);
    if (!v.is_object()) {
        throw std::logic_error("source_sums: reference AttributeError (non-mapping .get chain)");
    }
    return v;
}

const json & get_or_null(const json & obj, const char * key) {
    static const json null_value = json(nullptr);
    if (obj.is_object() && obj.contains(key)) {
        return obj.at(key);
    }
    return null_value;
}

}  // namespace

bool eligible(const json & record, const std::string & name, bool has_media) {
    // spec = record["fields"][name]
    if (!record.is_object() || !record.contains("fields") ||
        !record.at("fields").is_object() || !record.at("fields").contains(name)) {
        throw std::logic_error("source_sums: reference KeyError/TypeError on record contract");
    }
    const json & spec = record.at("fields").at(name);
    if (!spec.is_object()) {
        throw std::logic_error("source_sums: reference AttributeError (non-mapping spec)");
    }

    // The and-chain (68-84) with the reference's exact short-circuit order.
    if (has_media) {
        return false;
    }
    if (json_value_truthy(get_or_null(record, "images"))) {
        return false;
    }
    if (json_value_truthy(get_or_null(record, "documents"))) {
        return false;
    }
    if (json_value_truthy(get_or_null(record, "_media_payload"))) {
        return false;
    }
    if (!(spec.contains("type") && spec.at("type") == json(std::string("number")))) {
        return false;
    }
    if (json_value_truthy(get_or_null(spec, "source_only"))) {
        return false;
    }
    if (json_value_truthy(get_or_null(spec, "knowledge"))) {
        return false;
    }
    if (json_value_truthy(get_or_null(spec, "_physical_row_scope"))) {
        return false;
    }
    // not annotation.get("parent") - annotation = the _meta chain (61-66).
    {
        const json & meta = chain_step(record, "_meta");
        const json & contract = chain_step(meta, "extraction_contract");
        const json & fields = chain_step(contract, "fields");
        if (fields.contains(name)) {
            const json & annotation = fields.at(name);
            if (!annotation.is_object()) {
                throw std::logic_error(
                    "source_sums: reference AttributeError (non-mapping annotation)");
            }
            if (annotation.contains("parent") && json_value_truthy(annotation.at("parent"))) {
                return false;
            }
        }
    }
    // name not in record.get("_source_row_gates", ())
    if (record.contains("_source_row_gates")) {
        const json & gates = record.at("_source_row_gates");
        if (gates.is_array()) {
            bool gated = false;
            for (const auto & g : gates) {
                if (g.is_string() && g.get<std::string>() == name) {
                    gated = true;
                    break;
                }
            }
            if (gated) {
                return false;
            }
        } else if (gates.is_string()) {
            if (gates.get<std::string>().find(name) != std::string::npos) {
                return false;
            }
        } else {
            throw std::logic_error(
                "source_sums: reference TypeError on _source_row_gates membership");
        }
    }
    if (server_grounding::state_only(spec)) {
        return false;
    }
    if (server_grounding::document_only(spec)) {
        return false;
    }
    // isinstance(instructions, str) - instructions = spec.get("instructions", "")
    if (spec.contains("instructions") && !spec.at("instructions").is_string()) {
        return false;
    }
    const std::string instructions =
        spec.contains("instructions") ? spec.at("instructions").get<std::string>()
                                      : std::string();
    const u32s cps = server_regex_vm::utf8_decode(instructions);
    if (!sum_phrase_search(cps)) {
        return false;
    }
    if (protected_search(cps)) {
        return false;
    }
    return true;
}

// prepare_task (source_sums.py:201-255): json null == None.
json prepare_task(const json & record, const std::string & name, bool has_media) {
    if (!eligible(record, name, has_media)) {
        return json(nullptr);
    }
    const std::string source = record.at("input").get<std::string>();
    json candidates = source_candidates(source);
    if (candidates.is_null() || candidates.empty()) {
        return json(nullptr);
    }
    const json spec = record.at("fields").at(name); // deepcopy (value copy)

    json displayed = json::array();
    for (size_t i = 0; i < candidates.size(); ++i) {
        const json & item = candidates.at(i);
        json d = json::object();
        d["id"] = item.at("id");
        d["printed"] = item.at("printed");
        d["context"] = item.at("context");
        displayed.push_back(d);
    }

    json ids = json::array();
    for (size_t i = 0; i < candidates.size(); ++i) {
        ids.push_back(candidates.at(i).at("id"));
    }
    json items_schema = json::object();
    items_schema["type"] = std::string("string");
    items_schema["enum"] = ids;
    json array_schema = json::object();
    array_schema["type"] = std::string("array");
    array_schema["minItems"] = static_cast<int64_t>(1);
    array_schema["maxItems"] = k_max_operands;
    array_schema["uniqueItems"] = true;
    array_schema["items"] = items_schema;
    json null_schema = json::object();
    null_schema["type"] = std::string("null");
    json any_of = json::array();
    any_of.push_back(null_schema);
    any_of.push_back(array_schema);
    json schema = json::object();
    schema["anyOf"] = any_of;

    const std::string instructions =
        spec.contains("instructions") && spec.at("instructions").is_string()
            ? spec.at("instructions").get<std::string>()
            : std::string();
    const std::string prompt =
        std::string(k_instruction) + "\nField: " + name +
        "\nField instructions: " + instructions +
        "\nCandidates in source order: " + py_dumps_compact(displayed) +
        "\n\nOriginal document:\n" + source;

    json grammar_obj = json::object();
    grammar_obj["ebnf"] = grammar(candidates);
    json task = json::object();
    task["version"] = static_cast<int64_t>(2);
    task["kind"] = std::string("source-occurrence-sum-v2");
    task["field"] = name;
    task["input_text"] = source;
    task["prompt"] = prompt;
    task["grammar"] = grammar_obj;
    task["json_schema"] = schema;
    task["candidates"] = candidates;
    task["field_spec"] = spec;
    task["max_operands"] = k_max_operands;
    task["source_sha256"] = sha256_hex(source);
    task["field_spec_sha256"] = sha256_hex(py_canonical(spec));
    task["semantic_completeness_proven_by_grounding"] = false;
    return task;
}

namespace {

// ---------------------------------------------- CPython-compatible json scan
// json.loads semantics over the codepoint domain: the value/object/array/
// string/number scan, the three JSON constants as parse_constant hooks
// (nonfinite_json), and the JSONDecodeError message strings with CPython's
// line/column/char positions (codepoint-based, probed against the golden
// parse_fail battery: 28 recorded cases).
class json_scanner {
  public:
    explicit json_scanner(std::string_view raw)
        : cps_(server_regex_vm::utf8_decode(raw)) {}

    json parse() {
        skip_ws();
        json v = parse_value();
        skip_ws();
        if (i_ < cps_.size()) {
            decode_error("Extra data", i_);
        }
        return v;
    }

  private:
    u32s cps_;
    size_t i_ = 0;

    [[noreturn]] void decode_error(const std::string & msg, size_t pos) const {
        size_t lineno = 1;
        for (size_t k = 0; k < pos; ++k) {
            if (cps_[k] == U'\n') {
                ++lineno;
            }
        }
        size_t last_nl = std::string::npos;
        for (size_t k = pos; k-- > 0;) {
            if (cps_[k] == U'\n') {
                last_nl = k;
                break;
            }
        }
        const size_t colno = (last_nl == std::string::npos) ? pos + 1 : pos - last_nl;
        char buf[96];
        std::snprintf(buf, sizeof(buf), ": line %zu column %zu (char %zu)", lineno, colno, pos);
        throw py_error(msg + buf);
    }

    bool at_end() const {
        return i_ >= cps_.size();
    }
    u32 cur() const {
        return cps_[i_];
    }
    void skip_ws() {
        while (i_ < cps_.size() && (cps_[i_] == U' ' || cps_[i_] == U'\t' ||
                                    cps_[i_] == U'\n' || cps_[i_] == U'\r')) {
            ++i_;
        }
    }
    bool match_lit(u32sv word) {
        size_t k = i_;
        for (size_t j = 0; j < word.size(); ++j) {
            if (k >= cps_.size() || cps_[k] != word[j]) {
                return false;
            }
            ++k;
        }
        i_ = k;
        return true;
    }
    static bool is_digit(u32 c) {
        return c >= U'0' && c <= U'9';
    }
    static bool is_hex(u32 c) {
        return (c >= U'0' && c <= U'9') || (c >= U'a' && c <= U'f') || (c >= U'A' && c <= U'F');
    }
    static u32 hex_val(u32 c) {
        return c <= U'9' ? c - U'0' : ((c | 32) - U'a' + 10);
    }

    json parse_value() {
        const size_t start = i_;
        if (at_end()) {
            decode_error("Expecting value", start);
        }
        const u32 c = cur();
        if (c == U'{') {
            return parse_object();
        }
        if (c == U'[') {
            return parse_array();
        }
        if (c == U'"') {
            return json(parse_string());
        }
        if (c == U't') {
            if (match_lit(U"true")) {
                return json(true);
            }
            decode_error("Expecting value", start);
        }
        if (c == U'f') {
            if (match_lit(U"false")) {
                return json(false);
            }
            decode_error("Expecting value", start);
        }
        if (c == U'n') {
            if (match_lit(U"null")) {
                return json(nullptr);
            }
            decode_error("Expecting value", start);
        }
        if (c == U'N') {
            if (match_lit(U"NaN")) {
                throw py_error("nonfinite_json");
            }
            decode_error("Expecting value", start);
        }
        if (c == U'I') {
            if (match_lit(U"Infinity")) {
                throw py_error("nonfinite_json");
            }
            decode_error("Expecting value", start);
        }
        if (c == U'-') {
            const size_t save = i_;
            if (match_lit(U"-Infinity")) {
                throw py_error("nonfinite_json");
            }
            i_ = save;
            return parse_number(start);
        }
        if (is_digit(c)) {
            return parse_number(start);
        }
        decode_error("Expecting value", start);
    }

    json parse_number(size_t start) {
        size_t k = i_;
        if (k < cps_.size() && cps_[k] == U'-') {
            ++k;
        }
        // int part: 0 | [1-9]\d* (the NUMBER_RE alternation; "0123" matches
        // just "0", the rest then fails the delimiter check).
        if (k >= cps_.size() || !is_digit(cps_[k])) {
            decode_error("Expecting value", start);
        }
        if (cps_[k] == U'0') {
            ++k;
        } else {
            while (k < cps_.size() && is_digit(cps_[k])) {
                ++k;
            }
        }
        bool is_float = false;
        if (k < cps_.size() && cps_[k] == U'.') {
            const size_t save = k;
            ++k;
            if (k < cps_.size() && is_digit(cps_[k])) {
                is_float = true;
                while (k < cps_.size() && is_digit(cps_[k])) {
                    ++k;
                }
            } else {
                k = save; // the frac group fails -> not consumed
            }
        }
        if (k < cps_.size() && (cps_[k] == U'e' || cps_[k] == U'E')) {
            const size_t save = k;
            ++k;
            if (k < cps_.size() && (cps_[k] == U'+' || cps_[k] == U'-')) {
                ++k;
            }
            if (k < cps_.size() && is_digit(cps_[k])) {
                is_float = true;
                while (k < cps_.size() && is_digit(cps_[k])) {
                    ++k;
                }
            } else {
                k = save; // the exp group fails -> not consumed
            }
        }
        i_ = k;
        const std::string text = cp_slice_str(cps_, start, k);
        if (is_float) {
            return json(std::strtod(text.c_str(), nullptr));
        }
        errno = 0;
        const long long iv = std::strtoll(text.c_str(), nullptr, 10);
        if (errno == 0) {
            return json(iv);
        }
        // int64 overflow rides as a double (documented limit; classification
        // only - the operand protocol rejects non-strings anyway).
        return json(std::strtod(text.c_str(), nullptr));
    }

    std::string parse_string() {
        const size_t begin = i_;
        ++i_; // opening quote
        u32s out;
        while (true) {
            if (at_end()) {
                decode_error("Unterminated string starting at", begin);
            }
            const u32 c = cur();
            if (c == U'"') {
                ++i_;
                break;
            }
            if (c == U'\\') {
                const size_t bs = i_;
                ++i_;
                if (at_end()) {
                    decode_error("Unterminated string starting at", begin);
                }
                const u32 e = cur();
                switch (e) {
                    case U'"': out += U'"'; ++i_; break;
                    case U'\\': out += U'\\'; ++i_; break;
                    case U'/': out += U'/'; ++i_; break;
                    case U'b': out += U'\b'; ++i_; break;
                    case U'f': out += U'\f'; ++i_; break;
                    case U'n': out += U'\n'; ++i_; break;
                    case U'r': out += U'\r'; ++i_; break;
                    case U't': out += U'\t'; ++i_; break;
                    case U'u': {
                        ++i_; // past 'u'
                        u32 v = 0;
                        bool ok = true;
                        for (int d = 0; d < 4; ++d) {
                            if (at_end() || !is_hex(cur())) {
                                ok = false;
                                break;
                            }
                            v = v * 16 + hex_val(cur());
                            ++i_;
                        }
                        if (!ok) {
                            // Recorded position: the 'u' (backslash + 1).
                            decode_error("Invalid \\uXXXX escape", bs + 1);
                        }
                        // Combine a surrogate pair when the next escape is a
                        // low surrogate (CPython json does); an invalid low
                        // keeps the high lone (no error, probed).
                        if (v >= 0xd800 && v <= 0xdbff && i_ + 1 < cps_.size() &&
                            cps_[i_] == U'\\' && cps_[i_ + 1] == U'u') {
                            const size_t save = i_;
                            i_ += 2;
                            u32 lo = 0;
                            bool lok = true;
                            for (int d = 0; d < 4; ++d) {
                                if (at_end() || !is_hex(cur())) {
                                    lok = false;
                                    break;
                                }
                                lo = lo * 16 + hex_val(cur());
                                ++i_;
                            }
                            if (lok && lo >= 0xdc00 && lo <= 0xdfff) {
                                v = 0x10000 + ((v - 0xd800) << 10) + (lo - 0xdc00);
                            } else {
                                i_ = save;
                            }
                        }
                        // Lone surrogates pass through (CPython allows); the
                        // UTF-8 re-encode is the documented domain limit.
                        out += v;
                        break;
                    }
                    default:
                        decode_error("Invalid \\escape", bs);
                }
                continue;
            }
            if (c < 0x20) {
                decode_error("Invalid control character at", i_);
            }
            out += c;
            ++i_;
        }
        return server_regex_vm::utf8_encode(u32sv(out.data(), out.size()));
    }

    json parse_object() {
        ++i_; // '{'
        json obj = json::object();
        skip_ws();
        if (!at_end() && cur() == U'}') {
            ++i_;
            return obj;
        }
        while (true) {
            skip_ws();
            if (at_end() || cur() != U'"') {
                decode_error("Expecting property name enclosed in double quotes", i_);
            }
            const std::string key = parse_string();
            skip_ws();
            if (at_end() || cur() != U':') {
                decode_error("Expecting ':' delimiter", i_);
            }
            ++i_;
            skip_ws();
            obj[key] = parse_value(); // duplicate keys: last wins (dict)
            skip_ws();
            if (at_end()) {
                decode_error("Expecting ',' delimiter", i_);
            }
            if (cur() == U',') {
                ++i_;
                continue;
            }
            if (cur() == U'}') {
                ++i_;
                return obj;
            }
            decode_error("Expecting ',' delimiter", i_);
        }
    }

    json parse_array() {
        ++i_; // '['
        json arr = json::array();
        skip_ws();
        if (!at_end() && cur() == U']') {
            ++i_;
            return arr;
        }
        while (true) {
            skip_ws();
            arr.push_back(parse_value());
            skip_ws();
            if (at_end()) {
                decode_error("Expecting ',' delimiter", i_);
            }
            if (cur() == U',') {
                ++i_;
                continue;
            }
            if (cur() == U']') {
                ++i_;
                return arr;
            }
            decode_error("Expecting ',' delimiter", i_);
        }
    }
};

// ---------------------------------------- jsonschema 4.16 error-string layer
// The subset the source_sums flow can reach: ar_schema's flat output
// (type list/string, minimum/maximum/exclusiveMinimum/exclusiveMaximum/
// enum). The first violation raises (validate() takes the first error);
// keyword order = ar_schema insertion order.
[[noreturn]] void schema_error(const std::string & msg, const char * keyword,
                               const json & schema, const json & instance) {
    throw py_error(msg + "\n\nFailed validating '" + keyword + "' in schema:\n    " +
                   py_pformat(schema) + "\n\nOn instance:\n    " + py_pformat(instance));
}

std::string types_join(const std::vector<std::string> & types) {
    std::string out;
    for (size_t i = 0; i < types.size(); ++i) {
        if (i) {
            out += ", ";
        }
        out += "'" + types[i] + "'";
    }
    return out;
}

void validate_instance(const json & schema, const json & value) {
    const std::string inst_repr = py_repr_value(value);
    if (schema.contains("type")) {
        std::vector<std::string> types;
        const json & t = schema.at("type");
        if (t.is_array()) {
            for (const auto & item : t) {
                types.push_back(item.get<std::string>());
            }
        } else {
            types.push_back(t.get<std::string>());
        }
        auto wants = [&](const char * name) {
            return std::find(types.begin(), types.end(), name) != types.end();
        };
        bool ok = false;
        if (value.is_null()) {
            ok = wants("null");
        } else if (value.is_boolean()) {
            ok = wants("boolean");
        } else if (value.is_number_integer()) {
            ok = wants("integer") || wants("number");
        } else if (value.is_number_float()) {
            ok = wants("number");
        } else if (value.is_string()) {
            ok = wants("string");
        } else if (value.is_object()) {
            ok = wants("object");
        } else if (value.is_array()) {
            ok = wants("array");
        }
        if (!ok) {
            schema_error(inst_repr + " is not of type " + types_join(types), "type", schema,
                         value);
        }
    }
    const bool numeric = value.is_number() && !value.is_boolean();
    auto bound_cmp = [&](const char * keyword, bool strict, bool is_max) {
        if (!numeric || !schema.contains(keyword)) {
            return;
        }
        const json & b = schema.at(keyword);
        if (!b.is_number()) {
            return; // unreachable domain: jsonschema would TypeError on None
        }
        const double v = value.is_number_integer()
                             ? static_cast<double>(value.get<int64_t>())
                             : value.get<double>();
        const double bound = b.is_number_integer() ? static_cast<double>(b.get<int64_t>())
                                                   : b.get<double>();
        const bool violated =
            strict ? (is_max ? !(v < bound) : !(v > bound))
                   : (is_max ? v > bound : v < bound);
        if (!violated) {
            return;
        }
        const std::string rel = is_max ? "maximum" : "minimum";
        const std::string msg =
            inst_repr +
            (strict ? (is_max ? " is greater than or equal to the "
                              : " is less than or equal to the ")
                    : (is_max ? " is greater than the " : " is less than the ")) +
            rel + " of " + py_repr_value(b);
        schema_error(msg, keyword, schema, value);
    };
    bound_cmp("minimum", false, false);
    bound_cmp("maximum", false, true);
    bound_cmp("exclusiveMinimum", true, false);
    bound_cmp("exclusiveMaximum", true, true);
    if (schema.contains("enum")) {
        const json & items = schema.at("enum");
        bool member = false;
        if (items.is_array()) {
            for (const auto & item : items) {
                if (item == value) {
                    member = true;
                    break;
                }
            }
        }
        if (!member) {
            schema_error(inst_repr + " is not one of " + py_pformat(items), "enum", schema,
                         value);
        }
    }
}

}  // namespace

// validate_result (source_sums.py:258-334).
json validate_result(const json & task, std::string_view raw_json, bool complete) {
    json result = json::object();
    result["valid"] = false;
    result["value"] = json(nullptr);
    result["operands"] = json::array();
    result["decimal_sum"] = json(nullptr);
    result["operand_count"] = static_cast<int64_t>(0);
    result["error"] = json(nullptr);
    result["semantic_completeness_proven_by_grounding"] = false;
    try {
        if (!complete) {
            throw py_error("incomplete_generation");
        }
        const std::string source = task.at("input_text").get<std::string>();
        if (sha256_hex(source) != task.at("source_sha256").get<std::string>()) {
            throw py_error("source_changed");
        }
        if (sha256_hex(py_canonical(task.at("field_spec"))) !=
            task.at("field_spec_sha256").get<std::string>()) {
            throw py_error("field_spec_changed");
        }
        json ids;
        {
            json_scanner scanner(raw_json);
            ids = scanner.parse();
        }
        if (ids.is_null()) {
            // Draft202012Validator(ar.schema(field_spec)).validate(None)
            validate_instance(ar_schema(task.at("field_spec")), json(nullptr));
            result["valid"] = true;
            result["error"] = json(nullptr);
            return result;
        }
        if (!ids.is_array() || ids.empty() ||
            static_cast<int64_t>(ids.size()) > task.at("max_operands").get<int64_t>()) {
            throw py_error("invalid_operand_count");
        }
        for (size_t k = 0; k < ids.size(); ++k) {
            if (!ids.at(k).is_string()) {
                throw py_error("operand_id_not_string");
            }
        }
        {
            std::set<std::string> uniq;
            for (size_t k = 0; k < ids.size(); ++k) {
                uniq.insert(ids.at(k).get<std::string>());
            }
            if (uniq.size() != ids.size()) {
                throw py_error("reused_source_occurrence");
            }
        }
        json recomputed = source_candidates(source);
        if (!(recomputed == task.at("candidates"))) {
            throw py_error("source_candidate_mapping_changed");
        }
        std::map<std::string, std::pair<int, const json *>> indexed;
        for (size_t k = 0; k < recomputed.size(); ++k) {
            indexed[recomputed.at(k).at("id").get<std::string>()] = {
                static_cast<int>(k), &recomputed.at(k)};
        }
        for (size_t k = 0; k < ids.size(); ++k) {
            if (!indexed.count(ids.at(k).get<std::string>())) {
                throw py_error("unknown_source_occurrence");
            }
        }
        std::vector<int> indices;
        for (size_t k = 0; k < ids.size(); ++k) {
            indices.push_back(indexed[ids.at(k).get<std::string>()].first);
        }
        if (!std::is_sorted(indices.begin(), indices.end())) {
            throw py_error("source_order_changed");
        }
        json operands = json::array();
        for (size_t k = 0; k < ids.size(); ++k) {
            operands.push_back(*indexed[ids.at(k).get<std::string>()].second);
        }
        for (size_t k = 0; k < operands.size(); ++k) {
            if (operands.at(k).at("decimal").is_null()) {
                throw py_error("ambiguous_operand_spelling");
            }
        }
        std::vector<dec> amounts;
        for (size_t k = 0; k < operands.size(); ++k) {
            const std::string text = operands.at(k).at("decimal").get<std::string>();
            const std::optional<dec> parsed = server_grounding::dec_parse_ascii(text);
            if (!parsed) {
                // Decimal(str) on a non-decimal string - unreachable: the
                // candidate decimals are dec_str outputs. Mirrored for
                // completeness (str() of the decimal exception).
                throw py_error("[<class 'decimal.InvalidOperation'>]");
            }
            amounts.push_back(*parsed);
        }
        // sum(amounts, Decimal(0)): exact via dec_add. The reference's
        // localcontext prec = max(28, highest - lowest + len(str(len)) + 3)
        // is always sufficient: the exact sum needs at most
        // highest - lowest + len(str(n)) coefficient digits, so no rounding
        // ever occurs and the exact chain is bit-identical.
        dec total;
        total.digits = "0";
        for (const dec & amount : amounts) {
            total = server_grounding::dec_add(total, amount);
        }
        const std::string total_str = server_grounding::dec_str(total);
        json value = pn_normalize_number_decimal(total_str, task.at("field_spec"));
        validate_instance(ar_schema(task.at("field_spec")), value);
        result["valid"] = true;
        result["value"] = value;
        result["operands"] = operands;
        result["decimal_sum"] = total_str;
        result["operand_count"] = static_cast<int64_t>(operands.size());
    } catch (const std::exception & e) {
        // str(error) or type(error).__name__ - every reachable error carries
        // its str(); the fallback keeps the mirror total.
        result["error"] = e.what()[0] ? std::string(e.what()) : std::string("Exception");
    }
    return result;
}

}  // namespace server_source_sums
