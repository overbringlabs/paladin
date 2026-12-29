// D7 ph1 receipt_totals port - see server-receipt-totals.h for the surface,
// the probed sre semantics and the documented domain limits. Reference
// sha256 provenance for every module read lives in the golden meta
// (tests/heuristics/receipt-totals.json).
//
// File-local mirrors (write-set forbids extending the shared headers):
// py_json_escape_str / py_dumps_compact / py_dumps_default / py_canonical /
// json_scanner / sha256_hex / cp_slice_str follow the committed
// server-source-sums.cpp implementations (they are file-local there); the
// scanner gains the strict/non-strict parse_constant modes this module
// needs (legacy+hybrid validate parse row["raw_json"] with the
// nonfinite_json hook; _selection_scores parses with CPython defaults).

#include "server-receipt-totals.h"

#include "server-grounding.h"
#include "server-printed-numbers.h"
#include "server-regex-vm.h"
#include "server-source-dates.h"
#include "server-source-sums.h"
#include "server-unicode-classes.h"

#include "hash/hash.h"

#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include <algorithm>
#include <functional>
#include <map>
#include <optional>
#include <set>
#include <unordered_map>

namespace server_receipt_totals {

using server_regex_vm::cp_span;
using server_regex_vm::u32s;
using server_regex_vm::u32sv;
using server_grounding::dec;

using u64 = uint64_t;



// Python type names for the json domain (json.loads / subscript / len /
// attribute error messages).
const char * py_typename(const json & v) {
    if (v.is_null()) return "NoneType";
    if (v.is_boolean()) return "bool";
    if (v.is_number_integer()) return "int";
    if (v.is_number_float()) return "float";
    if (v.is_string()) return "str";
    if (v.is_array()) return "list";
    return "dict";
}

[[noreturn]] void py_key_error(const std::string & key) {
    throw py_error("'" + key + "'");
}

// row[key] on a non-dict row: the reference's TypeError messages differ by
// type (probed).
[[noreturn]] void py_subscript_error(const json & v) {
    switch (v.is_boolean() ? 1 : v.is_number_integer() ? 2
              : v.is_number_float() ? 3
              : v.is_null() ? 4
              : v.is_array() ? 5
              : v.is_string() ? 6 : 0) {
        case 5:
            throw py_error("list indices must be integers or slices, not str");
        case 6:
            throw py_error("string indices must be integers");
        default:
            throw py_error(std::string("'") + py_typename(v) +
                           "' object is not subscriptable");
    }
}

// len(x) on a non-sized value (packet["tasks"] etc.). str has a length.
[[noreturn]] void py_len_error(const json & v) {
    if (v.is_string()) {
        throw std::logic_error("rt: len() on str tasks");  // crash class mirror
    }
    throw py_error(std::string("object of type '") + py_typename(v) +
                   "' has no len()");
}

namespace {
// str.upper() mirror: ASCII a-z, U+0131 -> I, U+017F -> S, U+00DF -> SS,
// identity elsewhere (header limit 3).
std::string py_upper_str(std::string_view s) {
    const u32s cps = server_regex_vm::utf8_decode(s);
    std::string out;
    out.reserve(s.size());
    for (u32 cp : cps) {
        if (cp >= U'a' && cp <= U'z') {
            out += static_cast<char>(cp - 32);
        } else if (cp == U'\u0131') {
            out += 'I';
        } else if (cp == U'\u017f') {
            out += 'S';
        } else if (cp == U'\u00df') {
            out += "SS";
        } else {
            out += server_regex_vm::utf8_encode(u32sv(&cp, 1));
        }
    }
    return out;
}

// single-codepoint upper (code[0].upper() on a currency match): same rule,
// one codepoint in, 1-2 codepoints out.
std::string py_upper_cp(u32 cp) {
    if (cp >= U'a' && cp <= U'z') {
        return std::string(1, static_cast<char>(cp - 32));
    }
    if (cp == U'\u0131') return "I";
    if (cp == U'\u017f') return "S";
    if (cp == U'\u00df') return "SS";
    return server_regex_vm::utf8_encode(u32sv(&cp, 1));
}
}  // namespace

// str.strip(): both ends, Unicode whitespace (uc_space == Python isspace).
std::string py_strip_default(std::string_view s) {
    u32s cps = server_regex_vm::utf8_decode(s);
    size_t left = 0;
    size_t right = cps.size();
    while (left < right && unicode_classes::uc_space(cps[left])) ++left;
    while (right > left && unicode_classes::uc_space(cps[right - 1])) --right;
    return server_regex_vm::utf8_encode(
        u32sv(cps.data() + left, right - left));
}

// str.strip(chars): the char-set variant (the " \t+-" gap strips). Named:
// the hybrid leaf shares it.
std::string py_strip_chars(std::string_view s, std::u32string_view chars) {
    u32s cps = server_regex_vm::utf8_decode(s);
    auto in_set = [&chars](u32 cp) {
        return chars.find(cp) != u32s::npos;
    };
    size_t left = 0;
    size_t right = cps.size();
    while (left < right && in_set(cps[left])) ++left;
    while (right > left && in_set(cps[right - 1])) --right;
    return server_regex_vm::utf8_encode(u32sv(cps.data() + left, right - left));
}

// Python truthiness over the json domain (dict/list/str len, number != 0,
// bool/null direct).
bool py_truthy(const json & v) {
    if (v.is_boolean()) return v.get<bool>();
    if (v.is_null()) return false;
    if (v.is_number_integer()) return v.get<int64_t>() != 0;
    if (v.is_number_float()) return v.get<double>() != 0.0;
    if (v.is_string()) return !v.get<std::string>().empty();
    if (v.is_array()) return v.size() != 0;
    return v.size() != 0;
}

std::string cp_slice_str(u32sv cps, size_t start, size_t end) {
    if (start > cps.size()) start = cps.size();
    if (end > cps.size()) end = cps.size();
    if (start > end) start = end;
    return server_regex_vm::utf8_encode(u32sv(cps.data() + start, end - start));
}

namespace {
// byte offset -> codepoint offset for the source_dates candidate spans
// (header limit 5). Regex matches sit on character boundaries.
struct byte_cp_map {
    std::vector<size_t> byte_to_cp;  // size: bytes + 1
    explicit byte_cp_map(const std::string & s) {
        byte_to_cp.assign(s.size() + 1, 0);
        size_t cp_i = 0;
        size_t b = 0;
        while (b < s.size()) {
            const unsigned char c0 = static_cast<unsigned char>(s[b]);
            const size_t len =
                c0 < 0x80   ? 1
                : c0 < 0xE0 ? 2
                : c0 < 0xF0 ? 3 : 4;
            const size_t end_b = std::min(b + len, s.size());
            ++cp_i;
            for (size_t k = b + 1; k <= end_b; ++k) byte_to_cp[k] = cp_i;
            b = end_b;
        }
    }
    size_t cp_of_byte(size_t b) const {
        return b >= byte_to_cp.size() ? byte_to_cp.empty() ? 0 : byte_to_cp.back()
                                      : byte_to_cp[b];
    }
};
}  // namespace

std::string sha256_hex(std::string_view bytes) {
    return hash_sha256_hex(bytes.data(), bytes.size());
}

// ------------------------------------------------------------ json dumps

namespace {
// json.dumps string escaping, ensure_ascii=False: only " \ and cp < 0x20
// escaped (named shortcuts for \b \f \n \r \t, \u00xx for the rest).
std::string py_json_escape_str(std::string_view s) {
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
        if (cp < 0x20) {
            char buf[8];
            std::snprintf(buf, sizeof(buf), "\\u%04x", cp);
            out += buf;
        } else {
            out += server_regex_vm::utf8_encode(u32sv(&cp, 1));
        }
    }
    out += "\"";
    return out;
}

enum class dumps_mode { compact, default_separators, canonical_sorted };

// json.dumps mirror: insertion-order objects (common_json keeps them),
// floats through py_float_repr, ints exact. canonical_sorted adds the
// sort_keys=True recursion + allow_nan=False throw; separators are (",",
// ":") for compact and canonical_sorted, (", ", ": ") for default.
std::string py_dumps(const json & v, dumps_mode mode) {
    const bool compact = mode != dumps_mode::default_separators;
    const char * sep = compact ? "," : ", ";
    const char * kv_sep = compact ? ":" : ": ";
    if (v.is_null()) return "null";
    if (v.is_boolean()) return v.get<bool>() ? "true" : "false";
    if (v.is_number_integer()) return std::to_string(v.get<int64_t>());
    if (v.is_number_float()) {
        const double d = v.get<double>();
        if (mode == dumps_mode::canonical_sorted &&
            (std::isnan(d) || std::isinf(d))) {
            throw py_error("Out of range float values are not JSON compliant");
        }
        return server_grounding::py_float_repr(d);
    }
    if (v.is_string()) return py_json_escape_str(v.get<std::string>());
    if (v.is_array()) {
        std::string out = "[";
        for (size_t i = 0; i < v.size(); ++i) {
            if (i) out += sep;
            out += py_dumps(v.at(i), mode);
        }
        out += "]";
        return out;
    }
    std::vector<std::string> keys;
    for (const auto & [key, val] : v.items()) {
        (void)val;
        keys.push_back(key);
    }
    if (mode == dumps_mode::canonical_sorted) {
        std::sort(keys.begin(), keys.end());
    }
    std::string out = "{";
    for (size_t i = 0; i < keys.size(); ++i) {
        if (i) out += sep;
        out += py_json_escape_str(keys[i]) + kv_sep + py_dumps(v.at(keys[i]), mode);
    }
    out += "}";
    return out;
}

// ------------------------------------------- CPython-compatible json scan

// json.loads semantics over the codepoint domain, mirroring the committed
// source-sums scanner (JSONDecodeError message strings with CPython's
// line/column/char positions). strict_constants: the three JSON constants
// raise py_error("nonfinite_json") (the validate loops' parse_constant
// hook); non-strict returns the nan/inf doubles CPython's default
// parse_constant produces (_selection_scores' raw parse).
class json_scanner {
  public:
    json_scanner(std::string_view raw, bool strict_constants)
        : strict_(strict_constants) {
        cps_ = server_regex_vm::utf8_decode(raw);
    }

    json parse() {
        skip_ws();
        json v = parse_value();
        skip_ws();
        if (i_ < cps_.size()) decode_error("Extra data", i_);
        return v;
    }

  private:
    u32s cps_;
    size_t i_ = 0;
    bool strict_;

    [[noreturn]] void decode_error(const std::string & msg, size_t pos) const {
        size_t lineno = 1;
        for (size_t k = 0; k < pos; ++k) {
            if (cps_[k] == U'\n') ++lineno;
        }
        size_t last_nl = std::string::npos;
        for (size_t k = pos; k-- > 0;) {
            if (cps_[k] == U'\n') {
                last_nl = k;
                break;
            }
        }
        const size_t colno =
            (last_nl == std::string::npos) ? pos + 1 : pos - last_nl;
        char buf[96];
        std::snprintf(buf, sizeof(buf), ": line %zu column %zu (char %zu)",
                      lineno, colno, pos);
        throw py_error(msg + buf);
    }

    bool at_end() const { return i_ >= cps_.size(); }
    u32 cur() const { return cps_[i_]; }
    void skip_ws() {
        while (i_ < cps_.size() && (cps_[i_] == U' ' || cps_[i_] == U'\t' ||
                                    cps_[i_] == U'\n' || cps_[i_] == U'\r')) {
            ++i_;
        }
    }
    bool match_lit(u32sv word) {
        size_t k = i_;
        for (size_t j = 0; j < word.size(); ++j) {
            if (k >= cps_.size() || cps_[k] != word[j]) return false;
            ++k;
        }
        i_ = k;
        return true;
    }
    static bool is_digit(u32 c) { return c >= U'0' && c <= U'9'; }
    static bool is_hex(u32 c) {
        return (c >= U'0' && c <= U'9') || (c >= U'a' && c <= U'f') ||
               (c >= U'A' && c <= U'F');
    }
    static u32 hex_val(u32 c) {
        return c <= U'9' ? c - U'0' : ((c | 32) - U'a' + 10);
    }


    json parse_value() {
        const size_t start = i_;
        if (at_end()) decode_error("Expecting value", start);
        const u32 c = cur();
        if (c == U'{') return parse_object();
        if (c == U'[') return parse_array();
        if (c == U'"') return json(parse_string());
        if (c == U't') {
            if (match_lit(U"true")) return json(true);
            decode_error("Expecting value", start);
        }
        if (c == U'f') {
            if (match_lit(U"false")) return json(false);
            decode_error("Expecting value", start);
        }
        if (c == U'n') {
            if (match_lit(U"null")) return json(nullptr);
            decode_error("Expecting value", start);
        }
        if (c == U'N') {
            if (match_lit(U"NaN")) {
                if (strict_) throw py_error("nonfinite_json");
                return json(std::nan(""));
            }
            decode_error("Expecting value", start);
        }
        if (c == U'I') {
            if (match_lit(U"Infinity")) {
                if (strict_) throw py_error("nonfinite_json");
                return json(HUGE_VAL);
            }
            decode_error("Expecting value", start);
        }
        if (c == U'-') {
            if (match_lit(U"-Infinity")) {
                if (strict_) throw py_error("nonfinite_json");
                return json(-HUGE_VAL);
            }
            return parse_number(start);
        }
        if (is_digit(c)) return parse_number(start);
        decode_error("Expecting value", start);
    }

    json parse_number(size_t start) {
        size_t k = i_;
        if (k < cps_.size() && cps_[k] == U'-') ++k;
        // int part: 0 | [1-9]\d* (NUMBER_RE alternation; "0123" matches
        // just "0", the rest then fails the delimiter check).
        if (k >= cps_.size() || !is_digit(cps_[k])) {
            decode_error("Expecting value", start);
        }
        if (cps_[k] == U'0') {
            ++k;
        } else {
            while (k < cps_.size() && is_digit(cps_[k])) ++k;
        }
        bool is_float = false;
        if (k < cps_.size() && cps_[k] == U'.') {
            const size_t save = k;
            ++k;
            if (k < cps_.size() && is_digit(cps_[k])) {
                is_float = true;
                while (k < cps_.size() && is_digit(cps_[k])) ++k;
            } else {
                k = save;
            }
        }
        if (k < cps_.size() && (cps_[k] == U'e' || cps_[k] == U'E')) {
            const size_t save = k;
            ++k;
            if (k < cps_.size() && (cps_[k] == U'+' || cps_[k] == U'-')) ++k;
            if (k < cps_.size() && is_digit(cps_[k])) {
                is_float = true;
                while (k < cps_.size() && is_digit(cps_[k])) ++k;
            } else {
                k = save;
            }
        }
        i_ = k;
        const std::string text = cp_slice_str(u32sv(cps_.data(), k), start, k);
        if (is_float) return json(std::strtod(text.c_str(), nullptr));
        errno = 0;
        const long long iv = std::strtoll(text.c_str(), nullptr, 10);
        if (errno == 0) return json(static_cast<int64_t>(iv));
        // int64 overflow rides as a double (header limit 1).
        return json(std::strtod(text.c_str(), nullptr));
    }

    std::string parse_string() {
        const size_t begin = i_;
        ++i_;
        u32s out;
        while (true) {
            if (at_end()) decode_error("Unterminated string starting at", begin);
            const u32 c = cur();
            if (c == U'"') {
                ++i_;
                break;
            }
            if (c == U'\\') {
                const size_t bs = i_;
                ++i_;
                if (at_end()) decode_error("Unterminated string starting at", begin);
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
                        ++i_;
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
                        if (!ok) decode_error("Invalid \\uXXXX escape", bs + 1);
                        // CPython combines a surrogate pair with a following
                        // low surrogate; an invalid low keeps the high lone.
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
                        out += v;  // lone surrogates pass through (CPython)
                        break;
                    }
                    default: decode_error("Invalid \\escape", bs);
                }
                continue;
            }
            if (c < 0x20) decode_error("Invalid control character at", i_);
            out += c;
            ++i_;
        }
        return server_regex_vm::utf8_encode(u32sv(out.data(), out.size()));
    }

    json parse_object() {
        ++i_;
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
            if (at_end() || cur() != U':') decode_error("Expecting ':' delimiter", i_);
            ++i_;
            skip_ws();
            obj[key] = parse_value();  // duplicate keys: last wins
            skip_ws();
            if (at_end()) decode_error("Expecting ',' delimiter", i_);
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
        ++i_;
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
            if (at_end()) decode_error("Expecting ',' delimiter", i_);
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
}  // namespace

// json.dumps wrappers - the canonical() body, the legacy/hybrid packet
// builders and the hybrid leaf share these.
std::string py_dumps_compact(const json & v) { return py_dumps(v, dumps_mode::compact); }
std::string py_dumps_default(const json & v) { return py_dumps(v, dumps_mode::default_separators); }

json py_loads_strict(std::string_view raw) {
    json_scanner scan(raw, true);
    return scan.parse();
}

json py_loads_default(std::string_view raw) {
    json_scanner scan(raw, false);
    return scan.parse();
}

// json.loads on a non-str raw: the TypeError message (probed).
[[noreturn]] void py_loads_type_error(const json & raw) {
    throw py_error(std::string("the JSON object must be str, bytes or "
                               "bytearray, not ") + py_typename(raw));
}

// ------------------------------------------------------------ math layer

// math.fsum - verbatim CPython 3.10.13 mathmodule.c transcription (header
// limit 8). NUM_PARTIALS = 32 initial capacity; the realloc path is pure
// capacity growth.
double rt_fsum(const std::vector<double> & xs) {
    std::vector<double> p(32, 0.0);
    size_t n = 0;
    double special_sum = 0.0;
    double inf_sum = 0.0;
    for (double x_in : xs) {
        double x = x_in;
        const double xsave = x;
        size_t i = 0;
        for (size_t j = 0; j < n; ++j) {  // for y in partials
            double y = p[j];
            if (std::fabs(x) < std::fabs(y)) {
                const double t = x;
                x = y;
                y = t;
            }
            const double hi = x + y;
            const double yr = hi - x;
            const double lo = y - yr;
            if (lo != 0.0) p[i++] = lo;
            x = hi;
        }
        n = i;  // ps[i:] = [x]
        if (x != 0.0) {
            if (!std::isfinite(x)) {
                // nonfinite x: intermediate overflow, or nan/inf summand
                if (std::isfinite(xsave)) {
                    throw py_error("intermediate overflow in fsum");
                }
                if (std::isinf(xsave)) inf_sum += xsave;
                special_sum += xsave;
                n = 0;  // reset partials
            } else {
                if (n >= p.size()) p.resize(p.size() * 2);
                p[n++] = x;
            }
        }
    }
    if (special_sum != 0.0) {
        if (std::isnan(inf_sum)) throw py_error("-inf + inf in fsum");
        return special_sum;
    }
    double hi = 0.0;
    if (n > 0) {
        hi = p[--n];
        double lo = 0.0;  // C leaves it uninitialized; the n > 0 guard below
        while (n > 0) {   // keeps the read dead exactly as in the reference
            const double x = hi;
            const double y = p[--n];
            hi = x + y;
            const double yr = hi - x;
            lo = y - yr;
            if (lo != 0.0) break;
        }
        // half-even rounding fix-up across multiple partials
        if (n > 0 && ((lo < 0.0 && p[n - 1] < 0.0) || (lo > 0.0 && p[n - 1] > 0.0))) {
            const double y = lo * 2.0;
            const double x = hi + y;
            const double yr = x - hi;
            if (y == yr) hi = x;
        }
    }
    return hi;
}

// math.isclose - verbatim CPython 3.10.13 mathmodule.c transcription.
bool rt_isclose(double a, double b, double rel_tol, double abs_tol) {
    if (rel_tol < 0.0 || abs_tol < 0.0) {
        throw py_error("tolerances must be non-negative");
    }
    if (a == b) return true;  // short circuit: two same-sign infinities
    if (std::isinf(a) || std::isinf(b)) return false;
    const double diff = std::fabs(b - a);
    return (diff <= std::fabs(rel_tol * b)) || (diff <= std::fabs(rel_tol * a)) ||
           (diff <= abs_tol);
}

}  // namespace server_receipt_totals// ------------------------------------------------------------ rt_regex
// Dedicated backtracking matcher for the module's patterns (header: the
// shared VM lacks windowed search, lookaround and the full Unicode ci
// fold; the write-set forbids extending it). The parser accepts exactly
// the syntax the 24 reference patterns use; sre semantics per the header
// notes (windowed \b, endpos-bounded lookahead, full-buffer lookbehind,
// U+000A-only (?m), zero-width finditer advance, empty-iteration repeat
// break). Malformed patterns are programmer errors (std::logic_error);
// the pattern table below is compile-once static.

namespace server_receipt_totals {
namespace {

constexpr size_t REPEAT_INF = static_cast<size_t>(-1);

struct rnode {
    enum kind {
        SEQ, ALT, LIT, CLASS, REPEAT, GROUP, BB, BA,
        LOOK_AHEAD, LOOK_NOT_AHEAD, LOOK_BEHIND, LOOK_NOT_BEHIND,
        ANCHOR_S, ANCHOR_E, ANY
    } kind = LIT;
    u32s lit;                                // LIT
    std::vector<std::pair<u32, u32>> ranges; // CLASS (inclusive pairs)
    bool neg = false;                        // CLASS
    bool c_space = false, c_word = false, c_digit = false;  // CLASS
    size_t rmin = 0, rmax = 0;               // REPEAT (greedy only)
    std::unique_ptr<rnode> child;            // REPEAT / GROUP / look*
    std::vector<rnode> parts;                // SEQ / ALT
};

// ci fold (header): tower + fixpoints on literals and class members.
u32 tower_lower(u32 cp) {
    if (cp >= U'A' && cp <= U'Z') return cp + 32;
    if (cp == U'\u0130') return U'i';
    if (cp == U'\u212a') return U'k';
    return cp;
}

bool ci_cp_match(u32 p, u32 t) {
    if (p == t) return true;
    if (tower_lower(p) == tower_lower(t)) return true;
    if ((p == U'i' && t == U'\u0131') || (p == U'\u0131' && t == U'i')) {
        return true;
    }
    if ((p == U's' && t == U'\u017f') || (p == U'\u017f' && t == U's')) {
        return true;
    }
    return false;
}

bool ci_range_hit(u32 lo, u32 hi, u32 cp, bool ci) {
    if (cp >= lo && cp <= hi) return true;
    if (!ci) return false;
    u32 alt = cp;
    if (cp >= U'A' && cp <= U'Z') {
        alt = cp + 32;
    } else if (cp >= U'a' && cp <= U'z') {
        alt = cp - 32;
    } else if (cp == U'\u0130') {
        alt = U'i';
    } else if (cp == U'\u212a') {
        alt = U'k';
    } else if (cp == U'\u0131') {
        alt = U'i';
    } else if (cp == U'\u017f') {
        alt = U's';
    } else {
        return false;
    }
    return alt >= lo && alt <= hi;
}

bool class_hit(const rnode & n, u32 cp, bool ci) {
    bool hit = false;
    if (n.c_space && unicode_classes::uc_space(cp)) hit = true;
    if (!hit && n.c_word && unicode_classes::uc_word(cp)) hit = true;
    if (!hit && n.c_digit && unicode_classes::uc_digit(cp)) hit = true;
    if (!hit) {
        for (const auto & r : n.ranges) {
            if (ci_range_hit(r.first, r.second, cp, ci)) {
                hit = true;
                break;
            }
        }
    }
    return n.neg ? !hit : hit;
}

// ---------------------------------------------------------------- parser

class rparser {
  public:
    rparser(const std::string & pattern, bool ci)
        : m_p(server_regex_vm::utf8_decode(pattern)), m_ci(ci) {}

    rnode parse_root() {
        rnode root = parse_alt();
        if (m_i < m_p.size()) fail("unbalanced parenthesis");
        return root;
    }

    bool multiline = false;  // set by an inline (?m)

  private:
    u32s m_p;
    size_t m_i = 0;
    bool m_ci;

    bool at_end() const { return m_i >= m_p.size(); }
    u32 cur() const { return at_end() ? 0 : m_p[m_i]; }
    u32 at(size_t j) const { return j < m_p.size() ? m_p[j] : 0; }
    [[noreturn]] void fail(const char * what) const {
        throw std::logic_error(std::string("rt_regex: ") + what);
    }
    void expect(u32 c) {
        if (at_end() || cur() != c) fail("pattern syntax");
        ++m_i;
    }

    rnode parse_alt() {
        std::vector<rnode> alts;
        alts.push_back(parse_seq());
        while (!at_end() && cur() == U'|') {
            ++m_i;
            alts.push_back(parse_seq());
        }
        if (alts.size() == 1) return std::move(alts[0]);
        rnode n;
        n.kind = rnode::ALT;
        n.parts = std::move(alts);
        return n;
    }

    rnode parse_seq() {
        rnode n;
        n.kind = rnode::SEQ;
        while (!at_end() && cur() != U')' && cur() != U'|') {
            if (cur() == U'(' && at(m_i + 1) == U'?' && at(m_i + 2) == U'm' &&
                at(m_i + 3) == U')') {
                m_i += 4;
                multiline = true;
                continue;
            }
            n.parts.push_back(parse_quantified());
        }
        return n;
    }

    rnode parse_quantified() {
        rnode a = parse_atom();
        if (at_end()) return a;
        size_t rmin = 0;
        size_t rmax = 0;
        bool quantified = false;
        const u32 c = cur();
        if (c == U'*') {
            ++m_i;
            rmin = 0;
            rmax = REPEAT_INF;
            quantified = true;
        } else if (c == U'+') {
            ++m_i;
            rmin = 1;
            rmax = REPEAT_INF;
            quantified = true;
        } else if (c == U'?') {
            ++m_i;
            rmin = 0;
            rmax = 1;
            quantified = true;
        } else if (c == U'{') {
            // {m} / {m,} / {m,n}; anything else is a literal '{' (sre).
            // Lazy modifiers do not occur in the module's patterns.
            const size_t save = m_i;
            ++m_i;
            size_t lo = 0;
            bool has_lo = false;
            while (!at_end() && cur() >= U'0' && cur() <= U'9') {
                lo = lo * 10 + size_t(cur() - U'0');
                ++m_i;
                has_lo = true;
            }
            if (has_lo && !at_end() && cur() == U',') {
                ++m_i;
                size_t hi = 0;
                bool has_hi = false;
                while (!at_end() && cur() >= U'0' && cur() <= U'9') {
                    hi = hi * 10 + size_t(cur() - U'0');
                    ++m_i;
                    has_hi = true;
                }
                if (!at_end() && cur() == U'}') {
                    ++m_i;
                    rmin = lo;
                    rmax = has_hi ? hi : REPEAT_INF;
                    if (rmax < rmin) fail("repeat min > max");
                    quantified = true;
                }
            } else if (has_lo && !at_end() && cur() == U'}') {
                ++m_i;
                rmin = lo;
                rmax = lo;
                quantified = true;
            }
            if (!quantified) m_i = save;
        }
        if (!quantified) return a;
        rnode r;
        r.kind = rnode::REPEAT;
        r.rmin = rmin;
        r.rmax = rmax;
        r.child = std::make_unique<rnode>(std::move(a));
        return r;
    }

    rnode parse_atom() {
        if (at_end()) fail("unexpected end of pattern");
        const u32 c = cur();
        if (c == U'(') return parse_group();
        if (c == U'[') return parse_class();
        if (c == U'.') {
            ++m_i;
            rnode n;
            n.kind = rnode::ANY;
            return n;
        }
        if (c == U'^') {
            ++m_i;
            rnode n;
            n.kind = rnode::ANCHOR_S;
            return n;
        }
        if (c == U'$') {
            ++m_i;
            rnode n;
            n.kind = rnode::ANCHOR_E;
            return n;
        }
        if (c == U'\\') return parse_escape();
        ++m_i;
        rnode n;
        n.kind = rnode::LIT;
        n.lit += c;
        return n;
    }

    rnode parse_group() {
        expect(U'(');
        if (!at_end() && cur() == U'?') {
            ++m_i;
            if (at_end()) fail("unterminated group syntax");
            const u32 t = cur();
            ++m_i;
            if (t == U':') return finish_group();
            if (t == U'=') {
                rnode g = finish_group();
                g.kind = rnode::LOOK_AHEAD;
                return g;
            }
            if (t == U'!') {
                rnode g = finish_group();
                g.kind = rnode::LOOK_NOT_AHEAD;
                return g;
            }
            if (t == U'<') {
                if (at_end()) fail("unterminated lookbehind");
                const u32 t2 = cur();
                if (t2 != U'=' && t2 != U'!') fail("unknown lookbehind");
                ++m_i;
                rnode g = finish_group();
                g.kind = t2 == U'=' ? rnode::LOOK_BEHIND
                                    : rnode::LOOK_NOT_BEHIND;
                return g;
            }
            fail("unknown group extension");
        }
        // Capturing group: treated as a plain group (no captures needed).
        return finish_group();
    }

    rnode finish_group() {
        rnode inner = parse_alt();
        expect(U')');
        rnode g;
        g.kind = rnode::GROUP;
        g.child = std::make_unique<rnode>(std::move(inner));
        return g;
    }

    u32 hex_u32(int digits) {
        u32 v = 0;
        for (int d = 0; d < digits; ++d) {
            if (at_end()) fail("truncated escape");
            const u32 c = cur();
            u32 hv;
            if (c >= U'0' && c <= U'9') {
                hv = c - U'0';
            } else if (c >= U'a' && c <= U'f') {
                hv = c - U'a' + 10;
            } else if (c >= U'A' && c <= U'F') {
                hv = c - U'A' + 10;
            } else {
                fail("bad hex escape");
            }
            v = v * 16 + hv;
            ++m_i;
        }
        return v;
    }

    rnode parse_escape() {
        expect(U'\\');
        if (at_end()) fail("unterminated escape");
        const u32 e = cur();
        ++m_i;
        rnode n;
        switch (e) {
            case U'b': n.kind = rnode::BB; return n;
            case U'B': n.kind = rnode::BA; return n;
            case U'd': n.kind = rnode::CLASS; n.c_digit = true; return n;
            case U'D':
                n.kind = rnode::CLASS;
                n.neg = true;
                n.c_digit = true;
                return n;
            case U'w': n.kind = rnode::CLASS; n.c_word = true; return n;
            case U'W':
                n.kind = rnode::CLASS;
                n.neg = true;
                n.c_word = true;
                return n;
            case U's': n.kind = rnode::CLASS; n.c_space = true; return n;
            case U'S':
                n.kind = rnode::CLASS;
                n.neg = true;
                n.c_space = true;
                return n;
            case U't': n.kind = rnode::LIT; n.lit += U'\t'; return n;
            case U'n': n.kind = rnode::LIT; n.lit += U'\n'; return n;
            case U'r': n.kind = rnode::LIT; n.lit += U'\r'; return n;
            case U'f': n.kind = rnode::LIT; n.lit += U'\f'; return n;
            case U'v': n.kind = rnode::LIT; n.lit += U'\v'; return n;
            case U'u': {
                const u32 cp = hex_u32(4);
                n.kind = rnode::LIT;
                n.lit += cp;
                return n;
            }
            case U'x': {
                const u32 cp = hex_u32(2);
                n.kind = rnode::LIT;
                n.lit += cp;
                return n;
            }
            default:
                // Escaped metacharacter: the literal itself.
                n.kind = rnode::LIT;
                n.lit += e;
                return n;
        }
    }

    rnode parse_class() {
        expect(U'[');
        rnode n;
        n.kind = rnode::CLASS;
        if (!at_end() && cur() == U'^') {
            n.neg = true;
            ++m_i;
        }
        bool first = true;
        while (true) {
            if (at_end()) fail("unterminated character set");
            if (cur() == U']' && !first) {
                ++m_i;
                break;
            }
            first = false;
            u32 lo = 0;
            if (cur() == U'\\') {
                ++m_i;
                if (at_end()) fail("unterminated escape");
                const u32 e = cur();
                ++m_i;
                switch (e) {
                    case U'd': n.c_digit = true; continue;
                    case U'w': n.c_word = true; continue;
                    case U's': n.c_space = true; continue;
                    case U'b': n.ranges.push_back({U'\b', U'\b'}); continue;
                    case U't': n.ranges.push_back({U'\t', U'\t'}); continue;
                    case U'n': n.ranges.push_back({U'\n', U'\n'}); continue;
                    case U'r': n.ranges.push_back({U'\r', U'\r'}); continue;
                    case U'f': n.ranges.push_back({U'\f', U'\f'}); continue;
                    case U'v': n.ranges.push_back({U'\v', U'\v'}); continue;
                    case U'u': {
                        const u32 cp = hex_u32(4);
                        n.ranges.push_back({cp, cp});
                        continue;
                    }
                    case U'x': {
                        const u32 cp = hex_u32(2);
                        n.ranges.push_back({cp, cp});
                        continue;
                    }
                    default:
                        n.ranges.push_back({e, e});
                        continue;
                }
            }
            lo = cur();
            ++m_i;
            if (!at_end() && cur() == U'-' && at(m_i + 1) != U']') {
                ++m_i;
                u32 hi = 0;
                if (cur() == U'\\') {
                    ++m_i;
                    if (at_end()) fail("unterminated escape");
                    const u32 e = cur();
                    ++m_i;
                    if (e == U'u') {
                        hi = hex_u32(4);
                    } else if (e == U'x') {
                        hi = hex_u32(2);
                    } else {
                        hi = e;
                    }
                } else {
                    hi = cur();
                    ++m_i;
                }
                if (hi < lo) fail("character range order");
                n.ranges.push_back({lo, hi});
            } else {
                n.ranges.push_back({lo, lo});
            }
        }
        return n;
    }
};

// ---------------------------------------------------------------- matcher

struct rctx {
    u32sv s;
    bool ci;
    bool multiline;
    size_t endpos;
};

using rcont = std::function<bool(size_t)>;

bool m_node_pub(const rnode & n, size_t pos, const rctx & c,
                const rcont & k);

bool m_seq(const std::vector<rnode> & parts, size_t idx, size_t pos,
           const rctx & c, const rcont & k) {
    if (idx == parts.size()) return k(pos);
    return m_node_pub(parts[idx], pos, c,
                      [&](size_t e) { return m_seq(parts, idx + 1, e, c, k); });
}

bool m_node_pub(const rnode & n, size_t pos, const rctx & c, const rcont & k);
bool m_node_pub(const rnode & n, size_t pos, const rctx & c, const rcont & k) {
    switch (n.kind) {
        case rnode::SEQ:
            return m_seq(n.parts, 0, pos, c, k);
        case rnode::ALT: {
            for (const auto & alt : n.parts) {
                if (m_seq(alt.parts, 0, pos, c, k)) return true;
            }
            return false;
        }
        case rnode::GROUP:
            return m_node_pub(*n.child, pos, c, k);
        case rnode::LIT: {
            size_t p = pos;
            for (size_t j = 0; j < n.lit.size(); ++j) {
                if (p >= c.endpos) return false;
                const u32 t = c.s[p];
                const bool hit = c.ci ? ci_cp_match(n.lit[j], t)
                                      : n.lit[j] == t;
                if (!hit) return false;
                ++p;
            }
            return k(p);
        }
        case rnode::CLASS:
            if (pos >= c.endpos) return false;
            if (!class_hit(n, c.s[pos], c.ci)) return false;
            return k(pos + 1);
        case rnode::ANY:
            if (pos >= c.endpos || c.s[pos] == U'\n') return false;
            return k(pos + 1);
        case rnode::BB: {
            // Windowed \b (header): before-side full buffer, after-side
            // endpos-bounded.
            const bool before =
                pos > 0 && unicode_classes::uc_word(c.s[pos - 1]);
            const bool after =
                pos < c.endpos && unicode_classes::uc_word(c.s[pos]);
            if (before == after) return false;
            return k(pos);
        }
        case rnode::BA: {
            const bool before =
                pos > 0 && unicode_classes::uc_word(c.s[pos - 1]);
            const bool after =
                pos < c.endpos && unicode_classes::uc_word(c.s[pos]);
            if (before != after) return false;
            return k(pos);
        }
        case rnode::LOOK_AHEAD:
        case rnode::LOOK_NOT_AHEAD: {
            if (pos >= c.endpos) {
                // At the limit the lookahead sees "nothing": negative
                // succeeds, positive fails (header, probed).
                return n.kind == rnode::LOOK_NOT_AHEAD ? k(pos) : false;
            }
            const bool ok =
                m_node_pub(*n.child, pos, c, [](size_t) { return true; });
            const bool want = n.kind == rnode::LOOK_AHEAD;
            if (ok != want) return false;
            return k(pos);
        }
        case rnode::LOOK_BEHIND:
        case rnode::LOOK_NOT_BEHIND: {
            // Full buffer left of pos; the child must end exactly at pos.
            bool ok = false;
            for (size_t j = pos + 1; j-- > 0;) {
                rctx c2 = c;
                c2.endpos = pos;
                if (m_node_pub(*n.child, j, c2,
                               [pos](size_t e) { return e == pos; })) {
                    ok = true;
                    break;
                }
            }
            const bool want = n.kind == rnode::LOOK_BEHIND;
            if (ok != want) return false;
            return k(pos);
        }
        case rnode::ANCHOR_S:
            if (!(pos == 0 ||
                  (c.multiline && pos > 0 && c.s[pos - 1] == U'\n'))) {
                return false;
            }
            return k(pos);
        case rnode::ANCHOR_E:
            if (!(pos == c.s.size() ||
                  (pos + 1 == c.s.size() && c.s[pos] == U'\n'))) {
                return false;
            }
            return k(pos);
        case rnode::REPEAT: {
            const rnode & ch = *n.child;
            const bool atomic =
                ch.kind == rnode::CLASS || ch.kind == rnode::ANY ||
                (ch.kind == rnode::LIT && ch.lit.size() == 1);
            if (atomic) {
                // Iterative run-length fast path: exact sre backtracking
                // over the run for a single-atom child.
                size_t run = 0;
                while (run < n.rmax && pos + run < c.endpos) {
                    const u32 t = c.s[pos + run];
                    bool hit = false;
                    switch (ch.kind) {
                        case rnode::CLASS:
                            hit = class_hit(ch, t, c.ci);
                            break;
                        case rnode::ANY:
                            hit = t != U'\n';
                            break;
                        default:
                            hit = c.ci ? ci_cp_match(ch.lit[0], t)
                                       : ch.lit[0] == t;
                            break;
                    }
                    if (!hit) break;
                    ++run;
                }
                for (size_t cnt = run;; --cnt) {
                    if (cnt >= n.rmin && k(pos + cnt)) return true;
                    if (cnt == 0) return false;
                }
            }
            // Composite child: recursion per iteration; an empty iteration
            // breaks the loop (sre REPEAT_MAX, header). A failed iteration
            // falls through to the zero-count termination - that is also
            // the backtrack point when a deeper count's continuation
            // fails (sre REPEAT rewinds, matching the atomic fast path).
            std::function<bool(size_t, size_t)> step =
                [&](size_t p, size_t cnt) -> bool {
                    if (cnt < n.rmax &&
                        m_node_pub(ch, p, c, [&](size_t e) {
                            if (e == p) return cnt >= n.rmin && k(p);
                            return step(e, cnt + 1);
                        })) {
                        return true;
                    }
                    return cnt >= n.rmin && k(p);
                };
            return step(pos, 0);
        }
    }
    return false;  // unreachable
}

}  // namespace

// ----------------------------------------------------------- rt_regex API

struct rt_regex::impl {
    rnode root;
    bool ci = false;
    bool multiline = false;
};

rt_regex::rt_regex(std::string pattern, bool ci, bool multiline)
    : m_impl(std::make_unique<impl>()) {
    rparser parser(pattern, ci);
    m_impl->root = parser.parse_root();
    m_impl->ci = ci;
    m_impl->multiline = parser.multiline || multiline;
}
rt_regex::~rt_regex() {
}

std::optional<rt_regex::span> rt_regex::search(u32sv s, size_t pos,
                                               size_t endpos) const {
    if (endpos > s.size()) endpos = s.size();
    if (pos > endpos) pos = endpos;
    const rctx c{s, m_impl->ci, m_impl->multiline, endpos};
    for (size_t i = pos; i <= endpos; ++i) {
        size_t found = 0;
        const bool ok = m_node_pub(m_impl->root, i, c,
                                   [&](size_t e) {
                                       found = e;
                                       return true;
                                   });
        if (ok) {
            return span{static_cast<int64_t>(i),
                        static_cast<int64_t>(found)};
        }
    }
    return std::nullopt;
}

std::vector<rt_regex::span> rt_regex::finditer(u32sv s, size_t pos,
                                               size_t endpos) const {
    std::vector<span> out;
    size_t i = pos;
    while (i <= endpos) {
        auto m = search(s, i, endpos);
        if (!m) break;
        out.push_back(*m);
        i = (*m)[1] == (*m)[0] ? static_cast<size_t>((*m)[0]) + 1
                               : static_cast<size_t>((*m)[1]);
    }
    return out;
}

std::optional<rt_regex::span> rt_regex::match(u32sv s) const {
    const rctx c{s, m_impl->ci, m_impl->multiline, s.size()};
    size_t found = 0;
    if (!m_node_pub(m_impl->root, 0, c, [&](size_t e) {
            found = e;
            return true;
        })) {
        return std::nullopt;
    }
    return span{0, static_cast<int64_t>(found)};
}

bool rt_regex::fullmatch(u32sv s) const {
    const rctx c{s, m_impl->ci, m_impl->multiline, s.size()};
    return m_node_pub(m_impl->root, 0, c,
                      [&](size_t e) { return e == s.size(); });
}

u32s rt_regex::sub(u32sv s, u32sv repl) const {
    u32s out;
    size_t prev = 0;
    for (const auto & m : finditer(s, 0, s.size())) {
        out.append(s.substr(prev, static_cast<size_t>(m[0]) - prev));
        out.append(repl);
        prev = static_cast<size_t>(m[1]);
    }
    out.append(s.substr(prev));
    return out;
}

}  // namespace server_receipt_totals// ------------------------------------------------------- pattern table
// Pattern text transcribed verbatim from the reference (composition:
// _MONTH = source_dates.py:37 sorted-by-length-desc months; _CURRENCY =
// "|".join(sorted(source_sums._CURRENCY_CODES))). The ad-hoc re.match /
// re.compile sites live with their functions.

namespace server_receipt_totals {
namespace {

// sorted(sums._CURRENCY_CODES) - Python frozenset iteration order is
// hash order, but the reference sorts: "|".join(sorted(...)).
const char *const k_currency_alts =
    "AUD|BRL|CAD|CHF|CNY|DKK|EUR|GBP|HKD|INR|JPY|KRW|MXN|NOK|NZD|SEK|SGD|"
    "USD|ZAR";

// source_dates._MONTH: "(?:" + "|".join(sorted(_MONTHS, key=len,
// reverse=True)) + ")\\.?" - stable sort by length desc, ties keep the
// dict insertion order.
const char *const k_month_alts =
    "february|september|november|december|january|october|august|march|"
    "april|june|july|sept|jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec";

// The 19 currency codes (source_sums._CURRENCY_CODES).
const std::set<std::string> & currency_codes() {
    static const std::set<std::string> codes = {
        "USD", "EUR", "GBP", "JPY", "CNY", "INR", "AUD", "CAD", "CHF",
        "HKD", "NZD", "SGD", "SEK", "NOK", "DKK", "KRW", "BRL", "MXN",
        "ZAR"};
    return codes;
}

// receipt_totals._CURRENCY_SYMBOLS (the Sc symbol -> code sets).
const std::map<std::string, std::set<std::string>> & currency_symbols() {
    static const std::map<std::string, std::set<std::string>> symbols = {
        {"$", {"USD", "AUD", "CAD", "HKD", "NZD", "SGD", "MXN", "BRL"}},
        {"\u20ac", {"EUR"}},
        {"\u00a3", {"GBP"}},
        {"\u00a5", {"JPY", "CNY"}},
        {"\u20b9", {"INR"}},
        {"\u20a9", {"KRW"}},
    };
    return symbols;
}

}  // namespace

// ------------------------------------------------------------ json access

// dict[key]: KeyError (py_error message "'key'") or the TypeError
// subscript mirror for non-dicts. Named: the hybrid leaf shares these.
const json & jsub(const json & v, const char * key) {
    if (!v.is_object()) py_subscript_error(v);
    if (!v.contains(key)) py_key_error(key);
    return v.at(key);
}

// list[i]: IndexError / the TypeError subscript mirror for non-lists.
const json & jidx(const json & v, size_t i) {
    if (!v.is_array()) {
        if (v.is_string()) {
            throw py_error("string indices must be integers");
        }
        throw py_error(std::string("'") + py_typename(v) +
                       "' object is not subscriptable");
    }
    if (i >= v.size()) throw py_error("list index out of range");
    return v.at(i);
}

namespace {


// The gap Sc->$ mapping (unicodedata.category(char) == "Sc" -> "$").
u32s sc_map(u32sv s, size_t from, size_t to) {
    u32s out;
    if (from > to) from = to;
    for (size_t i = from; i < to && i < s.size(); ++i) {
        out += unicode_classes::uc_scur(s[i]) ? U'$' : s[i];
    }
    return out;
}

bool any_sc(u32sv s) {
    for (u32 cp : s) {
        if (unicode_classes::uc_scur(cp)) return true;
    }
    return false;
}
}  // namespace

// non_amount(item): any metadata span swallows the candidate's left edge
// (the reference's shadowed (start, end) are the metadata pair). Named:
// receipt_hybrid_inventory.inventory's closure is this same logic.
bool non_amount_item(const json & item, u32sv src,
                     const std::vector<std::array<int64_t, 2>> & metadata) {
    const int64_t left = jidx(jsub(item, "span"), 0).get<int64_t>();
    const int64_t right = jidx(jsub(item, "span"), 1).get<int64_t>();
    for (const auto & span : metadata) {
        const int64_t ms = span[0];
        const int64_t me = span[1];
        if (right <= me &&
            (ms <= left ||
             py_strip_chars(cp_slice_str(src, static_cast<size_t>(left),
                                         static_cast<size_t>(ms)),
                            U" \t+-")
                 .empty())) {
            return true;
        }
    }
    return false;
}

// ------------------------------------------------------------ accessors

const rt_regex & rt_re_receipt() {
    static const rt_regex p("\\breceipts?\\b", true);
    return p;
}
const rt_regex & rt_re_requested_total() {
    static const rt_regex p("\\btotals?\\b", true);
    return p;
}
const rt_regex & rt_re_compound() {
    static const rt_regex p(
        "\\b(?:averag\\w*|mean|median|subtract\\w*|deduct\\w*|minus|less|"
        "plus|add(?:s|ed|ing)?|multipl\\w*|times|divid\\w*|quotient|ratio|"
        "percent(?:age)?|discount\\w*|surcharge\\w*|convert\\w*|"
        "conversion\\w*|exchange|fx|clamp\\w*|cap(?:ped)?|net[ \\t]+of)\\b|"
        "[*/\u00d7\u00f7%=]|(?<=\\s)[+-][ \\t]*\\d|\\b(?:in|to)[ \\t]+cents?\\b",
        true);
    return p;
}
const rt_regex & rt_re_round_each() {
    static const rt_regex p(
        "\\b(?:round\\w*|ceil\\w*|floor\\w*|truncat\\w*)\\b[^.;\\n]*"
        "(?:\\b(?:each|every|per|individually|before)\\b|\\breceipts?\\b)|"
        "\\b(?:each|every|per|individual(?:ly)?)\\b[^.;\\n]*\\b"
        "(?:round\\w*|ceil\\w*|floor\\w*|truncat\\w*)\\b",
        true);
    return p;
}
const rt_regex & rt_re_total() {
    static const rt_regex p(
        "\\b(?:amount[ \\t]+charged|(?:grand[ \\t]+)?total(?:[ \\t]+"
        "(?:charges|claimed|paid|due|amount))?)\\b",
        true);
    return p;
}
const rt_regex & rt_re_separator() {
    static const rt_regex p("\\r?\\n[ \\t]*\\r?\\n");
    return p;
}
const rt_regex & rt_re_record() {
    static const rt_regex p("\\b(?:receipt|payment)\\b", true);
    return p;
}
const rt_regex & rt_re_reference() {
    static const rt_regex p(
        "\\b(?:(?:room|receipt)[ \\t]+\\d+|(?:odometer[ \\t]+(?:start|end)|"
        "(?:trip[ \\t]+)?miles)[ \\t]+\\d+|[a-z][a-z0-9_]*[-/#][a-z0-9_/-]*"
        "\\d[a-z0-9_/-]*|[a-z]+\\d+[a-z0-9]*)\\b",
        true);
    return p;
}
const rt_regex & rt_re_measurement() {
    static const rt_regex p("\\b\\d+(?:\\.\\d+)?[ \\t]+(?:miles?|nights?)\\b",
                            true);
    return p;
}
const rt_regex & rt_re_distance_rate() {
    static const rt_regex p("(?<!\\w)(?:\\$|USD[ \\t]+)?\\d+(?:\\.\\d+)?/miles?\\b",
                            true);
    return p;
}
const rt_regex & rt_re_card_reference() {
    static const rt_regex p("\\*{2,}\\d+\\b");
    return p;
}
const rt_regex & rt_re_confirmation() {
    static const rt_regex p(
        "\\b(?:conf(?:irmation)?|booking|reference)[ \\t]*[#:]?[ \\t]+[a-z0-9]+\\b",
        true);
    return p;
}
const rt_regex & rt_re_clock() {
    static const rt_regex p("\\b(?:[01]?\\d|2[0-3]):[0-5]\\d(?::[0-5]\\d)?\\b");
    return p;
}
const rt_regex & rt_re_short_date() {
    // source_dates._MONTH = "(?:" + alts + ")\\.?" - the optional trailing
    // dot belongs to the group; _SHORT_DATE embeds it twice, verbatim.
    static const std::string month =
        std::string("(?:") + k_month_alts + ")\\.?";
    static const rt_regex p(std::string("(?<!\\w)(?:") + month + "[ \\t]+\\d{1,2}|" +
                     "\\d{1,2}[ \\t-]+" + month + ")(?!\\w)",
                     true);
    return p;
}
const rt_regex & rt_re_date_cell() {
    static const rt_regex p(
        "(?m)^[ \\t]*(?:0?[1-9]|1[0-2])/(?:0?[1-9]|[12]\\d|3[01])(?=[ \\t])");
    return p;
}
const rt_regex & rt_re_component() {
    static const rt_regex p(
        "\\b(?:sub[ \\t-]?total|food|tax(?:es)?(?:/fees)?|tip|fare|room(?:[ \\t]+"
        "charge)?|occupancy[ \\t]+tax|facility[ \\t]+fee|balance[ \\t]+due|"
        "ticket[ \\t]+was)\\b",
        true);
    return p;
}
const rt_regex & rt_re_component_connector() {
    static const rt_regex p("\\b(?:incl(?:uding)?|and)\\b", true);
    return p;
}
const rt_regex & rt_re_amount_gap() {
    static const rt_regex p("[\\s.,:;=()+\\-\\u2212/&*]*");
    return p;
}
const rt_regex & rt_re_bridge() {
    static const rt_regex p(std::string("(?:[\\s:=()$+\\-\\u2212]|") +
                                k_currency_alts + ")*",
                            true);
    return p;
}
const rt_regex & rt_re_currency_code() {
    static const rt_regex p(std::string("\\b(?:") + k_currency_alts + ")\\b",
                            true);
    return p;
}

// ------------------------------------------------- paragraphs / metadata

std::vector<std::array<int64_t, 2>> rt_paragraphs(const std::string & source) {
    const u32s src = server_regex_vm::utf8_decode(source);
    std::vector<std::array<int64_t, 2>> out;
    const auto seps = rt_re_separator().finditer(src, 0, src.size());
    size_t start = 0;
    for (size_t si = 0; si <= seps.size(); ++si) {
        const bool has_boundary = si < seps.size();
        const size_t end = has_boundary ? static_cast<size_t>(seps[si][0])
                                        : src.size();
        size_t left = start;
        size_t right = end;
        while (left < right && unicode_classes::uc_space(src[left])) ++left;
        while (right > left && unicode_classes::uc_space(src[right - 1])) --right;
        if (left < right) {
            out.push_back({static_cast<int64_t>(left),
                           static_cast<int64_t>(right)});
        }
        if (has_boundary) start = static_cast<size_t>(seps[si][1]);
    }
    return out;
}

std::vector<std::array<int64_t, 2>> rt_metadata_spans(const std::string & source) {
    std::vector<std::array<int64_t, 2>> spans;
    // source_dates.candidates(source): byte spans -> codepoint offsets
    // (header limit 5).
    const byte_cp_map cmap(source);
    for (const auto & cand : source_dates_candidates(source)) {
        spans.push_back({static_cast<int64_t>(
                            cmap.cp_of_byte(static_cast<size_t>(cand.start))),
                        static_cast<int64_t>(
                            cmap.cp_of_byte(static_cast<size_t>(cand.end)))});
    }
    const u32s src = server_regex_vm::utf8_decode(source);
    // _REFERENCE, filtered by the first-letter-not-a-currency-code rule
    // (re.match("[a-z]+", match[0], IGNORECASE)[0].upper() - every
    // alternative starts with a letter, so the match always exists;
    // the upper() of one codepoint is never one of the 3-letter codes,
    // kept faithful rather than folded away).
    for (const auto & m : rt_re_reference().finditer(src, 0, src.size())) {
        const std::string up =
            py_upper_cp(src[static_cast<size_t>(m[0])]);
        if (!currency_codes().count(up)) {
            spans.push_back(m);
        }
    }
    // The seven metadata patterns, reference order.
    static const rt_regex *const k_meta_patterns[] = {
        &rt_re_measurement(), &rt_re_distance_rate(), &rt_re_card_reference(),
        &rt_re_confirmation(), &rt_re_clock(), &rt_re_short_date(),
        &rt_re_date_cell(),
    };
    for (const rt_regex * p : k_meta_patterns) {
        for (const auto & m : p->finditer(src, 0, src.size())) {
            spans.push_back(m);
        }
    }
    return spans;
}

// ---------------------------------------------------------------- _blocks

json rt_blocks(const json & task,
               const std::vector<std::array<int64_t, 2>> * paragraphs) {
    // input_text is a str by the sums.prepare_task contract (the battery
    // stays in domain); a non-str there diverges from the reference's
    // TypeError downstream.
    const std::string source_u8 = jsub(task, "input_text").get<std::string>();
    const u32s src = server_regex_vm::utf8_decode(source_u8);
    const auto metadata = rt_metadata_spans(source_u8);
    const json & cands = jsub(task, "candidates");

    std::vector<std::array<int64_t, 2>> spans;
    if (paragraphs != nullptr) {
        spans = *paragraphs;
    } else {
        spans = rt_paragraphs(source_u8);
    }

    json blocks = json::array();
    for (const auto & pair : spans) {
        const int64_t start = pair[0];
        const int64_t end = pair[1];
        const auto labels = rt_re_total().finditer(src, static_cast<size_t>(start),
                                                   static_cast<size_t>(end));
        std::vector<size_t> numbers;
        for (size_t ci = 0; ci < cands.size(); ++ci) {
            const int64_t cl = jidx(jsub(cands.at(ci), "span"), 0).get<int64_t>();
            if (start <= cl && cl < end) numbers.push_back(ci);
        }
        if (labels.empty()) {
            const u32sv text(
                src.data() + static_cast<size_t>(start),
                static_cast<size_t>(end) - static_cast<size_t>(start));
            bool any_amount = false;
            for (size_t ci : numbers) {
                if (!non_amount_item(cands.at(ci), src, metadata)) {
                    any_amount = true;
                    break;
                }
            }
            if (any_amount || rt_re_record().search(text) ||
                rt_re_currency_code().search(text) || any_sc(text)) {
                return json();  // None
            }
            continue;
        }
        if (labels.size() != 1 ||
            rt_re_record()
                .finditer(src, static_cast<size_t>(start),
                          static_cast<size_t>(end))
                .size() > 1) {
            return json();  // None
        }
        const auto & label = labels[0];
        const int64_t label_start = label[0];
        const int64_t label_end = label[1];

        // Linking pass 1: amounts at/after the label within the gap.
        std::vector<size_t> linked;
        for (size_t ci = 0; ci < cands.size(); ++ci) {
            const int64_t left =
                jidx(jsub(cands.at(ci), "span"), 0).get<int64_t>();
            const int64_t right =
                jidx(jsub(cands.at(ci), "span"), 1).get<int64_t>();
            if (!(label_end <= left &&
                  left <= label_end + rt_max_label_amount_gap) ||
                right > end) {
                continue;
            }
            const u32s gap = sc_map(src, static_cast<size_t>(label_end),
                                    static_cast<size_t>(left));
            if (rt_re_bridge().fullmatch(gap)) linked.push_back(ci);
        }
        if (linked.empty()) {
            // Pass 2: amounts before the label.
            for (size_t ci = 0; ci < cands.size(); ++ci) {
                const int64_t left =
                    jidx(jsub(cands.at(ci), "span"), 0).get<int64_t>();
                const int64_t right =
                    jidx(jsub(cands.at(ci), "span"), 1).get<int64_t>();
                if (left < start ||
                    !(label_start - rt_max_label_amount_gap <= right &&
                      right <= label_start)) {
                    continue;
                }
                const u32s gap = sc_map(src, static_cast<size_t>(right),
                                        static_cast<size_t>(label_start));
                if (rt_re_bridge().fullmatch(gap)) linked.push_back(ci);
            }
        }
        if (linked.size() != 1) return json();  // None
        const size_t item_idx = linked[0];

        // Component check: every other monetary number in the paragraph
        // needs a bridged component label before its left edge.
        for (size_t other : numbers) {
            if (other == item_idx) continue;
            if (non_amount_item(cands.at(other), src, metadata)) continue;
            const int64_t left =
                jidx(jsub(cands.at(other), "span"), 0).get<int64_t>();
            const size_t win_start = static_cast<size_t>(
                std::max<int64_t>(start, left - 48));
            const auto components = rt_re_component().finditer(
                src, win_start, static_cast<size_t>(left));
            bool bridged = false;
            for (const auto & comp : components) {
                const u32s gap = sc_map(src, static_cast<size_t>(comp[1]),
                                        static_cast<size_t>(left));
                if (rt_re_bridge().fullmatch(gap)) {
                    bridged = true;
                    break;
                }
            }
            if (!bridged) return json();  // None
        }

        // Pairwise amount-gap validation.
        std::vector<size_t> monetary;
        for (size_t ci : numbers) {
            if (!non_amount_item(cands.at(ci), src, metadata)) {
                monetary.push_back(ci);
            }
        }
        for (size_t pi = 0; pi + 1 < monetary.size(); ++pi) {
            const int64_t left = jidx(jsub(cands.at(monetary[pi]), "span"), 1)
                                     .get<int64_t>();
            const int64_t right = jidx(jsub(cands.at(monetary[pi + 1]), "span"), 0)
                                     .get<int64_t>();
            u32s gap;
            for (size_t i = static_cast<size_t>(std::max<int64_t>(left, 0));
                 i < static_cast<size_t>(std::min<int64_t>(right, (int64_t)src.size()));
                 ++i) {
                gap += src[i];
            }
            for (const auto & meta : metadata) {
                const size_t lo = static_cast<size_t>(
                    std::max<int64_t>(left, meta[0]));
                const size_t hi = static_cast<size_t>(
                    std::min<int64_t>(right, meta[1]));
                for (size_t off = lo; off < hi && off - static_cast<size_t>(left) < gap.size();
                     ++off) {
                    gap[off - static_cast<size_t>(left)] = U' ';
                }
            }
            for (u32 & ch : gap) {
                if (unicode_classes::uc_scur(ch)) ch = U' ';
            }
            gap = rt_re_total().sub(gap, U" ");
            gap = rt_re_component().sub(gap, U" ");
            gap = rt_re_component_connector().sub(gap, U" ");
            gap = rt_re_currency_code().sub(gap, U" ");
            if (!rt_re_amount_gap().fullmatch(gap)) return json();  // None
        }

        // The block entry: total_occurrence copies (id, span, printed)
        // in that order.
        const json & item = cands.at(item_idx);
        json occurrence = json::object();
        occurrence["id"] = jsub(item, "id");
        occurrence["span"] = jsub(item, "span");
        occurrence["printed"] = jsub(item, "printed");
        json block = json::object();
        json span_arr = json::array();
        span_arr.push_back(start);
        span_arr.push_back(end);
        block["block_span"] = span_arr;
        block["source_block"] = cp_slice_str(
            src, static_cast<size_t>(start), static_cast<size_t>(end));
        block["total_label"] = server_regex_vm::utf8_encode(
            u32sv(src.data() + static_cast<size_t>(label_start),
                  static_cast<size_t>(label_end) -
                      static_cast<size_t>(label_start)));
        json label_span = json::array();
        label_span.push_back(label_start);
        label_span.push_back(label_end);
        block["total_label_span"] = label_span;
        block["total_occurrence"] = occurrence;
        blocks.push_back(block);
        if ((int64_t)blocks.size() > rt_max_blocks) return json();  // None
    }
    if (blocks.empty()) return json();  // None
    return blocks;
}

// ------------------------------------------------- _compatible_currencies

bool rt_compatible_currencies(const json & task, const json & blocks) {
    std::set<std::string> allowed = currency_codes();
    const json & spec = jsub(task, "field_spec");
    const json unit_v = spec.contains("unit") ? spec.at("unit") : json();
    // unit not in (None, ""):
    if (!(unit_v.is_null() ||
          (unit_v.is_string() && unit_v.get<std::string>().empty()))) {
        if (!unit_v.is_string()) return false;
        const std::string u = unit_v.get<std::string>();
        const std::string stripped = py_strip_default(u);
        const std::string normalized = py_upper_str(stripped);
        if (currency_codes().count(normalized)) {
            allowed = {normalized};
        } else {
            auto sym = currency_symbols().find(stripped);
            if (sym == currency_symbols().end()) return false;
            std::set<std::string> inter;
            for (const auto & c : sym->second) {
                if (allowed.count(c)) inter.insert(c);
            }
            allowed = inter;
        }
    }
    // instructions + every block's source_block.
    std::vector<std::string> texts;
    texts.push_back(jsub(spec, "instructions").get<std::string>());
    for (size_t i = 0; i < blocks.size(); ++i) {
        texts.push_back(jsub(blocks.at(i), "source_block").get<std::string>());
    }
    for (const auto & text : texts) {
        const u32s t = server_regex_vm::utf8_decode(text);
        for (const auto & m : rt_re_currency_code().finditer(t, 0, t.size())) {
            // code[0] is the FULL match text (group 0); .upper() of it.
            const std::string matched = server_regex_vm::utf8_encode(
                u32sv(t.data() + static_cast<size_t>(m[0]),
                      static_cast<size_t>(m[1]) - static_cast<size_t>(m[0])));
            const std::string up = py_upper_str(matched);
            if (!allowed.count(up)) {
                allowed.clear();
            } else {
                allowed = {up};
            }
        }
        for (u32 ch : t) {
            if (!unicode_classes::uc_scur(ch)) continue;
            const std::string key =
                server_regex_vm::utf8_encode(u32sv(&ch, 1));
            auto sym = currency_symbols().find(key);
            if (sym == currency_symbols().end()) {
                allowed.clear();  // intersection with the empty set
            } else {
                std::set<std::string> inter;
                for (const auto & c : sym->second) {
                    if (allowed.count(c)) inter.insert(c);
                }
                allowed = inter;
            }
        }
    }
    return !allowed.empty();
}

}  // namespace server_receipt_totals// The hybrid leaf header is included here (not in part1's block) because
// only the public bodies dispatch into it; the leaf includes
// server-receipt-totals.h, never the reverse.
#include "server-receipt-hybrid-inventory.h"

namespace server_receipt_totals {
namespace {

// ar.VERSION (ar.py:8).
const char *const k_ar_version = "parallel-ar-json-scalar-v1";

// len(x) for the json domain: list/dict size, str codepoint count,
// else the TypeError mirror.
int64_t py_len(const json & v) {
    if (v.is_array() || v.is_object()) return static_cast<int64_t>(v.size());
    if (v.is_string()) {
        return static_cast<int64_t>(
            server_regex_vm::utf8_decode(v.get<std::string>()).size());
    }
    py_len_error(v);
}

// Canonical dec key for numeric equality (the subsets map keys):
// trailing-zero-stripped digits + exp; every zero collapses to "Z"
// (-0 == 0 in the reference).
std::string dec_key(const dec & v) {
    if (v.is_zero()) return "Z";
    std::string d = v.digits;
    int64_t e = v.exp;
    while (d.size() > 1 && d.back() == '0') {
        d.pop_back();
        ++e;
    }
    return std::string(v.neg ? "-" : "") + d + "@" + std::to_string(e);
}

// adjusted(): exp + len(digits) - 1; a zero's adjusted is its exp
// (probed: Decimal("0.00").adjusted() == -2).
int64_t dec_adjusted(const dec & v) {
    if (v.is_zero()) return v.exp;
    return v.exp + static_cast<int64_t>(v.digits.size()) - 1;
}

// normalized(value) = Decimal(str(ar.normalize_number(value, spec))):
// the shared pn decimal entry, then the str() round-trip through the
// CPython float repr / exact int digits. nullopt only on the unreachable
// passthrough domain (header limit 6).
std::optional<dec> normalize_dec(const dec & value, const json & spec) {
    const json out = pn_normalize_number_decimal(
        server_grounding::dec_str(value), spec);
    std::string s;
    if (out.is_number_integer()) {
        s = std::to_string(out.get<int64_t>());
    } else if (out.is_number_float()) {
        s = server_grounding::py_float_repr(out.get<double>());
    } else {
        return std::nullopt;
    }
    return server_grounding::dec_parse_ascii(s);
}

// subsets(items): the reference's {Decimal: bool} insertion-ordered dict
// (previous = list(totals) snapshot; existing key -> flag update, new
// key -> append).
struct subset_map {
    std::vector<std::pair<dec, bool>> entries;  // insertion order
    std::map<std::string, size_t> pos;          // dec_key -> entries idx
};

subset_map make_subsets(const std::vector<dec> & items, size_t begin,
                       size_t end) {
    subset_map totals;
    totals.entries.push_back({dec{}, false});  // Decimal(0): False
    totals.pos["Z"] = 0;
    for (size_t i = begin; i < end; ++i) {
        const std::vector<std::pair<dec, bool>> previous = totals.entries;
        for (const auto & entry : previous) {
            const dec nv = server_grounding::dec_add(entry.first, items[i]);
            const std::string nk = dec_key(nv);
            auto it = totals.pos.find(nk);
            if (it != totals.pos.end()) {
                totals.entries[it->second].first = nv;
                totals.entries[it->second].second = true;
            } else {
                totals.pos[nk] = totals.entries.size();
                totals.entries.push_back({nv, true});
            }
        }
    }
    return totals;
}

}  // namespace

// ------------------------------------------------------------ canonical

std::string canonical(const json & value) {
    return py_dumps(value, dumps_mode::canonical_sorted);
}

// ------------------------------------------------------------- eligible

bool eligible(const json & record, const std::string & name, bool has_media) {
    if (!server_source_sums::eligible(record, name, has_media)) return false;
    // The sums gate guarantees fields[name].instructions is a str.
    const std::string instructions =
        jsub(jsub(jsub(record, "fields"), name.c_str()), "instructions")
            .get<std::string>();
    const u32s cps = server_regex_vm::utf8_decode(instructions);
    return rt_re_receipt().search(cps).has_value() &&
           rt_re_requested_total().search(cps).has_value() &&
           !rt_re_compound().search(cps).has_value() &&
           !rt_re_round_each().search(cps).has_value();
}

// ---------------------------------------------------------- prepare_task

json prepare_task(const json & record, const std::string & name,
                  bool has_media) {
    if (!eligible(record, name, has_media)) return json();
    json task = server_source_sums::prepare_task(record, name, has_media);
    if (task.is_null()) return json();
    json legacy = rt_from_sum_task_legacy(task);
    if (!legacy.is_null()) return legacy;
    json packet = server_receipt_hybrid_inventory::from_sum_task(task);
    if (packet.is_null()) return json();
    // The reference's four-way None gate, short-circuit order kept.
    if (!py_truthy(jsub(packet, "currency_compatible"))) return json();
    if (py_truthy(
            jsub(packet, "unresolved_fragments_without_numeric_candidates"))) {
        return json();
    }
    if (py_len(jsub(packet, "tasks")) > rt_max_blocks) return json();
    return packet;
}

// ---------------------------------------------------- legacy packet body

namespace {

const char *const k_packet_head =
    "Classify each source block using the entire supplied document.\n"
    "Original document:\n";

// The full decision tail (receipt_totals.py:296, verbatim).
const char *const k_decision_tail =
    "\nDecide whether the candidate block is one receipt record in the "
    "requested sum. Use its category, entity, date and the original "
    "requested scope. Return true if and only if this record's explicit "
    "total is one requested operand. A total label alone does not "
    "establish inclusion. Hotel, airline and claim-summary blocks remain "
    "candidates; include them only when the requested receipt scope "
    "includes them. A claim summary is not an additional underlying "
    "receipt. Do not separately select food, subtotal, tax, tip or other "
    "components already included in a total. A zero or refund remains a "
    "present amount. Distinct source records remain distinct even with "
    "equal totals. Do not calculate the sum. Return false for an excluded "
    "record; return null if the evidence does not determine its "
    "inclusion. No expected values are supplied. Return exactly one JSON "
    "Boolean or null, then end immediately.\n";

const char *const k_candidate_suffix_head = "\nCandidate source block: ";

json boolean_grammar() {
    json grammar = json::object();
    grammar["ebnf"] = std::string("root ::= \"true\" | \"false\" | \"null\"");
    return grammar;
}

json boolean_schema() {
    json schema = json::object();
    json types = json::array();
    types.push_back(std::string("boolean"));
    types.push_back(std::string("null"));
    schema["type"] = types;
    return schema;
}

}  // namespace

json rt_from_sum_task_legacy(const json & task) {
    json blocks = rt_blocks(task, nullptr);
    if (blocks.is_null() || !rt_compatible_currencies(task, blocks)) {
        return json();
    }
    const std::string prefix =
        std::string(k_packet_head) + jsub(task, "input_text").get<std::string>() +
        "\n\nRequested numeric field: " +
        jsub(task, "field").get<std::string>() +
        "\nOriginal field schema and instructions: " +
        py_dumps_compact(jsub(task, "field_spec")) + k_decision_tail;
    json tasks = json::array();
    for (size_t i = 0; i < blocks.size(); ++i) {
        const json & block = blocks.at(i);
        const std::string suffix =
            std::string(k_candidate_suffix_head) + py_dumps_compact(block);
        json t = json::object();
        t["occurrence_id"] = jsub(jsub(block, "total_occurrence"), "id");
        t["suffix"] = suffix;
        t["prompt"] = prefix + suffix;
        t["json_schema"] = boolean_schema();
        t["grammar"] = boolean_grammar();
        tasks.push_back(t);
    }
    json out = json::object();
    out["version"] = static_cast<int64_t>(1);
    out["kind"] = std::string("source-receipt-block-boolean-sum-diagnostic-v1");
    out["sum_task"] = task;
    out["shared_prefix"] = prefix;
    out["shared_prefix_sha256"] = sha256_hex(prefix);
    out["tasks"] = tasks;
    out["blocks"] = blocks;
    out["all_candidates_require_complete_decisions"] = true;
    out["native_typed_boolean_head"] = false;
    out["runtime_changes"] = false;
    out["semantic_completeness_proven_by_grounding"] = false;
    return out;
}

// --------------------------------------------------------- supports_sum

json supports_sum(const json & packet, const json & primary_value) {
    // The reference's isinstance gate sits OUTSIDE the try.
    if (primary_value.is_boolean() ||
        !(primary_value.is_number_integer() || primary_value.is_number_float())) {
        return json();
    }
    try {
        // target = Decimal(str(primary_value)); non-finite -> None.
        std::string target_str;
        if (primary_value.is_number_integer()) {
            target_str = std::to_string(primary_value.get<int64_t>());
        } else {
            const double d = primary_value.get<double>();
            if (!std::isfinite(d)) return json();
            target_str = server_grounding::py_float_repr(d);
        }
        auto target_opt = server_grounding::dec_parse_ascii(target_str);
        if (!target_opt) return json();
        const dec target = *target_opt;

        const json & task = jsub(packet, "sum_task");
        const bool hybrid =
            packet.is_object() && packet.contains("kind") &&
            packet.at("kind").is_string() &&
            packet.at("kind").get<std::string>() ==
                "receipt-hybrid-paragraph-runtime-v1";
        const json & blocks = jsub(packet, hybrid ? "descriptors" : "blocks");
        // len(blocks) on a tampered non-container raises in the reference
        // and yields None here identically (every tamper shape ends at
        // None through the except); a non-list never reaches the loop.
        if (!blocks.is_array()) {
            py_len_error(blocks);
        }
        if (!(blocks.size() > 0 &&
              static_cast<int64_t>(blocks.size()) <= rt_max_support_blocks)) {
            return json();
        }

        // recomputed = prepare_task({"input": ..., "fields": {...}}, field)
        const std::string field = jsub(task, "field").get<std::string>();
        json record = json::object();
        record["input"] = jsub(task, "input_text");
        json fields = json::object();
        fields[field] = jsub(task, "field_spec");
        record["fields"] = fields;
        json recomputed = prepare_task(record, field);
        if (recomputed.is_null() || canonical(recomputed) != canonical(packet)) {
            return json();
        }

        // indexed = {item["id"]: item for item in task["candidates"]}
        const json & cands = jsub(task, "candidates");
        std::map<std::string, size_t> indexed;
        for (size_t i = 0; i < cands.size(); ++i) {
            indexed[jsub(cands.at(i), "id").get<std::string>()] = i;
        }

        std::vector<dec> amounts;
        for (size_t i = 0; i < blocks.size(); ++i) {
            const json & block = blocks.at(i);
            const std::string occ_id =
                jsub(jsub(block, hybrid ? "occurrence" : "total_occurrence"),
                     "id")
                    .get<std::string>();
            auto it = indexed.find(occ_id);
            if (it == indexed.end()) py_key_error(occ_id);
            const json & dec_v = jsub(cands.at(it->second), "decimal");
            if (dec_v.is_null()) return json();
            auto amount_opt =
                server_grounding::dec_parse_ascii(dec_v.get<std::string>());
            if (!amount_opt) return json();  // ArithmeticError domain
            amounts.push_back(*amount_opt);
        }

        // values = [target, *amounts]; highest/lowest under the written
        // forms (adjusted / as_tuple exponent).
        std::vector<dec> values;
        values.push_back(target);
        for (const auto & a : amounts) values.push_back(a);
        int64_t highest = dec_adjusted(values[0]);
        int64_t lowest = values[0].exp;
        for (size_t i = 1; i < values.size(); ++i) {
            highest = std::max(highest, dec_adjusted(values[i]));
            lowest = std::min(lowest, values[i].exp);
        }
        const int64_t n = static_cast<int64_t>(amounts.size());
        const int64_t required_digits =
            highest - lowest + static_cast<int64_t>(std::to_string(n).size()) + 3;
        const int64_t precision = std::max<int64_t>(28, required_digits);
        if (precision > rt_max_support_precision) return json();

        const json & spec = jsub(task, "field_spec");

        // With the precision gate passed, every intermediate the
        // reference computes under localcontext(prec=precision) is exact
        // (digit counts stay <= required_digits - 2 < precision), so the
        // port's exact dec_add matches the reference arithmetic.
        auto nt = normalize_dec(target, spec);
        if (!nt || !server_grounding::dec_eq(*nt, target)) return json();

        const size_t middle = amounts.size() / 2;
        const subset_map left = make_subsets(amounts, 0, middle);
        const subset_map right = make_subsets(amounts, middle, amounts.size());
        for (const auto & entry : left.entries) {
            const dec rest =
                server_grounding::dec_add(target, server_grounding::dec_negate(entry.first));
            auto rit = right.pos.find(dec_key(rest));
            if (rit == right.pos.end()) continue;
            if (!entry.second && !right.entries[rit->second].second) continue;
            const dec total = server_grounding::dec_add(entry.first, rest);
            auto n = normalize_dec(total, spec);
            if (n && server_grounding::dec_eq(*n, target)) return json(true);
        }

        for (const auto & a : amounts) {
            auto n = normalize_dec(a, spec);
            if (!n || !server_grounding::dec_eq(*n, a)) return json();
        }
        if (required_digits > 15) {
            for (const auto & a : amounts) {
                if (!a.integral()) return json();
            }
        }
        return json(false);
    } catch (const std::exception &) {
        // The reference's five classes (ArithmeticError/AttributeError/
        // KeyError/TypeError/ValueError) - header limit 9: the port
        // raises nothing outside that set on reachable inputs.
        return json();
    }
}

// --------------------------------------------------- _selection_scores

json rt_selection_scores(const json & decisions,
                         const std::vector<std::string> & expected) {
    std::vector<double> scores;
    for (const auto & identifier : expected) {
        if (!decisions.is_object()) py_subscript_error(decisions);
        if (!decisions.contains(identifier)) py_key_error(identifier);
        const json & row = decisions.at(identifier);
        if (!row.is_object()) {
            throw py_error(std::string("'") + py_typename(row) +
                           "' object has no attribute 'get'");
        }
        const json score_v =
            row.contains("log_probability") ? row.at("log_probability") : json();
        const json valid_v =
            row.contains("valid") ? row.at("valid") : json();
        const json complete_v =
            row.contains("complete") ? row.at("complete") : json();
        const json value_v =
            row.contains("value") ? row.at("value") : json();
        const json decoder_v =
            row.contains("decoder") ? row.at("decoder") : json();
        const json method_v = row.contains("confidence_method")
                                  ? row.at("confidence_method")
                                  : json();
        bool gate = false;
        if (!(valid_v.is_boolean() && valid_v.get<bool>())) {
            gate = true;
        } else if (!(complete_v.is_boolean() && complete_v.get<bool>())) {
            gate = true;
        } else if (!value_v.is_boolean()) {
            gate = true;
        } else {
            // row["value"] is not json.loads(row["raw_json"])
            const json & raw_v = jsub(row, "raw_json");
            if (!raw_v.is_string()) py_loads_type_error(raw_v);
            // The reference parses here with CPython defaults (no
            // parse_constant hook): NaN/Infinity ride as the doubles the
            // default hook produces; decode errors propagate verbatim.
            const json parsed = py_loads_default(raw_v.get<std::string>());
            const bool identical = parsed.is_boolean() &&
                                   value_v.get<bool>() == parsed.get<bool>();
            if (!identical) gate = true;
        }
        if (!gate &&
            !(decoder_v.is_string() &&
              decoder_v.get<std::string>() == k_ar_version)) {
            gate = true;
        }
        if (!gate &&
            !(method_v.is_string() &&
              method_v.get<std::string>() == "ar_sequence_probability")) {
            gate = true;
        }
        if (!gate && score_v.is_boolean()) gate = true;
        if (!gate &&
            !(score_v.is_number_integer() || score_v.is_number_float())) {
            gate = true;
        }
        if (gate) return json();  // None
        try {
            const double d = score_v.is_number_integer()
                                 ? static_cast<double>(score_v.get<int64_t>())
                                 : score_v.get<double>();
            if (!std::isfinite(d) || d > 0) return json();
            scores.push_back(d);
        } catch (const std::exception &) {
            return json();  // OverflowError/ValueError mirror
        }
    }
    double total = 0.0;
    try {
        total = rt_fsum(scores);
    } catch (const std::exception &) {
        // The reference catches OverflowError only; "-inf + inf in fsum"
        // (ValueError) is unreachable here - every score passed the
        // isfinite gate - so the broader catch is observationally equal.
        return json();
    }
    if (!std::isfinite(total)) return json();
    json out = json::object();
    out["log_probability"] = total;
    out["confidence"] = std::exp(total);
    out["confidence_method"] =
        std::string("receipt_block_boolean_joint_sequence_probability");
    out["score_scope"] =
        std::string("all_receipt_block_inclusion_decisions");
    out["decision_count"] = static_cast<int64_t>(scores.size());
    return out;
}

// ------------------------------------------------------ validate_result

json validate_result(const json & packet, const json & decisions) {
    if (!packet.is_object()) {
        // packet.get(...) outside the try: the AttributeError propagates
        // exactly like the reference.
        throw py_error(std::string("'") + py_typename(packet) +
                       "' object has no attribute 'get'");
    }
    const json kind_v = packet.contains("kind") ? packet.at("kind") : json();
    if (kind_v.is_string() &&
        kind_v.get<std::string>() == "receipt-hybrid-paragraph-runtime-v1") {
        return server_receipt_hybrid_inventory::validate_result(packet,
                                                                decisions);
    }
    json result = json::object();
    result["valid"] = false;
    result["value"] = json();
    result["operands"] = json::array();
    result["decimal_sum"] = json();
    result["operand_count"] = static_cast<int64_t>(0);
    result["error"] = json();
    result["selection_method"] =
        std::string("per_receipt_block_boolean_diagnostic");
    result["decision_count"] = static_cast<int64_t>(0);
    result["required_decision_count"] = static_cast<int64_t>(0);
    result["semantic_completeness_proven_by_grounding"] = false;
    try {
        const json & task = jsub(packet, "sum_task");
        result["required_decision_count"] = py_len(jsub(packet, "tasks"));
        const std::string field = jsub(task, "field").get<std::string>();
        json record = json::object();
        record["input"] = jsub(task, "input_text");
        json fields = json::object();
        fields[field] = jsub(task, "field_spec");
        record["fields"] = fields;
        json recomputed = prepare_task(record, field);
        if (recomputed.is_null() ||
            canonical(recomputed) != canonical(packet)) {
            throw py_error(
                "receipt_block_prompt_or_source_mapping_changed");
        }
        const json & tasks_v = jsub(packet, "tasks");
        std::vector<std::string> expected;
        for (size_t i = 0; i < tasks_v.size(); ++i) {
            expected.push_back(
                jsub(tasks_v.at(i), "occurrence_id").get<std::string>());
        }
        bool cov_ok = decisions.is_object();
        if (cov_ok) {
            std::set<std::string> dkeys;
            for (const auto & kv : decisions.items()) dkeys.insert(kv.key());
            const std::set<std::string> ekeys(expected.begin(),
                                              expected.end());
            cov_ok = dkeys == ekeys;
        }
        if (!cov_ok) {
            throw py_error("receipt_block_coverage_incomplete_or_extra");
        }
        std::vector<std::string> selected;
        for (const auto & identifier : expected) {
            const json & row = decisions.at(identifier);
            const bool complete = row.is_object() && row.contains("complete") &&
                                  row.at("complete").is_boolean() &&
                                  row.at("complete").get<bool>();
            if (!complete) {
                throw py_error("incomplete_boolean_generation:" + identifier);
            }
            const json & raw_v = jsub(row, "raw_json");
            if (!raw_v.is_string()) py_loads_type_error(raw_v);
            const json value = py_loads_strict(raw_v.get<std::string>());
            if (value.is_null()) {
                throw py_error("unresolved_boolean_inclusion:" + identifier);
            }
            if (!value.is_boolean()) {
                throw py_error("invalid_boolean_scalar:" + identifier);
            }
            result["decision_count"] =
                result["decision_count"].get<int64_t>() + 1;
            if (value.get<bool>()) selected.push_back(identifier);
        }
        // result.update(sums.validate_result(task, dumps(selected)|"null",
        // complete=True)) - dict.update: existing keys replaced in place,
        // missing keys appended.
        json sel_arr = json::array();
        for (const auto & s : selected) sel_arr.push_back(s);
        const std::string raw_out =
            selected.empty() ? std::string("null") : py_dumps_default(sel_arr);
        const json checked =
            server_source_sums::validate_result(task, raw_out, true);
        for (const auto & kv : checked.items()) {
            result[kv.key()] = kv.value();
        }
        result["selected_ids"] = sel_arr;
        if (py_truthy(result.at("valid"))) {
            json scores = rt_selection_scores(decisions, expected);
            if (!scores.is_null()) result["selection_scores"] = scores;
        }
    } catch (const std::exception & error) {
        std::string msg = error.what();
        if (msg.empty()) msg = "Exception";
        result["valid"] = false;
        result["value"] = json();
        result["operands"] = json::array();
        result["decimal_sum"] = json();
        result["operand_count"] = static_cast<int64_t>(0);
        result["error"] = msg;
    }
    return result;
}

}  // namespace server_receipt_totals