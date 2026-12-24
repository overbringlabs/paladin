// D7 ph1 port of clairic_runtime/printed_numbers.py - see the header for the
// verbatim-semantics map, the port-model decisions and the domain limits.
// This file owns:
// - the Python string/Unicode helpers (str.isspace / \w / \d+Nd value /
//   str.isdigit via the shared generated utility server-unicode-classes,
//   the regex normalization map, the hand-written split scanner);
// - the decimal model (signed digit-string coefficient + int64 exponent,
//   ROUND_HALF_UP quantize) covering ar.normalize_number and normalize();
// - the module functions in reference order.

#include "server-printed-numbers.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <regex>

#include "server-ar-schema.h"
#include "server-unicode-classes.h"

const std::string PN_COPY_INSTRUCTION =
    " Copy the complete requested number exactly as printed, including every "
    "digit, currency symbol, grouping separator, sign or parentheses. Do not "
    "calculate, normalize or round. Return null only if this requested value "
    "is absent.";
const std::string PN_PAYMENT_PRESENCE_INSTRUCTION =
    " Every separately printed payment actually received is a present row, "
    "including an amount of zero, a negative amount, or a few cents. Copy all "
    "matching printed received-payment rows in their printed order, "
    "preserving duplicate rows. Do not return null or end the list while a "
    "matching received-payment row remains.";

pn_error::pn_error(std::string type_name, std::string message)
    : std::invalid_argument(message), type_name(std::move(type_name)) {}

namespace {

// ------------------------------------------------------------ Unicode helpers

// Shared Unicode classification utility (tools/server/server-unicode-classes):
// generated full-domain tables - CPython-probed per codepoint over
// 0x0000-0x10FFFF for str.isspace / re \s, re \w, re \d + Nd value,
// str.isdigit; replayed by test-unicode-classes (21331 assertions,
// full-domain sweep 0 mismatches). The hand-scoped compatibility sets
// previously transcribed here diverged from Python via SPURIOUS \b -
// out-of-table scripts (Armenian, Georgian, Tamil, Thai, ...) classified
// as non-word where Python \w sees them - and missed ASCII '_' (\w
// member). Ruling (a): consumers inherit the utility; the recorded
// domain limits below are retired with the tables.
using unicode_classes::uc_digit;
using unicode_classes::uc_isdigit;
using unicode_classes::uc_nd_value;
using unicode_classes::uc_space;
using unicode_classes::uc_word;

// Decode one UTF-8 sequence at pos; advances pos past it. Invalid bytes are
// passed through as single-byte codepoints (the port never sees invalid UTF-8:
// subjects are JSON strings, machine-built names, or instruction free text).
uint32_t utf8_next(const std::string & s, size_t & pos) {
    const unsigned char c = static_cast<unsigned char>(s[pos]);
    if (c < 0x80) {
        pos += 1;
        return c;
    }
    size_t extra = 0;
    uint32_t cp = 0;
    if ((c & 0xe0) == 0xc0) { extra = 1; cp = c & 0x1fu; }
    else if ((c & 0xf0) == 0xe0) { extra = 2; cp = c & 0x0fu; }
    else if ((c & 0xf8) == 0xf0) { extra = 3; cp = c & 0x07u; }
    else { pos += 1; return c; }  // lone continuation byte
    if (pos + extra < s.size()) {
        for (size_t k = 1; k <= extra; ++k) {
            cp = (cp << 6) | (static_cast<unsigned char>(s[pos + k]) & 0x3fu);
        }
        pos += extra + 1;
        return cp;
    }
    pos += 1;
    return c;
}

// Byte position where the sequence containing idx-1 ends backward-safely:
// the first byte of the sequence that ends at idx (exclusive).
size_t utf8_seq_start(const std::string & s, size_t idx) {
    size_t start = idx - 1;
    while (start > 0 && (static_cast<unsigned char>(s[start]) & 0xc0) == 0x80) {
        start--;
    }
    return start;
}

// str.strip()/rstrip() over the full isspace set.
std::string py_lstrip(std::string s) {
    size_t pos = 0;
    while (pos < s.size()) {
        size_t next = pos;
        uint32_t cp = utf8_next(s, next);
        if (!uc_space(cp)) {
            break;
        }
        pos = next;
    }
    return s.substr(pos);
}

std::string py_rstrip(std::string s) {
    size_t end = s.size();
    while (end > 0) {
        const size_t start = utf8_seq_start(s, end);
        uint32_t cp = 0;
        {
            size_t p = start;
            cp = utf8_next(s, p);
        }
        if (!uc_space(cp)) {
            break;
        }
        end = start;
    }
    return s.substr(0, end);
}

std::string py_strip(std::string s) {
    return py_rstrip(py_lstrip(std::move(s)));
}

// str.isdigit() per codepoint over the generated utility (the full
// digit-property set - probe-verified, not hand-scoped). Child-name
// suffixes are machine-generated ASCII (schema.py:32-36), so the
// non-ASCII surface is hand-crafted-record-only; the battery pins
// digit-property suffixes (U+00B2, U+2074, U+2460 - isdigit true)
// against 'X' and "".
bool py_isdigit_str(const std::string & s) {
    if (s.empty()) {
        return false;  // "".isdigit() is False
    }
    size_t pos = 0;
    while (pos < s.size()) {
        size_t next = pos;
        if (!uc_isdigit(utf8_next(s, next))) {
            return false;
        }
        pos = next;
    }
    return true;
}

// \w membership via the utility on original codepoints: the hand-written
// split scanner runs on ORIGINAL bytes because \n is a split trigger that
// normalization would erase. ASCII '_' is a Python \w member.
bool word_boundary_before(const std::string & s, size_t i) {
    if (i == 0) {
        return true;
    }
    const size_t start = utf8_seq_start(s, i);
    size_t p = start;
    return !uc_word(utf8_next(s, p));
}

bool word_boundary_after(const std::string & s, size_t i) {
    if (i >= s.size()) {
        return true;
    }
    size_t p = i;
    return !uc_word(utf8_next(s, p));
}

// The regex-subject normalization (header): whitespace -> ' ', Nd ->
// ASCII digit (the utility's probed int value), \w -> 'a', the three
// currencies -> '$', everything else -> '#'. The normalized subject is
// pure ASCII, which is also what makes the pattern's [$€£¥] class
// byte-safe.
std::string py_regex_normalize(const std::string & s) {
    std::string out;
    out.reserve(s.size());
    size_t pos = 0;
    while (pos < s.size()) {
        size_t next = pos;
        const uint32_t cp = utf8_next(s, next);
        if (uc_space(cp)) {
            out += ' ';
        } else if (cp < 0x80) {
            out += static_cast<char>(cp);
        } else if (uc_digit(cp)) {
            out += static_cast<char>('0' + uc_nd_value(cp));
        } else if (uc_word(cp)) {
            out += 'a';
        } else if (cp == 0x00a3 || cp == 0x00a5 || cp == 0x20ac) {
            out += '$';
        } else {
            out += '#';
        }
        pos = next;
    }
    return out;
}

// Python float repr (shortest round-trip; positional for exp10 in [-4, 16),
// scientific otherwise) - the established row_omission helper, needed for
// Decimal(str(value)).
std::string py_repr_double(double d) {
    if (std::isnan(d)) {
        return "nan";
    }
    if (std::isinf(d)) {
        return d < 0 ? "-inf" : "inf";
    }
    if (d == 0.0) {
        return std::signbit(d) ? "-0.0" : "0.0";
    }
    char buf[64];
    for (int prec = 0; prec <= 17; ++prec) {
        std::snprintf(buf, sizeof buf, "%.*e", prec, d);
        if (std::strtod(buf, nullptr) == d) {
            break;
        }
    }
    const std::string s(buf);
    bool neg = false;
    size_t pos = 0;
    if (s[0] == '-' || s[0] == '+') {
        neg = s[0] == '-';
        pos = 1;
    }
    const size_t epos = s.find('e', pos);
    std::string digits = s.substr(pos, epos - pos);
    digits.erase(std::remove(digits.begin(), digits.end(), '.'), digits.end());
    while (digits.size() > 1 && digits.back() == '0') {
        digits.pop_back();
    }
    const int exp10 = static_cast<int>(std::strtol(s.c_str() + epos + 1, nullptr, 10));
    std::string out;
    if (neg) {
        out += '-';
    }
    const int n = static_cast<int>(digits.size());
    if (exp10 >= -4 && exp10 < 16) {
        if (exp10 >= 0) {
            if (n <= exp10 + 1) {
                out += digits;
                out.append(static_cast<size_t>(exp10 + 1 - n), '0');
                out += ".0";
            } else {
                out += digits.substr(0, static_cast<size_t>(exp10 + 1));
                out += '.';
                out += digits.substr(static_cast<size_t>(exp10 + 1));
            }
        } else {
            out += "0.";
            out.append(static_cast<size_t>(-exp10 - 1), '0');
            out += digits;
        }
    } else {
        out += digits[0];
        if (n > 1) {
            out += '.';
            out += digits.substr(1);
        }
        char ebuf[16];
        std::snprintf(ebuf, sizeof ebuf, "e%+03d", exp10);
        out += ebuf;
    }
    return out;
}

// Python truthiness over json values (null/bool/int/float/str/array/object -
// the json_value_truthy shape from server-image-rows.cpp, kept local per the
// self-contained-module pattern).
bool pn_truthy(const json & v) {
    if (v.is_null()) {
        return false;
    }
    if (v.is_boolean()) {
        return v.get<bool>();
    }
    if (v.is_number_integer()) {
        return v.get<int64_t>() != 0;
    }
    if (v.is_number_float()) {
        return v.get<double>() != 0.0;
    }
    if (v.is_string()) {
        return !v.get<std::string>().empty();
    }
    if (v.is_array()) {
        return v.size() != 0;
    }
    if (v.is_object()) {
        return v.size() != 0;
    }
    return false;
}

// Crash equivalents throw std::logic_error and propagate like the reference's
// uncaught AttributeError/TypeError/InvalidOperation (header: domain limits).

// ------------------------------------------------------------------- regexes
// ECMAScript grammar, IGNORECASE like every reference pattern. The [$€£¥]
// class keeps its reference bytes: on the normalized (pure-ASCII) subject
// only '$' can ever match. Named groups -> positional: open=1 before=2
// after=3 number=4 close=5.

const std::regex & pn_number_re() {
    static const std::regex re(
        "\\s*(\\()?\\s*([+-]?)\\s*(?:[$€£¥]|USD|EUR|GBP|CAD|AUD|JPY)?"
        "\\s*([+-]?)\\s*((?:\\d{1,3}(?:,\\d{3})+|\\d+)(?:\\.\\d+)?"
        "(?:[eE][+-]?\\d+)?)\\s*(\\))?",
        std::regex_constants::ECMAScript | std::regex_constants::icase);
    return re;
}

const std::regex & pn_transform_re() {
    static const std::regex re(
        "\\b(?:calculat\\w*|comput\\w*|deriv\\w*|convert\\w*|summar\\w*|"
        "aggregat\\w*|group\\w*|combin\\w*|deduplicat\\w*|normaliz\\w*)\\b",
        std::regex_constants::ECMAScript | std::regex_constants::icase);
    return re;
}

const std::regex & pn_sub_re() {
    static const std::regex re(
        "\\b(?:do\\s+not|never|don't)\\s+(?:calculate\\w*|compute\\w*|"
        "derive\\w*|convert\\w*|summarize\\w*|aggregate\\w*|group\\w*|"
        "combine\\w*|deduplicate\\w*|normalize\\w*)\\b",
        std::regex_constants::ECMAScript | std::regex_constants::icase);
    return re;
}

const std::regex & pn_pay1_re() {
    static const std::regex re(
        "\\bpayments?\\b[^.\\n]*\\breceived\\b",
        std::regex_constants::ECMAScript | std::regex_constants::icase);
    return re;
}

const std::regex & pn_pay2_re() {
    static const std::regex re(
        "\\breceived\\b[^.\\n]*\\bpayments?\\b",
        std::regex_constants::ECMAScript | std::regex_constants::icase);
    return re;
}

const std::regex & pn_negation_re() {
    static const std::regex re(
        "\\b(?:not|never|exclude|excluding|ignore|without)\\b",
        std::regex_constants::ECMAScript | std::regex_constants::icase);
    return re;
}

// fullmatch() emulation: search + the match must span the whole subject.
bool regex_fullmatch(const std::string & s, const std::regex & re, std::smatch & m) {
    return std::regex_search(s, m, re) && m.position(0) == 0 &&
           m[0].length() == s.size();
}

// The hand-written "[.\n]|\bExclude\b" split scanner over the ORIGINAL bytes:
// '.' and '\n' are ASCII and can never be UTF-8 continuation bytes; the
// Exclude alternative is matched case-insensitively with py-word-boundary
// checks decoded per codepoint. Normalization cannot serve the split because
// it erases the \n trigger. Returns the byte position of the first trigger
// (npos when none) - re.split(maxsplit=1)[0] is the prefix before it.
size_t pn_split_first(const std::string & s) {
    static const char word[] = "Exclude";
    for (size_t i = 0; i < s.size(); ++i) {
        const char c = s[i];
        if (c == '.' || c == '\n') {
            return i;
        }
        if (c != 'E' && c != 'e') {
            continue;
        }
        bool ok = i + 7 <= s.size();
        for (size_t k = 0; ok && k < 7; ++k) {
            ok = std::tolower(static_cast<unsigned char>(s[i + k])) ==
                 std::tolower(static_cast<unsigned char>(word[k]));
        }
        if (ok && word_boundary_before(s, i) && word_boundary_after(s, i + 7)) {
            return i;
        }
    }
    return std::string::npos;
}

// ------------------------------------------------------------------ decimal
// The port's decimal model: a signed digit-string coefficient + int64
// exponent. Covers the reachable domain (header: port-model decisions).

struct py_decimal {
    bool neg = false;
    std::string digits;  // coefficient, leading zeros stripped, never empty
    long long exp = 0;   // saturated int64 domain
    bool invalid = false;  // the reference's InvalidOperation
};

// Exponent overflow boundary: int64 (probed - "1e1000000" constructs,
// 20-digit exponents raise InvalidOperation).
bool parse_exp_int(const std::string & d, bool negative, long long & out) {
    size_t i = 0;
    while (i < d.size() && d[i] == '0') {
        i++;
    }
    const std::string v = d.substr(i);
    if (v.empty()) {
        out = 0;
        return true;
    }
    const char * lim = negative ? "9223372036854775808" : "9223372036854775807";
    if (v.size() > 19 || (v.size() == 19 && v > lim)) {
        return false;
    }
    // stoll cannot overflow: the limit check above caps |v| at 2^63.
    out = std::stoll(v == "9223372036854775808" ? "9223372036854775807" : v);
    if (negative) {
        out = -out;
    }
    return true;
}

// Parse a well-formed number group (commas already removed):
// \d+(\.\d+)?([eE][+-]?\d+)? - malformed input is unreachable via the
// regex; a defensively-invalid result maps to the reference's
// InvalidOperation.
py_decimal py_decimal_parse(const std::string & s) {
    py_decimal d;
    size_t i = 0;
    std::string int_part;
    std::string frac_part;
    while (i < s.size() && s[i] >= '0' && s[i] <= '9') {
        int_part += s[i++];
    }
    if (i < s.size() && s[i] == '.') {
        ++i;
        while (i < s.size() && s[i] >= '0' && s[i] <= '9') {
            frac_part += s[i++];
        }
    }
    long long exp_val = 0;
    if (i < s.size() && (s[i] == 'e' || s[i] == 'E')) {
        ++i;
        bool eneg = false;
        if (i < s.size() && (s[i] == '+' || s[i] == '-')) {
            eneg = s[i] == '-';
            ++i;
        }
        std::string ed;
        while (i < s.size() && s[i] >= '0' && s[i] <= '9') {
            ed += s[i++];
        }
        if (ed.empty() || !parse_exp_int(ed, eneg, exp_val)) {
            d.invalid = true;
            return d;
        }
    }
    if (i != s.size()) {
        d.invalid = true;
        return d;
    }
    std::string coeff = int_part + frac_part;
    size_t z = 0;
    while (z < coeff.size() && coeff[z] == '0') {
        z++;
    }
    d.digits = coeff.substr(z);
    if (d.digits.empty()) {
        d.digits = "0";
    }
    const __int128 e = static_cast<__int128>(exp_val) -
                       static_cast<__int128>(frac_part.size());
    constexpr __int128 kSat = 4000000000000000000;
    d.exp = static_cast<long long>(e > kSat ? kSat : (e < -kSat ? -kSat : e));
    return d;
}

constexpr long long kDecimalSat = 4000000000000000000LL;

bool py_decimal_is_integral(const py_decimal & d) {
    if (d.digits == "0") {
        return true;
    }
    if (d.exp >= 0) {
        return true;
    }
    const size_t drop = static_cast<size_t>(-d.exp);
    if (drop >= d.digits.size()) {
        return false;  // 0 < |value| < 1
    }
    for (size_t k = d.digits.size() - drop; k < d.digits.size(); ++k) {
        if (d.digits[k] != '0') {
            return false;
        }
    }
    return true;
}

double py_decimal_to_double(const py_decimal & d) {
    if (d.digits == "0") {
        return d.neg ? -0.0 : 0.0;
    }
    const __int128 adj = static_cast<__int128>(d.digits.size()) - 1 + d.exp;
    long long a;
    if (adj > 4000) {
        a = 4000;  // saturate: strtod yields inf exactly like float(Decimal)
    } else if (adj < -4000) {
        a = -4000;  // saturate: strtod yields 0.0 (underflow)
    } else {
        a = static_cast<long long>(adj);
    }
    std::string s;
    if (d.neg) {
        s += '-';
    }
    s += d.digits[0];
    if (d.digits.size() > 1) {
        s += '.';
        s += d.digits.substr(1);
    }
    s += 'e';
    s += std::to_string(a);
    return std::strtod(s.c_str(), nullptr);
}

// int(value) for an integral decimal; false = outside the int64 domain (the
// reference would produce a bignum - header: domain limits).
bool py_decimal_to_int64(const py_decimal & d, long long & out) {
    if (!py_decimal_is_integral(d)) {
        return false;
    }
    std::string m;
    if (d.exp >= 0) {
        if (static_cast<__int128>(d.digits.size()) + d.exp > 19) {
            return false;  // guard before materializing zeros
        }
        m = d.digits;
        m.append(static_cast<size_t>(d.exp), '0');
    } else {
        m = d.digits.substr(0, d.digits.size() - static_cast<size_t>(-d.exp));
    }
    size_t z = 0;
    while (z < m.size() && m[z] == '0') {
        z++;
    }
    m = m.substr(z);
    if (m.empty()) {
        m = "0";
    }
    const char * lim = d.neg ? "9223372036854775808" : "9223372036854775807";
    if (m.size() > 19 || (m.size() == 19 && m > lim)) {
        return false;
    }
    out = std::stoll(d.neg ? "-" + m : m);
    return true;
}

// int(value) for a non-negative integral decimal; false = outside the
// uint64 domain (the reference would produce a bignum - the source_sums
// header documents the double ride beyond it).
bool py_decimal_to_uint64(const py_decimal & d, unsigned long long & out) {
    if (!py_decimal_is_integral(d) || d.neg) {
        return false;
    }
    std::string m;
    if (d.exp >= 0) {
        if (static_cast<__int128>(d.digits.size()) + d.exp > 20) {
            return false;  // guard before materializing zeros
        }
        m = d.digits;
        m.append(static_cast<size_t>(d.exp), '0');
    } else {
        m = d.digits.substr(0, d.digits.size() - static_cast<size_t>(-d.exp));
    }
    size_t z = 0;
    while (z < m.size() && m[z] == '0') {
        z++;
    }
    m = m.substr(z);
    if (m.empty()) {
        out = 0;
        return true;
    }
    if (m.size() > 20 || (m.size() == 20 && m > "18446744073709551615")) {
        return false;
    }
    out = std::stoull(m);
    return true;
}

// quantize(Decimal(1).scaleb(-dec), ROUND_HALF_UP): ties go away from zero;
// the sign is kept on zero results (-0.0). prec mirrors the reference's
// localcontext.prec = max(28, adjusted + decimals + 2); exceeding it is the
// InvalidOperation path.
py_decimal py_decimal_quantize(const py_decimal & in, long long dec, long long prec) {
    py_decimal out;
    const __int128 shift128 = static_cast<__int128>(in.exp) + dec;
    const __int128 kSat = kDecimalSat;
    const long long shift = static_cast<long long>(
        shift128 > kSat ? kSat : (shift128 < -kSat ? -kSat : shift128));
    std::string n;
    if (shift >= 0) {
        if (shift > 10000) {
            out.invalid = true;  // materialization guard (header: unreachable)
            return out;
        }
        n = in.digits == "0" ? "0" : in.digits + std::string(static_cast<size_t>(shift), '0');
    } else {
        const long long k = -shift;
        const size_t len = in.digits.size();
        if (k >= static_cast<long long>(len)) {
            if (k == static_cast<long long>(len)) {
                std::string half = "5" + std::string(len - 1, '0');
                n = in.digits >= half ? "1" : "0";
            } else {
                n = "0";  // padded value starts with '0' < half's '5'
            }
        } else {
            const size_t cut = len - static_cast<size_t>(k);
            std::string prefix = in.digits.substr(0, cut);
            const std::string rest = in.digits.substr(cut);
            const std::string half = "5" + std::string(static_cast<size_t>(k - 1), '0');
            if (rest >= half) {  // tie and above both go up (away from zero)
                long i = static_cast<long>(prefix.size()) - 1;
                while (i >= 0 && prefix[static_cast<size_t>(i)] == '9') {
                    prefix[static_cast<size_t>(i)] = '0';
                    i--;
                }
                if (i < 0) {
                    prefix = "1" + prefix;
                } else {
                    prefix[static_cast<size_t>(i)]++;
                }
            }
            size_t z = 0;
            while (z < prefix.size() && prefix[z] == '0') {
                z++;
            }
            prefix = prefix.substr(z);
            n = prefix.empty() ? "0" : prefix;
        }
    }
    if (n != "0" && static_cast<long long>(n.size()) > prec) {
        out.invalid = true;
        return out;
    }
    out.neg = in.neg;
    out.digits = n;
    out.exp = -dec;
    return out;
}

long long py_decimal_prec(const py_decimal & d, long long dec) {
    const __int128 adj = static_cast<__int128>(d.digits.size()) - 1 + d.exp;
    const __int128 p = adj + dec + 2;
    if (p <= 28) {
        return 28;
    }
    return static_cast<long long>(p > kDecimalSat ? kDecimalSat : p);
}

}  // namespace

// ------------------------------------------------------------------ validation subset
// The Draft202012Validator(ar.schema(spec)).validate(result) calls of the
// flow only ever see the schema shapes ar_schema() emits for text/number/
// integer/boolean/enum/object specs (inventory schemas are unreachable here:
// the inventory marker rides on list parents, image_rows.py:40, and
// _payment_property requires type object). Semantics probed against
// jsonschema 4.16: "integer" accepts integral floats; enum/minimum compare
// across int/float; pattern is a partial search; minLength/maxLength count
// codepoints; bool is not a number.

size_t utf8_cp_count(const std::string & s) {
    size_t pos = 0;
    size_t count = 0;
    while (pos < s.size()) {
        size_t next = pos;
        utf8_next(s, next);
        count++;
        pos = next;
    }
    return count;
}

bool schema_type_ok(const std::string & t, const json & v) {
    if (t == "null") {
        return v.is_null();
    }
    if (t == "boolean") {
        return v.is_boolean();
    }
    if (t == "string") {
        return v.is_string();
    }
    if (t == "object") {
        return v.is_object();
    }
    if (t == "array") {
        return v.is_array();
    }
    if (t == "number") {
        return v.is_number_integer() || v.is_number_float();
    }
    if (t == "integer") {
        if (v.is_number_integer()) {
            return true;
        }
        if (v.is_number_float()) {
            const double d = v.get<double>();
            return std::isfinite(d) && d == std::floor(d);
        }
        return false;
    }
    return true;  // unknown type keyword: jsonschema treats it as unmatched,
                  // but ar_schema only emits the seven kinds above
}

void pn_validate_schema(const json & schema, const json & v) {
    if (!schema.is_object()) {
        throw std::logic_error("pn: schema must be an object");
    }
    if (schema.contains("type")) {
        const json & t = schema.at("type");
        bool ok = false;
        if (t.is_string()) {
            ok = schema_type_ok(t.get<std::string>(), v);
        } else if (t.is_array()) {
            for (const auto & e : t) {
                if (e.is_string() && schema_type_ok(e.get<std::string>(), v)) {
                    ok = true;
                    break;
                }
            }
        }
        if (!ok) {
            throw pn_error("ValidationError", "type mismatch");
        }
    }
    if (schema.contains("enum")) {
        bool ok = false;
        for (const auto & e : schema.at("enum")) {
            if (e == v) {
                ok = true;
                break;
            }
        }
        if (!ok) {
            throw pn_error("ValidationError", "enum mismatch");
        }
    }
    if (v.is_number_integer() || v.is_number_float()) {
        const double dv = v.is_number_integer()
            ? static_cast<double>(v.get<int64_t>())
            : v.get<double>();
        // jsonschema bound semantics: minimum violation dv < b, maximum
        // dv > b, exclusiveMinimum dv <= b, exclusiveMaximum dv >= b.
        auto bound = [&](const char * key, bool strict, bool upper) {
            if (schema.contains(key)) {
                const double b = schema.at(key).get<double>();
                const bool violation = upper
                    ? (strict ? dv >= b : dv > b)
                    : (strict ? dv <= b : dv < b);
                if (violation) {
                    throw pn_error("ValidationError", std::string(key) + " violation");
                }
            }
        };
        bound("minimum", false, false);
        bound("maximum", false, true);
        bound("exclusiveMinimum", true, false);
        bound("exclusiveMaximum", true, true);
    }
    if (v.is_string()) {
        const std::string sv = v.get<std::string>();
        if (schema.contains("minLength") &&
            utf8_cp_count(sv) < static_cast<size_t>(schema.at("minLength").get<int64_t>())) {
            throw pn_error("ValidationError", "minLength violation");
        }
        if (schema.contains("maxLength") &&
            utf8_cp_count(sv) > static_cast<size_t>(schema.at("maxLength").get<int64_t>())) {
            throw pn_error("ValidationError", "maxLength violation");
        }
        if (schema.contains("pattern") && schema.at("pattern").is_string()) {
            try {
                const std::regex re(schema.at("pattern").get<std::string>());
                if (!std::regex_search(sv, re)) {
                    throw pn_error("ValidationError", "pattern violation");
                }
            } catch (const std::regex_error &) {
                // Python compiled the pattern as Unicode re; the port is an
                // ECMA-subset byte regex - documented divergence, the
                // battery keeps patterns ECMA-safe.
                throw std::logic_error("pn: pattern not ECMA-representable");
            }
        }
    }
    if (v.is_object()) {
        if (schema.contains("required")) {
            for (const auto & key : schema.at("required")) {
                if (!key.is_string() || !v.contains(key.get<std::string>())) {
                    throw pn_error("ValidationError", "required property missing");
                }
            }
        }
        const bool additional_false =
            schema.contains("additionalProperties") &&
            schema.at("additionalProperties").is_boolean() &&
            !schema.at("additionalProperties").get<bool>();
        const json props =
            (schema.contains("properties") && schema.at("properties").is_object())
                ? schema.at("properties")
                : json::object();
        for (const auto & [prop_key, prop_val] : v.items()) {
            if (props.contains(prop_key)) {
                pn_validate_schema(props.at(prop_key), prop_val);
            } else if (additional_false) {
                throw pn_error("ValidationError", "additional property");
            }
        }
    }
}

// ------------------------------------------------- ar.normalize_number port
// (ar.py:18-45, co-located - see the header for the shared-surface note).

enum class pn_vkind { none, boolean, integer, real, string, other, decimal };

json pn_normalize_number_impl(pn_vkind kind, const json & jval,
                              const py_decimal & dval, const json & spec) {
    if (!spec.is_object()) {
        throw std::logic_error("pn: spec must be an object");
    }
    // decimals = 0 if spec.get("integer") else spec.get("decimals"). The
    // str/float/list/dict kinds are NOT validated here: the reference only
    // throws once the decimals branch actually runs (the prec arithmetic
    // `adjusted() + decimals + 2` and the float->Decimal conversion inside
    // scaleb), and a None value or non-"number" spec returns first.
    bool has_dec = false;
    long long dec = 0;
    json dec_json;
    if (spec.contains("integer") && pn_truthy(spec.at("integer"))) {
        has_dec = true;
        dec = 0;
    } else if (spec.contains("decimals") && !spec.at("decimals").is_null()) {
        has_dec = true;
        dec_json = spec.at("decimals");
        if (dec_json.is_number_integer()) {
            dec = dec_json.get<int64_t>();
        } else if (dec_json.is_boolean()) {
            dec = dec_json.get<bool>() ? 1 : 0;  // -True == -1 in the reference
        }
    }
    // value None short-circuits before spec["type"] is touched.
    if (kind == pn_vkind::none) {
        return jval;
    }
    if (!spec.contains("type")) {
        throw pn_error("KeyError", "'type'");
    }
    const std::string stype =
        spec.at("type").is_string() ? spec.at("type").get<std::string>() : std::string();
    if (stype != "number") {
        if (kind == pn_vkind::decimal) {
            // The reference returns the Decimal unchanged; normalize()'s
            // jsonschema validate then rejects it (a Decimal is not an
            // int/float instance) -> ValidationError.
            throw pn_error("ValidationError", "decimal is not of type 'number'");
        }
        return jval;
    }
    if (kind == pn_vkind::boolean) {
        throw pn_error("TypeError", "A boolean is not a numeric answer");
    }
    if (!has_dec) {
        if (kind == pn_vkind::decimal) {
            if (py_decimal_is_integral(dval)) {
                long long out = 0;
                unsigned long long uout = 0;
                if (py_decimal_to_int64(dval, out)) {
                    return json(out);
                }
                if (py_decimal_to_uint64(dval, uout)) {
                    // The reference produces a bignum; nlohmann holds up to
                    // uint64 in an integer type (source-sums huge_total).
                    return json(uout);
                }
                // Beyond uint64: ride as a double (documented limit).
                return py_decimal_to_double(dval);
            }
            return py_decimal_to_double(dval);
        }
        if (kind == pn_vkind::real && !std::isfinite(jval.get<double>())) {
            throw pn_error("ValueError", "Nonfinite number");
        }
        return jval;
    }
    // decimals branch: build the decimal (Decimal(str(value)) sits OUTSIDE
    // the reference's try - an InvalidOperation there is a crash class),
    // then validate the decimals kind at the prec-arithmetic point, then
    // quantize.
    py_decimal number;
    if (kind == pn_vkind::decimal) {
        number = dval;
    } else if (kind == pn_vkind::integer) {
        number = py_decimal_parse(std::to_string(jval.get<int64_t>()));
        if (number.invalid) {
            throw std::logic_error("pn: integer decimal parse");  // unreachable
        }
    } else if (kind == pn_vkind::real) {
        number = py_decimal_parse(py_repr_double(jval.get<double>()));
        if (number.invalid) {
            throw std::logic_error("pn: repr decimal parse");  // unreachable
        }
    } else if (kind == pn_vkind::string) {
        number = py_decimal_parse(jval.get<std::string>());
        if (number.invalid) {
            throw std::logic_error("pn: InvalidOperation on str decimal input");
        }
    } else {
        throw std::logic_error("pn: Decimal(str(value)) on non-scalar value");
    }
    // The reference's throw points inside the localcontext block: the prec
    // arithmetic `number.adjusted() + decimals + 2` (TypeError: unsupported
    // operand type(s) for +) and the float conversion in scaleb (TypeError:
    // conversion from float to Decimal). Neither is a DecimalException, so
    // they escape the quantize handler; messages pinned by probe.
    if (dec_json.is_string()) {
        throw pn_error("TypeError", "unsupported operand type(s) for +: 'int' and 'str'");
    }
    if (dec_json.is_number_float()) {
        throw pn_error("TypeError", "conversion from float to Decimal is not supported");
    }
    if (dec_json.is_array()) {
        throw pn_error("TypeError", "unsupported operand type(s) for +: 'int' and 'list'");
    }
    if (!dec_json.is_null() && dec_json.is_object()) {
        throw pn_error("TypeError", "unsupported operand type(s) for +: 'int' and 'dict'");
    }
    const py_decimal q = py_decimal_quantize(number, dec, py_decimal_prec(number, dec));
    if (q.invalid) {
        throw pn_error("ValueError",
                       "Cannot represent numeric answer at the requested precision");
    }
    if (dec == 0) {
        long long out = 0;
        if (!py_decimal_to_int64(q, out)) {
            throw std::logic_error("pn: quantized integer outside int64 domain");
        }
        return json(out);
    }
    return py_decimal_to_double(q);
}

json pn_normalize_number(const json & value, const json & spec) {
    pn_vkind kind;
    if (value.is_null()) {
        kind = pn_vkind::none;
    } else if (value.is_boolean()) {
        kind = pn_vkind::boolean;
    } else if (value.is_number_integer()) {
        kind = pn_vkind::integer;
    } else if (value.is_number_float()) {
        kind = pn_vkind::real;
    } else if (value.is_string()) {
        kind = pn_vkind::string;
    } else {
        kind = pn_vkind::other;
    }
    return pn_normalize_number_impl(kind, value, py_decimal(), spec);
}

// Decimal-input entry (see the header): py_decimal_parse carries no sign
// handling of its own - strip the leading '-' (dec_str never emits '+')
// and delegate to the shared impl. dec_str output is always parseable
// ("inf"/"nan" never appear in the domain); invalid => the caller fed a
// non-decimal string (domain break, not a reference path).
json pn_normalize_number_decimal(const std::string & dec_canonical,
                                 const json & spec) {
    bool neg = false;
    std::string s = dec_canonical;
    if (!s.empty() && s[0] == '-') {
        neg = true;
        s.erase(0, 1);
    }
    py_decimal d = py_decimal_parse(s);
    if (d.invalid) {
        throw std::logic_error("pn: decimal-string input outside the dec domain");
    }
    d.neg = neg;
    return pn_normalize_number_impl(pn_vkind::decimal, json(), d, spec);
}

// --------------------------------------------------------------- normalize()
// (reference: normalize(), printed_numbers.py:91-120)

json pn_normalize(const json & value, const json & spec) {
    if (value.is_null()) {
        return json();
    }
    if (!value.is_string()) {
        throw pn_error("TypeError", "A printed number must be a string");
    }
    std::string raw = py_strip(value.get<std::string>());
    if (spec.contains("unit") && pn_truthy(spec.at("unit"))) {
        if (!spec.at("unit").is_string()) {
            throw std::logic_error("pn: unit endswith on non-str");  // crash class
        }
        const std::string unit = spec.at("unit").get<std::string>();
        if (!unit.empty() && raw.size() >= unit.size() &&
            raw.compare(raw.size() - unit.size(), unit.size(), unit) == 0) {
            // raw[:-len(unit)] slices codepoints; because raw ends with the
            // unit's codepoints, dropping the unit's UTF-8 bytes is exact.
            raw = py_rstrip(raw.substr(0, raw.size() - unit.size()));
        }
    }
    const std::string norm = py_regex_normalize(raw);
    std::smatch m;
    if (!regex_fullmatch(norm, pn_number_re(), m)) {
        throw pn_error("ValueError", "Unsupported printed number");
    }
    const std::string open = m[1].matched ? m[1].str() : "";
    const std::string before = m[2].matched ? m[2].str() : "";
    const std::string after = m[3].matched ? m[3].str() : "";
    const std::string number = m[4].matched ? m[4].str() : "";
    const std::string close = m[5].matched ? m[5].str() : "";
    if ((!open.empty()) != (!close.empty()) ||
        (!before.empty() && !after.empty()) ||
        (!open.empty() && (!before.empty() || !after.empty()))) {
        throw pn_error("ValueError", "Unsupported printed number");
    }
    std::string cleaned;
    cleaned.reserve(number.size());
    for (const char c : number) {
        if (c != ',') {
            cleaned += c;
        }
    }
    const py_decimal dec = py_decimal_parse(cleaned);
    if (dec.invalid) {
        throw pn_error("ValueError", "Unsupported printed number");
    }
    if (std::isinf(py_decimal_to_double(dec))) {
        throw pn_error("ValueError", "Nonfinite numeric answer");
    }
    py_decimal value_dec = dec;
    if (!open.empty() || before == "-" || after == "-") {
        value_dec.neg = !value_dec.neg;  // copy_negate()
    }
    json result = pn_normalize_number_impl(pn_vkind::decimal, json(), value_dec, spec);
    if (result.is_number_float() && !std::isfinite(result.get<double>())) {
        throw pn_error("ValueError", "Nonfinite numeric answer");
    }
    pn_validate_schema(ar_schema(spec), result);
    return result;
}

// ------------------------------------------------------------------ _literal

bool pn_literal(const json & spec) {
    if (!spec.is_object()) {
        throw std::logic_error("pn: spec must be an object");  // crash class
    }
    const json instructions =
        spec.contains("instructions") ? spec.at("instructions") : json(std::string(""));
    if (!instructions.is_string()) {
        return false;
    }
    if (spec.contains("knowledge") && pn_truthy(spec.at("knowledge"))) {
        return false;
    }
    std::string norm = py_regex_normalize(instructions.get<std::string>());
    norm = std::regex_replace(norm, pn_sub_re(), "");
    return !std::regex_search(norm, pn_transform_re());
}

// ------------------------------------------------------ _payment_property

std::string pn_payment_property(const json & spec) {
    if (!spec.is_object()) {
        throw std::logic_error("pn: spec must be an object");  // crash class
    }
    const std::string stype =
        (spec.contains("type") && spec.at("type").is_string())
            ? spec.at("type").get<std::string>()
            : std::string();
    const json properties =
        spec.contains("properties") ? spec.at("properties") : json::object();
    if (stype != "object") {
        return "";  // short-circuits before len()/values()
    }
    // len(properties): object/array/str lengths are reachable without a
    // crash; anything else is the reference's TypeError(len()) crash class.
    size_t plen;
    if (properties.is_object() || properties.is_array()) {
        plen = properties.size();
    } else if (properties.is_string()) {
        plen = utf8_cp_count(properties.get<std::string>());
    } else {
        throw std::logic_error("pn: len() on non-sized properties");
    }
    if (plen != 2) {
        return "";
    }
    if (!pn_literal(spec)) {
        return "";
    }
    // all(isinstance(child, dict) and _literal(child) ...) - a non-dict
    // child short-circuits to None before the sum clauses; with len 2 a
    // non-object properties would already have crashed at .values().
    if (!properties.is_object()) {
        throw std::logic_error("pn: properties.values() on non-object");
    }
    int text_count = 0;
    int number_count = 0;
    for (const auto & [child_key, child] : properties.items()) {
        if (!child.is_object() || !pn_literal(child)) {
            return "";
        }
        const std::string ct =
            (child.contains("type") && child.at("type").is_string())
                ? child.at("type").get<std::string>()
                : std::string();
        if (ct == "text") {
            text_count++;
        } else if (ct == "number") {
            number_count++;
        }
    }
    if (text_count != 1 || number_count != 1) {
        return "";
    }
    for (const auto & [number_key, child] : properties.items()) {
        const std::string ct =
            (child.contains("type") && child.at("type").is_string())
                ? child.at("type").get<std::string>()
                : std::string();
        if (ct == "number") {
            return number_key;
        }
    }
    return "";  // unreachable: the counts guarantee a number child exists
}

// ---------------------------------------------------------- payment_lists

std::vector<std::string> pn_payment_lists(const json & fields) {
    std::vector<std::string> selected;
    if (!fields.is_object()) {
        throw std::logic_error("pn: fields must be an object");  // crash class
    }
    for (const auto & [name, spec] : fields.items()) {
        if (!spec.is_object()) {
            throw std::logic_error("pn: spec must be an object");  // crash class
        }
        if (!(spec.contains("type") && spec.at("type").is_string() &&
              spec.at("type").get<std::string>() == "list")) {
            continue;
        }
        if (!spec.contains("items") || !spec.at("items").is_object()) {
            continue;
        }
        if (!pn_literal(spec)) {
            continue;
        }
        if (pn_payment_property(spec.at("items")).empty()) {
            continue;
        }
        std::string instructions;
        if (spec.contains("instructions")) {
            if (!spec.at("instructions").is_string()) {
                // _literal screened non-str instructions out above (isinstance
                // gate -> not literal -> continue), so this is unreachable.
                throw std::logic_error("pn: split on non-str instructions");
            }
            instructions = spec.at("instructions").get<std::string>();
        }
        const size_t pos = pn_split_first(instructions);
        const std::string positive = py_regex_normalize(instructions.substr(0, pos));
        const bool pay = std::regex_search(positive, pn_pay1_re()) ||
                         std::regex_search(positive, pn_pay2_re());
        const bool neg = std::regex_search(positive, pn_negation_re());
        if (pay && !neg) {
            selected.push_back(name);
        }
    }
    return selected;
}

// ------------------------------------------------------------------ prepare

static json pn_text_spec(const json & spec) {
    // _text_spec (printed_numbers.py:123-128): key order type, nullable,
    // instructions.
    if (!spec.is_object()) {
        throw std::logic_error("pn: spec must be an object");  // crash class
    }
    json t = json::object();
    t["type"] = "text";
    t["nullable"] = spec.contains("nullable") ? pn_truthy(spec.at("nullable")) : true;
    std::string instr;
    if (spec.contains("instructions")) {
        if (!spec.at("instructions").is_string()) {
            throw std::logic_error("pn: instructions concatenation on non-str");
        }
        instr = spec.at("instructions").get<std::string>();
    }
    t["instructions"] = instr + PN_COPY_INSTRUCTION;
    return t;
}

std::pair<json, json> pn_prepare(const json & fields_in, const json & payment_rows_in) {
    if (!fields_in.is_object()) {
        throw std::logic_error("pn: fields must be an object");  // crash class
    }
    json fields = fields_in;  // the reference's {name: dict(spec)} is one level
                              // shallow; the deep copy is safe because every
                              // mutation goes through replace-with-new-dict
    json contracts = json::object();
    // set(payment_rows): deduplicated; the injection result is
    // order-independent (each child is rewritten independently), so the
    // port keeps first-occurrence order for determinism.
    std::vector<std::string> payment_rows;
    if (!payment_rows_in.is_null()) {
        if (!payment_rows_in.is_array()) {
            throw std::logic_error("pn: payment_rows must be a collection");
        }
        for (const auto & v : payment_rows_in) {
            if (!v.is_string()) {
                throw std::logic_error("pn: startswith on non-str row name");
            }
            const std::string & name = v.get<std::string>();
            if (std::find(payment_rows.begin(), payment_rows.end(), name) ==
                payment_rows.end()) {
                payment_rows.push_back(name);
            }
        }
    }
    for (const std::string & parent : pn_payment_lists(fields)) {
        const std::string prefix = parent + ".item";
        std::vector<std::string> children;
        for (const std::string & name : payment_rows) {
            if (name.size() < prefix.size() ||
                name.compare(0, prefix.size(), prefix) != 0) {
                continue;
            }
            if (!py_isdigit_str(name.substr(prefix.size()))) {
                continue;
            }
            children.push_back(name);
        }
        if (children.empty()) {
            continue;
        }
        const json & pspec = fields.at(parent);
        if (!pspec.is_object()) {
            throw std::logic_error("pn: parent spec must be an object");
        }
        std::string instructions;
        if (pspec.contains("instructions")) {
            if (!pspec.at("instructions").is_string()) {
                throw std::logic_error("pn: PPI membership on non-str");
            }
            instructions = pspec.at("instructions").get<std::string>();
        }
        if (instructions.find(PN_PAYMENT_PRESENCE_INSTRUCTION) != std::string::npos) {
            continue;
        }
        fields[parent]["instructions"] = instructions + PN_PAYMENT_PRESENCE_INSTRUCTION;
        for (const std::string & child : children) {
            if (!fields.contains(child)) {
                continue;
            }
            if (!fields.at(child).is_object()) {
                throw std::logic_error("pn: child spec must be an object");
            }
            if (pn_payment_property(fields.at(child)).empty()) {
                continue;
            }
            std::string requested;
            if (fields.at(child).contains("instructions")) {
                if (!fields.at(child).at("instructions").is_string()) {
                    throw std::logic_error("pn: child instructions on non-str");
                }
                requested = fields.at(child).at("instructions").get<std::string>();
            }
            std::string new_instr;
            if (!instructions.empty() &&
                requested.find(instructions) != std::string::npos) {
                const size_t pos = requested.find(instructions);
                new_instr = requested.substr(0, pos) + instructions +
                            PN_PAYMENT_PRESENCE_INSTRUCTION +
                            requested.substr(pos + instructions.size());
            } else {
                new_instr = requested + PN_PAYMENT_PRESENCE_INSTRUCTION;
            }
            fields[child]["instructions"] = new_instr;
        }
    }
    // The contract pass iterates fields in insertion order while replacing
    // values in place - snapshot the keys first (dict iteration stays safe
    // because no key is added or removed).
    std::vector<std::string> names;
    for (const auto & [key, spec_val] : fields.items()) {
        names.push_back(key);
    }
    for (const std::string & name : names) {
        const json spec = fields.at(name);
        if (!spec.is_object()) {
            throw std::logic_error("pn: spec must be an object");
        }
        if (!spec.contains("type")) {
            throw pn_error("KeyError", "'type'");  // propagates: prepare has no handler
        }
        const std::string type =
            spec.at("type").is_string() ? spec.at("type").get<std::string>()
                                        : std::string();
        const bool source_only =
            spec.contains("source_only") && pn_truthy(spec.at("source_only"));
        if (type == "number" && source_only) {
            contracts[name] = json::object();
            contracts[name]["scalar"] = spec;
            fields[name] = pn_text_spec(spec);
        } else if (type == "list" && source_only && spec.contains("items") &&
                   spec.at("items").is_string() &&
                   spec.at("items").get<std::string>() == "number") {
            json n = spec;  // {**spec, "items": "text", "instructions": ...}
            n["items"] = "text";
            std::string instr;
            if (spec.contains("instructions")) {
                if (!spec.at("instructions").is_string()) {
                    throw std::logic_error("pn: instructions concatenation on non-str");
                }
                instr = spec.at("instructions").get<std::string>();
            }
            n["instructions"] = instr + PN_COPY_INSTRUCTION;
            fields[name] = n;
        } else {
            const bool in_rows = std::find(payment_rows.begin(), payment_rows.end(),
                                           name) != payment_rows.end();
            const std::string number_name =
                in_rows ? pn_payment_property(spec) : std::string();
            if (in_rows && !number_name.empty()) {
                const json & props = spec.at("properties");  // reachable: the
                                                             // property check passed
                const json number_spec = props.at(number_name);
                json c = json::object();
                c["row"] = spec;
                json cprops = json::object();
                cprops[number_name] = number_spec;
                c["properties"] = cprops;
                contracts[name] = c;
                json n = spec;
                json new_props = props;
                new_props[number_name] = pn_text_spec(number_spec);
                n["properties"] = new_props;
                fields[name] = n;
            }
        }
    }
    return {fields, contracts};
}

// --------------------------------------------------------- _normalize_row

json pn_normalize_row(const json & raw, const json & contract, const json & record,
                      const std::string & name) {
    json result;
    if (raw.is_null()) {
        result = json();
    } else if (raw.is_object()) {
        result = raw;  // dict(raw): shallow in the reference, deep here - the
                       // only mutations are in-place property assignments
        // current = record.get("fields", {}).get(name, {}).get("properties", {})
        json current = json::object();
        if (record.contains("fields")) {
            if (!record.at("fields").is_object()) {
                throw std::logic_error("pn: record fields non-object");  // crash
            }
            if (record.at("fields").contains(name)) {
                if (!record.at("fields").at(name).is_object()) {
                    throw std::logic_error("pn: field spec non-object");  // crash
                }
                if (record.at("fields").at(name).contains("properties")) {
                    if (!record.at("fields").at(name).at("properties").is_object()) {
                        throw std::logic_error("pn: properties non-object");  // crash
                    }
                    current = record.at("fields").at(name).at("properties");
                }
            }
        }
        if (!contract.contains("properties")) {
            throw pn_error("KeyError", "'properties'");
        }
        const json & cprops = contract.at("properties");
        if (!cprops.is_object()) {
            throw std::logic_error("pn: contract properties non-object");  // crash
        }
        for (const auto & [property_name, spec] : cprops.items()) {
            if (!raw.contains(property_name)) {
                throw pn_error("KeyError", "'" + property_name + "'");
            }
            const json & value = raw.at(property_name);
            json cur_spec;
            if (current.contains(property_name)) {
                if (!current.at(property_name).is_object()) {
                    throw std::logic_error("pn: current spec non-object");  // crash
                }
                cur_spec = current.at(property_name);
            }
            const bool is_number_type =
                cur_spec.contains("type") && cur_spec.at("type").is_string() &&
                cur_spec.at("type").get<std::string>() == "number";
            if (is_number_type) {
                if (!value.is_null() &&
                    (value.is_boolean() ||
                     !(value.is_number_integer() || value.is_number_float()))) {
                    throw pn_error("TypeError", "A numeric row value must be a number");
                }
                result[property_name] = pn_normalize_number(value, spec);
            } else {
                const bool media =
                    record.contains("_media_payload") &&
                    pn_truthy(record.at("_media_payload"));
                if (!value.is_null() && !media) {
                    if (!record.contains("input")) {
                        throw pn_error("KeyError", "'input'");
                    }
                    if (!record.at("input").is_string()) {
                        // `value not in <non-str>`: TypeError for the
                        // non-iterables, a membership test for list/dict -
                        // unreachable (input is a pydantic str, api.py:110).
                        throw std::logic_error("pn: membership on non-str input");
                    }
                    if (!value.is_string() ||
                        record.at("input").get<std::string>().find(
                            value.get<std::string>()) == std::string::npos) {
                        throw pn_error("ValueError", "not_in_source");
                    }
                }
                result[property_name] = pn_normalize(value, spec);
            }
        }
    } else {
        throw pn_error("TypeError", "A printed payment row must be an object");
    }
    if (!contract.contains("row")) {
        throw pn_error("KeyError", "'row'");
    }
    pn_validate_schema(ar_schema(contract.at("row")), result);
    return result;
}

// -------------------------------------------------- normalize_predictions

json pn_normalize_predictions(const json & record, const json & predictions) {
    json result = predictions;
    // record.get("_meta", {}).get("printed_numbers", {}).items()
    json meta_contracts = json::object();
    if (record.contains("_meta")) {
        if (!record.at("_meta").is_object()) {
            throw std::logic_error("pn: record _meta non-object");  // crash
        }
        if (record.at("_meta").contains("printed_numbers")) {
            if (!record.at("_meta").at("printed_numbers").is_object()) {
                throw std::logic_error("pn: printed_numbers non-object");  // crash
            }
            meta_contracts = record.at("_meta").at("printed_numbers");
        }
    }
    std::vector<std::string> names;
    for (const auto & [key, contract_val] : meta_contracts.items()) {
        names.push_back(key);
    }
    for (const std::string & name : names) {
        const json contract = meta_contracts.at(name);
        if (!result.contains(name)) {
            // KeyError propagates: outside the reference's try block.
            throw pn_error("KeyError", "'" + name + "'");
        }
        if (!result.at(name).is_object()) {
            throw std::logic_error("pn: dict(answer) on non-object");  // crash
        }
        json answer = result.at(name);
        result[name] = answer;
        if (pn_truthy(answer.contains("valid") ? answer.at("valid") : json())) {
            // raw = answer["value"] - KeyError propagates (outside the try).
            if (!answer.contains("value")) {
                throw pn_error("KeyError", "'value'");
            }
            const json raw = answer.at("value");
            try {
                if (contract.is_object() && contract.contains("properties")) {
                    answer["value"] = pn_normalize_row(raw, contract, record, name);
                } else {
                    if (!contract.is_object()) {
                        throw std::logic_error("pn: contract non-object");  // crash
                    }
                    const bool media =
                        record.contains("_media_payload") &&
                        pn_truthy(record.at("_media_payload"));
                    if (!raw.is_null() && !media) {
                        if (!record.contains("input")) {
                            throw pn_error("KeyError", "'input'");
                        }
                        if (!raw.is_string()) {
                            throw pn_error("ValueError", "not_in_source");
                        }
                        if (!record.at("input").is_string()) {
                            throw std::logic_error("pn: membership on non-str input");
                        }
                        if (record.at("input").get<std::string>().find(
                                raw.get<std::string>()) == std::string::npos) {
                            throw pn_error("ValueError", "not_in_source");
                        }
                    }
                    if (!contract.contains("scalar")) {
                        throw pn_error("KeyError", "'scalar'");
                    }
                    answer["value"] = pn_normalize(raw, contract.at("scalar"));
                }
                // the reference stamps printed_value + normalization_method
                // after both branches, inside the try.
                answer["printed_value"] = raw;
                answer["normalization_method"] = "printed_number_v1";
            } catch (const pn_error & e) {
                // answer.update(value=None, valid=False, confidence=0.0,
                // span=None, failure_reason=...) - existing keys replace in
                // place, missing keys append in kwarg order (common_json
                // keeps insertion order).
                answer["value"] = json();
                answer["valid"] = false;
                answer["confidence"] = 0.0;
                answer["span"] = json();
                answer["failure_reason"] =
                    std::string(e.what()) == "not_in_source"
                        ? "not_in_source"
                        : "invalid_printed_number";
            }
            result[name] = answer;  // write the mutations back (the reference
                                    // mutates the shared dict in place)
        }
    }
    return result;
}
