// D7 ph1 port of clairic_runtime/printed_temporal.py. See the header for
// provenance and the documented approximation set. Reference line numbers
// below refer to the recorded reference (sha256 in the golden meta).

#include "server-printed-temporal.h"
#include "server-unicode-classes.h"

#include <cstdio>
#include <optional>
#include <regex>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

// Utility predicates (generated full-domain tables - see the header).
using unicode_classes::uc_digit;
using unicode_classes::uc_nd_value;
using unicode_classes::uc_space;
using unicode_classes::uc_word;

namespace {

// ---------------------------------------------------------------------------
// Python str semantics helpers (duplicated from server-source-rows.cpp; the
// anonymous namespace keeps both modules translation-unit independent).
// ---------------------------------------------------------------------------

bool is_ascii_digit(char c) { return c >= '0' && c <= '9'; }

char lower_char(char c) {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}

std::string lower_ascii(std::string s) {
    for (char & c : s) {
        c = lower_char(c);
    }
    return s;
}

bool starts_with_at_ci(std::string_view s, size_t pos, std::string_view prefix) {
    if (pos + prefix.size() > s.size()) {
        return false;
    }
    for (size_t k = 0; k < prefix.size(); ++k) {
        if (lower_char(s[pos + k]) != lower_char(prefix[k])) {
            return false;
        }
    }
    return true;
}

// ASCII subset of Python str.isspace() (also what regex \s matches here):
// \t \n \v \f \r, space, and the \x1c-\x1f control separators.
bool py_isspace_ascii(char c) {
    unsigned char u = static_cast<unsigned char>(c);
    return u == ' ' || (u >= 0x09 && u <= 0x0d) || (u >= 0x1c && u <= 0x1f);
}

// Length of the whitespace character (Python str.isspace(), enumerated by
// probe: 29 codepoints - 0x09-0x0d, 0x1c-0x20, 0x85, 0xa0, 0x1680,
// 0x2000-0x200a, 0x2028-0x2029, 0x202f, 0x205f, 0x3000) starting at pos:
// 1 for ASCII, 2 for NEL U+0085 / NBSP U+00A0, 3 for the five Zs ranges
// U+1680, U+2000-U+200a, U+2028-2029, U+202f, U+205f, U+3000. Full set -
// no whitespace domain limit; the regex layer's py_normalize_for_regex
// covers every one, the hand-written scanners use this length directly.
size_t py_space_len(std::string_view s, size_t pos) {
    if (pos >= s.size()) {
        return 0;
    }
    unsigned char c = static_cast<unsigned char>(s[pos]);
    if (py_isspace_ascii(static_cast<char>(c))) {
        return 1;
    }
    if (c == 0xc2 && pos + 1 < s.size()) {
        unsigned char c1 = static_cast<unsigned char>(s[pos + 1]);
        if (c1 == 0x85 || c1 == 0xa0) {
            return 2;
        }
    }
    if (c == 0xe1 && pos + 2 < s.size()) {
        unsigned char c1 = static_cast<unsigned char>(s[pos + 1]);
        if (c1 == 0x9a && static_cast<unsigned char>(s[pos + 2]) == 0x80) {
            return 3;  // U+1680 OGHAM SPACE MARK
        }
    }
    if (c == 0xe2 && pos + 2 < s.size()) {
        unsigned char c1 = static_cast<unsigned char>(s[pos + 1]);
        unsigned char c2 = static_cast<unsigned char>(s[pos + 2]);
        if (c1 == 0x80 && ((c2 >= 0x80 && c2 <= 0x8a) || c2 == 0xaf)) {
            return 3;  // U+2000-U+200a Zs / U+202f NARROW NBSP
        }
        if (c1 == 0x80 && (c2 == 0xa8 || c2 == 0xa9)) {
            return 3;  // U+2028 LS / U+2029 PS
        }
        if (c1 == 0x81 && c2 == 0x9f) {
            return 3;  // U+205f MEDIUM MATHEMATICAL SPACE
        }
    }
    if (c == 0xe3 && pos + 2 < s.size()) {
        unsigned char c1 = static_cast<unsigned char>(s[pos + 1]);
        if (c1 == 0x80 && static_cast<unsigned char>(s[pos + 2]) == 0x80) {
            return 3;  // U+3000 IDEOGRAPHIC SPACE
        }
    }
    return 0;
}

size_t skip_space(std::string_view s, size_t pos) {
    while (pos < s.size()) {
        size_t l = py_space_len(s, pos);
        if (!l) {
            break;
        }
        pos += l;
    }
    return pos;
}

// str.strip(): trim leading/trailing whitespace characters.
std::string py_strip(std::string_view s) {
    size_t b = 0;
    size_t e = s.size();
    while (b < e) {
        size_t l = py_space_len(s, b);
        if (!l) {
            break;
        }
        b += l;
    }
    while (e > b) {
        size_t matched = 0;
        for (size_t l = 3; l >= 1; --l) {
            if (e >= l && py_space_len(s, e - l) == l) {
                matched = l;
                break;
            }
        }
        if (!matched) {
            break;
        }
        e -= matched;
    }
    return std::string(s.substr(b, e - b));
}

// Python truthiness for json values.
bool py_truthy(const json & v) {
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
        return v.size() > 0;
    }
    if (v.is_object()) {
        return v.size() > 0;
    }
    return false;
}

bool regex_search(const std::string & s, const std::regex & re) {
    std::smatch m;
    return std::regex_search(s, m, re);
}

// Normalize the instruction text for std::regex's ASCII classes, via the
// shared generated utility (server-unicode-classes): whitespace -> ' '
// (the FULL str.isspace set, probe-equal to re \s), Nd -> ASCII digit
// (probed int value), \w -> 'a', U+00A3/U+00A5/U+20AC -> '$', everything
// else -> '#'. The result is pure ASCII, so std::regex's \b/\w/\s/\d
// agree with Python's Unicode classes on the ORIGINAL text: word stays
// word, non-word stays non-word, boundary structure preserved. Same map
// as printed_numbers' py_regex_normalize (established S11 pattern);
// this retires the SPURIOUS \b class (out-of-table scripts counted as
// non-word where Python \w sees them) and the ASCII-\d limit for
// instructions (net ٣٠). Inputs are JSON strings - valid UTF-8; a
// truncated sequence passes its raw byte through (unreachable).
std::string py_normalize_for_regex(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    size_t pos = 0;
    while (pos < s.size()) {
        const unsigned char c0 = static_cast<unsigned char>(s[pos]);
        uint32_t cp = c0;
        size_t len = 1;
        if ((c0 & 0xE0) == 0xC0) {
            cp = c0 & 0x1F;
            len = 2;
        } else if ((c0 & 0xF0) == 0xE0) {
            cp = c0 & 0x0F;
            len = 3;
        } else if ((c0 & 0xF8) == 0xF0) {
            cp = c0 & 0x07;
            len = 4;
        }
        if (pos + len > s.size()) {
            out += static_cast<char>(c0);
            ++pos;
            continue;
        }
        for (size_t k = 1; k < len; ++k) {
            cp = (cp << 6) | (static_cast<unsigned char>(s[pos + k]) & 0x3F);
        }
        pos += len;
        if (uc_space(cp)) {
            out += ' ';
        } else if (cp < 0x80) {
            out += static_cast<char>(cp);
        } else if (uc_digit(cp)) {
            out += static_cast<char>('0' + uc_nd_value(cp));
        } else if (uc_word(cp)) {
            out += 'a';
        } else if (cp == 0x00A3 || cp == 0x00A5 || cp == 0x20AC) {
            out += '$';
        } else {
            out += '#';
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// Reference constants (reference lines 6-23). The golden meta records
// sha256(COPY_INSTRUCTION); the generator reads the constant from the live
// reference, so the expected values are generated, never transcribed.
// ---------------------------------------------------------------------------

const char * const COPY_INSTRUCTION =
    " Copy only a date or time explicitly printed for this exact requested "
    "role. Return null if this role has no printed date or time. Do not use "
    "invoice or due dates for service or billing period boundaries. Do not "
    "infer a period from its duration. Copy the requested date or time "
    "exactly as printed, including AM or PM when present. Preserve every "
    "digit. Do not normalize or convert the value. Return null only if the "
    "requested value is absent.";

const std::regex & literal_re() {
    static const std::regex re(R"re(\b(?:print\w*|explicit\w*|verbatim|shown)\b)re",
                               std::regex::icase);
    return re;
}

const std::regex & derived_re() {
    static const std::regex re(
        R"re(\b(?:calculat\w*|comput\w*|deriv\w*|infer\w*|after|before|ago|next|previous|following|prior|add|subtract|plus|minus|earlier|later|offset|duration|terms)\b|\bnet\s*\d+\b|\b(?:first|last)\s+day\s+of\b)re",
        std::regex::icase);
    return re;
}

const std::regex & document_date_re() {
    static const std::regex re(
        R"re(\b(?:invoice|billing|service|subscription|document|receipt)\b)re",
        std::regex::icase);
    return re;
}

bool is_date_role(const std::string & folded_name) {
    return folded_name == "invoice_date" || folded_name == "due_date" ||
           folded_name == "period_start" || folded_name == "period_end" ||
           folded_name == "start_date" || folded_name == "end_date";
}

// ---------------------------------------------------------------------------
// strptime subset engine (reference day(), lines 68-96). The 9 fixed formats
// are tokenized the way _strptime.pattern() builds them: directives become
// tokens, whitespace runs become \s+ tokens, everything else a literal.
// Matching is recursive backtracking in _strptime's alternation order; the
// fullmatch requirement ("unconverted data remains" otherwise) is threaded
// as need_end so the engine only succeeds on paths that consume the string
// exactly - the regex fullmatch semantics without regex.
// ---------------------------------------------------------------------------

struct st_token {
    enum class kind { y4, mnum, dnum, month_full, month_abbr, ws, lit } k;
    std::string lit;
};

std::vector<st_token> build_format_tokens(const std::string & fmt) {
    std::vector<st_token> toks;
    size_t i = 0;
    while (i < fmt.size()) {
        if (fmt[i] == '%') {
            st_token t;
            switch (fmt[i + 1]) {
            case 'Y': t.k = st_token::kind::y4; break;
            case 'm': t.k = st_token::kind::mnum; break;
            case 'd': t.k = st_token::kind::dnum; break;
            case 'B': t.k = st_token::kind::month_full; break;
            case 'b': t.k = st_token::kind::month_abbr; break;
            default:
                // Unreachable: the format table is fixed (reference lines
                // 70-80) and every directive in it is handled above.
                throw std::logic_error("unexpected strptime directive");
            }
            toks.push_back(t);
            i += 2;
        } else if (py_isspace_ascii(fmt[i])) {
            while (i < fmt.size() && py_isspace_ascii(fmt[i])) {
                ++i;
            }
            toks.push_back(st_token{st_token::kind::ws, std::string()});
        } else {
            std::string lit;
            while (i < fmt.size() && fmt[i] != '%' && !py_isspace_ascii(fmt[i])) {
                lit += fmt[i];
                ++i;
            }
            toks.push_back(st_token{st_token::kind::lit, std::move(lit)});
        }
    }
    return toks;
}

const std::vector<std::vector<st_token>> & day_formats() {
    static const std::vector<std::vector<st_token>> fmts = {
        build_format_tokens("%Y-%m-%d"),
        build_format_tokens("%Y/%m/%d"),
        build_format_tokens("%Y.%m.%d"),
        build_format_tokens("%B %d, %Y"),
        build_format_tokens("%b %d, %Y"),
        build_format_tokens("%B %d %Y"),
        build_format_tokens("%b %d %Y"),
        build_format_tokens("%d %B %Y"),
        build_format_tokens("%d %b %Y"),
    };
    return fmts;
}

// C-locale English month names exactly as _strptime builds them: full names
// sorted longest-first (stable), abbreviations in calendar order (all
// length 3); matched case-insensitively (the pattern compiles IGNORECASE).
// English names have no prefix collisions, so alternation order beyond
// content is unobservable (documented). Each entry carries its calendar
// month number: the reference maps the matched name back through its month
// list, so the table position is NOT the month (index arithmetic
// re-derived per L-20261215-03 item 3 - the December->04 bug class).
struct month_entry {
    std::string name;
    int month;
};

const std::vector<month_entry> & month_full_table() {
    static const std::vector<month_entry> table = {
        {"september", 9}, {"february", 2}, {"november", 11}, {"december", 12},
        {"january", 1}, {"october", 10}, {"august", 8}, {"march", 3},
        {"april", 4}, {"june", 6}, {"july", 7}, {"may", 5}};
    return table;
}

const std::vector<month_entry> & month_abbr_table() {
    static const std::vector<month_entry> table = {
        {"jan", 1}, {"feb", 2}, {"mar", 3}, {"apr", 4}, {"may", 5},
        {"jun", 6}, {"jul", 7}, {"aug", 8}, {"sep", 9}, {"oct", 10},
        {"nov", 11}, {"dec", 12}};
    return table;
}

struct st_fields {
    int year = 0;
    int month = 1;  // datetime.strptime defaults; every fixed format sets it
    int day = 1;    // (" %d" space-day included); %Y/%m/%d all present
};

bool st_match_from(const std::string & s, const std::vector<st_token> & toks,
                   size_t pos, size_t i, size_t need_end, st_fields & f) {
    const size_t n = s.size();
    if (i == toks.size()) {
        if (pos == need_end) {
            return true;
        }
        return false;  // "unconverted data remains" -> format fails
    }
    const st_token & t = toks[i];
    switch (t.k) {
    case st_token::kind::lit:
        if (!starts_with_at_ci(s, pos, t.lit)) {
            return false;
        }
        return st_match_from(s, toks, pos + t.lit.size(), i + 1, need_end, f);
    case st_token::kind::ws: {
        // \s+ : maximal run, backtracking to shorter runs (only the maximal
        // can continue into non-whitespace, but the regex tries all).
        std::vector<size_t> cuts;
        size_t p = pos;
        while (p < n) {
            size_t l = py_space_len(s, p);
            if (!l) {
                break;
            }
            p += l;
            cuts.push_back(p);
        }
        for (size_t k = cuts.size(); k >= 1; --k) {
            if (st_match_from(s, toks, cuts[k - 1], i + 1, need_end, f)) {
                return true;
            }
        }
        return false;
    }
    case st_token::kind::y4: {
        if (pos + 4 > n) {
            return false;
        }
        for (size_t k = 0; k < 4; ++k) {
            if (!is_ascii_digit(s[pos + k])) {
                return false;
            }
        }
        int y = (s[pos] - '0') * 1000 + (s[pos + 1] - '0') * 100 +
                (s[pos + 2] - '0') * 10 + (s[pos + 3] - '0');
        int save = f.year;
        f.year = y;
        if (st_match_from(s, toks, pos + 4, i + 1, need_end, f)) {
            return true;
        }
        f.year = save;
        return false;
    }
    case st_token::kind::mnum: {
        // 1[0-2] | 0[1-9] | [1-9] - regex alternation order.
        struct cand { size_t len; int val; };
        std::vector<cand> cands;
        if (pos + 2 <= n) {
            if (s[pos] == '1' && s[pos + 1] >= '0' && s[pos + 1] <= '2') {
                cands.push_back({2, 10 + (s[pos + 1] - '0')});
            }
            if (s[pos] == '0' && s[pos + 1] >= '1' && s[pos + 1] <= '9') {
                cands.push_back({2, s[pos + 1] - '0'});
            }
        }
        if (pos + 1 <= n && s[pos] >= '1' && s[pos] <= '9') {
            cands.push_back({1, s[pos] - '0'});
        }
        for (const auto & c : cands) {
            int save = f.month;
            f.month = c.val;
            if (st_match_from(s, toks, pos + c.len, i + 1, need_end, f)) {
                return true;
            }
            f.month = save;
        }
        return false;
    }
    case st_token::kind::dnum: {
        // 3[0-1] | [1-2]\d | 0[1-9] | [1-9] | " [1-9]" - regex order. The
        // space-day alternative is a literal ASCII space (not \s).
        struct cand { size_t len; int val; };
        std::vector<cand> cands;
        if (pos + 2 <= n) {
            if (s[pos] == '3' && s[pos + 1] >= '0' && s[pos + 1] <= '1') {
                cands.push_back({2, 30 + (s[pos + 1] - '0')});
            }
            if (s[pos] >= '1' && s[pos] <= '2' && is_ascii_digit(s[pos + 1])) {
                cands.push_back({2, (s[pos] - '0') * 10 + (s[pos + 1] - '0')});
            }
            if (s[pos] == '0' && s[pos + 1] >= '1' && s[pos + 1] <= '9') {
                cands.push_back({2, s[pos + 1] - '0'});
            }
        }
        if (pos + 1 <= n && s[pos] >= '1' && s[pos] <= '9') {
            cands.push_back({1, s[pos] - '0'});
        }
        if (pos + 2 <= n && s[pos] == ' ' && s[pos + 1] >= '1' && s[pos + 1] <= '9') {
            cands.push_back({2, s[pos + 1] - '0'});
        }
        for (const auto & c : cands) {
            int save = f.day;
            f.day = c.val;
            if (st_match_from(s, toks, pos + c.len, i + 1, need_end, f)) {
                return true;
            }
            f.day = save;
        }
        return false;
    }
    case st_token::kind::month_full:
    case st_token::kind::month_abbr: {
        const std::vector<month_entry> & table =
            (t.k == st_token::kind::month_full) ? month_full_table()
                                                : month_abbr_table();
        for (const month_entry & entry : table) {
            const std::string & name = entry.name;
            if (pos + name.size() > n) {
                continue;
            }
            if (!starts_with_at_ci(s, pos, name)) {
                continue;
            }
            const int save = f.month;
            f.month = entry.month;
            if (st_match_from(s, toks, pos + name.size(), i + 1, need_end, f)) {
                return true;
            }
            f.month = save;
        }
        return false;
    }
    }
    return false;
}

bool is_leap_year(int y) { return (y % 4 == 0 && y % 100 != 0) || y % 400 == 0; }

int days_in_month(int y, int m) {
    static const int dim[12] = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
    if (m == 2 && is_leap_year(y)) {
        return 29;
    }
    return dim[m - 1];
}

// datetime(year, month, day) validity (reference lines 82/91): year 1..9999
// (datetime.MINYEAR/MAXYEAR), month 1..12, day within the month.
bool valid_datetime(int y, int m, int d) {
    if (y < 1 || y > 9999) {
        return false;
    }
    if (m < 1 || m > 12) {
        return false;
    }
    return d >= 1 && d <= days_in_month(y, m);
}

std::string iso_datetime(int y, int m, int d) {
    // 40 bytes: worst-case int widths (35 chars + NUL); callers pass
    // valid_datetime-checked ranges, so truncation is impossible.
    char buf[40];
    std::snprintf(buf, sizeof buf, "%04d-%02d-%02d", y, m, d);
    return buf;
}

int digit_run_value(std::string_view s, size_t pos, size_t len) {
    int v = 0;
    for (size_t k = 0; k < len; ++k) {
        v = v * 10 + (s[pos + k] - '0');
    }
    return v;
}

// ---------------------------------------------------------------------------
// clock() scanner (reference lines 49-65). Every greedy quantifier here is
// provably safe to take maximally: the continuation after \s* is [AP] (not
// whitespace) or end-of-string, the seconds group only ever blocks
// end-of-string when skipped, and the meridiem dot variants cannot
// cross-backtrack into a different end (dot at p+1 cannot also be M).
// ---------------------------------------------------------------------------

// Matches (\d{1,2}:\d{2}(?::\d{2})?\s*(?:[AP]\.?M\.?)?) at pos; returns the
// group end (the caller requires it to equal s.size() for fullmatch).
std::optional<size_t> match_time_group(const std::string & s, size_t pos) {
    const size_t n = s.size();
    size_t p = pos;
    // (\d{1,2}) greedy 2-then-1, must be followed by ':'.
    std::optional<int> hour;
    for (size_t len = 2; len >= 1; --len) {
        if (p + len > n) {
            continue;
        }
        if (!is_ascii_digit(s[p])) {
            continue;
        }
        if (len == 2 && !is_ascii_digit(s[p + 1])) {
            continue;
        }
        if (p + len >= n || s[p + len] != ':') {
            continue;
        }
        hour = digit_run_value(s, p, len);
        p += len + 1;  // past the ':'
        break;
    }
    if (!hour) {
        return std::nullopt;
    }
    // (\d{2}) minute - exact.
    if (p + 2 > n || !is_ascii_digit(s[p]) || !is_ascii_digit(s[p + 1])) {
        return std::nullopt;
    }
    p += 2;
    // (?::(\d{2}))? - with-first is provably optimal (skipping the group
    // leaves ':' blocking every continuation before end).
    if (p < n && s[p] == ':' && p + 2 < n && is_ascii_digit(s[p + 1]) &&
        is_ascii_digit(s[p + 2])) {
        p += 3;
    }
    // \s* maximal.
    p = skip_space(s, p);
    // (?:[AP]\.?M\.?)? - optional; dots greedy, no cross-backtrack (see above).
    if (p < n) {
        char lo = lower_char(s[p]);
        if (lo == 'a' || lo == 'p') {
            size_t q = p + 1;
            if (q < n && s[q] == '.') {
                ++q;
            }
            if (q < n && lower_char(s[q]) == 'm') {
                ++q;
                if (q < n && s[q] == '.') {
                    ++q;
                }
                return q;
            }
        }
    }
    return p;  // meridiem absent: group ends after \s*
}

// ---------------------------------------------------------------------------
// normalize() datetime split (reference lines 108-116): fullmatch
// (.+?)(?:T|\s+(?:at\s+)?)(time-group) IGNORECASE over the stripped value.
// The lazy date group expands one character at a time ('.' excludes '\n',
// so the scan stops at the first newline inside the date prefix); the time
// group must run to the end (fullmatch).
// ---------------------------------------------------------------------------

std::optional<std::pair<std::string, std::string>>
datetime_split(const std::string & s) {
    const size_t n = s.size();
    for (size_t d = 1; d < n && s[d - 1] != '\n'; ++d) {
        // Separator alternative 1: T (IGNORECASE).
        if (s[d] == 'T' || s[d] == 't') {
            auto te = match_time_group(s, d + 1);
            if (te && *te == n) {
                return std::pair<std::string, std::string>(s.substr(0, d), s.substr(d + 1));
            }
        }
        // Separator alternative 2: \s+ (at\s+)? - \s+ maximal (a shorter
        // run leaves whitespace where the continuation needs a digit/'at').
        size_t q = skip_space(s, d);
        if (q > d) {
            if (starts_with_at_ci(s, q, "at")) {
                size_t q2 = skip_space(s, q + 2);
                if (q2 > q + 2) {
                    auto te = match_time_group(s, q2);
                    if (te && *te == n) {
                        return std::pair<std::string, std::string>(s.substr(0, d), s.substr(q2));
                    }
                }
            }
            // at-group absent (or its continuation failed): time at q.
            auto te2 = match_time_group(s, q);
            if (te2 && *te2 == n) {
                return std::pair<std::string, std::string>(s.substr(0, d), s.substr(q));
            }
        }
    }
    return std::nullopt;
}

// normalize() body shared by the public entry and normalize_predictions
// (which passes the _meta kind as json - a non-string kind reaches the
// final ValueError exactly like the reference's == comparisons).
json normalize_value_kind(const json & value, const json & kind_json) {
    if (value.is_null()) {
        return json(nullptr);
    }
    if (!value.is_string()) {
        throw temporal_error("TypeError", "A printed temporal answer must be a string");
    }
    const std::string s = value.get<std::string>();
    if (kind_json.is_string()) {
        const std::string kind = kind_json.get<std::string>();
        if (kind == "time") {
            return json(printed_temporal_clock(s));
        }
        if (kind == "date") {
            return json(printed_temporal_day(s));
        }
        if (kind == "datetime") {
            auto split = datetime_split(py_strip(s));
            if (!split) {
                throw temporal_error("ValueError", "Unsupported printed datetime");
            }
            // Reference line 116: day(...) + "T" + clock(...) - left-to-right;
            // the day error wins when both parts fail. Sequenced explicitly
            // (C++ operand evaluation is indeterminately sequenced).
            const std::string day_part = printed_temporal_day(split->first);
            const std::string time_part = printed_temporal_clock(split->second);
            return json(day_part + "T" + time_part);
        }
    }
    throw temporal_error("ValueError", "Unsupported temporal type");
}

}  // namespace

temporal_error::temporal_error(std::string type_name_in, std::string message)
    : std::invalid_argument(std::move(message)), type_name(std::move(type_name_in)) {}

// explicit_fields (reference lines 26-46). Guard precedence (lines 30-37):
// (type not in TYPES and not date_list) or "source_only" in spec or
// "null_threshold" in spec or truthy knowledge - `and` binds tighter than
// `or` in Python; re-derived, not eyeballed (L-20261215-03 item 3).
json printed_temporal_explicit_fields(const json & fields) {
    if (!fields.is_object()) {
        throw std::invalid_argument("fields must be an object");
    }
    json result = fields;
    for (const auto & [name, spec_ref] : fields.items()) {
        if (!spec_ref.is_object()) {
            throw std::invalid_argument("field spec must be an object");
        }
        const json & spec = spec_ref;
        const bool type_is_list =
            spec.contains("type") && spec.at("type").is_string() &&
            spec.at("type").get<std::string>() == "list";
        const bool items_is_date =
            spec.contains("items") && spec.at("items").is_string() &&
            spec.at("items").get<std::string>() == "date";
        const bool date_list = type_is_list && items_is_date;
        bool type_in_types = false;
        if (spec.contains("type") && spec.at("type").is_string()) {
            const std::string ty = spec.at("type").get<std::string>();
            type_in_types = (ty == "date" || ty == "time" || ty == "datetime");
        }
        // spec.get("type") not in TYPES: a missing or non-string type is
        // never a member of the tuple.
        const bool skip = (!type_in_types && !date_list) ||
                          spec.contains("source_only") ||
                          spec.contains("null_threshold") ||
                          (spec.contains("knowledge") && py_truthy(spec.at("knowledge")));
        if (skip) {
            continue;
        }
        std::string instructions;
        if (spec.contains("instructions")) {
            const json & iv = spec.at("instructions");
            if (!iv.is_string()) {
                continue;  // isinstance check (line 39)
            }
            instructions = iv.get<std::string>();
        }
        // Normalized for std::regex's ASCII classes (see py_normalize_for_regex).
        const std::string normalized = py_normalize_for_regex(instructions);
        const bool role = is_date_role(lower_ascii(name)) &&
                          regex_search(normalized, document_date_re());
        const bool literal = regex_search(normalized, literal_re());
        const bool derived = regex_search(normalized, derived_re());
        if ((literal || role) && !derived) {
            json updated = spec;  // {**spec, "source_only": True}
            updated["source_only"] = true;
            result[name] = updated;
        }
    }
    return result;
}

// clock (reference lines 49-65).
std::string printed_temporal_clock(const std::string & value) {
    const size_t n = value.size();
    size_t p = skip_space(value, 0);  // \s*
    // (\d{1,2}):
    std::optional<int> hour;
    for (size_t len = 2; len >= 1; --len) {
        if (p + len > n) {
            continue;
        }
        if (!is_ascii_digit(value[p])) {
            continue;
        }
        if (len == 2 && !is_ascii_digit(value[p + 1])) {
            continue;
        }
        if (p + len >= n || value[p + len] != ':') {
            continue;
        }
        hour = digit_run_value(value, p, len);
        p += len + 1;
        break;
    }
    if (!hour) {
        throw temporal_error("ValueError", "Unsupported printed time");
    }
    // :(\d{2})
    if (p + 2 > n || !is_ascii_digit(value[p]) || !is_ascii_digit(value[p + 1])) {
        throw temporal_error("ValueError", "Unsupported printed time");
    }
    const int minute = digit_run_value(value, p, 2);
    p += 2;
    // (?::(\d{2}))?
    int second = 0;
    if (p < n && value[p] == ':' && p + 2 < n && is_ascii_digit(value[p + 1]) &&
        is_ascii_digit(value[p + 2])) {
        second = digit_run_value(value, p + 1, 2);
        p += 3;
    }
    // \s*([AP]\.?M\.?)?\s*
    p = skip_space(value, p);
    bool meridiem = false;
    bool is_pm = false;
    if (p < n) {
        char lo = lower_char(value[p]);
        if (lo == 'a' || lo == 'p') {
            size_t q = p + 1;
            if (q < n && value[q] == '.') {
                ++q;
            }
            if (q < n && lower_char(value[q]) == 'm') {
                ++q;
                if (q < n && value[q] == '.') {
                    ++q;
                }
                meridiem = true;
                is_pm = (lo == 'p');
                p = q;
            }
        }
    }
    p = skip_space(value, p);
    if (p != n) {
        throw temporal_error("ValueError", "Unsupported printed time");
    }
    if (meridiem) {
        if (*hour < 1 || *hour > 12) {
            throw temporal_error("ValueError", "Invalid 12-hour clock");
        }
    }
    // Hour fold: reference line 62 - hour % 12 + (12 if PM else 0). The
    // fold applies whenever a meridiem is present (12 am -> 00, 12 pm ->
    // 12), not only on PM.
    int h = *hour;
    if (meridiem) {
        h = h % 12 + (is_pm ? 12 : 0);
    }
    // Line 63: 0 <= hour < 24 and 0 <= minute < 60 and 0 <= second < 60.
    if (h < 0 || h >= 24 || minute < 0 || minute >= 60 || second < 0 || second >= 60) {
        throw temporal_error("ValueError", "Invalid printed time");
    }
    char buf[16];
    std::snprintf(buf, sizeof buf, "%02d:%02d:%02d", h, minute, second);
    return buf;
}

// day (reference lines 68-96).
std::string printed_temporal_day(const std::string & value) {
    const std::string v = py_strip(value);
    for (const auto & toks : day_formats()) {
        st_fields f;
        if (st_match_from(v, toks, 0, 0, v.size(), f) && valid_datetime(f.year, f.month, f.day)) {
            return iso_datetime(f.year, f.month, f.day);
        }
    }
    // Numeric fallback (line 85): (\d{1,2})([-/.])(\d{1,2})\2(\d{4})
    // fullmatch, with the backreference \2 hand-checked. Index arithmetic
    // re-derived per L-20261215-03 item 3.
    const size_t n = v.size();
    for (size_t len1 = 2; len1 >= 1; --len1) {
        if (len1 + 1 > n) {
            continue;  // need len1 digits + the separator
        }
        bool ok = true;
        for (size_t k = 0; k < len1; ++k) {
            if (!is_ascii_digit(v[k])) {
                ok = false;
                break;
            }
        }
        if (!ok) {
            continue;
        }
        const char sep = v[len1];
        if (sep != '-' && sep != '/' && sep != '.') {
            continue;
        }
        for (size_t len2 = 2; len2 >= 1; --len2) {
            const size_t p2 = len1 + 1;
            if (p2 + len2 + 1 > n) {
                continue;  // need len2 digits + the backreferenced separator
            }
            ok = true;
            for (size_t k = 0; k < len2; ++k) {
                if (!is_ascii_digit(v[p2 + k])) {
                    ok = false;
                    break;
                }
            }
            if (!ok || v[p2 + len2] != sep) {
                continue;
            }
            const size_t py = p2 + len2 + 1;
            if (py + 4 > n) {
                continue;  // need the 4-digit year
            }
            ok = true;
            for (size_t k = 0; k < 4; ++k) {
                if (!is_ascii_digit(v[py + k])) {
                    ok = false;
                    break;
                }
            }
            if (!ok || py + 4 != n) {
                continue;  // fullmatch: the year is the last group
            }
            // Structural match found: the readings decide (lines 87-95). A
            // set-deduplicated single valid ISO date wins; zero or two
            // readings raise - no further regex backtracking (the match
            // already happened).
            const int first = digit_run_value(v, 0, len1);
            const int second = digit_run_value(v, p2, len2);
            const int year = digit_run_value(v, py, 4);
            std::vector<std::string> readings;
            const int pairs[2][2] = {{first, second}, {second, first}};
            for (const auto & pr : pairs) {
                if (!valid_datetime(year, pr[0], pr[1])) {
                    continue;
                }
                const std::string iso = iso_datetime(year, pr[0], pr[1]);
                bool dup = false;
                for (const auto & r : readings) {
                    if (r == iso) {
                        dup = true;
                        break;
                    }
                }
                if (!dup) {
                    readings.push_back(iso);
                }
            }
            if (readings.size() == 1) {
                return readings[0];
            }
            break;  // matched but unresolvable -> raise (line 96)
        }
    }
    throw temporal_error("ValueError", "Unsupported or ambiguous printed date");
}

// normalize (reference lines 99-117).
json printed_temporal_normalize(const json & value, const std::string & kind) {
    return normalize_value_kind(value, json(kind));
}

// prepare (reference lines 120-141).
std::pair<json, json> printed_temporal_prepare(const json & fields) {
    if (!fields.is_object()) {
        throw std::invalid_argument("fields must be an object");
    }
    json out_fields = json::object();
    json kinds = json::object();
    for (const auto & [name, spec_ref] : fields.items()) {
        if (!spec_ref.is_object()) {
            throw std::invalid_argument("field spec must be an object");
        }
        json spec = spec_ref;  // dict(spec) - the reference copies up front
        out_fields[name] = spec;
        // Line 126: truthiness gate (contrast explicit_fields' membership).
        if (!spec.contains("source_only") || !py_truthy(spec.at("source_only"))) {
            continue;
        }
        // Line 128: spec["type"] - reference KeyError when missing.
        if (!spec.contains("type")) {
            throw std::invalid_argument("spec missing 'type' (reference KeyError)");
        }
        const bool type_is_list = spec.at("type").is_string() &&
                                  spec.at("type").get<std::string>() == "list";
        if (type_is_list) {
            if (!spec.contains("items")) {
                throw std::invalid_argument("list spec missing 'items' (reference KeyError)");
            }
            const bool items_is_date = spec.at("items").is_string() &&
                                       spec.at("items").get<std::string>() == "date";
            if (items_is_date) {
                // Lines 129-130: mutate the copy in place; no kinds entry.
                out_fields[name]["items"] = "text";
                std::string instr;
                if (spec.contains("instructions")) {
                    if (!spec.at("instructions").is_string()) {
                        throw std::invalid_argument(
                            "instructions must be a string (reference TypeError)");
                    }
                    instr = spec.at("instructions").get<std::string>();
                }
                out_fields[name]["instructions"] = instr + COPY_INSTRUCTION;
                continue;
            }
            // items != "date": fall through - kind "list" is not in TYPES.
        }
        // Line 132: kind = spec["type"]; a non-string kind is never a TYPES
        // member -> the spec stays an untouched copy.
        if (!spec.at("type").is_string()) {
            continue;
        }
        const std::string kind = spec.at("type").get<std::string>();
        if (kind != "date" && kind != "time" && kind != "datetime") {
            continue;
        }
        kinds[name] = kind;
        // Lines 136-140: full replacement, key order type/nullable/
        // instructions; nullable is carried verbatim (default True).
        json new_spec = json::object();
        new_spec["type"] = "text";
        if (spec.contains("nullable")) {
            new_spec["nullable"] = spec.at("nullable");
        } else {
            new_spec["nullable"] = true;
        }
        std::string instr;
        if (spec.contains("instructions")) {
            if (!spec.at("instructions").is_string()) {
                throw std::invalid_argument(
                    "instructions must be a string (reference TypeError)");
            }
            instr = spec.at("instructions").get<std::string>();
        }
        new_spec["instructions"] = instr + COPY_INSTRUCTION;
        out_fields[name] = new_spec;
    }
    return {out_fields, kinds};
}

// normalize_predictions (reference lines 144-178).
json printed_temporal_normalize_predictions(const json & record,
                                            const json & predictions) {
    if (!record.is_object()) {
        throw std::invalid_argument("record must be an object");
    }
    if (!predictions.is_object()) {
        throw std::invalid_argument("predictions must be an object");
    }
    json result = predictions;
    // Line 148: record.get("_meta", {}).get("printed_temporal", {}) -
    // non-object intermediates are reference AttributeErrors.
    const json * meta_pt = nullptr;
    if (record.contains("_meta")) {
        const json & meta = record.at("_meta");
        if (!meta.is_object()) {
            throw std::invalid_argument("record '_meta' must be an object (reference AttributeError)");
        }
        if (meta.contains("printed_temporal")) {
            const json & pt = meta.at("printed_temporal");
            if (!pt.is_object()) {
                throw std::invalid_argument(
                    "'_meta.printed_temporal' must be an object (reference AttributeError)");
            }
            meta_pt = &pt;
        }
    }
    if (!meta_pt) {
        return result;
    }
    const bool has_media =
        record.contains("_media_payload") && py_truthy(record.at("_media_payload"));
    for (const auto & [name, kind_json] : meta_pt->items()) {
        if (!result.contains(name)) {
            throw std::invalid_argument("prediction name missing from predictions (reference KeyError)");
        }
        const json & pred_ref = result.at(name);
        if (!pred_ref.is_object()) {
            throw std::invalid_argument("prediction must be an object (reference TypeError)");
        }
        json answer = pred_ref;  // dict(result[name])
        result[name] = answer;
        // Line 151: truthiness gate on "valid".
        if (!answer.contains("valid") || !py_truthy(answer.at("valid"))) {
            continue;
        }
        // Line 153: answer["value"] - reference KeyError when missing.
        if (!answer.contains("value")) {
            throw std::invalid_argument("prediction missing 'value' (reference KeyError)");
        }
        const json printed = answer.at("value");
        answer["printed_value"] = printed;
        // Lines 155-159: printed is not None and no truthy media payload
        // and (not a string or not a substring of record["input"]). The
        // `or` short-circuit skips the input access for non-strings, and
        // record["input"] is only touched when the first two hold.
        bool not_in_source = false;
        if (!printed.is_null() && !has_media) {
            if (!printed.is_string()) {
                not_in_source = true;
            } else {
                if (!record.contains("input")) {
                    throw std::invalid_argument("record missing 'input' (reference KeyError)");
                }
                const json & in_ref = record.at("input");
                if (!in_ref.is_string()) {
                    throw std::invalid_argument(
                        "record 'input' must be a string (reference TypeError)");
                }
                not_in_source = in_ref.get<std::string>().find(
                                    printed.get<std::string>()) == std::string::npos;
            }
        }
        if (not_in_source) {
            // Lines 160-167: update() - existing keys overwritten in place,
            // new keys appended.
            answer["value"] = nullptr;
            answer["valid"] = false;
            answer["confidence"] = 0.0;
            answer["span"] = nullptr;
            answer["failure_reason"] = "not_in_source";
            result[name] = answer;
            continue;
        }
        try {
            answer["value"] = normalize_value_kind(printed, kind_json);
            answer["normalization_method"] = "printed_temporal_v1";
            result[name] = answer;
        } catch (const temporal_error &) {
            // Lines 171-177: except (TypeError, ValueError); span is NOT
            // touched on this path (contrast not_in_source).
            answer["value"] = nullptr;
            answer["valid"] = false;
            answer["confidence"] = 0.0;
            answer["failure_reason"] = "invalid_printed_temporal";
            result[name] = answer;
        }
    }
    return result;
}
