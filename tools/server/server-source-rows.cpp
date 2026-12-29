#include "server-source-rows.h"

#include "hash/hash.h"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <optional>
#include <regex>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

// ---------------------------------------------------------------------------
// Python str semantics helpers (ASCII + the documented UTF-8 whitespace set)
// ---------------------------------------------------------------------------

bool is_ascii_alpha(char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'); }
bool is_ascii_digit(char c) { return c >= '0' && c <= '9'; }
bool is_ascii_alnum(char c) { return is_ascii_alpha(c) || is_ascii_digit(c); }
bool is_hex_digit(char c) {
    return is_ascii_digit(c) || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
}

std::string lower_ascii(std::string s) {
    for (char & c : s) {
        if (c >= 'A' && c <= 'Z') {
            c = static_cast<char>(c - 'A' + 'a');
        }
    }
    return s;
}

bool starts_with_at(std::string_view s, size_t pos, std::string_view prefix) {
    return pos <= s.size() && s.compare(pos, prefix.size(), prefix) == 0;
}

bool starts_with_at_ci(std::string_view s, size_t pos, std::string_view prefix) {
    if (pos + prefix.size() > s.size()) {
        return false;
    }
    for (size_t k = 0; k < prefix.size(); ++k) {
        char a = s[pos + k];
        char b = prefix[k];
        if (a >= 'A' && a <= 'Z') {
            a = static_cast<char>(a - 'A' + 'a');
        }
        if (b >= 'A' && b <= 'Z') {
            b = static_cast<char>(b - 'A' + 'a');
        }
        if (a != b) {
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
// U+1680, U+2000-U+200a, U+2028-2029, U+202f, U+205f and U+3000. Full
// set - no whitespace domain limit; siblings share this table.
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

// str.splitlines() boundaries: \n \r \r\n \v \f \x1c \x1d \x1e NEL LS PS.
// (\x1f and NBSP are isspace but not line boundaries.)
size_t splitline_len(std::string_view s, size_t pos) {
    if (pos >= s.size()) {
        return 0;
    }
    char c = s[pos];
    if (c == '\n' || c == '\v' || c == '\f' || c == '\x1c' || c == '\x1d' || c == '\x1e') {
        return 1;
    }
    if (c == '\r') {
        return (pos + 1 < s.size() && s[pos + 1] == '\n') ? 2 : 1;
    }
    unsigned char u = static_cast<unsigned char>(c);
    if (u == 0xc2 && pos + 1 < s.size() && static_cast<unsigned char>(s[pos + 1]) == 0x85) {
        return 2;
    }
    if (u == 0xe2 && pos + 2 < s.size() && static_cast<unsigned char>(s[pos + 1]) == 0x80) {
        unsigned char c2 = static_cast<unsigned char>(s[pos + 2]);
        if (c2 == 0xa8 || c2 == 0xa9) {
            return 3;
        }
    }
    return 0;
}

std::vector<std::string> py_splitlines(std::string_view s) {
    std::vector<std::string> out;
    size_t start = 0;
    size_t i = 0;
    while (i < s.size()) {
        size_t l = splitline_len(s, i);
        if (!l) {
            ++i;
            continue;
        }
        out.emplace_back(s.substr(start, i - start));
        i += l;
        start = i;
    }
    if (start < s.size()) {
        out.emplace_back(s.substr(start));
    }
    return out;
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

// Append a codepoint as UTF-8.
void append_utf8(std::string & out, uint32_t cp) {
    if (cp < 0x80) {
        out += static_cast<char>(cp);
    } else if (cp < 0x800) {
        out += static_cast<char>(0xc0 | (cp >> 6));
        out += static_cast<char>(0x80 | (cp & 0x3f));
    } else if (cp < 0x10000) {
        out += static_cast<char>(0xe0 | (cp >> 12));
        out += static_cast<char>(0x80 | ((cp >> 6) & 0x3f));
        out += static_cast<char>(0x80 | (cp & 0x3f));
    } else {
        out += static_cast<char>(0xf0 | (cp >> 18));
        out += static_cast<char>(0x80 | ((cp >> 12) & 0x3f));
        out += static_cast<char>(0x80 | ((cp >> 6) & 0x3f));
        out += static_cast<char>(0x80 | (cp & 0x3f));
    }
}

// html.unescape, numeric references only: &#<digits>;? / &#x<hex>;? with the
// semicolon optional. Named references pass through unchanged (documented in
// the header). Mirrors Lib/html/__init__.py _replace_charref rules.
std::string html_unescape_numeric(const std::string & s) {
    if (s.find('&') == std::string::npos) {
        return s;
    }
    // Reference mapping for 0x80-0x9f (Lib/html/_invalid_charrefs subset);
    // index = codepoint - 0x80.
    static const uint32_t kC1Replacements[32] = {
        0x20ac, 0x0081, 0x201a, 0x0192, 0x201e, 0x2026, 0x2020, 0x2021,
        0x02c6, 0x2030, 0x0160, 0x2039, 0x0152, 0x008d, 0x017d, 0x008f,
        0x0090, 0x2018, 0x2019, 0x201c, 0x201d, 0x2022, 0x2013, 0x2014,
        0x02dc, 0x2122, 0x0161, 0x203a, 0x0153, 0x009d, 0x017e, 0x0178,
    };
    // _invalid_codepoints: dropped (empty replacement).
    auto is_invalid_codepoint = [](uint64_t cp) {
        if ((cp >= 0x1 && cp <= 0x8) || cp == 0xb || (cp >= 0xe && cp <= 0x1f)) {
            return true;
        }
        if (cp >= 0x7f && cp <= 0x9f) {
            return true;
        }
        if (cp >= 0xfdd0 && cp <= 0xfdef) {
            return true;
        }
        if (cp == 0xfffe || cp == 0xffff) {
            return true;
        }
        for (uint64_t plane = 1; plane <= 0x10; ++plane) {
            if (cp == ((plane << 16) | 0xfffe) || cp == ((plane << 16) | 0xffff)) {
                return true;
            }
        }
        return false;
    };

    std::string out;
    size_t i = 0;
    const size_t n = s.size();
    while (i < n) {
        if (s[i] != '&') {
            out += s[i];
            ++i;
            continue;
        }
        size_t p = i + 2;
        bool hexv = false;
        if (p < n && (s[p] == 'x' || s[p] == 'X')) {
            hexv = true;
            ++p;
        }
        size_t dstart = p;
        while (p < n && (hexv ? is_hex_digit(s[p]) : is_ascii_digit(s[p]))) {
            ++p;
        }
        if (p == dstart) {
            out += s[i];
            ++i;
            continue;
        }
        // Decode the number; > 0x10FFFF saturates to the replacement path.
        uint64_t num = 0;
        const uint64_t base = hexv ? 16 : 10;
        for (size_t q = dstart; q < p; ++q) {
            unsigned digit = hexv
                ? (is_ascii_digit(s[q]) ? static_cast<unsigned>(s[q] - '0')
                                        : static_cast<unsigned>(std::tolower(static_cast<unsigned char>(s[q])) - 'a' + 10))
                : static_cast<unsigned>(s[q] - '0');
            num = num * base + digit;
            if (num > 0x10ffff) {
                num = 0x110000;  // saturate: too large -> U+FFFD
                break;
            }
        }
        i = (p < n && s[p] == ';') ? p + 1 : p;
        uint64_t cp = num;
        if (cp == 0) {
            append_utf8(out, 0xfffd);
        } else if (cp == 0x0d) {
            out += '\r';
        } else if (cp >= 0x80 && cp <= 0x9f) {
            append_utf8(out, kC1Replacements[cp - 0x80]);
        } else if ((cp >= 0xd800 && cp <= 0xdfff) || cp > 0x10ffff) {
            append_utf8(out, 0xfffd);
        } else if (is_invalid_codepoint(cp)) {
            // dropped
        } else {
            append_utf8(out, static_cast<uint32_t>(cp));
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// Regexes (reference patterns verbatim; ASCII class approximation documented)
// ---------------------------------------------------------------------------

const std::regex & one_per_row_re() {
    static const std::regex re(
        "\\bone\\s+(?:[\\w-]+\\s+){0,5}per\\s+(?:[\\w-]+\\s+){0,5}row\\b",
        std::regex_constants::icase);
    return re;
}

const std::regex & negation_re() {
    static const std::regex re("\\b(?:not|never|multiple|two|three)\\b|don't",
                               std::regex_constants::icase);
    return re;
}

// Reference gate: re.search("<table(?:\s|>)", source, re.IGNORECASE). Hand-written
// scanner because Python's \s also matches the Unicode whitespace set that
// py_space_len already models (std::regex \s would not).
bool has_table_tag(const std::string & source) {
    const size_t n = source.size();
    for (size_t i = 0; i + 7 <= n; ++i) {
        if (source[i] != '<') {
            continue;
        }
        if ((static_cast<unsigned char>(source[i + 1]) | 0x20) != 't' ||
            (static_cast<unsigned char>(source[i + 2]) | 0x20) != 'a' ||
            (static_cast<unsigned char>(source[i + 3]) | 0x20) != 'b' ||
            (static_cast<unsigned char>(source[i + 4]) | 0x20) != 'l' ||
            (static_cast<unsigned char>(source[i + 5]) | 0x20) != 'e') {
            continue;
        }
        const size_t p = i + 6;
        if (source[p] == '>' || py_space_len(source, p) > 0) {
            return true;
        }
    }
    return false;
}

const std::regex & digit_re() {
    static const std::regex re("\\d");
    return re;
}

bool regex_search(const std::string & s, const std::regex & re) {
    return std::regex_search(s.begin(), s.end(), re);
}

// ---------------------------------------------------------------------------
// csv reader (strict=True) - replay of csv.reader(io.StringIO(source),
// delimiter=d, strict=True) line semantics, verified probe-by-probe against
// CPython 3.10: lines split on '\n' only; a '\r' that ends a line or precedes
// the line's '\n' is absorbed, any other unquoted '\r' is an error; quoted
// fields keep '\r'/'\n' literal and survive line breaks; an empty line yields
// an empty row; EOF inside a quote is an error; a pending unterminated line
// flushes as a final row.
// ---------------------------------------------------------------------------

struct csv_error {};

std::vector<std::vector<std::string>> csv_reader(const std::string & source, char delimiter) {
    std::vector<std::vector<std::string>> rows;
    std::vector<std::string> row;
    std::string field;
    enum class state_t { START, FIELD, QUOTED, CLOSED } state = state_t::START;
    bool line_has_content = false;
    const size_t n = source.size();
    size_t i = 0;

    auto end_row = [&]() {
        if (!line_has_content) {
            rows.push_back({});
        } else {
            row.push_back(field);
            rows.push_back(row);
            row.clear();
        }
        field.clear();
        state = state_t::START;
        line_has_content = false;
    };

    while (i < n) {
        char c = source[i];
        if (state == state_t::QUOTED) {
            if (c == '"') {
                if (i + 1 < n && source[i + 1] == '"') {
                    field += '"';
                    i += 2;
                    continue;
                }
                state = state_t::CLOSED;
                ++i;
                continue;
            }
            field += c;
            line_has_content = true;
            ++i;
            continue;
        }
        if (state == state_t::CLOSED) {
            if (c == delimiter) {
                row.push_back(field);
                field.clear();
                state = state_t::START;
                line_has_content = true;
                ++i;
                continue;
            }
            if (c == '\n') {
                end_row();
                ++i;
                continue;
            }
            if (c == '\r') {
                if (i + 1 < n && source[i + 1] == '\n') {
                    end_row();
                    i += 2;
                    continue;
                }
                if (i + 1 == n) {
                    end_row();
                    ++i;
                    continue;
                }
                throw csv_error{};
            }
            throw csv_error{};  // "',' expected after '\"'"
        }
        // START or FIELD (unquoted)
        if (state == state_t::START && c == '"') {
            state = state_t::QUOTED;
            line_has_content = true;
            ++i;
            continue;
        }
        if (c == delimiter) {
            row.push_back(field);
            field.clear();
            state = state_t::START;
            line_has_content = true;
            ++i;
            continue;
        }
        if (c == '\n') {
            end_row();
            ++i;
            continue;
        }
        if (c == '\r') {
            if (i + 1 < n && source[i + 1] == '\n') {
                end_row();
                i += 2;
                continue;
            }
            if (i + 1 == n) {
                end_row();
                ++i;
                continue;
            }
            throw csv_error{};  // "new-line character seen in unquoted field"
        }
        field += c;
        if (state == state_t::START) {
            state = state_t::FIELD;
        }
        line_has_content = true;
        ++i;
    }
    if (state == state_t::QUOTED) {
        throw csv_error{};  // "unexpected end of data"
    }
    if (line_has_content) {
        row.push_back(field);
        rows.push_back(row);
    }
    return rows;
}

// ---------------------------------------------------------------------------
// HTML tokenizer: faithful replay of html.parser.HTMLParser(convert_charrefs
// =False) for table_rows' single feed()+close() flow. The _Table state
// machine and the tag/attr scanners mirror the reference implementations
// (goahead, parse_starttag, check_for_whole_start_tag, parse_endtag,
// parse_comment, parse_pi, parse_html_declaration, parse_marked_section,
// parse_bogus_comment, tagfind/attrfind/locatestarttagend/endtagfind).
// ---------------------------------------------------------------------------

// Mirrors the AssertionError paths table_rows catches.
struct html_error {};

using attr_list = std::vector<std::pair<std::string, std::optional<std::string>>>;

class html_table_parser {
  public:
    // _Table state (reference: class _Table).
    int tables = 0;
    int depth = 0;
    bool closed = false;
    bool row_header = false;
    bool in_cell = false;
    bool ambiguous = false;
    std::vector<std::set<std::string>> rows;

    void feed(const std::string & src) {
        rawdata = src;
        goahead(false);
    }

    void close_parsed() { goahead(true); }

  private:
    std::string rawdata;
    bool cdata_mode = false;
    std::string cdata_elem;

    // --- event handlers (_Table overrides) ---

    void handle_starttag(const std::string & tag, const attr_list & attrs) {
        if (in_cell && (tag == "br" || tag == "div" || tag == "p" || tag == "ul" ||
                        tag == "ol" || tag == "li" || tag == "table")) {
            ambiguous = true;
        }
        if (tag == "table") {
            ++tables;
            ++depth;
        }
        if (depth == 1) {
            if (tag == "tr") {
                rows.push_back(std::set<std::string>());
            } else if ((tag == "td" || tag == "th") && !rows.empty()) {
                in_cell = true;
                for (const auto & a : attrs) {
                    if ((a.first == "rowspan" || a.first == "colspan") &&
                        a.second != std::optional<std::string>("1")) {
                        ambiguous = true;
                    }
                }
                rows.back().insert(tag);
                if (rows.size() == 1) {
                    // dict(attrs).get("scope") or "" - last occurrence wins.
                    std::optional<std::string> scope;
                    for (const auto & a : attrs) {
                        if (a.first == "scope") {
                            scope = a.second;
                        }
                    }
                    std::string s = scope.value_or("");
                    std::string folded = lower_ascii(s);
                    if (folded == "row" || folded == "rowgroup") {
                        row_header = true;
                    }
                }
            }
        }
    }

    void handle_endtag(const std::string & tag) {
        if (tag == "td" || tag == "th") {
            in_cell = false;
        }
        if (tag == "table") {
            --depth;
            closed = depth == 0;
        }
    }

    void handle_data(const std::string & data) {
        if (!in_cell) {
            return;
        }
        int count = 0;
        for (const std::string & line : py_splitlines(data)) {
            if (!py_strip(line).empty()) {
                ++count;
                if (count > 1) {
                    ambiguous = true;
                    return;
                }
            }
        }
    }

    // --- cdata mode ---

    void set_cdata_mode(const std::string & elem) {
        cdata_mode = true;
        cdata_elem = lower_ascii(elem);
    }

    void clear_cdata_mode() {
        cdata_mode = false;
        cdata_elem.clear();
    }

    // interesting.search() equivalents. Returns false when no match.
    bool interesting_search(size_t i, size_t & j) {
        if (cdata_mode) {
            // </\s*elem\s*> case-insensitive, leftmost match.
            for (size_t p = i; p + 1 < rawdata.size(); ++p) {
                if (rawdata[p] != '<' || rawdata[p + 1] != '/') {
                    continue;
                }
                size_t q = skip_space(rawdata, p + 2);
                if (q + cdata_elem.size() > rawdata.size()) {
                    continue;
                }
                bool ok = true;
                for (size_t k = 0; k < cdata_elem.size(); ++k) {
                    char a = rawdata[q + k];
                    if (a >= 'A' && a <= 'Z') {
                        a = static_cast<char>(a - 'A' + 'a');
                    }
                    if (a != cdata_elem[k]) {
                        ok = false;
                        break;
                    }
                }
                if (!ok) {
                    continue;
                }
                size_t r = skip_space(rawdata, q + cdata_elem.size());
                if (r < rawdata.size() && rawdata[r] == '>') {
                    j = p;
                    return true;
                }
            }
            return false;
        }
        size_t p = rawdata.find_first_of("&<", i);
        if (p == std::string::npos) {
            return false;
        }
        j = p;
        return true;
    }

    // --- goahead (reference: HTMLParser.goahead, convert_charrefs=False) ---

    void goahead(bool end) {
        size_t i = 0;
        const size_t n = rawdata.size();
        while (i < n) {
            size_t j = 0;
            bool found = interesting_search(i, j);
            if (!found) {
                if (cdata_mode) {
                    break;
                }
                j = n;
            }
            if (i < j) {
                handle_data(rawdata.substr(i, j - i));
            }
            i = j;  // updatepos(i, j) returns j
            if (i == n) {
                break;
            }
            if (rawdata[i] == '<') {
                int k;
                if (i + 1 < n && is_ascii_alpha(rawdata[i + 1])) {
                    k = parse_starttag(i);
                } else if (starts_with_at(rawdata, i, "</")) {
                    k = parse_endtag(i);
                } else if (starts_with_at(rawdata, i, "<!--")) {
                    k = parse_comment(i);
                } else if (starts_with_at(rawdata, i, "<?")) {
                    k = parse_pi(i);
                } else if (starts_with_at(rawdata, i, "<!")) {
                    k = parse_html_declaration(i);
                } else if (i + 1 < n) {
                    handle_data("<");
                    k = static_cast<int>(i + 1);
                } else {
                    break;
                }
                if (k < 0) {
                    if (!end) {
                        break;
                    }
                    size_t gt = rawdata.find('>', i + 1);
                    size_t kk;
                    if (gt != std::string::npos) {
                        kk = gt + 1;
                    } else {
                        size_t lt = rawdata.find('<', i + 1);
                        kk = (lt == std::string::npos) ? i + 1 : lt;
                    }
                    handle_data(rawdata.substr(i, kk - i));
                    k = static_cast<int>(kk);
                }
                i = static_cast<size_t>(k);
            } else {
                // rawdata[i] == '&'
                if (starts_with_at(rawdata, i, "&#")) {
                    size_t k = 0;
                    if (charref_match(i, k)) {
                        if (rawdata[k - 1] != ';') {
                            --k;
                        }
                        i = k;
                        continue;
                    }
                    if (rawdata.find(';', i) != std::string::npos) {
                        handle_data(rawdata.substr(i, 2));
                        i += 2;
                    }
                    break;
                }
                size_t k = 0;
                if (entityref_match(i, k)) {
                    if (rawdata[k - 1] != ';') {
                        --k;
                    }
                    i = k;
                    continue;
                }
                if (i + 1 < n && (is_ascii_alpha(rawdata[i + 1]) || rawdata[i + 1] == '#')) {
                    // incomplete: &[a-zA-Z#]; the group equals the remainder
                    // only when the remainder is exactly these 2 chars.
                    if (end && i + 2 >= n) {
                        i = i + 1;
                    }
                    break;
                }
                if (i + 1 < n) {
                    handle_data("&");
                    i += 1;
                } else {
                    break;
                }
            }
        }
        if (end && i < n && !cdata_mode) {
            handle_data(rawdata.substr(i));
            i = n;
        }
        rawdata = rawdata.substr(i);
    }

    // charref: &#(?:[0-9]+|[xX][0-9a-fA-F]+)[^0-9a-fA-F] (match at i).
    bool charref_match(size_t i, size_t & k_out) {
        const size_t n = rawdata.size();
        size_t p = i + 2;
        bool hexv = false;
        if (p < n && (rawdata[p] == 'x' || rawdata[p] == 'X')) {
            hexv = true;
            ++p;
        }
        size_t dstart = p;
        while (p < n && (hexv ? is_hex_digit(rawdata[p]) : is_ascii_digit(rawdata[p]))) {
            ++p;
        }
        if (p == dstart) {
            return false;
        }
        if (p >= n) {
            return false;  // boundary character required
        }
        if (is_hex_digit(rawdata[p])) {
            return false;  // [^0-9a-fA-F]
        }
        k_out = p + 1;
        return true;
    }

    // entityref: &([a-zA-Z][-.a-zA-Z0-9]*)[^a-zA-Z0-9] (match at i).
    bool entityref_match(size_t i, size_t & k_out) {
        const size_t n = rawdata.size();
        size_t p = i + 1;
        if (p >= n || !is_ascii_alpha(rawdata[p])) {
            return false;
        }
        ++p;
        while (p < n && (rawdata[p] == '-' || rawdata[p] == '.' || is_ascii_alnum(rawdata[p]))) {
            ++p;
        }
        if (p >= n) {
            return false;
        }
        k_out = p + 1;
        return true;
    }

    // Tag-name stop set for [^\t\n\r\f />\x00] classes.
    static bool is_tag_name_stop(char c) {
        return c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == ' ' || c == '/' ||
               c == '>' || c == '\0';
    }

    // (?:\s|/(?!>))* trailing consumption shared by tagfind/attrfind.
    size_t consume_tag_trailing(size_t p) const {
        while (p < rawdata.size()) {
            size_t l = py_space_len(rawdata, p);
            if (l) {
                p += l;
                continue;
            }
            if (rawdata[p] == '/' && !(p + 1 < rawdata.size() && rawdata[p + 1] == '>')) {
                ++p;
                continue;
            }
            break;
        }
        return p;
    }

    // tagfind_tolerant at pos: ([a-zA-Z][^\t\n\r\f />\x00]*)(?:\s|/(?!>))*
    bool tagfind_scan(size_t pos, std::string & name, size_t & end_out) {
        if (pos >= rawdata.size() || !is_ascii_alpha(rawdata[pos])) {
            return false;
        }
        size_t p = pos + 1;
        while (p < rawdata.size() && !is_tag_name_stop(rawdata[p])) {
            ++p;
        }
        name = rawdata.substr(pos, p - pos);
        end_out = consume_tag_trailing(p);
        return true;
    }

    struct attr_scan_result {
        std::string name;
        bool rest_matched = false;      // the value-indicator group matched
        std::optional<std::string> value;  // group(3): quoted token incl. quotes, or bare
        size_t end = 0;
    };

    // attrfind_tolerant at k:
    // ((?<=[\'"\s/])[^\s/>][^\s/=>]*)(\s*=+\s*('[^']*'|"[^"]*"|(?![\'"])[^>\s]*))?(?:\s|/(?!>))*
    std::optional<attr_scan_result> attrfind_scan(size_t k) {
        const size_t n = rawdata.size();
        if (k == 0 || k >= n) {
            return std::nullopt;
        }
        char prev = rawdata[k - 1];
        if (!(prev == '"' || prev == '\'' || prev == '/' || py_space_len(rawdata, k - 1) > 0)) {
            return std::nullopt;
        }
        char c0 = rawdata[k];
        if (c0 == '/' || c0 == '>' || py_space_len(rawdata, k) > 0) {
            return std::nullopt;
        }
        size_t p = k + 1;
        while (p < n && rawdata[p] != '/' && rawdata[p] != '>' && rawdata[p] != '=' &&
               py_space_len(rawdata, p) == 0) {
            ++p;
        }
        attr_scan_result r;
        r.name = rawdata.substr(k, p - k);
        // Optional value indicator: \s*=+\s*(quoted | bare), then \s*.
        size_t v = skip_space(rawdata, p);
        if (v < n && rawdata[v] == '=') {
            while (v < n && rawdata[v] == '=') {
                ++v;
            }
            v = skip_space(rawdata, v);
            bool value_ok = false;
            if (v < n) {
                char q = rawdata[v];
                if (q == '\'' || q == '"') {
                    size_t close = rawdata.find(q, v + 1);
                    if (close != std::string::npos) {
                        r.value = rawdata.substr(v, close - v + 1);  // incl. quotes
                        p = close + 1;
                        value_ok = true;
                    }
                    // unterminated: the whole value group fails -> name-only attr
                } else {
                    size_t b = v;
                    while (b < n && rawdata[b] != '>' && py_space_len(rawdata, b) == 0) {
                        ++b;
                    }
                    r.value = rawdata.substr(v, b - v);  // bare, may be empty
                    p = b;
                    value_ok = true;
                }
            } else {
                // bare empty at buffer end
                r.value = std::string();
                p = v;
                value_ok = true;
            }
            if (value_ok) {
                r.rest_matched = true;
                p = skip_space(rawdata, p);
            }
        }
        r.end = consume_tag_trailing(p);
        return r;
    }

    // locatestarttagend_tolerant scanner + check_for_whole_start_tag tail.
    int check_for_whole_start_tag(size_t i) {
        const size_t n = rawdata.size();
        size_t j = i;
        // Caller guaranteed starttagopen: '<' + letter at i.
        j = i + 2;
        while (j < n && !is_tag_name_stop(rawdata[j])) {
            ++j;
        }
        // (?:[\s/]* (?:attribute)* )? then trailing \s*
        while (j < n && (py_space_len(rawdata, j) > 0 || rawdata[j] == '/')) {
            size_t l = py_space_len(rawdata, j);
            j += l ? l : 1;
        }
        for (;;) {
            if (j >= n) {
                break;
            }
            char prev = rawdata[j - 1];
            if (!(prev == '"' || prev == '\'' || prev == '/' || py_space_len(rawdata, j - 1) > 0)) {
                break;  // lookbehind fails -> attribute group ends
            }
            char c0 = rawdata[j];
            if (c0 == '/' || c0 == '>' || py_space_len(rawdata, j) > 0) {
                break;
            }
            // attribute name: [^\s/>][^\s/=>]*
            ++j;
            while (j < n && rawdata[j] != '/' && rawdata[j] != '>' && rawdata[j] != '=' &&
                   py_space_len(rawdata, j) == 0) {
                ++j;
            }
            // optional value indicator \s*=+\s*(alt)\s*
            size_t v = skip_space(rawdata, j);
            if (v < n && rawdata[v] == '=') {
                while (v < n && rawdata[v] == '=') {
                    ++v;
                }
                v = skip_space(rawdata, v);
                if (v < n) {
                    char q = rawdata[v];
                    if (q == '\'' || q == '"') {
                        size_t close = rawdata.find(q, v + 1);
                        if (close != std::string::npos) {
                            j = close + 1;
                            j = skip_space(rawdata, j);
                        }
                        // unterminated quote: value group fails, j stays at name end
                    } else {
                        size_t b = v;
                        while (b < n && rawdata[b] != '>' && py_space_len(rawdata, b) == 0) {
                            ++b;
                        }
                        j = b;
                    }
                } else {
                    j = v;  // bare empty at end
                }
            }
            // attribute trailing (?:\s|/(?!>))*
            j = consume_tag_trailing(j);
        }
        while (j < n && py_space_len(rawdata, j) > 0) {
            size_t l = py_space_len(rawdata, j);
            j += l;
        }
        // check_for_whole_start_tag next-character logic.
        if (j >= n) {
            return -1;  // end of input
        }
        char next = rawdata[j];
        if (next == '>') {
            return static_cast<int>(j + 1);
        }
        if (next == '/') {
            if (starts_with_at(rawdata, j, "/>")) {
                return static_cast<int>(j + 2);
            }
            return -1;  // buffer boundary
        }
        if (is_ascii_alpha(next) || next == '=') {
            return -1;
        }
        if (j > i) {
            return static_cast<int>(j);
        }
        return static_cast<int>(i + 1);
    }

    int parse_starttag(size_t i) {
        int endpos = check_for_whole_start_tag(i);
        if (endpos < 0) {
            return endpos;
        }
        const size_t endpos_u = static_cast<size_t>(endpos);
        std::string tag;
        size_t k = 0;
        if (!tagfind_scan(i + 1, tag, k)) {
            throw html_error{};  // assert match - unreachable via goahead dispatch
        }
        tag = lower_ascii(tag);
        attr_list attrs;
        while (k < endpos_u) {
            auto m = attrfind_scan(k);
            if (!m) {
                break;
            }
            std::optional<std::string> value = m->value;
            if (!m->rest_matched) {
                value = std::nullopt;
            } else if (value && value->size() >= 1) {
                char f = value->front();
                char l = value->back();
                if ((f == '\'' && l == '\'') || (f == '"' && l == '"')) {
                    value = value->substr(1, value->size() - 2);
                }
            }
            if (value && !value->empty()) {
                value = html_unescape_numeric(*value);
            }
            attrs.emplace_back(lower_ascii(m->name), std::move(value));
            k = m->end;
        }
        std::string end = py_strip(rawdata.substr(k, endpos_u - k));
        if (end != ">" && end != "/>") {
            handle_data(rawdata.substr(i, endpos_u - i));
            return static_cast<int>(endpos_u);
        }
        if (end.size() >= 2 && end.compare(end.size() - 2, 2, "/>") == 0) {
            // handle_startendtag: start + end.
            handle_starttag(tag, attrs);
            handle_endtag(tag);
        } else {
            handle_starttag(tag, attrs);
            if (tag == "script" || tag == "style") {
                set_cdata_mode(tag);
            }
        }
        return static_cast<int>(endpos_u);
    }

    // endtagfind at i: </\s*([a-zA-Z][-.a-zA-Z0-9:_]*)\s*>
    bool endtagfind_match(size_t i, std::string & elem_out) {
        const size_t n = rawdata.size();
        size_t p = skip_space(rawdata, i + 2);
        if (p >= n || !is_ascii_alpha(rawdata[p])) {
            return false;
        }
        size_t start = p;
        ++p;
        while (p < n && (rawdata[p] == '-' || rawdata[p] == '.' || rawdata[p] == ':' ||
                         rawdata[p] == '_' || is_ascii_alnum(rawdata[p]))) {
            ++p;
        }
        elem_out = rawdata.substr(start, p - start);
        p = skip_space(rawdata, p);
        return p < n && rawdata[p] == '>';
    }

    int parse_endtag(size_t i) {
        const size_t gt = rawdata.find('>', i + 1);
        if (gt == std::string::npos) {
            return -1;
        }
        const size_t gtpos = gt + 1;
        std::string elem;
        if (endtagfind_match(i, elem)) {
            std::string e = lower_ascii(elem);
            if (cdata_mode && e != cdata_elem) {
                handle_data(rawdata.substr(i, gtpos - i));
                return static_cast<int>(gtpos);
            }
            handle_endtag(e);
            clear_cdata_mode();
            return static_cast<int>(gtpos);
        }
        if (cdata_mode) {
            handle_data(rawdata.substr(i, gtpos - i));
            return static_cast<int>(gtpos);
        }
        std::string tagname;
        size_t nm_end = 0;
        if (!tagfind_scan(i + 2, tagname, nm_end)) {
            if (starts_with_at(rawdata, i, "</>")) {
                return static_cast<int>(i + 3);
            }
            return parse_bogus_comment(i);
        }
        size_t g2 = rawdata.find('>', nm_end);
        if (g2 == std::string::npos) {
            g2 = gt;  // argued unreachable; keep the scan bounded
        }
        handle_endtag(lower_ascii(tagname));
        return static_cast<int>(g2 + 1);
    }

    // parse_comment: <!-- ... --\s*>
    int parse_comment(size_t i) {
        size_t q = i + 4;
        while (true) {
            q = rawdata.find("--", q);
            if (q == std::string::npos) {
                return -1;
            }
            size_t r = skip_space(rawdata, q + 2);
            if (r < rawdata.size() && rawdata[r] == '>') {
                return static_cast<int>(r + 1);
            }
            ++q;
        }
    }

    // parse_pi: <? ... >
    int parse_pi(size_t i) {
        size_t g = rawdata.find('>', i + 2);
        if (g == std::string::npos) {
            return -1;
        }
        return static_cast<int>(g + 1);  // handle_pi is a no-op
    }

    // parse_bogus_comment: <! ... > / </ ... >
    int parse_bogus_comment(size_t i) {
        size_t pos = rawdata.find('>', i + 2);
        if (pos == std::string::npos) {
            return -1;
        }
        return static_cast<int>(pos + 1);  // handle_comment is a no-op
    }

    // parse_html_declaration: <![... / <!doctype... / bogus comment.
    int parse_html_declaration(size_t i) {
        if (starts_with_at(rawdata, i, "<![")) {
            return parse_marked_section(i);
        }
        if (starts_with_at_ci(rawdata, i, "<!doctype")) {
            size_t g = rawdata.find('>', i + 9);
            if (g == std::string::npos) {
                return -1;
            }
            return static_cast<int>(g + 1);  // handle_decl is a no-op
        }
        return parse_bogus_comment(i);
    }

    // parse_marked_section: <![name ... ]]> (or ]> for MS Office keywords).
    int parse_marked_section(size_t i) {
        const size_t n = rawdata.size();
        size_t p = i + 3;
        if (p >= n) {
            return -1;  // _scan_name: i == n -> (None, -1)
        }
        if (!is_ascii_alpha(rawdata[p])) {
            throw html_error{};  // _scan_name AssertionError
        }
        size_t start = p;
        ++p;
        while (p < n && (rawdata[p] == '-' || rawdata[p] == '_' || rawdata[p] == '.' ||
                         is_ascii_alnum(rawdata[p]))) {
            ++p;
        }
        size_t match_end = skip_space(rawdata, p);
        std::string name = lower_ascii(py_strip(rawdata.substr(start, match_end - start)));
        if (match_end == n) {
            return -1;  // end of buffer
        }
        bool ms_office = false;
        if (name == "temp" || name == "cdata" || name == "ignore" || name == "include" ||
            name == "rcdata") {
            // _markedsectionclose: ]\s*]\s*>
        } else if (name == "if" || name == "else" || name == "endif") {
            ms_office = true;  // _msmarkedsectionclose: ]\s*>
        } else {
            throw html_error{};  // unknown status keyword AssertionError
        }
        for (size_t q = i + 3; q < n; ++q) {
            if (rawdata[q] != ']') {
                continue;
            }
            size_t r = q + 1;
            r = skip_space(rawdata, r);
            if (!ms_office) {
                if (r >= n || rawdata[r] != ']') {
                    continue;
                }
                r = skip_space(rawdata, r + 1);
            }
            if (r < n && rawdata[r] == '>') {
                return static_cast<int>(r + 1);
            }
        }
        return -1;
    }
};

}  // namespace

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

std::optional<int> source_rows_table_rows(const std::string & source) {
    if (has_table_tag(source)) {
        html_table_parser parser;
        try {
            parser.feed(source);
            parser.close_parsed();
        } catch (const html_error &) {
            return std::nullopt;
        }
        if (parser.tables != 1 || !parser.closed || parser.depth != 0 || parser.rows.empty() ||
            parser.rows[0] != (std::set<std::string> {"th"}) || parser.row_header ||
            parser.ambiguous) {
            return std::nullopt;
        }
        return static_cast<int>(parser.rows.size()) - 1;
    }
    std::vector<std::string> lines = py_splitlines(source);
    if (lines.size() < 2) {
        return std::nullopt;
    }
    const char delimiters[] = {',', '\t', ';', '|'};
    for (char delimiter : delimiters) {
        if (lines[0].find(delimiter) == std::string::npos) {
            continue;
        }
        std::vector<std::vector<std::string>> rows;
        try {
            rows = csv_reader(source, delimiter);
        } catch (const csv_error &) {
            continue;
        }
        if (rows.empty() || rows[0].size() < 2) {
            continue;
        }
        bool bad = false;
        for (const auto & row : rows) {
            if (row.empty() || row.size() != rows[0].size()) {
                bad = true;
                break;
            }
        }
        if (bad) {
            continue;
        }
        for (const auto & cell : rows[0]) {
            if (py_strip(cell).empty() || regex_search(cell, digit_re())) {
                bad = true;
                break;
            }
        }
        if (bad) {
            continue;
        }
        bool any_digit = false;
        for (size_t r = 1; r < rows.size() && !any_digit; ++r) {
            for (const auto & cell : rows[r]) {
                if (regex_search(cell, digit_re())) {
                    any_digit = true;
                    break;
                }
            }
        }
        if (!any_digit) {
            continue;
        }
        return static_cast<int>(rows.size()) - 1;
    }
    return std::nullopt;
}

json source_rows_list_bounds(const std::string & source, const json & fields, bool has_images) {
    if (has_images) {
        return json::object();
    }
    std::vector<std::string> parents;
    if (fields.is_object()) {
        for (const auto & [name, spec] : fields.items()) {
            if (!spec.is_object()) {
                throw std::invalid_argument("field spec must be an object");
            }
            std::string instructions;
            if (spec.contains("instructions")) {
                const json & v = spec.at("instructions");
                if (!v.is_string()) {
                    throw std::invalid_argument("instructions must be a string");
                }
                instructions = v.get<std::string>();
            }
            bool is_list = spec.contains("type") && spec.at("type").is_string() &&
                           spec.at("type").get<std::string>() == "list";
            bool items_ok = false;
            if (spec.contains("items") && spec.at("items").is_string()) {
                std::string items = spec.at("items").get<std::string>();
                items_ok = (items == "text" || items == "number");
            }
            bool knowledge_set = spec.contains("knowledge") && py_truthy(spec.at("knowledge"));
            if (is_list && items_ok && !knowledge_set &&
                regex_search(instructions, one_per_row_re()) &&
                !regex_search(instructions, negation_re())) {
                parents.push_back(name);
            }
        }
    }
    if (parents.empty()) {
        return json::object();
    }
    std::optional<int> count = source_rows_table_rows(source);
    if (!count) {
        return json::object();
    }
    json out = json::object();
    for (const std::string & name : parents) {
        out[name] = *count;
    }
    return out;
}

std::string source_rows_list_item_name(const std::string & parent, int index) {
    std::string suffix = ".item" + std::to_string(index);
    if (parent.size() + suffix.size() <= 64) {
        return parent + suffix;
    }
    std::string digest = hash_sha256_hex(parent.data(), parent.size()).substr(0, 8);
    // parent[: 64 - len(suffix) - 9] with Python slice semantics for a
    // negative bound (pathological long suffixes only).
    long keep = 64L - static_cast<long>(suffix.size()) - 9L;
    std::string head;
    if (keep >= 0) {
        head = parent.substr(0, std::min(static_cast<size_t>(keep), parent.size()));
    } else {
        size_t drop = std::min(static_cast<size_t>(-keep), parent.size());
        head = parent.substr(0, parent.size() - drop);
    }
    return head + "_" + digest + suffix;
}

json source_rows_bounded_predictions(
    const json & predictions, const json & fields, const json & bounds,
    const std::function<std::string(const std::string &, int)> & item_name) {
    if (!bounds.is_object() || bounds.empty()) {
        return predictions;
    }
    json result = predictions;
    for (const auto & [parent, count] : bounds.items()) {
        if (!count.is_number_integer()) {
            throw std::invalid_argument("bounds values must be integers");
        }
        std::string name = item_name(parent, count.get<int>() + 1);
        if (!fields.contains(name) || !result.contains(name)) {
            continue;
        }
        const json & previous = result.at(name);
        if (!previous.is_object()) {
            throw std::invalid_argument("prediction must be an object");
        }
        bool value_null = !previous.contains("value") || previous.at("value").is_null();
        bool valid = previous.contains("valid") ? py_truthy(previous.at("valid")) : true;
        if (value_null && valid) {
            continue;
        }
        json updated = previous;  // {**previous}
        updated["value"] = nullptr;
        updated["valid"] = true;
        updated["complete"] = true;
        updated["span"] = nullptr;
        updated["confidence"] = 1.0;
        updated["log_probability"] = 0.0;
        updated["confidence_method"] = "source_structure";
        updated["grounding_method"] = "source_row_bound";
        result[name] = updated;
    }
    return result;
}
