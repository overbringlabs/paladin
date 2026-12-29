#include "server-source-dates.h"

#include <algorithm>
#include <cstdio>
#include <map>
#include <regex>
#include <stdexcept>

namespace {

// ------------------------------------------------------------------ constants

// _MONTHS (reference source_dates.py:11-36).
const std::map<std::string, int> & month_numbers() {
    static const std::map<std::string, int> months = {
        {"jan", 1},     {"january", 1},     {"feb", 2},     {"february", 2},
        {"mar", 3},     {"march", 3},       {"apr", 4},     {"april", 4},
        {"may", 5},     {"jun", 6},         {"june", 6},    {"jul", 7},
        {"july", 7},    {"aug", 8},         {"august", 8},  {"sep", 9},
        {"sept", 9},    {"september", 9},   {"oct", 10},    {"october", 10},
        {"nov", 11},    {"november", 11},   {"dec", 12},    {"december", 12},
    };
    return months;
}

// _MONTH alternation: the reference sorts the dict stable-by-length descending
// (longest names first), which is the exact order below.
const char * const MONTH_ALT =
    "september|february|november|december|january|october|august|march|"
    "april|june|july|sept|jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec";

// ------------------------------------------------------------------ regexes
//
// ECMAScript conversions of the reference patterns. Everything is verbatim
// except: (?<!...) lookbehinds are removed and enforced by post-match byte
// checks (named_bounds_ok / numeric_bounds_ok), and named groups became the
// positional groups numbered below.

struct date_patterns {
    // (?<!\w)(?:the\s+)?(1:day)(2:ordinal)?\s+(?:(?:day\s+)?of\s+)?(3:month),?\s+(4:year)(?!\w)
    std::regex dmy;
    // (?<!\w)(1:month)\s+(?:the\s+)?(2:day)(3:ordinal)?,?\s+(4:year)(?!\w)
    std::regex mdy;
    // (?<![\w./-])(1:year)(2:sep)(3:month)\2(4:day)(?!(?:[\w/-]|\.\w))
    std::regex ymd;
    // (?<![\w./-])(1:first)(2:sep)(3:second)\2(4:year)(?!(?:[\w/-]|\.\w))
    std::regex numeric;
    // instruction screens; every \b-constrained alternative starts and ends
    // with an ASCII word character (see search_instructions).
    std::regex derived;
    std::regex relative;
    std::regex reading;
    std::regex expression;
    std::regex calendar;

    date_patterns()
        : dmy(std::string("(?:the\\s+)?(\\d{1,2})(st|nd|rd|th)?\\s+(?:(?:day\\s+)?of\\s+)?((?:")
                  + MONTH_ALT
                  + ")\\.?),?\\s+(\\d{4})(?!\\w)",
              std::regex::icase),
          mdy(std::string("((?:") + MONTH_ALT
                  + ")\\.?)\\s+(?:the\\s+)?(\\d{1,2})(st|nd|rd|th)?,?\\s+(\\d{4})(?!\\w)",
              std::regex::icase),
          ymd(R"RE((\d{4})([-/.])(\d{1,2})\2(\d{1,2})(?!(?:[\w/-]|\.\w)))RE"),
          numeric(R"RE((\d{1,2})([-/.])(\d{1,2})\2(\d{4})(?!(?:[\w/-]|\.\w)))RE"),
          derived(R"RE(\b(?:calculat\w*|comput\w*|deriv\w*|infer\w*|after|before|ago|next|previous|following|prior|add|subtract|plus|minus|earlier|later|offset|duration|anniversar\w*|turns?)\b|\b(?:first|last)\s+day\s+of\b|\bnet\s*\d+\b)RE",
                  std::regex::icase),
          relative(R"RE(\b(?:today|tomorrow|yesterday|now)\b|\bcurrent\s+(?:calendar\s+)?date\b|\bbusiness\s+days?\b|\b(?:days?|weeks?|months?|years?)\s+from\b|\b(?:this|last)\s+(?:week|month|year)\b|\b(?:in|within)\s+(?:\d+|[a-z]+(?:[\s-]+[a-z]+){0,2})\s+(?:business\s+)?(?:days?|weeks?|months?|years?)\b)RE",
                   std::regex::icase),
          reading(R"RE(\b(?:dates?|dated|calendar\s+day|printed|explicit(?:ly)?|stated|shown|recorded|written|literal|verbatim)\b)RE",
                  std::regex::icase),
          expression(R"RE(\b(?:value\s+(?:of|for)|evaluat\w*|expression|formula|variable|constant|function|code)\b)RE",
                     std::regex::icase),
          calendar(R"RE(\b(?:add|sub(?:tract)?|plus|minus|offset|shift|set)[_]?(?:business[_]?)?(?:days?|weeks?|months?|years?)\s*\(|\b(?:date_?(?:add|sub|diff)|timedelta|relativedelta|DateOffset|EDATE|EOMONTH|WORKDAY)\s*\(|\.\s*(?:set(?:UTC)?(?:Date|Month|FullYear)|add|subtract)\s*\(|\binterval\s+(?:['"]|\d)|\b(?:date|datetime)(?:\s*\.\s*\w+)?\s*\([^;\n]*\)\s*[+-])RE",
                   std::regex::icase) {}
};

const date_patterns & patterns() {
    static const date_patterns p;
    return p;
}

// ------------------------------------------------------------------ byte helpers

// ASCII \w exactly; any byte >= 0x80 counts as a word character (the Unicode
// approximation documented in the header).
bool is_word_byte(char c) {
    const unsigned char u = static_cast<unsigned char>(c);
    return u >= 0x80
        || (u >= '0' && u <= '9')
        || (u >= 'A' && u <= 'Z')
        || (u >= 'a' && u <= 'z')
        || u == '_';
}

std::string fold_ascii(const std::string & s) {
    std::string out;
    out.reserve(s.size());
    for (const char c : s) {
        out += (c >= 'A' && c <= 'Z') ? static_cast<char>(c + 32) : c;
    }
    return out;
}

// Instruction-pattern search with Python-Unicode \b emulation: the ASCII regex
// \b catches ASCII word characters; the edge post-checks reject >= 0x80 bytes
// (header approximation note). A boundary rejection advances one byte from the
// match start, exactly like the Python engine retrying the next start
// position. `dot_alternative_unchecked`: _CALENDAR_EXPRESSION alternative 3
// starts with '.', which carries no \b constraint; such matches skip the
// leading check.
bool search_instructions(const std::regex & re, const std::string & text,
                         bool leading, bool trailing,
                         bool dot_alternative_unchecked = false) {
    size_t i = 0;
    std::smatch m;
    while (i < text.size()
           && std::regex_search(text.begin() + static_cast<std::ptrdiff_t>(i),
                                text.end(), m, re)) {
        const size_t s = static_cast<size_t>(m[0].first - text.begin());
        const size_t e = static_cast<size_t>(m[0].second - text.begin());
        bool ok = true;
        if (leading
            && !(dot_alternative_unchecked && s < text.size() && text[s] == '.')) {
            ok = s == 0 || !is_word_byte(text[s - 1]);
        }
        if (ok && trailing && e < text.size() && is_word_byte(text[e])) {
            ok = false;
        }
        if (ok) {
            return true;
        }
        i = s + 1;
    }
    return false;
}

bool calendar_expression_in_source(const std::string & text) {
    return search_instructions(patterns().calendar, text,
                               /*leading=*/true, /*trailing=*/false,
                               /*dot_alternative_unchecked=*/true);
}

// DMY/MDY bounds: reference (?<!\w) ... (?!\w). The ASCII regex keeps the
// trailing (?!\w); >= 0x80 bytes are caught here.
bool named_bounds_ok(const std::string & text, size_t s, size_t e) {
    if (s > 0 && is_word_byte(text[s - 1])) {
        return false;
    }
    return e >= text.size() || !is_word_byte(text[e]);
}

// YMD/NUMERIC bounds: reference (?<![\w./-]) ... (?!(?:[\w/-]|\.\w)). The
// ASCII regex keeps the trailing lookahead; >= 0x80 bytes and '.' + word
// character are caught here.
bool numeric_bounds_ok(const std::string & text, size_t s, size_t e) {
    if (s > 0) {
        const char p = text[s - 1];
        if (is_word_byte(p) || p == '.' || p == '/' || p == '-') {
            return false;
        }
    }
    if (e < text.size()) {
        const char c = text[e];
        if (is_word_byte(c) || c == '/' || c == '-') {
            return false;
        }
        if (c == '.' && e + 1 < text.size() && is_word_byte(text[e + 1])) {
            return false;
        }
    }
    return true;
}

// ------------------------------------------------------------------ date math

bool is_leap(int year) {
    return (year % 4 == 0 && year % 100 != 0) || year % 400 == 0;
}

int days_in_month(int year, int month) {
    static const int days[12] = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
    return month == 2 && is_leap(year) ? 29 : days[month - 1];
}

// _iso(): date(year, month, day).isoformat(), or nullopt where Python's date()
// raises ValueError. date() enforces MINYEAR 1 / MAXYEAR 9999 and per-month
// day counts; isoformat zero-pads.
std::optional<std::string> make_iso(int year, int month, int day) {
    if (year < 1 || year > 9999 || month < 1 || month > 12) {
        return std::nullopt;
    }
    if (day < 1 || day > days_in_month(year, month)) {
        return std::nullopt;
    }
    char buf[24];  // validated inputs format to at most "9999-12-31"; the
                   // compiler cannot see the validation, so size past its
                   // worst-case %04d estimate to keep -W format-truncation quiet
    std::snprintf(buf, sizeof(buf), "%04d-%02d-%02d", year, month, day);
    return std::string(buf);
}

// _ordinal_valid(): an unmarked day is always legal; a printed ordinal must
// agree with the day's legal ordinal (case-insensitive).
bool ordinal_valid(int day, const char * suffix) {
    if (suffix == nullptr || *suffix == '\0') {
        return true;
    }
    const int mod100 = day % 100;
    const char * expected;
    if (mod100 >= 11 && mod100 <= 13) {
        expected = "th";
    } else {
        switch (day % 10) {
            case 1: expected = "st"; break;
            case 2: expected = "nd"; break;
            case 3: expected = "rd"; break;
            default: expected = "th"; break;
        }
    }
    return fold_ascii(suffix) == expected;
}

// match["month"].rstrip(".").casefold() -> _MONTHS.
int month_number(const std::string & matched) {
    size_t len = matched.size();
    while (len > 0 && matched[len - 1] == '.') {
        --len;
    }
    return month_numbers().at(fold_ascii(matched.substr(0, len)));
    // .at() like the reference KeyError: unreachable, the pattern only
    // matches dict keys.
}

// date.fromisoformat(value).isoformat() == value under strict YYYY-MM-DD
// parsing. The round-trip makes a 3.10-strict and a 3.11+-lenient parser agree
// on every input: a lenient parse normalizes to something different from the
// input unless the input was already canonical.
bool canonical_iso(const std::string & value) {
    if (value.size() != 10 || value[4] != '-' || value[7] != '-') {
        return false;
    }
    for (const size_t k : {size_t(0), size_t(1), size_t(2), size_t(3),
                           size_t(5), size_t(6), size_t(8), size_t(9)}) {
        if (value[k] < '0' || value[k] > '9') {
            return false;
        }
    }
    const int year = std::stoi(value.substr(0, 4));
    const int month = std::stoi(value.substr(5, 2));
    const int day = std::stoi(value.substr(8, 2));
    return make_iso(year, month, day).has_value();
}

// Python truthiness of a JSON value (`not answer.get("valid")` etc.).
bool json_truthy(const json & value) {
    if (value.is_null()) {
        return false;
    }
    if (value.is_boolean()) {
        return value.get<bool>();
    }
    if (value.is_number()) {
        return value.get<double>() != 0.0;
    }
    if (value.is_string()) {
        return !value.get<std::string>().empty();
    }
    return !value.empty();  // array / object
}

json span_to_json(const std::optional<std::array<int, 2>> & span) {
    if (!span) {
        return json();  // null
    }
    return json::array({json((*span)[0]), json((*span)[1])});
}

}  // namespace

// ------------------------------------------------------------------ constants

const char * const source_dates_version = "source-date-candidates-v1";
const char * const source_dates_instruction =
    "Return the complete calendar date for this requested field as YYYY-MM-DD. "
    "Choose only a date explicitly printed for the requested role in the supplied source. "
    "Use the full day, month, and year, including legal ordinal date wording. "
    "Do not derive an unprinted date from a duration, term length, another date, or general knowledge. "
    "Return null if the requested role has no printed date. "
    "A date for another role does not fill this field.";

// ------------------------------------------------------------------ candidate

json source_date_candidate::to_json() const {
    json iso = json::array();
    for (const auto & value : iso_values) {
        iso.push_back(value);
    }
    json out = json::object();
    out["start"] = start;
    out["end"] = end;
    out["printed"] = printed;
    out["iso_values"] = std::move(iso);
    out["notation"] = notation;
    return out;
}

std::vector<source_date_candidate> source_dates_candidates(
    const std::string & source,
    const std::optional<std::string> & numeric_order) {
    if (numeric_order && *numeric_order != "mdy" && *numeric_order != "dmy") {
        throw std::invalid_argument("Numeric date order must be explicitly mdy or dmy");
    }
    const date_patterns & p = patterns();
    std::vector<source_date_candidate> result;
    std::smatch m;

    // Consumption semantics (header note): a boundary rejection advances one
    // byte from the match start (the Python regex would have failed there); a
    // semantic rejection (invalid ordinal, invalid calendar date) advances to
    // the match end (finditer consumed it; the reference `continue`s without
    // re-examining the match's inside - "31 February 2024" must NOT yield the
    // inner "1 February 2024").

    // _DMY, then _MDY (reference pass order).
    for (int pass = 0; pass < 2; ++pass) {
        const std::regex & re = pass == 0 ? p.dmy : p.mdy;
        size_t i = 0;
        while (i < source.size()
               && std::regex_search(source.begin() + static_cast<std::ptrdiff_t>(i),
                                    source.end(), m, re)) {
            const size_t s = static_cast<size_t>(m[0].first - source.begin());
            const size_t e = static_cast<size_t>(m[0].second - source.begin());
            if (!named_bounds_ok(source, s, e)) {
                i = s + 1;
                continue;
            }
            const std::string day_s   = pass == 0 ? m[1].str() : m[2].str();
            const std::string ordinal = pass == 0 ? (m[2].matched ? m[2].str() : std::string())
                                                  : (m[3].matched ? m[3].str() : std::string());
            const std::string month_s = pass == 0 ? m[3].str() : m[1].str();
            const int day = std::stoi(day_s);
            if (!ordinal_valid(day, ordinal.empty() ? nullptr : ordinal.c_str())) {
                i = e;
                continue;
            }
            const auto iso = make_iso(std::stoi(m[4].str()), month_number(month_s), day);
            if (iso) {
                result.push_back(source_date_candidate{
                    static_cast<int>(s), static_cast<int>(e), m[0].str(),
                    {*iso}, "named_month"});
            }
            i = e;
        }
    }

    // _YMD.
    size_t i = 0;
    while (i < source.size()
           && std::regex_search(source.begin() + static_cast<std::ptrdiff_t>(i),
                                source.end(), m, p.ymd)) {
        const size_t s = static_cast<size_t>(m[0].first - source.begin());
        const size_t e = static_cast<size_t>(m[0].second - source.begin());
        if (!numeric_bounds_ok(source, s, e)) {
            i = s + 1;
            continue;
        }
        const auto iso = make_iso(std::stoi(m[1].str()), std::stoi(m[3].str()),
                                  std::stoi(m[4].str()));
        if (iso) {
            result.push_back(source_date_candidate{
                static_cast<int>(s), static_cast<int>(e), m[0].str(),
                {*iso}, "year_first"});
        }
        i = e;
    }

    // _NUMERIC: mdy + dmy readings unless a single order was requested.
    i = 0;
    while (i < source.size()
           && std::regex_search(source.begin() + static_cast<std::ptrdiff_t>(i),
                                source.end(), m, p.numeric)) {
        const size_t s = static_cast<size_t>(m[0].first - source.begin());
        const size_t e = static_cast<size_t>(m[0].second - source.begin());
        if (!numeric_bounds_ok(source, s, e)) {
            i = s + 1;
            continue;
        }
        const int first = std::stoi(m[1].str());
        const int second = std::stoi(m[3].str());
        const int year = std::stoi(m[4].str());
        std::vector<std::string> readings;
        const auto add_reading = [&](int month, int day) {
            const auto iso = make_iso(year, month, day);
            if (iso && std::find(readings.begin(), readings.end(), *iso) == readings.end()) {
                readings.push_back(*iso);
            }
        };
        if (!numeric_order || *numeric_order == "mdy") {
            add_reading(first, second);
        }
        if (!numeric_order || *numeric_order == "dmy") {
            add_reading(second, first);
        }
        std::sort(readings.begin(), readings.end());  // tuple(sorted(readings))
        if (!readings.empty()) {
            result.push_back(source_date_candidate{
                static_cast<int>(s), static_cast<int>(e), m[0].str(),
                std::move(readings), "numeric"});
        }
        i = e;
    }

    // sorted(set(result), key=(start, -end)). The set is a no-op: distinct
    // patterns carry distinct notations, and finditer matches never overlap,
    // so no two candidates can carry equal tuples.
    std::stable_sort(result.begin(), result.end(),
                     [](const source_date_candidate & a, const source_date_candidate & b) {
                         return a.start != b.start ? a.start < b.start : a.end > b.end;
                     });
    return result;
}

// ------------------------------------------------------------------ eligibility

bool source_dates_eligible(const json & spec) {
    if (!spec.contains("type") || !spec.at("type").is_string()
        || spec.at("type").get<std::string>() != "date") {
        return false;
    }
    // knowledge must be falsy; source_only / null_threshold must be absent -
    // presence alone disqualifies, even with a null value.
    if (spec.contains("knowledge") && json_truthy(spec.at("knowledge"))) {
        return false;
    }
    if (spec.contains("source_only") || spec.contains("null_threshold")) {
        return false;
    }
    // get("instructions", ""): a missing key reads as the empty string, which
    // can never carry a reading intent.
    const json instructions =
        spec.contains("instructions") ? spec.at("instructions") : json(std::string());
    if (!instructions.is_string()) {
        return false;
    }
    const std::string text = instructions.get<std::string>();
    if (!search_instructions(patterns().reading, text, true, true)) {
        return false;
    }
    return !search_instructions(patterns().derived, text, true, true)
        && !search_instructions(patterns().relative, text, true, true)
        && !search_instructions(patterns().expression, text, true, true);
}

// ------------------------------------------------------------------ DateSource

source_date_source::source_date_source(
    std::string source,
    const std::optional<std::string> & numeric_order)
    : m_text(std::move(source)),
      m_candidates(source_dates_candidates(m_text, numeric_order)) {
    for (size_t k = 0; k < m_candidates.size(); ++k) {
        const source_date_candidate & candidate = m_candidates[k];
        if (candidate.ambiguous()) {
            m_ambiguous.push_back(candidate);
            continue;
        }
        const std::string & value = candidate.iso_values.front();
        auto entry = std::find_if(m_support.begin(), m_support.end(),
                                  [&value](const auto & pair) { return pair.first == value; });
        if (entry == m_support.end()) {
            m_values.push_back(value);
            m_support.emplace_back(value, std::vector<size_t>{k});
        } else {
            entry->second.push_back(k);
        }
    }
}

const std::vector<size_t> * source_date_source::find_support(const std::string & value) const {
    for (const auto & entry : m_support) {
        if (entry.first == value) {
            return &entry.second;
        }
    }
    return nullptr;
}

json source_date_source::constraint(bool nullable) const {
    std::vector<std::string> literals;
    literals.reserve(m_values.size() + 1);
    for (const auto & value : m_values) {
        // json.dumps() of a canonical ISO date: plain quotes, nothing to escape.
        literals.push_back("\"" + value + "\"");
    }
    if (nullable) {
        literals.push_back("null");
    }
    if (literals.empty()) {
        throw std::invalid_argument(
            "No unambiguous source date satisfies a nonnullable date contract");
    }
    // The reference joins json.dumps(literal) - a second JSON pass that
    // escapes the inner quotes of the date literals and quotes the bare
    // null. Values and null are ASCII, so nlohmann's dump() matches
    // json.dumps() byte-for-byte (no ensure_ascii divergence possible).
    std::string ebnf = "root ::= ";
    for (size_t k = 0; k < literals.size(); ++k) {
        if (k > 0) {
            ebnf += " | ";
        }
        ebnf += json(literals[k]).dump();
    }
    json out = json::object();
    out["ebnf"] = ebnf;
    return out;
}

std::pair<bool, std::optional<std::array<int, 2>>> source_date_source::span(
    const json & value) const {
    if (!value.is_string()) {
        return {false, std::nullopt};
    }
    const auto * support = find_support(value.get<std::string>());
    if (support == nullptr || support->empty()) {
        return {false, std::nullopt};
    }
    // The set of (start, end) intervals: a unique interval is reportable,
    // disagreeing intervals report found without a span.
    std::vector<std::array<int, 2>> intervals;
    for (const size_t k : *support) {
        const source_date_candidate & candidate = m_candidates[k];
        const std::array<int, 2> interval = {candidate.start, candidate.end};
        if (std::find(intervals.begin(), intervals.end(), interval) == intervals.end()) {
            intervals.push_back(interval);
        }
    }
    if (intervals.size() == 1) {
        return {true, intervals.front()};
    }
    return {true, std::nullopt};
}

json source_date_source::evidence(const std::string & value) const {
    json out = json::array();
    if (const auto * support = find_support(value)) {
        for (const size_t k : *support) {
            out.push_back(m_candidates[k].to_json());
        }
    }
    return out;
}

json source_date_source::annotate_predictions(const json & predictions,
                                              const std::vector<std::string> & names) const {
    json result = predictions;
    for (const auto & name : names) {
        if (!predictions.contains(name)) {
            continue;
        }
        json answer = predictions.at(name);
        answer["date_decoder"] = source_dates_version;
        answer["score_representation"] = std::string("native_json_iso_date_wire");
        const bool valid_ok =
            answer.contains("valid") && json_truthy(answer.at("valid"));
        const bool complete_ok =
            answer.contains("complete") && json_truthy(answer.at("complete"));
        const bool value_present =
            answer.contains("value") && !answer.at("value").is_null();
        if (!valid_ok || !complete_ok || !value_present) {
            result[name] = std::move(answer);
            continue;
        }
        // Copy: later mutations of `answer` must not invalidate it.
        const json value = answer.at("value");
        const auto found_span = span(value);
        if (!found_span.first) {
            answer["valid"] = false;
            answer["value"] = nullptr;
            answer["span"] = nullptr;
            answer["failure_reason"] = std::string("not_a_printed_date_candidate");
            result[name] = std::move(answer);
            continue;
        }
        answer["grounding_method"] = std::string("printed_date_candidates_source");
        answer["span"] = span_to_json(found_span.second);
        answer["source_date_candidates"] = evidence(value.get<std::string>());
        answer.erase("span_method");
        if (found_span.second) {
            answer["span_method"] = std::string("unique_normalized_printed_date_match");
            answer["printed_value"] = m_text.substr(
                static_cast<size_t>((*found_span.second)[0]),
                static_cast<size_t>((*found_span.second)[1])
                    - static_cast<size_t>((*found_span.second)[0]));
        }
        result[name] = std::move(answer);
    }
    return result;
}

json source_date_source::merge_predictions(const json & original,
                                           const json & alternatives,
                                           const std::vector<std::string> & names) const {
    // The reference returns `original` itself when nothing merges (identity is
    // not observable in the output); value semantics make that moot.
    json result = original;
    if (!automatic_route_safe()) {
        return result;
    }
    const auto strict_true = [](const json & answer, const char * key) {
        return answer.contains(key) && answer.at(key).is_boolean()
            && answer.at(key).get<bool>();
    };
    const auto string_eq = [](const json & answer, const char * key,
                              const std::string & expected) {
        return answer.contains(key) && answer.at(key).is_string()
            && answer.at(key).get<std::string>() == expected;
    };
    for (const auto & name : names) {
        if (!original.contains(name) || !alternatives.contains(name)) {
            continue;
        }
        const json & previous = original.at(name);
        const json & answer = alternatives.at(name);
        if (!previous.is_object() || !answer.is_object()) {
            continue;
        }
        // Previous-type gate: missing, null, or "date" passes.
        if (previous.contains("type")) {
            const json & type = previous.at("type");
            if (!type.is_null() && !(type.is_string() && type.get<std::string>() == "date")) {
                continue;
            }
        }
        if (!previous.contains("value") || !previous.at("value").is_string()) {
            continue;
        }
        const std::string previous_value = previous.at("value").get<std::string>();
        if (find_support(previous_value) != nullptr) {
            continue;
        }
        // The alternative must be a fully qualified, source-grounded answer.
        if (!strict_true(answer, "valid") || !strict_true(answer, "complete")) {
            continue;
        }
        if (!answer.contains("value") || !answer.at("value").is_string()) {
            continue;
        }
        const std::string value = answer.at("value").get<std::string>();
        if (find_support(value) == nullptr) {
            continue;
        }
        if (!string_eq(answer, "date_decoder", source_dates_version)
            || !string_eq(answer, "grounding_method", "printed_date_candidates_source")) {
            continue;
        }
        const json actual_span =
            answer.contains("span") ? answer.at("span") : json();
        if (!(actual_span == span_to_json(span(answer.at("value")).second))) {
            continue;
        }
        if (!answer.contains("raw") || !answer.at("raw").is_string()) {
            continue;
        }
        if (!canonical_iso(value)) {
            continue;
        }
        // json.loads(raw) == value: the raw text must parse as JSON to exactly
        // this string. parse_no_throw plays the role of the try/except.
        const json parsed = json::parse_no_throw(answer.at("raw").get<std::string>());
        if (parsed.is_discarded() || !parsed.is_string()
            || parsed.get<std::string>() != value) {
            continue;
        }
        if (value == previous_value) {
            continue;
        }
        json merged = answer;
        merged["type"] = std::string("date");
        result[name] = std::move(merged);
    }
    return result;
}

bool source_date_source::automatic_route_safe() const {
    return !m_values.empty() && m_ambiguous.empty()
        && !calendar_expression_in_source(m_text);
}

bool source_date_source::allows(const json & spec) const {
    return source_dates_eligible(spec) && automatic_route_safe();
}

json source_date_source::report() const {
    json values = json::array();
    for (const auto & value : m_values) {
        values.push_back(value);
    }
    json candidates_json = json::array();
    for (const auto & candidate : m_candidates) {
        candidates_json.push_back(candidate.to_json());
    }
    json ambiguous_json = json::array();
    for (const auto & candidate : m_ambiguous) {
        ambiguous_json.push_back(candidate.to_json());
    }
    json out = json::object();
    out["version"] = source_dates_version;
    out["values"] = std::move(values);
    out["candidates"] = std::move(candidates_json);
    out["ambiguous_candidates"] = std::move(ambiguous_json);
    out["calendar_expression_in_source"] = calendar_expression_in_source(m_text);
    out["automatic_route_safe"] = automatic_route_safe();
    return out;
}
