#pragma once

// D7 ph1 port of clairic_runtime/source_dates.py (source-date-candidates-v1):
// printed source-date candidate extraction for /v1/extraction date fields.
//
// The Python reference is the golden oracle. tests/heuristics/gen_source_dates.py
// records reference outputs into tests/heuristics/source-dates.json (battery:
// fixture corpus states + targeted synthetics + eligible/annotate/merge cases);
// tests/test-source-dates.cpp replays the battery against this port.
//
// Deliberate approximations (the battery pins every case where the two agree):
// - std::regex (ECMAScript) has no lookbehind. The reference's (?<!...) prefix
//   constraints became post-match checks on the preceding byte.
// - Python \w is Unicode; the port's \w is ASCII and any byte >= 0x80 counts as
//   a word character at pattern edges. Exact for the ASCII parity corpus;
//   non-ASCII punctuation adjacent to a date would over-reject (documented,
//   not gated).
// - ECMAScript \s differs from Python \s only outside ASCII; same corpus note.
// - The port reproduces the reference's finditer consumption semantics exactly:
//   a Unicode-boundary rejection advances the scan one byte from the match
//   start (the Python engine would have failed the match there and moved on),
//   while a semantic rejection (invalid ordinal, invalid calendar date)
//   advances to the match end (finditer already consumed the match; the
//   reference `continue`s without re-examining its inside).

#include <array>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "json.h"

// Same-type alias redeclaration is legal when server-common.h is also included.
using json = common_json;

// Printed-date candidate: one regex match of a date pattern, with the ISO
// readings it unambiguously or ambiguously denotes (reference: Candidate).
struct source_date_candidate {
    int start = 0;                  // byte offset into the source text
    int end = 0;                    // exclusive byte offset
    std::string printed;            // the matched source substring
    std::vector<std::string> iso_values;
    std::string notation;           // "named_month" | "year_first" | "numeric"

    bool ambiguous() const { return iso_values.size() != 1; }

    json to_json() const;
};

// Wire constants (reference: VERSION / INSTRUCTION, verbatim).
extern const char * const source_dates_version;
extern const char * const source_dates_instruction;

// eligible(): spec gate for automatic date routing (reference: eligible()).
bool source_dates_eligible(const json & spec);

// candidates(): printed date candidates in source order (reference:
// candidates()). numeric_order: absent -> both mdy and dmy readings of
// "first-second-year" numerics (ambiguous when they differ); "mdy"/"dmy" ->
// single reading. Throws std::invalid_argument on any other value (reference:
// ValueError).
std::vector<source_date_candidate> source_dates_candidates(
    const std::string & source,
    const std::optional<std::string> & numeric_order = std::nullopt);

// DateSource: candidate index over one source text (reference: class
// DateSource). The constructor runs candidates() and throws std::invalid_argument
// on an invalid numeric_order, like the reference constructor.
class source_date_source {
public:
    explicit source_date_source(
        std::string source,
        const std::optional<std::string> & numeric_order = std::nullopt);

    const std::string & text() const { return m_text; }
    const std::vector<source_date_candidate> & candidates() const { return m_candidates; }
    const std::vector<source_date_candidate> & ambiguous() const { return m_ambiguous; }
    const std::vector<std::string> & values() const { return m_values; }

    // constraint(): EBNF literal constraint (reference: constraint()). Throws
    // std::invalid_argument when a non-nullable contract has no unambiguous
    // values (reference: ValueError).
    json constraint(bool nullable = true) const;

    // span(): {found, unique span}. found is true when the value has support;
    // the span is nullopt when the value's printed intervals disagree
    // (reference: span()).
    std::pair<bool, std::optional<std::array<int, 2>>> span(const json & value) const;

    // evidence(): support candidates as JSON objects, in candidate order.
    json evidence(const std::string & value) const;

    // annotate_predictions(): grounds predicted dates in printed source dates
    // (reference: annotate_predictions()). `names` filters which predictions
    // are processed; the input is not modified.
    json annotate_predictions(const json & predictions,
                              const std::vector<std::string> & names) const;

    // merge_predictions(): replaces unsupported previous answers with qualified
    // alternatives, only when the source is automatic-route safe
    // (reference: merge_predictions()). The inputs are not modified.
    json merge_predictions(const json & original, const json & alternatives,
                           const std::vector<std::string> & names) const;

    bool automatic_route_safe() const;
    bool allows(const json & spec) const;
    json report() const;

private:
    const std::vector<size_t> * find_support(const std::string & value) const;

    std::string m_text;
    std::vector<source_date_candidate> m_candidates;
    std::vector<source_date_candidate> m_ambiguous;
    std::vector<std::string> m_values;  // unambiguous values, insertion order
    // value -> candidate indices into m_candidates, insertion order
    std::vector<std::pair<std::string, std::vector<size_t>>> m_support;
};
