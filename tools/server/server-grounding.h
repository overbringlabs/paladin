#pragma once

// D7 ph1 port of clairic_runtime/grounding.py plus the model.py numeral
// machinery it consumes (NUMERAL_RUN, NUMERAL_READINGS, numeral_convention,
// numeral_values): the prompt-side grounding gates and numeral reading.
//
// The Python reference is the golden oracle. tests/heuristics/
// gen_grounding.py records reference outputs into tests/heuristics/
// grounding.json (hand-built corners + seeded differential fuzz over the
// numeral and instruction domains); tests/test-grounding.cpp replays the
// battery against this port.
//
// All text operations run in the CODEPOINT domain (Python strings are
// codepoint sequences): UTF-8 input is decoded once, spans are returned as
// codepoint offsets (Python slice semantics), and the Unicode classes come
// from the generated utility server-unicode-classes (uc_space/uc_word/
// uc_digit/uc_nd_value/uc_scur - the Sc currency class was added for the
// numeral sign walks; resume#5).
//
// Design points the battery pins (L-20261215-03 checklist applied):
// - The instruction patterns (state_only/document_only gates, numeral-
//   convention detection) run on a hand-written backtracking VM over
//   codepoints with Python-faithful \b (uc_word), \s (uc_space), $ (end-or-
//   final-newline) and lookbehind semantics. The printed_temporal
//   normalize-for-std::regex map is deliberately NOT reused here: its
//   non-ASCII folds (word->'a', everything-else->'#') conflate distinct
//   literals ("Albar" + accented fold vs ASCII "Albaran"-style collisions,
//   '#' vs the x/div/minus classes in _DERIVED_NUMBER) - fidelity first.
// - NUMERAL_READINGS form matching translates the subject per the shared
//   fold (Nd -> ASCII digit, the six non-ASCII separators -> control chars)
//   and fullmatches pre-translated std::regex patterns: the alphabet is
//   single-byte so ECMAScript byte classes stay codepoint-faithful, and
//   regex_match is exact fullmatch (no lookarounds in any form).
// - numbers() reproduces the reference gate exactly: integral values keep
//   unconditionally (str(int) round-trips exactly - probed); non-integral
//   values go through float -> CPython repr rules (scientific iff decpt
//   <= -4 or decpt >= 17, ADD_DOT_0) -> Decimal(str) reparse -> numeric
//   equality. float overflow yields inf, NOT an exception (probed): the
//   reparse Decimal("inf") != value drops the reading, matching.
// - Decimal values are the reference's digit-string+exponent pair kept
//   FORM-PRESERVING (leading zeros stripped; written trailing zeros and
//   the exponent survive as written; zero keeps its written exponent and
//   sign). Equality within the grounding slice stays numeric (dec_eq);
//   the written form matters at str(), which the source_sums port
//   consumes (candidate "decimal" strings, decimal_sum) - dec_str/
//   dec_negate/dec_add/dec_parse_ascii/py_float_repr/numeral_run_search
//   are the shared surface for that port.
// - state_only/document_only read spec["type"] strictly (missing key
//   throws, mirroring the reference KeyError); "knowledge"/"instructions"
//   use Python truthiness.

#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

#include "json.h"
#include "server-regex-vm.h"

namespace server_grounding {

using json = common_json;

// A Decimal value: int(digits) * 10^exp with sign, form-preserving - the
// written form survives parsing (digits carry no leading zeros but keep
// written trailing zeros; a zero keeps its written exponent and sign;
// digits "" or "0" <=> zero). Equality is numeric (dec_eq ignores form);
// str() follows Python's Decimal rules over the written form.
struct dec {
    std::string digits;
    int64_t exp = 0;
    bool neg = false;

    bool is_zero() const { return digits.empty() || digits == "0"; }
    // Python: value == value.to_integral_value() - identity for integral
    // values at any digit count; trailing zeros make e.g. "10.0" integral.
    bool integral() const {
        if (is_zero()) {
            return true;
        }
        size_t i = digits.size();
        while (i > 1 && digits[i - 1] == '0') {
            --i;
        }
        return exp + static_cast<int64_t>(digits.size() - i) >= 0;
    }
};

// Python numeric equality (1.0 == 1.00; -0 == 0).
bool dec_eq(const dec & a, const dec & b);

// Python Decimal str() rules over the form-preserving form (scientific
// iff exp > 0 or adjusted < -6; zero: "0" / "0." + (-exp) zeros /
// "0E+exp", sign-prefixed). Output contract for prompt-side modules
// where the reference str() of a Decimal is part of the payload.
std::string dec_str(const dec & v);

// copy_negate: the sign flip applies to zero as well ("0.00" -> "-0.00");
// the str() form of a negated zero is part of the source_sums payload.
dec dec_negate(const dec & v);

// Decimal(str) parse of CPython decimal/float-repr strings ([-]digits
// [.digits] [e[+-]digits]); nullopt = the reference's ArithmeticError
// domain (callers gate before the reparse).
std::optional<dec> dec_parse_ascii(std::string_view s);

// Exact Decimal addition for the source_sums sum chain (sum(amounts,
// Decimal(0)) under a context prec that is always sufficient - proven in
// server-source-sums.cpp). Result exp = min(exp_a, exp_b); a zero result
// keeps the min exponent with digits "0" and sign +; non-zero results
// take the sign of the larger magnitude (equal magnitudes cancel to +0).
dec dec_add(const dec & a, const dec & b);

// CPython float str()/repr() formatting: shortest round-trip digits,
// scientific iff decpt <= -4 or decpt >= 17, ADD_DOT_0 in plain form.
std::string py_float_repr(double d);

// model.py NUMERAL_RUN.search(s, start, endpos): first numeral run within
// [start, end) (codepoint domain). Digit runs truncate at end; the
// leading '.' group's lookbehind sees text before start (Python allows
// lookbehind before pos - probed) and its lookahead needs a digit inside
// the window (a digit at/after end fails the group's \d+ anyway - probed
// equivalent). Caller contract: start < end <= s.size().
std::optional<server_regex_vm::cp_span> numeral_run_search(
    server_regex_vm::u32sv s, size_t start, size_t end);

// model.py numeral_convention: "eu" / "us" / nullptr (UTF-8 text in).
const char * numeral_convention(std::string_view text);

// model.py numeral_values: the readings of one printed numeral under the
// detected/stated convention (convention nullptr == None). Input domain:
// NUMERAL_RUN charset strings (run groups and split fragments - the only
// inputs the reference pipeline ever passes).
std::vector<dec> numeral_values(std::string_view printed, const char * convention);

struct number_span {
    int start; // codepoint offsets, Python-slice semantics
    int end;
};

struct number_entry {
    dec value;                      // dict key (numeric-equality grouped)
    std::vector<number_span> spans; // insertion order
};

// The grounding.py span()/normalized_span() result pair (:313-333:
// `return (bool(matches), list(matches[0]) if len(matches) == 1 else
// None)`): found=true with a null span is the multi-match domain (the
// reference returns (True, None) when the value occurs at more than
// one distinct position).
struct span_hit {
    bool found = false;
    std::optional<number_span> span;
};

// grounding.py numbers(): every readable numeral in the source with its
// spans, grouped by value in first-seen order (dict[Decimal, list] shape).
std::vector<number_entry> grounding_numbers(std::string_view source);

// grounding.py state_only()/document_only(): instruction gates. spec
// follows the reference contract ("type" required - missing key throws,
// mirroring the reference KeyError; "instructions" defaults to "").
bool state_only(const json & spec);
bool document_only(const json & spec);

// grounding.py explicit_media_scope(spec): whether one field spec is an
// explicit media reference — spec["type"] ∈ {"text","number"} (missing or
// non-str type → false; the reference's bare `return False` — this branch
// never raises), no truthy knowledge entry (.get → None falsy when
// missing), and instructions matching \b(?:page|image)\s+\d+\b with
// IGNORECASE (hand scanner in the .cpp — the NUMERAL precedent: \d is the
// Unicode Nd class; ASCII tolower fold per the VM LIT-ci convention). A
// non-str instructions value is the reference's re.search TypeError
// domain — the json get<std::string> parity throw (read_spec idiom).
// backend.py:652-656 splits original_request.fields with it (scoped vs
// unscoped media; the state variant's text_task gate at backend.py:714).
bool explicit_media_scope(const json & spec);

// grounding.py Source (281-417): the source-bound constraint surface the
// AR extraction seam consumes (backend.py:784-794 - applies()-true fields
// get source.constraint(record["fields"][name]) with
// source = grounding.Source(request.state, normalize_whitespace=True)).
// The constructor precomputes numbers(text) (grounding_numbers above);
// constraint(spec) answers {"ebnf": grammar} or {"json_schema": schema
// dump}. Every dump is Python json.dumps with ensure_ascii=False and the
// default (", ", ": ") separators (server_receipt_totals::py_dumps_default,
// the receipt-totals shared surface) over the ar_schema() ordered object -
// non-ASCII passes through raw. The AR grammar-fallback emitter
// (server-extraction-generative.cpp) and the image-rows emitter
// (server-image-rows.cpp) follow DIFFERENT conventions and are
// deliberately not shared with this surface.
//
// Throw parity (the battery's convention - messages are provenance-only):
// missing spec["type"] (reference KeyError) and non-string "instructions"
// reaching the _EXACT_TEXT search (reference TypeError) throw from the
// common_json at()/get<std::string> reads; the two ValueError domains
// throw std::invalid_argument with the exact reference messages
// ("Field constraints permit no literal source value or null", "Empty
// source permits no non-null text value"). A schema "pattern" meeting a
// string candidate in branch-1 validation is applied as the house ECMA-
// subset std::regex search (same subset as printed-numbers /
// identifier-spelling; reference: jsonschema re.search) - a match passes,
// a mismatch fails like every other keyword; Python-only syntax that does
// not compile under ECMA stays a loud std::logic_error (mini-regex
// Python source compiler: parked TODO). The contracts.py:9 pattern+enum
// combination now validates both keywords.
//
// GEN-3 (2026-12-17) ports span() (298-333: literal + whitespace-
// normalized + numerals domains) and keeps the collapse offsets via
// normalized_full(); the constraint caches normalize the reference's
// raw nullable value to
// truthiness (0/False already collapse under Python ==; "x"/True stay
// distinct entries with identical grammar - one entry here, same
// output). Decimal int-conversion stays in the int64 magnitude domain
// (the reference is arbitrary-precision; the battery and realistic
// documents stay below 10^18 - the ar_normalize_number precedent).
class Source {
  public:
    explicit Source(std::string_view text, bool normalize_whitespace = false);

    // grounding.py constraint (335-351): cached per (schema dump,
    // document_numbers, whitespace_normalization). Returns a copy -
    // the reference's shared-dict aliasing is unobservable at the seam.
    json constraint(const json & spec);

    // grounding.py:290-291 whitespace_normalization(): the constructor
    // flag AND allows_whitespace_normalization(spec) (the spec gate
    // short-circuits; a non-str "instructions" reaching the
    // _EXACT_TEXT search is the reference TypeError domain - the
    // get<std::string> parity throw documented above).
    bool whitespace_normalization(const json & spec);

    // grounding.py:313-333 span(): (found, span|None) - span_hit.
    // String domain: codepoint find in text_; with a spec whose
    // whitespace_normalization holds -> normalized_span (:298-311: the
    // raw + collapsed match sets mapped through the collapse offsets,
    // unique match or none). Non-string domain: Decimal(str(value))
    // numerals lookup - int exact; double via the CPython repr
    // (py_float_repr; value-equal to the reference's Decimal(token) in
    // the double-exact battery domain - dec_eq); bool/null/array/
    // object and non-finite doubles collapse to (False, None) parity
    // (the reference's Decimal(str(...)) failure / is_finite guard -
    // both out of the recorded domain). `spec` follows the reference's
    // call shapes (:272-273 constructor-flag spec-carrying call,
    // :332-333 bare call).
    span_hit span(const json & value, const json * spec = nullptr);

    // The constructor attribute surface (backend.py:284 evidence.text,
    // :311 getattr(evidence, "normalize_whitespace", False)).
    bool normalize_whitespace() const { return normalize_; }
    server_regex_vm::u32sv text() const { return text_; }

  private:
    json constraint_impl(const json & spec, const json & schema,
                         bool document_numbers);
    // collapse_whitespace cache (reference _whitespace_source, 293-297):
    // the collapsed-text half for the grammar seam.
    const server_regex_vm::u32s & normalized_source();
    // collapse_whitespace (grounding.py:77-83) FULL form: collapsed
    // codepoints + per-codepoint source offsets (start, end) - the
    // offsets half normalized_span maps a collapsed match back to
    // source coordinates.
    const std::pair<server_regex_vm::u32s,
                    std::vector<std::pair<int, int>>> &
    normalized_full();
    // normalized_span (:298-311) - the collapsed-match half of span();
    // the caller gates the string domain.
    span_hit normalized_span(const json & value);

    server_regex_vm::u32s text_;
    bool normalize_ = false;
    std::vector<number_entry> numerals_;
    std::optional<std::pair<server_regex_vm::u32s,
                            std::vector<std::pair<int, int>>>>
        normalized_;
    std::map<std::tuple<std::string, bool, bool>, json> constraints_;
    std::map<std::tuple<bool, bool>, std::string> grammars_;
};

// Python str.find semantics in the codepoint domain (the file-local
// cp_find generalized with the reference's start offset): first
// occurrence at or after `from`, nullopt when absent (an empty needle
// never reaches it - the callers guard). Shared surface: the GEN-3
// assembly's source-span fallback (backend.py:376-381) and the
// grounding_method containment check (:312-314) consume it.
std::optional<size_t> cp_find_from(server_regex_vm::u32sv hay,
                                   server_regex_vm::u32sv needle,
                                   size_t from);

// jsonschema Draft202012Validator.is_valid subset for the schema shapes
// ar_schema() emits: type/enum/numeric bounds/string lengths, array
// minItems/maxItems/items, object properties/required/additionalProperties
// - the constraint port's validator, server-grounding.cpp). Shared surface
// (the receipt-totals py_dumps_default precedent): the GEN-3 answer
// assembly validates parsed answers with it (backend.py:265/:282/:291).
// A schema "pattern" on a string value throws std::logic_error - the
// documented domain limit above (no arbitrary regex compiled).
bool js_schema_is_valid(const json & value, const json & schema);

}  // namespace server_grounding
