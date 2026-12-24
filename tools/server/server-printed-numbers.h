#pragma once

// D7 ph1 golden-replay port of clairic_runtime/printed_numbers.py (the
// "printed numbers" heuristic module: literal-copy number extraction,
// payment-row detection, source_only -> text contract rewriting, printed
// value normalization, and prediction post-processing).
//
// The Python reference is the golden oracle:
//   python3 tests/heuristics/gen_printed_numbers.py --ref <clairic_runtime dir>
// writes tests/heuristics/printed-numbers.json; tests/test-printed-numbers.cpp
// replays the same battery in C++ against this module and deep-compares,
// including the reference exception class and message for error cases.
//
// Verbatim semantics (reference printed_numbers.py, line numbers from the
// sha recorded in the golden meta):
// - COPY_INSTRUCTION / PAYMENT_PRESENCE_INSTRUCTION (lines 10-11) are
//   transcribed as PN_COPY_INSTRUCTION / PN_PAYMENT_PRESENCE_INSTRUCTION;
//   the generator reads them from the reference, never transcribes.
// - _literal (22-32): non-str instructions or truthy knowledge -> false;
//   the negation-expression sub (\b(?:do\s+not|never|don't)\s+<transform>\b,
//   IGNORECASE) removes every occurrence, then _TRANSFORM (\b<stem>\w*\b
//   families, IGNORECASE) must not match the remainder.
// - _payment_property (35-55): type object, exactly 2 properties, parent
//   literal, every child a dict and literal, exactly one text + one number
//   child; returns the first number property name (insertion order) or None.
// - payment_lists (58-88): list specs whose items are dicts passing
//   _payment_property, parent literal; the instructions split at the first
//   trigger of "[.\n]|\bExclude\b" (IGNORECASE, maxsplit=1) yields the
//   positive prefix; a payments?/received co-occurrence (either word order,
//   [^.\n]* gap) without a negation word (not|never|exclude|excluding|
//   ignore|without) selects the field.
// - normalize (91-120): null -> null; non-str -> TypeError; strip (full
//   str.isspace set), optional truthy "unit" suffix removed (codepoint
//   count) + rstrip; _NUMBER fullmatch (parens XOR, both signs, paren+sign
//   gates -> ValueError "Unsupported printed number"); the number group
//   (commas removed) parses as a decimal - an exponent overflowing int64
//   is the reference's InvalidOperation boundary (probed: "1e1000000"
//   constructs, 20-digit exponents do not) -> ValueError "Unsupported
//   printed number"; a non-finite value -> ValueError "Nonfinite numeric
//   answer"; open paren or a "-" in before/after negates;
//   ar.normalize_number then a final finiteness check and
//   Draft202012Validator(ar.schema(spec)).validate(result).
// - _text_spec (123-128) and prepare (131-192): payment parents get the
//   presence instruction appended (skipped when already present or when no
//   digit-suffixed children exist); children get it injected after the
//   parent's instructions (first occurrence) or appended when the parent
//   has no instructions; then the contract pass - number+source_only ->
//   {"scalar": spec} contract and a text spec swap; list+source_only+
//   items=="number" -> items "text" + COPY_INSTRUCTION; payment rows ->
//   {"row": spec, "properties": {number_name: number_spec}} contract and
//   the number child swapped to a text spec.
// - _normalize_row (195-220): null row -> null; dict row -> shallow copy,
//   per contract property: current spec type "number" -> bool/non-numeric
//   TypeError "A numeric row value must be a number" else
//   ar.normalize_number; otherwise the source check (str + substring of
//   record["input"], skipped for a truthy _media_payload) -> ValueError
//   "not_in_source" and normalize(); a missing property is a KeyError;
//   non-dict non-null row -> TypeError "A printed payment row must be an
//   object"; the result validates against ar.schema(contract["row"]).
// - normalize_predictions (223-259): shallow copy; per
//   _meta.printed_numbers contract (insertion order): answer copy stamped
//   into place; falsy "valid" skips; the dispatch (row vs scalar) normalizes
//   answer["value"], stamps printed_value + normalization_method
//   "printed_number_v1"; any ValueError/TypeError/KeyError/OverflowError/
//   ValidationError resets value=null valid=false confidence=0.0 span=null
//   and failure_reason = "not_in_source" iff str(error) == "not_in_source"
//   else "invalid_printed_number" (dict.update semantics: existing keys
//   replaced in place, missing keys appended in kwarg order).
// - pn_normalize_number is the co-located port of ar.normalize_number
//   (ar.py:18-45): decimals = 0 when the integer flag is truthy else the
//   spec "decimals" (missing -> None); null value or non-"number" spec type
//   passes through; bool -> TypeError "A boolean is not a numeric answer";
//   the None branch returns integrals as int and everything else as-is
//   (non-finite float -> ValueError "Nonfinite number"); the decimals
//   branch builds Decimal(str(value)) (floats via the shortest round-trip
//   repr), quantizes with ROUND_HALF_UP on decimal digits at prec
//   max(28, adjusted + decimals + 2) - DecimalException -> ValueError
//   "Cannot represent numeric answer at the requested precision" - and
//   returns int when decimals == 0 else float.
//
// Port model decisions (probed against the reference, pinned by the battery):
// - Exceptions: pn_error carries the reference class name ("ValueError",
//   "TypeError", "KeyError", "ValidationError") + message; KeyError
//   messages use Python's repr quoting ("'input'"). ValidationError
//   messages are NOT reproduced (jsonschema's text is implementation
//   detail; failure_reason only compares str(error) == "not_in_source");
//   the golden records the type alone for ValidationError.
// - Decimal: a signed digit-string coefficient + int64 exponent covers the
//   reachable domain (the reference's arbitrary precision only matters
//   beyond int64/10^10 materialization, which the finiteness pre-checks and
//   the JSON value range keep unreachable). Exponent int64 overflow is the
//   InvalidOperation boundary; ROUND_HALF_UP ties go away from zero;
//   quantize keeps the sign on zero results (-0.0).
// - Regex: the reference patterns run on a normalized copy of the subject
//   (see below); named groups -> positional (open=1 before=2 after=3
//   number=4 close=5); fullmatch is regex_search + full-span check.
// - Unicode \s/\w/\d: Python's classes are Unicode-wide; the port
//   normalizes each subject first via the shared generated utility
//   (server-unicode-classes.h - CPython-probed per codepoint over the
//   full 0x0000-0x10FFFF domain): whitespace -> ' ', Nd -> ASCII digit,
//   re \w -> 'a' (word, not \d), U+00A3/U+00A5/U+20AC -> '$' (the
//   pattern class [$€£¥] is byte-safe: the normalized subject is ASCII),
//   everything else -> '#'. The hand-written split scanner runs on the
//   ORIGINAL bytes because \n is a split trigger that normalization would
//   erase ('.' and '\n' are ASCII; "Exclude" is matched case-insensitively
//   with \w-boundary checks decoded per codepoint - ASCII '_' included,
//   as in Python's \w).
//
// Domain limits (documented, never recorded) - crash-equivalent paths
// throw std::logic_error and propagate like the reference's uncaught
// AttributeError/KeyError/InvalidOperation, each unreachable behind the
// cited guard on machine-built inputs:
// - non-dict specs in fields/properties chains, non-str "type", non-dict
//   "properties" on an object spec (_payment_property len().values()):
//   contracts.py:37-43/67-79 validate field specs before records exist;
//   records are machine-built (backend.py:155-165, 295-303).
// - non-str instructions reaching split/concatenate (prepare,
//   payment_lists): instructions are free text validated as str
//   (contracts.py:44-45) - _literal's isinstance check screens the
//   payment_lists path; prepare trusts machine specs.
// - result[name] missing in predictions, answer["value"] missing,
//   dict(answer) on a non-dict answer: the decoder emits one answer per
//   contract name with a "value" key (backend.py:295-303).
// - record["input"] non-str: a pydantic str (api.py:110).
// - huge decimal materialization (>10^10 zeros/digits) or int64-overflowing
//   integer results: the finiteness pre-checks and JSON's value range keep
//   these unreachable; the generator's fuzz stays in domain.
// - non-int "decimals" of unexpected kinds: contracts.py validates field
//   specs; the battery pins str/float/bool decimals only.
// - Homoglyph caveat: a non-ASCII \w character mapped to 'a' can complete
//   an ASCII keyword the reference would not match (e.g. U+03C5 between
//   "calc" and "late") - the mapping preserves \b/\w structure but not
//   literal identity; divergence direction: port completes the keyword
//   (matches), the reference does not. Ruling (b): accepted - a sentinel
//   redesign of the normalization would break the intentional
//   [$€£¥]/digit-property behavior; the trigger adjacency is contrived,
//   not natural.
// - Python \d is Nd-only (re \d == category Nd, probe-verified over the
//   full domain); digit-property characters (str.isdigit, also
//   probe-verified) map to 'a' in the normalization so \d stays false
//   for them. py_isdigit_str (prepare's child-suffix gate) applies the
//   probed str.isdigit per codepoint - child suffixes are machine-
//   generated ASCII (schema.py:32-36 list_item_name), so the non-ASCII
//   surface is hand-crafted-record-only.

#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "json.h"

// Same-type alias redeclaration is legal when server-common.h is also included.
using json = common_json;

// COPY_INSTRUCTION / PAYMENT_PRESENCE_INSTRUCTION (printed_numbers.py:10-11).
extern const std::string PN_COPY_INSTRUCTION;
extern const std::string PN_PAYMENT_PRESENCE_INSTRUCTION;

// The reference's ValueError/TypeError/KeyError/ValidationError, tagged with
// the Python exception class name so golden error cases compare exactly.
// Derives from std::invalid_argument; normalize_predictions catches it where
// the reference catches the five exception classes, while the malformed-input
// crash equivalents (plain std::logic_error) propagate like the reference's
// uncaught AttributeError/InvalidOperation.
struct pn_error : std::invalid_argument {
    pn_error(std::string type_name, std::string message);
    std::string type_name;  // "ValueError" / "TypeError" / "KeyError" / "ValidationError"
};

// _literal(): the instruction-screening predicate (reference: _literal()).
bool pn_literal(const json & spec);

// _payment_property(): the first number property name of a payment row spec,
// or "" for the reference's None (reference: _payment_property()).
std::string pn_payment_property(const json & spec);

// payment_lists(): the selected payment-parent field names in insertion
// order (reference: payment_lists()).
std::vector<std::string> pn_payment_lists(const json & fields);

// normalize(): the printed-number parse pipeline (reference: normalize()).
// Returns json null / integer / float per the reference's int | float | None.
json pn_normalize(const json & value, const json & spec);

// pn_normalize_number(): the co-located port of ar.normalize_number
// (ar.py:18-45) - shared surface for future receipt_totals/source_sums
// ports (they call ar.normalize_number too: receipt_totals.py:419,
// source_sums.py:321, backend.py:281/286).
json pn_normalize_number(const json & value, const json & spec);

// pn_normalize_number_decimal(): the Decimal-input entry of the shared
// normalize surface - a dec_str-canonical string ("[-]digits[.digits]
// [e[+-]digits]", negative zero sign preserved), the form the source_sums
// total arrives in (validate_result: ar.normalize_number(total: Decimal,
// spec), source_sums.py:321).
json pn_normalize_number_decimal(const std::string & dec_canonical,
                                 const json & spec);

// prepare(): (fields, contracts) after payment injection and the contract
// pass; payment_rows is the child-name collection (deduplicated - the
// reference builds a set, and the injection result is order-independent)
// (reference: prepare()).
std::pair<json, json> pn_prepare(const json & fields, const json & payment_rows);

// _normalize_row(): one payment row through the contract (reference:
// _normalize_row()); exposed for the battery like the generator reaches
// the private reference function.
json pn_normalize_row(const json & raw, const json & contract, const json & record,
                      const std::string & name);

// normalize_predictions(): the prediction post-pass (reference:
// normalize_predictions()).
json pn_normalize_predictions(const json & record, const json & predictions);
