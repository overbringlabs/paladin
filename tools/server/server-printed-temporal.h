#pragma once

// D7 ph1 port of clairic_runtime/printed_temporal.py: the prompt-side
// printed date/time module - explicit_fields gating, clock()/day() parsing,
// normalize(), prepare() spec rewriting and normalize_predictions()
// integration.
//
// The Python reference is the golden oracle. tests/heuristics/
// gen_printed_temporal.py records reference outputs into
// tests/heuristics/printed-temporal.json (guard/format matrices + a month
// name sweep generated from calendar + seeded differential fuzz);
// tests/test-printed-temporal.cpp replays the battery against this port.
//
// Deliberate approximations (the battery pins every case where the two
// agree; L-20261215-03 checklist applied):
// - Python \s is Unicode-wide. The hand-written scanners (clock, datetime
//   split, strptime whitespace runs) recognize the FULL str.isspace()
//   set: py_space_len enumerates all 29 codepoints by probe (0x09-0x0d,
//   0x1c-0x20, 0x85, 0xa0, 0x1680, 0x2000-0x200a, 0x2028-0x2029,
//   0x202f, 0x205f, 0x3000), the table shared with
//   server-source-rows/server-row-omission. The std::regex instruction
//   searches (_LITERAL/_DERIVED/_DOCUMENT_DATE) run on a FULLY
//   NORMALIZED copy of the instructions (py_normalize_for_regex, built
//   on the shared generated utility server-unicode-classes):
//   whitespace -> ' ', Nd -> ASCII digit, \w -> 'a', the three
//   currencies -> '$', everything else -> '#'. Pure-ASCII output makes
//   std::regex's \b/\w/\s/\d agree with Python's Unicode classes on the
//   original text - word stays word, non-word stays non-word, so
//   boundary structure is preserved. The battery pins U+3000/U+2000/
//   U+205f/U+202f separator cases plus multilingual adjacency and
//   non-ASCII-digit instruction cases (resume#4 ruling (a): the
//   SPURIOUS \b class - out-of-table scripts counted as non-word where
//   Python \w sees them - is retired with this normalization; the same
//   map landed in printed_numbers).
// - \d in the std::regex classes was the instruction-side limit; the
//   normalization folds instruction digits (net ٣٠). The VALUE-side
//   scans (strptime token matcher, date/time validation, numeric
//   fallback) remain hand-written ASCII byte scans: a different
//   mechanism from the regex classes (normalization cannot reach
//   them), and ASCII on both sides of the parity corpus; non-ASCII
//   digits inside extracted values would diverge (documented residual -
//   instructions are free text validated only as a string,
//   contracts.py:44-45; no upstream guard exists).
// - Homoglyph residual (same family as printed_numbers): a non-ASCII
//   \w character normalized to 'a' can complete an ASCII keyword the
//   reference would not match literally - divergence direction: port
//   matches, reference does not. Accepted (ruling (b)): a sentinel
//   redesign would break the intentional normalization; the trigger
//   adjacency is contrived, not natural.
// - strptime is replayed as a token matcher over the 9 fixed formats with
//   _strptime's directive patterns (%Y \d\d\d\d, %m 1[0-2]|0[1-9]|[1-9],
//   %d 3[0-1]|[1-2]\d|0[1-9]|[1-9]|" [1-9]"), month names from the C
//   locale sorted longest-first (stable) and matched case-insensitively
//   exactly as _strptime compiles them; the full-match requirement is
//   threaded through the matcher (need_end), so backtracking equals the
//   regex. English month names have no prefix collisions, so the
//   alternation order is unobservable beyond content. Format whitespace
//   runs are \s+ (scanner-based, the full str.isspace() set).
// - name.casefold() is an ASCII fold: the reference casefolds field names
//   against _DATE_ROLES (printed_temporal.py:41); names are machine-built
//   child names or user JSON keys - uncased scripts (CJK etc.) fold
//   identically on both sides; only characters with non-ASCII case maps
//   (ß, İ, ligatures - probed) would diverge (documented limit).
// - Reference KeyErrors/TypeErrors/AttributeErrors on malformed inputs
//   (spec missing type/items, non-object record/predictions/answers,
//   non-string record input) throw std::invalid_argument instead of
//   crashing; the shipped pipeline rejects these upstream (contracts.py:
//   37-43 type/options, 89-94 items; records machine-built at
//   backend.py:155-165, 295-303; input a pydantic str, api.py:110), so
//   the battery
//   pins agreement cases only. temporal_error carries the reference
//   exception class name ("ValueError"/"TypeError") for the golden
//   comparison; it derives from std::invalid_argument so the
//   normalize_predictions catch mirrors the reference's
//   except (TypeError, ValueError).

#include <stdexcept>
#include <string>
#include <utility>

#include "json.h"

// Same-type alias redeclaration is legal when server-common.h is also included.
using json = common_json;

// The reference's ValueError/TypeError, tagged with the Python exception
// class name so golden error cases compare exactly. Derives from
// std::invalid_argument; normalize_predictions catches it where the
// reference catches (TypeError, ValueError), while the malformed-input
// crash equivalents (plain std::invalid_argument) propagate like the
// reference's KeyError/AttributeError.
struct temporal_error : std::invalid_argument {
    temporal_error(std::string type_name, std::string message);
    std::string type_name;  // "ValueError" or "TypeError"
};

// explicit_fields(): adds source_only=true to specs whose instructions
// print/copy a date verbatim for a date role (or name it dates), unless a
// derived/computed word appears. Guard precedence mirrors the reference:
// (type not in TYPES and not a date list) or "source_only" in spec or
// "null_threshold" in spec or truthy knowledge -> untouched. Membership
// (not truthiness) gates source_only/null_threshold here. (reference:
// explicit_fields()).
json printed_temporal_explicit_fields(const json & fields);

// clock(): fullmatch \s*(\d{1,2}):(\d{2})(?::(\d{2}))?\s*([AP]\.?M\.?)?\s*
// (IGNORECASE) -> "HH:MM:SS"; meridiem hours 1-12 only, PM adds 12 after
// the mod-12 fold. ValueError "Unsupported printed time" /
// "Invalid 12-hour clock" / "Invalid printed time". (reference: clock()).
std::string printed_temporal_clock(const std::string & value);

// day(): strip, then the 9 strptime formats ("%Y-%m-%d", "%Y/%m/%d",
// "%Y.%m.%d", "%B %d, %Y", "%b %d, %Y", "%B %d %Y", "%b %d %Y",
// "%d %B %Y", "%d %b %Y"), then the numeric fallback
// (\d{1,2})([-/.])(\d{1,2})\2(\d{4}) with set-deduplicated readings;
// exactly one valid ISO date or ValueError "Unsupported or ambiguous
// printed date". (reference: day()).
std::string printed_temporal_day(const std::string & value);

// normalize(): null -> null; non-string -> TypeError; kind "time"/"date"
// dispatch to clock()/day(); kind "datetime" splits
// (.+?)(?:T|\s+(?:at\s+)?)(time-group) over the stripped value and
// returns day + "T" + clock (day evaluated first - the reference's
// left-to-right order is sequencing-pinned); other kinds -> ValueError
// "Unsupported temporal type". (reference: normalize()).
json printed_temporal_normalize(const json & value, const std::string & kind);

// prepare(): for each source_only-truthy spec: date-list specs get
// items="text" + the COPY_INSTRUCTION appended in place; TYPES specs are
// replaced by {type:"text", nullable: carried verbatim (default true),
// instructions + COPY_INSTRUCTION} and registered in kinds. Returns
// (fields, kinds). (reference: prepare()).
std::pair<json, json> printed_temporal_prepare(const json & fields);

// normalize_predictions(): for every _meta.printed_temporal entry, stamp
// printed_value, then reset to not_in_source (printed absent from the
// record input, no media payload) or normalize via printed_temporal_
// normalize (failures -> invalid_printed_temporal). Valid gating, media
// bypass, span/confidence preservation and non-string kinds follow the
// reference exactly. (reference: normalize_predictions()).
json printed_temporal_normalize_predictions(const json & record,
                                            const json & predictions);
