#pragma once

// Shared Unicode classification utility (L-20261215-03 rule 1: character
// tables by generation, never hand-transcribed or hand-scoped).
//
// The classification table is GENERATED: tests/heuristics/gen_unicode_classes.py
// probes CPython for every codepoint 0x0000-0x10FFFF (str.isspace, re \d +
// int() value, re \w, str.isdigit, unicodedata.category == "Sc", str.isalpha,
// chr(cp).upper() - the exact predicates each consumer uses),
// range-compresses the runs, and writes server-unicode-classes-data.inc (the
// compiled table + the sparse upper map) plus tests/heuristics/
// unicode-classes.json (meta provenance, the recorded ranges, the sparse
// upper map, and the differential battery). tests/test-unicode-classes.cpp
// replays both: battery-vs-probe (oracle spot-check at every range boundary
// + seeded samples + upper corners) and full-domain sweeps of the compiled
// tables against the recorded ranges/upper map.
//
// Consumers: server-printed-numbers.cpp (regex-subject normalization, the
// hand-written split scanner's word boundaries, prepare's child-suffix
// isdigit gate), server-printed-temporal.cpp (instruction normalization) and
// server-grounding.cpp (numeral sign walks: currency symbols + accounting
// detection); the ph1 queue (source_sums/math/receipt_totals) + ph2.
//
// Probed equivalences recorded in the golden meta (0 mismatches over the
// full domain, CPython 3.10.13): str.isspace == re \s, re \d == category Nd,
// re \w == isalnum-or-underscore, str.isalpha == category L*. Note re \w
// includes ASCII '_' (Python word character) - a hand-scoped isalnum check
// diverges there.

#include <cstddef>
#include <cstdint>

namespace unicode_classes {

// str.isspace() membership (== re \s over the full domain).
bool uc_space(uint32_t cp);

// re \w membership: Unicode alphanumerics plus '_' (== isalnum-or-underscore,
// probed). Letters of every script, Nd digits, digit-property characters
// (superscripts, circled digits, ...) and ASCII letters/digits/'_'.
bool uc_word(uint32_t cp);

// re \d membership: the Nd class (decimal digits of every script).
bool uc_digit(uint32_t cp);

// str.isdigit(): Nd plus the digit-property characters (\d false, \w true -
// probed; e.g. U+00B2, U+2460).
bool uc_isdigit(uint32_t cp);

// unicodedata.category == "Sc" membership: the currency-symbol class
// ($, €, £, ¥, ¢, ...). No regex equivalent - probed directly (the
// generator's recorded predicate). Disjoint from space/digit/word (pinned
// by the test's range invariants).
bool uc_scur(uint32_t cp);

// str.isalpha() membership: the L* categories of every script (probed,
// cross-checked against unicodedata.category - 0 mismatches recorded).
// Implies uc_word; disjoint from uc_digit/uc_isdigit/uc_scur (pinned by
// the test's range invariants).
bool uc_alpha(uint32_t cp);

// The decimal value (0-9) of an Nd codepoint - the ASCII-fold value the
// printed-number normalization uses. Meaningful only when uc_digit(cp).
uint32_t uc_nd_value(uint32_t cp);

// The sparse str.upper() map: cps/len receive the upper-mapped codepoints
// (1+ entries; e.g. U+00DF -> "SS", U+017F -> "S", U+FB03 -> "FFI",
// U+0390 -> three codepoints). false = identity (upper(chr(cp)) == chr(cp),
// probed). Zero-copy view into the generated table (sorted by cp,
// binary-searched; generator invariant pinned by test-unicode-classes
// "upper_sweep"), valid for the program duration.
bool uc_upper_map(uint32_t cp, const uint32_t *&cps, size_t &len);

}  // namespace unicode_classes
