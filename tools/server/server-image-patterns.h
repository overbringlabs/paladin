#pragma once

// D7 ph2 S11f Cluster B shared pattern kit - the instruction-scanner
// primitives the image-cluster ports (image_ragged_rows / image_party_names /
// image_identifier / image_financial_lines) replay against.
//
// Precedent: the table_rows port runs its reference re.* patterns as
// hand-written scanners over the codepoint domain with the GENERATED Unicode
// classes (server-unicode-classes.h - probed equivalences: re \s ==
// str.isspace, re \w == isalnum-or-underscore); the ci fold follows the
// committed py_ci_fold precedent (ASCII + U+017F, server-table-rows.cpp).
// Full Unicode case folding is out of domain (fixture-pinned; documented in
// each consumer's header).
//
// Everything works on codepoints (u32s): consumers decode UTF-8 once via the
// shared server_regex_vm kit (utf8_decode/utf8_encode) and re-encode for
// output. Spans returned by ci_word_search are CODEPOINT offsets (Python
// re span semantics on the decoded subject).

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "mtmd-vision.h"
#include "server-regex-vm.h"

// (utf8_decode/utf8_encode/u32/u32s/u32sv come from the shared VM kit via
// server-regex-vm.h; the image modules decode once and hand codepoints to
// this kit.)

namespace server_image_patterns {

using server_regex_vm::u32;
using server_regex_vm::u32s;
using server_regex_vm::u32sv;

// re.IGNORECASE fold: ASCII A-Z -> a-z plus U+017F (sharps s) -> 's'.
// Idempotent; applied to pattern words once at build time and to subject
// codepoints at compare time.
u32 ci_fold(u32 cp);
u32s ci_folded(u32s s);

// Python re \w membership (generated utility, full domain).
bool is_word(u32 cp);

// \b semantics at codepoint indices: a boundary sits where word/non-word
// membership changes (string edges count as non-word). before(i) guards the
// codepoint at i; after(end) guards the codepoint just past a match.
bool word_boundary_before(u32sv s, size_t i);
bool word_boundary_after(u32sv s, size_t end);

// \b(?:w1|w2|...)\b with re.IGNORECASE, words pre-folded (ci_folded).
// Leftmost-first: positions ascend; at each position the word list order is
// the alternation order. Word-boundary failures fall through to the next
// alternative (sre backtracking at a fixed position). Returns the first
// match's (start, end) codepoint span, or nullopt.
std::optional<std::pair<size_t, size_t>> ci_word_search(u32sv s,
                                                        const std::vector<u32s> & words_folded);

// re.split("[chars]", s, maxsplit=1): the first codepoint in chars splits the
// subject into two pieces; no hit -> one piece. chars are single codepoints
// (the reference classes are [.;\n] / [.\n] style).
std::vector<u32s> split_first(u32sv s, u32sv chars);

// PIL Image.crop((left, top, right, bottom)) with the box clamped to the
// image bounds (every reference crop site pre-clamps; the port clamps too -
// off-domain boxes degrade to the intersection instead of PIL's zero fill).
// Degenerate boxes (right <= left or bottom <= top) yield a 0x0 bitmap.
clair_vision::rgb_bitmap crop_clamped(const clair_vision::rgb_bitmap & image,
                                      int left, int top, int right, int bottom);

}  // namespace server_image_patterns
