#pragma once

// D7 ph2 S11f Cluster B segment 3 port of clairic_runtime/image_financial_lines.py
// (reference sha256 recorded in tests/goldens/image-financial-lines.json meta):
// the printed-financial-line extraction lane - the label/amount line parser,
// the row-band gate over RGB images, the scope classifier for list fields
// (tax/fee/charge), the encode-time prepare orchestration (one child request
// per band + a presence gate per selected field) and the assemble-side answer
// builder.
//
// Surface (reference line refs @ the recorded sha):
//   ifl_role()                 - role (89-97): summary/payment/tax/fee/charge
//   ifl_scope()                - scope (100-181): "tax"/"fee"/"charge"/None
//   ifl_parse()                - parse (184-198): (label, amount)/None
//   ifl_bands()                - bands (201-216): row bands/None
//   ifl_prepare()              - prepare (219-305)
//   ifl_assemble()             - assemble (308-393)
//
// Reuse (never re-derived):
//   band runs                  itr_runs (server-image-table-rows.h - the
//                               reference itself calls image_table_rows._runs)
//   mutual-exclusion detects   itr_detect (server-image-table-rows.h) /
//                               irr_detect (server-image-ragged-rows.h)
//   ci fold / \b / crop        server_image_patterns (server-image-patterns.h -
//                               the kit names this module as a consumer)
//   Unicode classes            uc_space / uc_word / uc_digit (server-unicode-
//                               classes.h - generated, full-domain probed)
//   utf8 codec                 server_regex_vm::utf8_decode/utf8_encode
//   number normalization       pn_normalize + pn_error (server-printed-numbers
//                               .h - the reference calls printed_numbers.
//                               normalize; the parse result feeds it verbatim)
//   row validation             pn_validate_schema + ar_schema (server-printed-
//                               numbers.h / server-ar-schema.h - the reference
//                               validates each row against ar.schema(items))
//   truthiness / max_items     json_value_truthy, image_rows_max_list_items
//   EncodedRequest tuple + encode  itr_encoded / itr_encode_fn (shared with the
//                               table_rows port - the ragged precedent)
//   grayscale / bicubic resize clair_pix::to_grayscale (convert("L") L24),
//                               mtmd::resize_pillow_rgb RESIZE_ALGO_BICUBIC
//   sha256                     hash_sha256_hex (vendor::hash)
//
// Error contract (reference raises, the port re-raises):
//   - missing record/annotation/prediction/plan keys -> common_json_error (the
//     reference's KeyError from record["_meta"][...], predictions[query],
//     predictions[child], predictions[plan["presence"]], plan["spec"],
//     spec["items"]["properties"], copy["confidence"], copy["p_null"],
//     record["_financial_line_plans"]).
//   - record["fields"].pop(child) with NO default (293) -> explicit
//     common_json_error throw when the child is missing (the table_rows
//     precedent); the sibling pops (294-295) carry default None.
//   - parse on a non-str line -> pn_error("TypeError", "Missing literal image
//     line") (185-186); the assemble parse loop catches pn_error where the
//     reference catches (ValueError, TypeError, OverflowError) - pn_normalize's
//     InvalidOperation boundary surfaces as ValueError "Unsupported printed
//     number" (printed_numbers port), so no OverflowError source exists.
//   - the score gate (355-368) -> pn_error("ValueError", "Invalid financial-
//     line model scores").
//   - next() StopIteration domains (328-333: the text/number property picks -
//     scope() guarantees exactly one of each in every recorded plan spec) and
//     the [0] gate-name index (289: the stub contract returns one task per
//     field) are unreachable in domain; both throw std::logic_error as the
//     crash equivalent.
//   - non-str "type"/"instructions" values inside specs/children: the
//     contract layer owns typing upstream; the reference's TypeError crash
//     boundaries (sorted() comparison at 116-119, re.search at 132-137) are
//     transcribed as std::logic_error, the explicit isinstance gates (103,
//     111, 122-124) as plain None returns.
//
// Documented domain limits (the battery pins every in-domain case):
//   - image.mode != "RGB" gate (203): rgb_bitmap is RGB by construction
//     (clair_vision::image_to_rgb guarantees the mode).
//   - request.images[0].to_pil() / record["_original_images"][0] image
//     resolution (233-234): the caller resolves the image per the reference
//     rule and passes it in (PIL objects are not JSON-serialisable; prepare
//     takes const rgb_bitmap &).
//   - the encode callback is a parameter (the reference receives the backend
//     encode callable); the batteries replay it with the deterministic stub
//     documented at itr_encode_fn - the production encode wiring is the
//     executor layer's (S13), not this module's. The stub's child tasks are
//     3-element arrays by contract (the reference's tuple unpacking at 252
//     requires exactly 3; element count is not re-checked).
//   - ci folding follows the committed kit precedent: ASCII A-Z plus U+017F
//     (server-image-patterns.h). Full Unicode case folding is out of domain
//     (fixture-pinned): subject characters whose Python re.IGNORECASE fold
//     maps onto a pattern letter beyond ASCII/U+017F (e.g. U+212A KELVIN SIGN
//     vs 'k') diverge by design.
//   - scope()'s instructions.lower() (125): the port applies the ASCII fold
//     plus the two probed full-domain mappers into [a-z] (U+0130 -> i + U+0307,
//     U+212A -> k; a full 0x80-0x10FFFF CPython probe found no other). Other
//     non-ASCII input stays codepoint-identical (their lower() images contain
//     no [a-z], so the findall runs are unaffected).
//   - non-finite p_null/log_probability cannot travel through JSON goldens;
//     the isfinite gate branches stay unpinned (the table_rows precedent).
//   - numpy float64 arithmetic is reproduced operation-for-operation; the
//     bands mean gate is an exact integer count / count division. The
//     probability sum/log/exp chain is IEEE-754 double (the sum keeps the
//     reference's int-vs-float promotion: all-int log_probabilities sum as
//     int64, then + math.log(event) promotes to double).
//   - L-20261216-02: no reference into json children is held across a
//     parent mutation - the plans loop copies `previous` before the pop
//     loop, the child pop loop re-binds through record.at() per use, and
//     annotations are only read by key.

#include <cstddef>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "json.h"
#include "server-image-table-rows.h" // itr_encoded / itr_encode_fn (shared)

// Same-type alias redeclaration is legal when server-common.h is included.
using json = common_json;

namespace clair_vision {
struct rgb_bitmap;
}

// role(label) (89-97): whitespace-normalize (" ".join(split())), rstrip(": "),
// then _SUMMARY fullmatch -> "summary", _PAYMENT search -> "payment",
// _TAX search -> "tax", _FEE search -> "fee", else "charge".
std::string ifl_role(const std::string & label);

// scope(spec) (100-181): the financial-line scope classifier over a list
// field spec. None -> nullopt; "tax"/"fee"/"charge" otherwise.
std::optional<std::string> ifl_scope(const json & spec);

// parse(line) (184-198): one printed line -> (label, normalized amount) or
// None -> nullopt. The amount is pn_normalize(cell, {"type": "number",
// "decimals": 2}) - its pn_error propagates (the assemble loop catches).
// A non-str line raises pn_error("TypeError", "Missing literal image line").
std::optional<std::pair<std::string, json>> ifl_parse(const json & line);

// bands(image) (201-216): the row-band gate. Width >= 100, white corner
// pixel, mean(grey < 200) <= 0.22, itr_runs of the row-any raster with
// 2 <= count <= MAX_LIST_ITEMS and every band 8..32 tall. None -> nullopt.
std::optional<std::vector<std::pair<int, int>>> ifl_bands(const clair_vision::rgb_bitmap & image);

// prepare(request.fields, encoded, encode, image_count, has_documents, image)
// (219-305). image_count/has_documents mirror the len(request.images) != 1 /
// request.documents gates (231); image is the resolved source image (see the
// domain limits above). Returns the encoded tuple unchanged on every
// passthrough branch; on the work path the record carries
// _financial_line_queries/_financial_line_plans and the rebuilt
// _ar_tasks/_ar_task_salts/_ar_prefix/_ar_group_prefixes.
itr_encoded ifl_prepare(const json & request_fields, itr_encoded encoded,
                        const itr_encode_fn & encode, size_t image_count,
                        bool has_documents, const clair_vision::rgb_bitmap & image);

// assemble(record, predictions) (308-393).
json ifl_assemble(const json & record, const json & predictions);
