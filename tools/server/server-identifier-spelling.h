#pragma once

// INT-1 S3a2 port of the field-transform chain at the reference encode()'s
// entry (backend.py:467-513) + the post-gather normalize leg
// (backend.py:1412-1414): entity_scope.prepare -> identifier_scope.
// prepare_fields -> [preserve_scalar_fields, the S3a leg] -> expand ->
// identifier_spelling.prepare -> the _source_row_names update; the
// normalize side stamps identifier_spelling contracts after the printed_
// temporal / printed_numbers legs (the run_chain normalize chain).
//
// Reference map (/tmp/clairic-ref/clairic_runtime/, sha256 recorded in the
// .cpp; line refs at the recorded shas):
// - entity_scope.py:15-37 prepare: COPY_NAME_INSTRUCTION (:5) appended to
//   text specs without truthy knowledge whose FIRST sentence (re.split
//   "[.\n]", instructions, maxsplit=1, take [0], :27) matches \bname\b
//   (icase) AND a _ROLE word AND NO _OTHER_VALUE word (:28-31). The
//   has_media gate (:18-19) returns the input unchanged.
// - identifier_scope.py:58-89 prepare_fields: generic-name fields
//   (name.casefold() in {"reference","value"}, :6) with type "text", no
//   truthy knowledge, nullable not explicitly false, no "enum" key
//   (:65-73); instructions a str matching _LITERAL and NOT _TRANSFORM /
//   _STATE_TEXT / _literal_target, with a non-excluded _PURCHASE_ORDER
//   positive and NO _OTHER_ROLE positive (:76-84). A match appends
//   ROLE_NOTE (:5) when not already a suffix (:86-87); the label
//   "purchase_order_reference" is set regardless (:88). Returns
//   (scoped_fields, labels) - scoped_fields is the input object when
//   nothing changed (:89).
// - identifier_spelling.py: VERSION (:12), INSTRUCTION (:16), decode_wire
//   (:19-28), prepare (:31-61) and normalize_predictions (:64-102) port
//   here (S3a2). The S3c view-chain builders prepare_pdf_tasks /
//   prepare_many_image_tasks / prepare_fallback (:105-235) land below;
//   fallback_record / merge_fallback (:238-281) are decode-side and live
//   in the executor lane (server-executor.cpp).
//
// Domain limits (house precedents; the genbutsu battery pins in-domain):
// - Python re \b/\w is Unicode-aware; std::regex ECMAScript \b is the
//   ASCII byte class - the printed_numbers precedent
//   (server-printed-numbers.cpp:299-350). Divergence needs a non-ASCII
//   word character adjacent to a keyword boundary.
// - Python `$` (no MULTILINE) matches at end-of-string OR just before a
//   trailing newline; std::regex `$` is end-only. _EXCLUDED and
//   _LITERAL_COMMAND_NEGATION are clause-end anchored - the port
//   emulates the second position (is_clause_search).
// - _QUOTED_LITERAL_TARGET's curly-quote content classes ([^"\n],
//   [^'\n]) exclude single CODEPOINTS; a byte regex class would exclude
//   the constituent bytes (every CJK/EUR character carries 0x80-0xBF
//   continuation bytes). The port emulates the codepoint exclusion with
//   a sequence lookahead per byte: (?:(?!(?:”|\n))[\s\S])+ (the ASCII
//   quote / backtick classes are unambiguous in UTF-8 and stay).
// - str.casefold() membership for the ASCII generic-name set: per-byte
//   ASCII lowercase is equivalent (no non-ASCII string casefolds to
//   "reference"/"value").
// - decode_wire walks codepoints through the house lenient UTF-8 decode
//   (server-integration.cpp:120-144 lineage): CESU-8-encoded surrogates
//   surface in 0xD800-0xDFFF and reject per :22-23; stray bytes pass
//   through as single-byte codepoints and re-encode byte-exact.
// - normalize's Draft2020 validation reuses server_grounding::
//   js_schema_is_valid - the shared S11-ph2 surface, the
//   server-extraction-generative.cpp:350-357 precedent. A schema
//   "pattern" on a string value throws std::logic_error - the inherited
//   documented domain limit (server-grounding.h:298-299).
//
// Error contract (house map, server-ar-schema.h:66-72):
// - KeyError -> common_json_error (the natural at() throw); propagates
//   (the reference's except (ValueError, TypeError, ValidationError)
//   at identifier_spelling.py:97 misses it too).
// - ValueError (decode_wire) -> std::invalid_argument, exact reference
//   message; normalize catches it (the :97 parity).
// - TypeError parity: str concatenation on a non-str instructions and
//   the non-object contract subscript land on the CAUGHT failure path
//   (the reference's except covers TypeError there); the AttributeError
//   parity (non-object fields / spec / answer / _meta reads) throws
//   std::logic_error "crash" guards - the pn precedent
//   (server-printed-numbers.cpp:1459-1481, image_focus server-image-
//   focus.cpp:25-40). identifier_scope's isinstance guards (:66-68)
//   make a non-object spec a SKIP, not an error; entity_scope has no
//   such guard - its spec.get raises.

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "json.h"
#include "server-image-table-rows.h"  // itr_encoded / itr_encode_fn (the shared
                                      // tuple + callback); rgb_bitmap via mtmd-vision.h

namespace server_identifier_spelling {

using json = common_json;
// Model-flag pins (clairic-flash, backend.py:400-422; large.py:23 flips
// PRESERVE_IMAGE_ENTITY_NAMES to True - the leg stays ported, the gate
// pins):
inline constexpr bool preserve_image_entity_names = false;  // backend.py:416
inline constexpr bool spell_visual_po_references = true;    // backend.py:410

// entity_scope.py:5 - byte-exact (leading space included).
extern const std::string entity_copy_name_instruction;

// identifier_scope.py:5 - byte-exact (leading space included).
extern const std::string identifier_role_note;

// identifier_spelling.py:12 / :16 - byte-exact.
extern const std::string identifier_spelling_version;
extern const std::string identifier_spelling_instruction;

// entity_scope.prepare(fields, *, has_media) (entity_scope.py:15-37).
json entity_scope_prepare(const json & fields, bool has_media);

// identifier_scope.prepare_fields(fields, *, has_media)
// (identifier_scope.py:58-89) -> (scoped_fields, query_labels); the
// labels map name -> "purchase_order_reference" in fields order.
std::pair<json, json> identifier_scope_prepare_fields(const json & fields,
                                                      bool has_media);

// decode_wire(value) (identifier_spelling.py:19-28): str-only, rejects
// unpaired surrogates (55296..57343) and invalid separators with the
// exact reference ValueError messages; returns the every-other-codepoint
// gather (value[::2]).
std::string decode_wire(const json & value);

// prepare(record, public_fields, query_labels, *, has_media)
// (identifier_spelling.py:31-61): mutates + returns record - the wire
// spec (the record field spec minus minLength/maxLength/pattern, the
// instructions prefixed with INSTRUCTION) replaces record["fields"][name]
// for every eligible query label; record["_meta"]
// ["identifier_spelling"] carries the contracts when any exist.
json prepare(json record, const json & public_fields,
             const json & query_labels, bool has_media);

// normalize_predictions(record, predictions)
// (identifier_spelling.py:64-102): the post-gather stamp pass.
json normalize_predictions(const json & record, const json & predictions);

// ---- the S3c view-chain builders (identifier_spelling.py:105-235) ----
//
// The encode-callback options (server-image-table-rows.h:114-127) carry the
// four row-module keys; the builders add the reference's view kwargs as
// flag keys (pdf_spelling_view / po_detail_view /
// identifier_spelling_disabled). The production adapter resolves the
// raster source via closure and reads only the flags + image_view_key -
// the stub-visible "views" log mirrors the itr/iir precedent (the
// production child encode never reads it). The child json extends the
// contract with "_typed" / "_eos" (the production adapter reports them; a
// battery stub omitting both exercises the reference's pass branches -
// typed None, eos equal). The child "record" is the full record json (the
// modules read the documented three keys; prepare_fallback stores the
// child record for the executor's fallback_record leg, which reads
// _ar_tasks off it).

// identifier_spelling.py:13-15 - byte-exact.
extern const std::string pdf_view_id;
extern const std::string many_image_view_id;
inline constexpr int64_t many_image_max_pixels = 800000;

// prepare_pdf_tasks(request, encoded, encode, *, enabled)
// (identifier_spelling.py:105-155): the PDF PO spelling view - the child
// encode runs identifier_view + pdf_spelling_view over the selected
// active wire contracts with image_views=originals (pdf_pages =
// originals[image_count:], :123-124); the merged record stamps
// _meta.identifier_spelling_pdf_view. image_count mirrors
// len(request.images); originals the caller-resolved
// record["_original_images"] rasters.
itr_encoded prepare_pdf_tasks(const json & request_fields, itr_encoded encoded,
                              const itr_encode_fn & encode, bool enabled,
                              bool has_documents, size_t image_count,
                              const std::vector<clair_vision::rgb_bitmap> & originals);

// prepare_fallback(request, encoded, encode)
// (identifier_spelling.py:158-183): the scalar-contract fallback child -
// identifier_spelling_disabled over every active contract name (no wire
// filter, :166); the child record lands at
// record["_identifier_spelling_fallback"] for the executor's
// fallback_record / merge_fallback legs. No image_views (:170-172).
itr_encoded prepare_fallback(const json & request_fields, itr_encoded encoded,
                             const itr_encode_fn & encode);

// prepare_many_image_tasks(request, encoded, encode)
// (identifier_spelling.py:186-235): the PO image detail view - 3 or 4
// images, no documents (:191); the child encode runs identifier_view +
// po_detail_view over the selected active wire contracts with
// image_views=originals (the count must match image_count, :205-206);
// the merged record stamps _meta.identifier_spelling_image_view.
itr_encoded prepare_many_image_tasks(const json & request_fields,
                                     itr_encoded encoded,
                                     const itr_encode_fn & encode,
                                     size_t image_count, bool has_documents,
                                     const std::vector<clair_vision::rgb_bitmap> & originals);

}  // namespace server_identifier_spelling
