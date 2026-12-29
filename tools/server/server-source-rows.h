#pragma once

// D7 ph1 port of clairic_runtime/source_rows.py: table-row counting
// (table_rows), list-field source bounds (list_bounds) and bounded
// list-item prediction resets (bounded_predictions), plus the pipeline's
// list-item naming helper (clairic_runtime/schema.py list_item_name).
//
// The Python reference is the golden oracle. tests/heuristics/gen_source_rows.py
// records reference outputs into tests/heuristics/source-rows.json (battery:
// fixture corpus states + targeted synthetics + seeded differential fuzz);
// tests/test-source-rows.cpp replays the battery against this port.
//
// Deliberate approximations (the battery pins every case where the two agree):
// - Python \s/\w/\d are Unicode; the port's regex classes are ASCII. The
//   hand-written tokenizer/scanner whitespace helpers recognize the FULL
//   str.isspace() set (py_space_len enumerates all 29 codepoints by
//   probe - 0x09-0x0d, 0x1c-0x20, 0x85, 0xa0, 0x1680, 0x2000-0x200a,
//   0x2028-0x2029, 0x202f, 0x205f, 0x3000; the table is shared across
//   the whitespace-scanning ports), so whitespace-adjacent patterns
//   agree. The regex \w/\d classes and the hand-written digit scans
//   remain ASCII: non-ASCII letters/digits adjacent to patterns would
//   diverge (documented limit - document text is free-form with no
//   upstream guard; flagged for ruling).
// - html.unescape (attribute values): numeric references (&#49; / &#x31;,
//   semicolon optional) are decoded with the reference's invalid-codepoint,
//   surrogate and replacement-character rules; named references pass through
//   unconverted. No named entity decodes to a value _Table inspects
//   ("1"/"row"/"rowgroup"), so this is observationally equivalent for
//   table_rows; the port decodes &#49;-style values exactly.
// - casefold()/lower() are ASCII-folded (reference casefold is Unicode).
// - str lengths for the 64-byte item-name rule count bytes, not characters
//   (reference counts characters; field names in the corpus are ASCII).
// - The HTML tokenizer is a faithful replay of html.parser.HTMLParser
//   (convert_charrefs=False) for the single feed()+close() flow table_rows
//   uses: absolute-offset goahead, incomplete-entity data fallbacks, cdata
//   (script/style) content dropping, and the AssertionError paths that
//   table_rows catches (marked-section names, _scan_name) throw
//   std::logic_error and resolve to nullopt.
// - Reference TypeErrors/AttributeErrors on malformed inputs (non-string
//   instructions, non-object specs/predictions) throw std::invalid_argument
//   instead of crashing; the shipped pipeline validates these inputs, so the
//   battery pins agreement cases only.

#include <functional>
#include <optional>
#include <string>

#include "json.h"

// Same-type alias redeclaration is legal when server-common.h is also included.
using json = common_json;

// table_rows(): number of data rows under a header row (reference:
// table_rows()). HTML branch (source matches <table followed by \s or >):
// exactly one closed table, first row a lone-<th> row, no row/rowgroup
// scope header, no span/structure ambiguity. Delimited branch: first line
// containing one of , \t ; | and a strict csv parse with uniform non-empty
// row widths, text-only header cells and at least one digit in the body.
// Returns nullopt when no branch resolves.
std::optional<int> source_rows_table_rows(const std::string & source);

// list_bounds(): {parent: count} for list-typed text/number fields whose
// instructions match the one-item-per-row pattern without negations and the
// source resolves a table count; {} when has_images, when no field qualifies,
// or when the source has no table (reference: list_bounds()). `fields` is a
// json object iterated in insertion order, like the reference dict.
json source_rows_list_bounds(const std::string & source, const json & fields,
                             bool has_images = false);

// list_item_name(): "parent.item<index>" while it fits 64 bytes, else
// "<parent[:64-len(suffix)-9]>_<sha256(parent)[0:8]>.item<index>"
// (reference: clairic_runtime/schema.py list_item_name()).
std::string source_rows_list_item_name(const std::string & parent, int index);

// bounded_predictions(): for each bounded parent, resets the (count+1)-th
// item prediction to the empty/source_structure placeholder when it exists
// in both fields and predictions and is either non-null or invalid; empty
// valid predictions are left untouched (reference: bounded_predictions()).
// item_name mirrors the reference's injected callable (the pipeline passes
// schema.list_item_name); predictions/fields/bounds are json objects in
// insertion order and the inputs are not modified.
json source_rows_bounded_predictions(
    const json & predictions, const json & fields, const json & bounds,
    const std::function<std::string(const std::string &, int)> & item_name);
