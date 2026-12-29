#pragma once

// Port of D7 ph2 S11e Cluster A html_rows (reference: clairic_runtime/html_rows.py,
// sha256 recorded in tests/goldens/html-rows.json meta): table extraction from
// HTML source. The reference drives the CPython 3.10 html.parser replay (_Tables
// subclass of HTMLParser) and returns list[list[dict]] | None.
//
// Surface:
//   html_rows_tables(source)  ->  optional<json>  (reference tables(source))
//
// Error contract (reference tables(), verbatim):
//   - ValueError / TypeError raised inside feed()+close()  ->  nullopt.
//     The only reachable raise is the decimal-charref int digit limit
//     (sys.int_max_str_digits = 4300, leading zeros counted; CPython 3.10.13
//     probe) inside html.unescape; it surfaces as html_value_error -> nullopt.
//   - Unbalanced-markup AssertionError (reference markupbase._scan_name:
//     "unknown status keyword '<kw>' in marked section" and the
//     "expected name token after '<!['" sibling)  ->  std::logic_error
//     propagates OUT of html_rows_tables (the reference does not catch it).
//   - Post-parse gate: parser.invalid || depth != 0 || row is open || cell is
//     open  ->  nullopt; otherwise the extracted tables.
//
// Parser faithfulness notes (mirrors the D7 ph1 server-source-rows.cpp HTML
// tokenizer, ported to code points; the reference tokenizer is the CPython
// 3.10.13 stdlib html.parser + markupbase):
//   - convert_charrefs=True end-to-end: text runs are bounded by '<' and
//     html.unescape applies to every data deliverable except the raw paths
//     inside cdata_elem mode (verbatim, reference goahead).
//   - feed()+close() == one goahead pass with end semantics: the amppos
//     trailing-'&' deferral only delays the flush to close(), and the k<0
//     incomplete-tag break consumes at end (find '>' / '<' / +1); handler
//     call order is identical (proved by the battery replay).
//   - position() == the absolute code-point index of getpos() (offsets[]
//     line-start table eliminated: offsets[line-1] + column is the index).
//   - str.strip()/str.lower() are Unicode in the reference; the port folds
//     ASCII A-Z only (strip uses the full py_space set via is_py_space;
//     lower affects tag/attr names and the aria-hidden value compare -
//     documented approximation, ASCII corpus).
//   - re.IGNORECASE literal compares fold ASCII case AND U+017F (Latin small
//     letter long s): CPython SRE probes confirm '\u017f' matches 's' under
//     re.I, so the hand-written style/cdata/marked-section scans fold it too.
//     (The shared server-regex-vm.cpp ascii_lower_cp folds ASCII only -
//     committed behavior; table_rows VM patterns keep VM semantics.)
//   - The HTML5 named-entity table is generated verbatim from CPython
//     3.10.13 html/entities.py (2231 entries; regen: gen_html_rows.py
//     --emit-entities); the longest-prefix fallback loop is 1:1 with
//     html.unescape._replace_charref (html/__init__.py, sha in golden meta).
#include <optional>
#include <string>

#include "json.h"

// Same-type alias redeclaration is legal when server-common.h is included
// (server-ar-schema.h, server-source-rows.h precedent).
using json = common_json;

// Reference html_rows.tables(source): list[list[dict]] | None.
std::optional<json> html_rows_tables(const std::string & source);
