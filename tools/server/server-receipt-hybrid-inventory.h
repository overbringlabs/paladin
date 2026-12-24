#pragma once

// D7 ph1 receipt_hybrid_inventory SUBSET leaf - orchestrator ruling (a′)
// 2026-12-16 (row_omission precedent f016dde/2f8fa49): receipt_totals'
// prepare_task/validate_result hard-depend on this module's
// _from_sum_task/validate_result/inventory, so the dependency closure
// lands here as its own pair. ph2's full-module port EXTENDS THIS SAME
// FILE - no duplication, no stubbing.
//
// Subset boundary (record for ph2): the reference module
// (clairic_runtime/receipt_hybrid_inventory.py, 377 lines, sha256 in the
// golden meta) consists of exactly six functions - metadata_spans,
// unresolved_record_coverage, inventory, _from_sum_task, prepare_task,
// validate_result - plus the aliases canonical = base.canonical,
// BOOLEAN_EBNF and MAX_DECISIONS = base.MAX_BLOCKS. The subset here is
// therefore the WHOLE module: ph2 owes this file nothing beyond the
// battery extension.
//   - metadata_spans: the shared implementation lives in
//     server_receipt_totals (rt_metadata_spans) because receipt_totals'
//     _blocks builds the identical span list inline in the reference;
//     this leaf re-exports nothing and calls it.
//   - prepare_task/validate_result: full ports. prepare_task is the
//     hybrid module's own entry (base.eligible -> base.sums.prepare_task
//     -> _from_sum_task); the reference tree's only consumer of it is
//     backend.py routing, which ph2 wires.
//   - Shared surface (pattern engine, json scanners/dumps, python
//     mirrors, fsum/isclose, canonical, _blocks, _paragraphs,
//     _compatible_currencies, _selection_scores, MAX_* constants):
//     declared in server-receipt-totals.h, defined once in
//     server-receipt-totals.cpp - this leaf includes that header.
//
// Golden/battery: tests/heuristics/gen_receipt_totals.py records this
// module's outputs alongside receipt_totals' (hybrid-eligible cases are
// in the receipt-totals battery); tests/test-receipt-totals.cpp replays
// them. ph2 adds the module-native battery + generator then.

#include <string>
#include <vector>

#include "json.h"
#include "server-receipt-totals.h"

namespace server_receipt_hybrid_inventory {

using json = common_json;

// receipt_hybrid_inventory._from_sum_task(task): json null == None.
// inventory -> unresolved_coverage gate -> descriptors (<= MAX_DECISIONS)
// -> legacy-style prefix + the hybrid "exact occurrence" tail -> tasks
// (whole_total: source_block suffix; unresolved_occurrence: descriptor
// suffix) -> the packet with currency_compatible /
// unresolved_fragments_without_numeric_candidates / sha256 provenance.
json from_sum_task(const json & task);

// receipt_hybrid_inventory.prepare_task(record, field_name, has_media):
// json null == None.
json prepare_task(const json & record, const std::string & name,
                  bool has_media = false);

// receipt_hybrid_inventory.validate_result(packet, decisions): hybrid
// per-decision contract (strict raw_json parse, bool value, complete
// flag, log_probability/confidence/token score contract, joint scores,
// currency gate) over sums.validate_result; the five-class except mirror
// (ArithmeticError/AttributeError/KeyError/TypeError/ValueError).
json validate_result(const json & packet, const json & decisions);

// ------------------------------------------- battery-exposed internals

// receipt_hybrid_inventory.inventory(task): {paragraphs, unresolved,
// unresolved_coverage} - always an object (the triple is never None).
json inventory(const json & task);

// receipt_hybrid_inventory.unresolved_record_coverage(source, start, end,
// monetary): json array of {span, text, reason[, occurrence_ids]}.
json unresolved_record_coverage(const std::string & source, int64_t start,
                                int64_t end, const json & monetary);

}  // namespace server_receipt_hybrid_inventory