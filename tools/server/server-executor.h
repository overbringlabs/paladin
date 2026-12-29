#pragma once

// S12 Wave 2 — the multi-pass orchestration executor (design source:
// the S8 forward-pass audit + the oracle provenance record (line 44).
// The reference runtime's per-request shape is a FIXED DAG, not an
// open loop: pass 1 = one batch (AR/generative tasks + one typed head-readout
// item, single worker thread), then five generative-only re-query stages —
// null recovery, row omission, identifier-spelling fallback, date supplement,
// receipt totals — each at most once, recovery depth <= 2, a 600 s global
// deadline, and per-stage swallow-vs-propagate error semantics. `usage.passes`
// is a METRIC DEFINITION (max completion-tokens of the request's longest
// single generative unit, recovery retries folded into the unit's own count),
// not a forward-pass tally.
//
// Reference pins (all reads from /tmp/clairic-ref, sha recorded in the golden
// meta of tests/goldens/server-executor.json):
// - backend.py:1372-1490  predict_async — the DAG: pass-1 gather, normalize
//   chain, identifier fallback, date supplement, receipt totals, bounded
//   list assembly.
// - backend.py:949-1158   _ar/_ar_all + null recovery (trigger predicate
//   :1066-1098, repair record :1123-1158, fold rule :1099-1115).
// - backend.py:1117-1120  row-omission call site (prepare/merge ported as
//   pure functions: server-row-omission.{h,cpp}).
// - backend.py:1160-1291  _encode_receipt_repairs + _complete_receipt_sums
//   (selector packets, batches of 32, cap 8, validate + update rule).
// - backend.py:1293-1370  _encode_request — _date_supplement / _receipt_sum_fields
//   record construction (both TEXT-ONLY gated).
// - backend.py:1584-1643  the usage block — compute_usage() below mirrors it
//   term for term.
// - batch_completion.py:328-449  first-item/cohort gating (plan + omit +
//   unexecuted accounting); :18-25 unused_prediction; :129-147 _completed_null;
//   :66-127 _ordinary_lists; :150-198 _row_cohorts; :201-278 _cohort_proof.
// - identifier_spelling.py:238-281  fallback_record + merge_fallback fold.
// - native.py:433  unit tokens = len(output) INCLUDING EOS; :470-504 the typed
//   head readout is prefill-only — head-readout units contribute 0 tokens.
// - __init__.py:4  MAX_OUTPUT_TOKENS = 256 (ordinary); image_rows.py:11
//   INVENTORY_OUTPUT_TOKENS = 2048; backend.py:1220 "_ar_max_output_tokens": 8
//   (receipt selector); receipt_hybrid_inventory.py:357-358 pins 1 <= tokens <= 8.
// - backend.py:420-422  REQUEST/DATE_SUPPLEMENT/RECEIPT_SUPPLEMENT timeouts = 600.
// - settings.py:28-29  max_concurrency must be 1 — the reference forbids
//   concurrency; per-slot pass-chain admission below is paladin-only design on
//   the S8 ENCODE-guard precedent (S8 audit record).
//
// Layering: this module is the ORCHESTRATION + ACCOUNTING brain. It owns the
// stage order, the once-only/depth/budget rules, the error semantics, the
// trigger predicates (pure ports of the reference predicates), the pure merge
// rules (null-recovery fold, identifier-fallback fold, row-omission merge via
// the ported pure functions, date annotate/merge via server-source-dates,
// receipt validate/update via server-receipt-totals), the usage formulas, the
// cohort-gating decisions, and the admission budgets. It does NOT own decode,
// tokenization, or prompt surgery: every generative re-query goes through an
// INJECTED stage runner (the server integration supplies the real runner on
// top of server-generative-decode; the battery supplies mocks; the smoke
// harness supplies a model-backed runner). Runner failures hit the reference's
// own per-stage error semantics: stages d/e swallow (backend.py:1453-1454,
// :1475-1477), stages a/b/c propagate.
//
// Documented Wave-2 limits (verdict report carries the full list):
// - The serving surface today is head-only/text-only (server-extraction.cpp
//   rejects the generative types), so stages a/b/c triggers are structurally
//   false on it and stage e is gated by the decoder stamp
//   (predictions[name]["decoder"] != ar.VERSION -> skip, backend.py:1183).
//   The machinery is complete and battery-verified; it activates when the
//   generative routing lands.
// - The handler-side re-query runner needs a decode-capable context held by
//   the pass chain (slot-hold chain = S13 surface; server-task.h is outside
//   this wave's write-set). On the HTTP handler path the date-supplement
//   runner reports backend-unavailable, which the reference's own swallow
//   semantics absorb (stage d exception -> ({}, []), backend.py:1453-1454);
//   the swallow is traced and logged, never silent.

#include "json.h"

#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace server_executor {

using json = common_json;

// ---------------------------------------------------------------------------
// Reference constants (citations above; the generator records each pin's sha).
// ---------------------------------------------------------------------------
namespace ref {

inline constexpr int64_t request_timeout_s          = 600; // backend.py:420
inline constexpr int64_t date_supplement_timeout_s  = 600; // backend.py:421
inline constexpr int64_t receipt_supplement_timeout_s = 600; // backend.py:422
inline constexpr int     max_output_tokens          = 256;  // __init__.py:4
inline constexpr int     inventory_output_tokens    = 2048; // image_rows.py:11
inline constexpr int     receipt_selector_tokens    = 8;    // backend.py:1220
inline constexpr int     receipt_batch_size         = 32;   // backend.py:1249-1257
inline constexpr int     receipt_token_min          = 1;    // receipt_hybrid_inventory.py:357
inline constexpr int     receipt_token_max          = 8;    // receipt_hybrid_inventory.py:358
inline constexpr int     recovery_depth_max         = 2;    // audit: depth <= 2 via flags
inline constexpr const char * ar_version            = "parallel-ar-json-scalar-v1"; // ar.py:8

}  // namespace ref

// ---------------------------------------------------------------------------
// The five stages, in fixed DAG order (audit report §1: pass1 ->
// (null-recovery -> row-omission) inside _ar_all -> identifier-fallback ->
// date-supplement -> receipt-totals, sequentially in predict_async).
// ---------------------------------------------------------------------------
enum class stage {
    null_recovery = 0,        // a — inside _ar_all; PROPAGATES
    row_omission,             // b — inside _ar_all; PROPAGATES
    identifier_fallback,      // c — predict_async; PROPAGATES
    date_supplement,          // d — predict_async; SWALLOWS
    receipt_totals,           // e — predict_async; SWALLOWS
    stage_count
};

const char * stage_name(stage s);

// The reference's error semantics: failures in d/e are swallowed; a/b/c
// failures propagate as ClairInferenceError (audit report §1 termination rules).
bool stage_swallows(stage s);

// ---------------------------------------------------------------------------
// Caps: the entry set {256 ordinary, 2048 inventory, 8 receipt selector}.
// Returns the validated value; throws std::runtime_error on any other.
// (server-generative-decode.h cap_for_max_new_tokens enforces the same set at
// the decode entry; the executor enforces it at the orchestration entry.)
// ---------------------------------------------------------------------------
int cap_for(int max_new_tokens);

// ---------------------------------------------------------------------------
// Folded-retry token accounting (backend.py:1584-1643).
//
// A "unit" is one generation unit of the request: a pass-1 AR task, the typed
// head-readout item (prefill-only, contributes 0 — native.py:470-504), an
// identifier-fallback result, a date-supplement result, or a receipt reading.
// Unit tokens = completion_tokens INCLUDING EOS (native.py:433). Recovery
// retries are FOLDED into the unit's own count, never counted as separate
// passes. compute_usage() mirrors backend.py:1584-1643 term for term:
//
//   input_tokens  = Σ task lengths + typed-item length
//                 + Σ pass-1 folded retry_input_tokens
//                 + Σ (fallback retry_input_tokens − attempt retry_input_tokens)
//                 + Σ date-task lengths + Σ receipt-task lengths
//                 − Σ unexecuted list-item lengths          (cohort gating)
//   output_tokens = Σ pass-1 unit tokens + Σ fallback RAW tokens
//                 + Σ date tokens + Σ receipt reading tokens
//   passes        = max([1] + Σ pass-1 unit tokens
//                            + merged fallback tokens + date tokens + receipt tokens)
//   input_work    = len(tasks) + has_item − len(unexecuted)
//                 + len(fallback) + len(date) + len(receipt)
//   schema_tokens = max(0, input_tokens − (state + image) × input_work)
//   image_tokens  = image-token count of the first media task, else of the
//                   typed item, when the request carries media; else 0.
//
// The output/passes asymmetry is the reference's own and is reproduced
// exactly: output_tokens sums the identifier-fallback results' RAW tokens
// (backend.py:1631 ← identifier_fallback_results.values()), while passes takes
// the MERGED tokens (backend.py:1637 ← predictions[name]["tokens"], merge
// folded original + alternative, identifier_spelling.py:278).
// ---------------------------------------------------------------------------
struct usage_unit {
    std::string name;              // the unit's task/field name (fold targeting)
    int64_t input_length      = 0; // len(ids) of the unit's task
    int64_t tokens            = 0; // completion_tokens incl. EOS; head units 0
    int64_t retry_input_tokens = 0; // folded recovery input (v.get("retry_input_tokens", 0))
};

struct fallback_account {
    int64_t raw_tokens               = 0; // identifier_fallback_results[name]["tokens"] (alt only)
    int64_t merged_tokens            = 0; // predictions[name]["tokens"] after merge_fallback
    int64_t retry_input_tokens       = 0; // merged retry_input_tokens
    int64_t attempt_retry_input_tokens = 0; // identifier_spelling_attempt.retry_input_tokens
};

struct usage_inputs {
    int64_t state_tokens = 0;
    std::vector<usage_unit> pass1;           // outputs[:len(tasks)] — folded accounts
    bool    has_typed_item = false;          // item is not None
    int64_t typed_item_length = 0;           // len(item.input_ids)
    std::vector<fallback_account> fallback;  // identifier-fallback merged predictions
    std::vector<usage_unit> date;            // date_results (+ date_tasks lengths in input_length)
    std::vector<usage_unit> receipt;         // receipt_readings (+ receipt_tasks lengths)
    int64_t unexecuted_count     = 0;        // len(record._unexecuted_list_items)
    int64_t unexecuted_input_sum = 0;        // sum(record._unexecuted_list_items.values())
    bool    has_media            = false;    // record._media_payload present
    int64_t image_tokens_first_task  = 0;    // tasks[0][1].count(image_id) when media
    int64_t image_tokens_typed_item  = 0;    // item.input_ids.count(image_id) when media
};

struct usage_output {
    int64_t state_tokens  = 0;
    int64_t image_tokens  = 0;
    int64_t schema_tokens = 0;
    int64_t input_tokens  = 0;
    int64_t output_tokens = 0;
    int64_t passes        = 1;
};

usage_output compute_usage(const usage_inputs & in);

// Fold rules (pure; the runners report the ingredients, the executor folds).
// Null recovery (backend.py:1099-1115): tokens = original + alternative
// (UNCONDITIONAL), retry_input_tokens = len(the field's repair-task ids),
// prediction replaced only when the alternative qualifies (valid ∧ value
// non-null ∧ (grounding literal/whitespace-normalized ∨ type number ∨
// (span non-null ∧ confidence > p_null))).
struct null_recovery_fold {
    int64_t tokens;
    int64_t retry_input_tokens;
    bool    replaces_prediction; // the qualification test, computed by the caller
};
null_recovery_fold fold_null_recovery(int64_t original_tokens,
                                      int64_t alternative_tokens,
                                      int64_t retry_task_len);

// Identifier-fallback merge (identifier_spelling.py:271-281): tokens =
// original + alternative; retry_input_tokens = original retry + len(fallback
// task ids); the merged prediction carries identifier_spelling_fallback,
// identifier_spelling_attempt (the original) and the native-scalar
// score_representation stamp.
struct fallback_fold {
    int64_t tokens;
    int64_t retry_input_tokens;
};
fallback_fold fold_identifier_fallback(int64_t original_tokens,
                                       int64_t original_retry_input_tokens,
                                       int64_t alternative_tokens,
                                       int64_t fallback_task_len);

// Row-omission merge stamp (row_omission.py:139-190; the full merge is the
// ported pure function row_omission_merge — this rule is its account pair):
// tokens = original + alternative-or-0 UNCONDITIONAL per context child;
// retry_input_tokens = original-or-0 + len(retry task ids).
struct omission_fold {
    int64_t tokens;
    int64_t retry_input_tokens;
};
omission_fold fold_row_omission(bool    original_has_tokens,
                                int64_t original_tokens,
                                bool    alternative_has_tokens,
                                int64_t alternative_tokens,
                                int64_t original_retry_input_tokens,
                                int64_t retry_task_len);

// ---------------------------------------------------------------------------
// First-item/cohort gating emulation (batch_completion.py:328-449).
//
// Gating is enabled only for single-image/no-document requests
// (backend.py:874-876 <- _share_image_row_description :1299-1303) and never
// inside a recovery record (_null_recovery). Effect on pass 1:
// - ordinary list groups (_ordinary_lists, :66-127): the list head generates
//   first; a null head (— _completed_null, :129-147: stop at EOS, output is
//   exactly "null") OMITS every sibling item task without generating
//   (omit() -> completion_tokens 0, :390-398); non-null heads let the tails
//   run in a second submission.
// - image-row cohorts (>8 proposals, _row_cohorts :150-198): the first 8
//   proposals run with the inventory; the rest are omitted ON PROOF
//   (_cohort_proof :201-278 — None => fallback: they run in the second
//   submission).
// Unexecuted items are subtracted from input_tokens via
// record._unexecuted_list_items (backend.py:1603-1604) and their count from
// input_work. Omitted tasks surface as unused-row-proposal predictions
// (batch_completion.py:18-25 + :390-398): value null, valid/complete false,
// tokens 0, _unused_row_proposal true.
//
// The proof itself (scalar_result + normalize + image_rows._select) is
// integration-side; the executor takes the per-cohort proof outcome (json or
// null) and applies the reference's decision structure.
// ---------------------------------------------------------------------------
struct gating_task {
    std::string name;
    int64_t     input_length = 0; // len(ids) — the unexecuted accounting unit
};

struct gating_group {
    std::string          parent;
    std::vector<size_t>  indices; // task indices; indices[0] = the head
};

struct gating_cohort {
    std::string              parent;
    size_t                   inventory = 0;   // task index of the parent inventory
    std::vector<size_t>      proposals;       // task indices, ordered
    std::vector<std::string> text_keys;       // text-typed item properties
};

struct cohort_plan {
    bool                     gated = false; // gating enabled for this record
    std::vector<gating_group> groups;
    std::vector<gating_cohort> cohorts;
    std::vector<size_t>       tails;        // group[1:] ∪ proposals[8:] (task indices)
    std::vector<size_t>       first_batch;  // sorted non-tail indices (first submission)
    std::vector<gating_task>  task_list;  // parallel to the pass-1 task list (names + lengths)
};

// plan_cohort_gating(): builds the plan from the record json + the pass-1 task
// list. Record fields consumed (reference shapes, machine-built — the
// crash-equivalents of the ports never fire here): _null_recovery,
// _first_item_list_gating, fields, _meta.extraction_contract.fields,
// _financial_line_plans, _list_source_bounds, _source_row_gates. Item naming
// is the ported source_rows_list_item_name (schema.py:32-36).
cohort_plan plan_cohort_gating(const json & record, const std::vector<gating_task> & tasks);

struct gating_outcome {
    std::vector<size_t>            omitted;   // second-round omissions (task indices)
    std::vector<size_t>            continued; // sorted second submission (task indices)
    std::map<std::string, int64_t> unexecuted; // name -> input_length
    std::vector<json>              proofs;    // record._row_cohort_gating entries
    std::vector<json>              omitted_results; // parallel to omitted
};

// apply_cohort_gating(): the reference's post-first-submission decision step.
// head_null[i]        = group i's head result satisfies _completed_null.
// cohort_proofs[i]    = _cohort_proof outcome for cohort i (json) or null
//                       (None => fallback: the cohort's proposals[8:] continue).
gating_outcome apply_cohort_gating(const cohort_plan & plan,
                                   const std::vector<bool> & head_null,
                                   const std::vector<std::optional<json>> & cohort_proofs);

// The omitted-task prediction shape (batch_completion.py:18-25 unused_prediction
// + :390-398 omit(): marker true, completion_tokens 0).
json unused_row_proposal_result(const std::string & marker);

// ---------------------------------------------------------------------------
// Per-slot pass-chain admission (paladin-only design — the reference forbids
// concurrency, settings.py:28-29, and raises ClairQueueFull on overflow,
// backend.py:1373-1375). S8 ENCODE-guard precedent (S8 audit record): extraction
// forward passes serialize by design (the joint head reads the whole batch);
// slots parallelize admission/queuing, not GPU passes.
//
// The chain (pass 1 + re-query stages) is admitted to one slot as a unit:
// - the global deadline is chain-scoped: deadline = admission + 600 s
//   (backend.py:1377); every supplement is bounded by min(600, deadline − now)
//   (backend.py:1441-1447, 1468-1474);
// - admission-time budget checks follow the ENCODE-guard shape: a chain that
//   cannot be admitted answers a per-request 400, never a cross-slot failure
//   (the S8 latent-DoS lesson);
// - a chain holds its slot for its duration; stages run sequentially on it;
//   other slots admit their own chains in parallel;
// - queue overflow rejects with 503, mirroring the reference ClairQueueFull.
// ---------------------------------------------------------------------------
struct chain_budget {
    int64_t deadline_ms = 0; // chain admission time + request_timeout_s * 1000

    // min(stage_timeout_s * 1000, deadline_ms − now_ms), clamped at 0
    // (backend.py:1441-1447, 1468-1474: timeout=max(0, min(600, deadline−now))).
    int64_t supplement_budget_ms(int64_t stage_timeout_s, int64_t now_ms) const;
};

// The ENCODE-guard-shaped admission check: pass-1 prompt within n_ubatch and
// span count within the pool cap (server-context.cpp EXTRACT_MAX_POOL_SPANS).
// false => per-request 400 at admission, never a cross-slot failure.
bool admission_prompt_ok(int64_t prompt_tokens, int64_t n_ubatch,
                         int64_t span_count, int64_t max_pool_spans);

// ---------------------------------------------------------------------------
// The DAG runner.
//
// run_pass_chain() executes the fixed DAG over a reference-shaped record +
// pass-1 predictions, calling the injected stage runners for generative
// re-query work. Runners receive the executor-built repair context (the pure
// half: field selection, instruction choice, constraints, budgets) and return
// parsed per-field answers; they own decode, tokenization and prompt surgery
// (the integration half). A runner that throws (or is absent) hits the
// stage's error semantics: d/e swallow (the stage's results reset to empty,
// backend.py:1453-1454 / :1475-1477), a/b/c propagate (std::runtime_error
// escapes — the ClairInferenceError equivalent).
//
// Record shapes consumed (machine-built, reference shapes):
// - record._null_recovery / _row_omission_recovery: depth flags (<= 2).
// - record._ar_tasks: [[name, ids, media], ...] — the ported task triple.
// - record._date_supplement: {source_text, names, dated, date_eos} — the
//   encode-time record (backend.py:1312-1350); `dated` is the re-encode the
//   runner decodes, dated._ar_tasks lengths feed accounting; the executor
//   rebuilds the DateSource (server-source-dates port) and applies the
//   post-pass-1 names filter (value is str ∧ not in source.support,
//   backend.py:1424-1433).
// - record._receipt_sum_fields: [name, ...] (backend.py:1351-1366).
// - record._meta.printed_temporal / _meta.printed_numbers: null-recovery
//   exclusion sets (backend.py:1082-1085).
// - predictions: name -> answer (value/valid/complete/tokens/decoder/...).
// ---------------------------------------------------------------------------

// One decoded re-query answer for one field.
struct requery_answer {
    int64_t tokens         = 0; // completion_tokens incl. EOS (native.py:433)
    int64_t retry_task_len = 0; // len(ids) of this field's repair task (fold input)
    json    prediction;         // parsed answer (the scalar_result shape)
};

// Stage runner: (repair context, budget ms) -> per-name answers. Throws
// std::runtime_error on failure. An empty function is backend-unavailable:
// the stage's error semantics apply to the unavailability exactly as the
// reference's swallow absorbs a date-supplement exception.
using stage_runner = std::function<std::map<std::string, requery_answer>(
    const json & repair, int64_t budget_ms)>;

// Receipt selector progress (backend.py:1170-1180 receipt_progress): the
// runner appends one completed selector task triple + its reading per batch;
// on failure the executor accounts the PARTIAL progress exactly like the
// reference (backend.py:1478-1481 reads the progress outside the try).
struct receipt_progress {
    std::vector<std::vector<json>> tasks;    // completed selector task triples
    std::vector<json>              readings; // parallel: completed _ar_all results
};

// One selector decision: occurrence_id -> answer.
struct receipt_selector_answer {
    int64_t tokens     = 0; // completion_tokens incl. EOS
    int64_t task_len   = 0; // len(ids) of the selector task (input accounting)
    json    prediction;    // the answer carrying "raw" (text) for raw_json
};

// Receipt runner: (repair context, budget ms, progress) -> per-field selector
// decisions. Throws std::runtime_error on failure (partial progress counts).
using receipt_runner = std::function<std::map<std::string, std::map<std::string, receipt_selector_answer>>(
    const json & repair, int64_t budget_ms, receipt_progress & progress)>;

struct stage_event {
    stage       which;
    bool        fired     = false;
    bool        swallowed = false; // an exception (or backend-unavailable) was swallowed
    std::string error;             // the exception message when fired-and-failed
    int64_t     budget_ms = 0;     // per-supplement budget when applicable (d/e)
};

struct pass_chain_options {
    // The pass-1 accounting seed: state tokens, the pass-1 units (stages a/b
    // re-stamp tokens/retry_input_tokens by name — the fold), the typed item,
    // the cohort-gating unexecuted outcome, the media image-token counts.
    // fallback/date/receipt vectors start empty; the executor fills them.
    usage_inputs pass1_seed;
    int64_t start_ms = 0; // chain admission time (deadline origin)
    // Clock injection for deterministic budgets; nullptr = steady clock ms.
    int64_t (*now_ms)() = nullptr;

    stage_runner null_recovery;      // a
    stage_runner row_omission;       // b
    stage_runner identifier_fallback; // c
    stage_runner date_supplement;    // d
    receipt_runner receipt_totals;   // e
};

struct pass_chain_result {
    json                       predictions; // final predictions (merged)
    usage_output               usage;       // compute_usage over seed + stage contributions
    std::vector<stage_event>   trace;       // fixed DAG order, one entry per stage
};

// run_pass_chain(): the fixed DAG. `record` is not modified; `predictions`
// (pass-1 state) is copied and merged per stage. Stages fire at most once;
// recovery depth stays <= 2 through the _null_recovery / _row_omission_recovery
// flags (the ported row_omission_prepare gates on them, row_omission.py:14;
// the null-recovery trigger gates on _null_recovery, backend.py:1066).
pass_chain_result run_pass_chain(const json & record,
                                 const json & predictions,
                                 const pass_chain_options & opts);

}  // namespace server_executor
