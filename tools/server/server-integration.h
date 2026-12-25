#pragma once

// G3 phase-2 serving integration — GEN-5 (plan P-20261218-GEN5, 2026-12-18).
//
// The text-only /v1/extraction full path: field routing (head-read types on
// the typed item, generated types on AR tasks), pass 1 over the decode seam,
// all five executor stages live, assembly + response + usage. This header is
// the pinned contract surface: S2-S6 implement against it, the S7 battery
// replays against it, no surface drift (house rule).
//
// Mechanism: ONE CHAIN TASK, inline.
// The chain is admitted to one slot as a unit and owns that slot's context
// (slot.ctx_tgt — per-slot contexts, server-context.cpp:282/1120/1350) for
// its duration; the loop dispatches the chain task to run_chain() on the
// loop thread. Blocking analysis: extraction passes serialize by design (the
// joint head refuses to batch span tasks — can_batch_with; AR decode is
// sequential per task — server-generative-decode.h batch note) and the
// reference is single-worker serial (settings max_concurrency = 1), so an
// inline chain degrades admission/queuing overlap, not GPU-pass throughput.
// The loop's yield_to_queue precedent covers metrics during long processing.
// Deadlock-free: one task, no cross-task dependency; the handler waits
// exactly like today's post_extraction (wait_for_all).
//
// Context discipline (the decode contract, server-generative-decode.h
// "Context contract"): every chain phase starts from cleared context memory
// (llama_memory_seq_rm pattern, server-context.cpp:2994); the typed-item
// readout is memory-less (the existing extract discipline); AR decode and
// re-queries run through the generative seam, which owns its own prefill.
//
// Scope: GEN-5 pinned the text-only path; INT-1/2 (plan
// the media-serving design (design β)) opens media
// serving: the reference-faithful flat token stream (pads inline) +
// serve-time mtmd injection at the pad offsets. The QA-3 gate still waits
// (QA-3a runs after INT). Date-supplement (d) + receipt-totals (e) are
// reference-gated ∧ no-media (backend.py:1293-1370): a media request
// disables both stages; the text-only path is bit-identical.
//
// Surface evolution log:
// - S1 (2026-12-18): initial pin — module boundary, plan/seams/run_chain.
// - 2026-12-18 (S3 contract-gap report, RunChainSpine2 + orchestrator
//   ruling): three additive evolutions. (a) chain_plan gains head_tokens +
//   head_span_types — the pinned head_read seam's inputs were unreachable
//   from run_chain (the plan carried only counts; fill_task is vocab-bound
//   to the planning side, which already calls it at the head-fill site).
//   (b) chain_seams gains format_answers — mirrors server-extraction.h:70
//   (rows -> predictions, truncated by-ref); head_read's documented
//   consumer had no seam of its own. (c) chain_plan gains header_text +
//   footer_text — date-supplement re-encode prefixes (record "_meta" was
//   rejected: the S7 encode fixtures compare record shape against oracle
//   goldens). Planning-side fill authorized for RunChainSpine2, additive
//   only; typed items land in S3 — no interim runtime_error path.
// - 2026-12-18 (S3 implementation, orchestrator ruling): (d) chain_seams
//   gains max_length — the pass-1 F3 gate input (backend.py:778-781: any
//   task len(ids) > settings.max_length -> the exact ValueError message
//   "AR input exceeds the model context; no input was truncated", thrown as
//   std::runtime_error; the S6 admission maps it to the per-request 400) +
//   ar_cap_for's inventory cap path. 0 disables the gate (test affordance;
//   every binding fills it from settings.max_length — the runner_seams
//   precedent). Additive; the S7 fixtures are unaffected (scripted decode
//   results bypass cap resolution; non-inventory caps never read it).
// - 2026-12-18 (S4 runner seams, orchestrator): (e) chain_plan gains
//   admission_ms — the S6 handler stamps the chain-admission time
//   (steady-clock ms domain); run_chain uses it as the pass-chain
//   deadline origin (0 = the chain-entry fallback clock). (f)
//   chain_seams: encode documented as the RAW tokenizer surface
//   (add_special_tokens=False — the surgery encodings, backend.py:
//   1124/1136, + state_tokens, backend.py:1584-1586) and selector_encode
//   added — the chat-template render + tokenize for the receipt selector
//   prompts (backend.py:1197-1204). The runner token_id binding throws
//   on an unknown name (the production vocab always resolves ar_eos /
//   "null" / "false"; a miss is a binding contract violation — loud at
//   the seam). (g) the date supplement is completed at encode time on
//   the planning side (the dated re-encode + date_eos via
//   context.token_id("ar_eos"), backend.py:1330-1350 — the reference's
//   own placement; run_chain has no prompt-tokenization placement —
//   chain_seams.encode is the raw surgery surface only).
// - 2026-12-18 (S5 assembly tail, orchestrator): (h) chain_plan gains
//   answer_fields — the S5 answers iteration domain: every request field
//   as (name, type) in body order (backend.py:1562-1565 iterates
//   request.fields.items(); parse_request splits the fields into the
//   head + generated vectors and the cross-vector body order is lost,
//   so plan_request captures the domain at parse time). The wire tail
//   also reads the request-level facts (state, return_state_text,
//   include_quantiles) off head_request — plan_request fills it with the
//   FULL parsed request copy unconditionally (server-integration.cpp:
//   1283); has_head gates only the fill_task use. Additive.
// - 2026-12-18 (S6 handler integration, orchestrator): (i) chain_plan gains
//   head_span - the per-token span-id map (the fill_task'd task's
//   decision.span at the authorized head-fill site): the head_read binding
//   sets the batch pool spans per token (llama_batch_ext_set_pool_span, the
//   set_batch_decision pattern, server-context.cpp:553-561); the plan carried
//   the span types only and the per-token map was unreachable from the
//   binding. Additive; chain_plan is internal contract, the S7 encode
//   fixtures never compare it.
// - 2026-12-18 (INT-1/2 media serving, orchestrator): (j) chain_plan gains
//   the media surface — has_media; media_images / media_original_images
//   (the prepared rasters, request order — moved out of prepared_set;
//   media_original_images is introspection-only: the view-chain battery
//   projects its dimensions, serve never reads it — S6 QA F6 ruling);
//   media_grids (prepared order; tokens = each image's pad-run length);
//   head_has_media (the typed-item media splice, model.py:669-670).
//   S6 QA F5 (2026-12-18): task_media_pad_offsets + head_media_pad_offsets
//   removed — zero readers; design β has the serve side re-scan the pads.
//   The media-serving design: design β — flat-ID stream
//   + serve-time mtmd injection; M-RoPE interleaved [11,11,10]
//   (math.py:363-364). Additive; text-only tasks keep empty descriptors.

#include "json.h"
#include "server-extraction.h"
#include "server-extraction-generative.h"
#include "server-extraction-media.h"
#include "server-executor.h"
#include "server-generative-decode.h"
#include "mtmd-vision.h" // clair_vision::rgb_bitmap — media rasters ride chain_plan

#include <functional>
#include <utility>
#include <vector>

namespace server_integration {

using json = common_json;

// ---------------------------------------------------------------------------
// Planning half — pure, HTTP-thread, no model and no context.
// ---------------------------------------------------------------------------

struct chain_plan {
    // The reference-shape record (backend.py encode output): fields, _meta,
    // _ar_tasks, _date_supplement / _receipt_sum_fields, recovery flags,
    // _ar_source(s), input. Consumed by run_pass_chain + the assembly tail.
    json record;

    // The pass-1 generated AR tasks (ar_route_tasks output, reference order).
    std::vector<server_extraction_generative::ar_task> tasks;

    // The typed head-readout item: present iff head-read fields routed.
    bool has_head = false;
    // fill_task input; valid iff has_head. The S5 wire tail also reads
    // the request-level facts (state, return_state_text,
    // include_quantiles) off it — plan_request fills the FULL parsed
    // request copy unconditionally (evolution (h)).
    server_extraction_request head_request; // fill_task input; valid iff has_head

    // expand_forecasts output (clair_schema.py:168); merge_forecasts input
    // (model.py:2984, backend.py:1579). Empty json = no forecasts.
    json forecasts;

    // Stage triggers, computed at encode time (text-only gates):
    bool date_supplement = false; // source_dates.eligible ∧ no media ∧ not printed_temporal
    bool receipt_totals  = false; // receipt_totals.eligible ∧ no media

    // Admission facts (ENCODE-guard shape, server-executor.h:348-353 — the
    // chain answers a per-request 400 at admission, never a cross-slot
    // failure). Tokenization placement is an S2/S6 decision recorded in the
    // plan; these facts are whatever the admission site can cheaply know.
    int64_t head_prompt_tokens = 0; // typed-item prompt length (n_ubatch gate)
    int64_t head_span_count    = 0; // pooled span count (EXTRACT_MAX_POOL_SPANS gate)
    int64_t ar_max_prompt_tokens = 0; // largest pass-1 AR task prompt (served-context gate:
                                      // an AR-only schema carries no head prompt, so the
                                      // ubatch admission never sees these)

    // Evolution 2026-12-18 (log above): the head_read seam's actual
    // inputs — the fill_task'd prompt ids + span types (the planning side
    // holds the vocab and already fills the task). The counts above stay
    // as the admission facts, same origin.
    std::vector<int32_t> head_tokens;
    std::vector<int32_t> head_span_types;
    // Evolution 2026-12-18 (i): the per-token span-id map (the fill_task'd
    // task's decision.span) - the head_read binding's set_pool_span input,
    // index-aligned with head_tokens.
    std::vector<int32_t> head_span;

    // Evolution 2026-12-18: chat-template header/footer (plan-side
    // surgery, server-integration.cpp:978-979) — the date-supplement
    // re-encode rebuilds its prefixes from these; task-prefix surgery
    // recovers them only while tasks is non-empty (date-only requests
    // would otherwise be unrecoverable).
    std::string header_text;
    std::string footer_text;

    // Evolution 2026-12-18 (e): the chain-admission time (steady-clock ms
    // domain) — the S6 handler stamps it at admission; run_chain uses it
    // as the pass-chain deadline origin (0 = the chain-entry fallback
    // clock).
    int64_t admission_ms = 0;

    // Evolution 2026-12-18 (h): the S5 answers domain — every request
    // field as (name, type) in body order (the reference iterates
    // request.fields.items(), backend.py:1562-1565). plan_request
    // fills it at parse time; the res.fields / res.generated split
    // loses the cross-vector body order.
    std::vector<std::pair<std::string, std::string>> answer_fields;

    // Evolution 2026-12-18 (j): media serving (INT-1/2 — plan
    // the media-serving design (design β)). The plan
    // side prepares the rasters and grids and computes the pad-expanded
    // prompts; the serve side encodes and injects at the pad offsets.
    bool has_media = false; // the body carried images or documents
    std::vector<clair_vision::rgb_bitmap> media_images; // prepared (focused)
                                                        // rasters, request order
                                                        // (prepared_set.images)
    std::vector<clair_vision::rgb_bitmap> media_original_images; // pre-focus
                                        // originals + PDF pages (view chains);
                                        // introspection only: the view-chain
                                        // battery projects dimensions (F6)
    std::vector<server_extraction_media::image_grid> media_grids; // per-image
                                        // grids, prepared order (tokens = the
                                        // pad-run length per image)

    // S3c: the view chains' per-task media - index-aligned with tasks: the
    // rasters + grids a view child encoded over (the plan-assembly rebuild
    // maps the child-view log; empty = the task encoded over the base media
    // surface). The reference's equivalent surface is the ImageCache warmup
    // (_ar_media_groups, backend.py:877-883) - ruled out (the salt
    // deviation: no warmup consumer port).
    std::vector<std::vector<clair_vision::rgb_bitmap>> task_view_images;
    std::vector<std::vector<server_extraction_media::image_grid>> task_view_grids;

    // Head side: the typed-item prompt splices media.ids at media_start
    // (model.py:669-670) — head_tokens is pad-expanded; the serve side
    // re-scans the pad runs (S6 QA F5: the write-only offset descriptor is
    // removed).
    bool head_has_media = false;
};

// S3c: the view flags of the reference's encode() kwargs (backend.py:444-456)
// - the child-encode adapter's input. The base call takes the default (all
// false = the base path); the view builders' child calls set the flags the
// reference child encodes with (backend.py:821-873), and the raster_source
// carries the child's image_views rasters (backend.py:544-550; the
// prepare_input channel, server-extraction-media.h:78-83).
struct view_flags {
    bool identifier_view              = false; // re-query view; the key suffix
    bool party_name_view              = false; // the _party_name_tasks child
    bool physical_row_view            = false; // the row-view children (itr/irr/ifl)
    bool identifier_spelling_disabled = false; // the spelling-fallback child
    bool po_detail_view               = false; // the PO detail focus params
    bool pdf_spelling_view            = false; // the PDF spelling child
    std::string image_view_key;                // empty = none (the key suffix)
    const std::vector<clair_vision::rgb_bitmap> *raster_source = nullptr;
};

// Request body -> chain plan. The head-only rejects retire here: generated
// types (server-extraction.cpp:722-723) and non-date lists (:839) ROUTE
// instead of throwing. Malformed input keeps throwing std::invalid_argument
// in the parse_request domain (pydantic message shapes, probed 2.14.1).
// Media in the body: validated at the boundary as today, then the
// NOT_SUPPORTED answer (the media branch of post_extraction stays).
chain_plan plan_request(const json & body, const server_extraction_context & extraction,
                        const view_flags & flags = {});

// ---------------------------------------------------------------------------
// Execution half — loop-thread; owns the slot context for its duration.
// ---------------------------------------------------------------------------

// Injected seams. The real integration wraps the slot context (decode =
// generative_decode on ctx; head_read = prefill + forward + pool-span rows,
// the send_decision extract-branch pattern, server-context.cpp:2502-2517);
// the battery scripts them from golden fixtures (the GEN-4 S4 pattern:
// synthetic encode vocab, stub token ids, scripted decode facts).
struct chain_seams {
    // AR / re-query decode, one request at a time (sequential per task —
    // per-task grammars preclude a shared sampler instance).
    std::function<server_generative_decode::decode_result(
            const server_generative_decode::decode_request &)> decode;

    // Parallel AR decode over a batch of tasks (text and/or media):
    // each request decodes on its own sequence of the slot context, so
    // per-task grammars stay isolated (the constraint the serial seam
    // carries) and the CPU-bound per-step vocab work (~248k logits/step)
    // parallelizes across fields. Media requests inject their encoded
    // image rows at pad runs during prefill. Output-identical to serial
    // `decode` (greedy, deterministic, order-independent). A null/empty
    // seam means "no parallel decode available" (fall back to serial
    // `decode`).
    std::function<std::vector<server_generative_decode::decode_result>(
            const std::vector<server_generative_decode::decode_request> &)>
            decode_parallel;

    // Typed head-readout: prompt ids + span types -> the concatenated rows,
    // LLAMA_EXTRACT_ROW_SIZE floats per extract-type span (the format_answers
    // input contract, server-extraction.h:53-54).
    std::function<std::vector<float>(
            const std::vector<int32_t> & prompt_tokens,
            const std::vector<int32_t> & span_types)> head_read;

    // Typed head-readout format: rows -> predictions json, query-keyed
    // (format_answers contract, server-extraction.h:113-116 - a ctx
    // method, vocab-bound, so it rides the seam). `truncated` mirrors the
    // by-ref out-param. run_chain:
    // has_head -> head_read(head_tokens, head_span_types) -> rows ->
    // format_answers(head_request, rows, truncated) -> typed predictions
    // last in the pass-1 gather. A null seam under has_head is a caller
    // contract violation -> std::runtime_error (loud, localized), never a
    // silent empty answer.
    std::function<json(const server_extraction_request &,
                       const std::vector<float> &, bool &)> format_answers;

    // Raw text -> token ids: tokenizer.encode(text, add_special_tokens=
    // False) — the surgery encodings (backend.py:1124/1136, via
    // runner_seams, server-extraction-generative.h:359-361) + the usage
    // state-token count (backend.py:1584-1586). Chat-template assembly
    // is the caller's (the marker split, backend.py:730-735; the module
    // contract, server-extraction-generative.h:84-90). Evolution
    // 2026-12-18 (f): the docs pin the raw surface — the selector
    // prompts got their own seam below.
    std::function<std::vector<int32_t>(const std::string &)> encode;

    // Evolution 2026-12-18 (f): selector prompt -> token ids: the chat-
    // template render + tokenize for the receipt selector prompts
    // (backend.py:1197-1204: apply_chat_template([{"role": "user",
    // "content": prompt}], tokenize=False, add_generation_prompt=True,
    // enable_thinking=False), then encode(add_special_tokens=False)).
    std::function<std::vector<int32_t>(const std::string &)> selector_encode;

    // Token name -> vocab id ("ar_eos" stop, "null" / "false" score ids —
    // backend.py:964-966, decode.h:85-86). Empty optional = unknown name.
    std::function<std::optional<int32_t>(const std::string & name)> token_id;

    // S3c: the per-task view media - the view chains' rasters. index ->
    // the encoded media_prompt for that task's view rasters (the plan's
    // task_view_* surface), null = the task decodes over the chain's
    // shared media surface (or text-only). The binding encodes lazily per
    // task and caches (the ViT pass is per-image deterministic - the S4
    // precedent); a null seam = no view binding (every task rides the
    // shared surface - the pre-S3c behavior).
    std::function<const server_media_decode::media_prompt *(size_t)> task_media;

    // Evolution 2026-12-18 (d): settings.max_length — the pass-1 F3 gate
    // (backend.py:778-781; run_chain throws the exact ValueError message as
    // std::runtime_error, the S6 admission maps it to the per-request 400)
    // + ar_cap_for's inventory path (server-extraction-generative.h:165-166).
    // 0 = gate disabled (test affordance; the binding always fills it — the
    // runner_seams.max_length precedent, server-extraction-generative.h:365).
    int64_t max_length = 0;
};

// The chain output: the wire JSON + the stage trace.
struct chain_result {
    // answers / truncated / usage{state_tokens, image_tokens, schema_tokens,
    // input_tokens, output_tokens, passes} / return_state_text -> state text.
    // The head-only handler's response construction is the template — the
    // same call site produces the reference numbers when routing lands (its
    // S12c comment says exactly this).
    json response;

    // Fixed DAG order, one entry per stage: fired / swallowed / error /
    // budget. Swallow decisions are traced and logged, never silent
    // (server-executor.h:66-70).
    std::vector<server_executor::stage_event> trace;
    // Evolution 2026-12-18 (j): the trace materializes on success only -
    // the handler's catch+break precedes the trace log loop, so a d/e
    // swallow that precedes an a/b/c propagation throw is never logged;
    // "never silent" holds on the 200 path only (S6QaReview-2 F-D).
};

// run_chain(): the full text-only path over the given seams —
//   pass 1 (AR tasks + typed item; gather order: task outputs first, the
//   typed item last — backend.py:1396-1415)
//   -> pass-1 normalize chain (printed_temporal -> printed_numbers ->
//   identifier_spelling; GEN-4 pin 1: runners stay raw, the chain is
//   integration territory, backend.py:1412-1418)
//   -> run_pass_chain (all five stages live; a/b/c over the GEN-4 factory
//   runners with these seams; d/e over the date/receipt runners)
//   -> assembly tail (bounded_predictions, list + table assembly, query_fields
//   merge — backend.py:1483-1560; the image-row assembles are inert without
//   media annotations — S5 verifies inertness, never assumes)
//   -> forecasts merge -> truncated flags -> wire serialization + usage.
// Throws std::runtime_error when a propagate stage (a/b/c) fails — the
// ClairInferenceError equivalent; d/e failures are swallowed inside
// run_pass_chain and surface in the trace.
chain_result run_chain(const chain_plan & plan, const chain_seams & seams);

}  // namespace server_integration