#pragma once

// G3 generative routing engine — scaffold contract (2026-12-17, orchestrator).
// The GEN task owns this file and evolves the surface inside the module; the
// phase-2 serving integration (post_extraction handler, server-context.cpp)
// calls these entries. Head-only serving rejects generated types at
// server-extraction.cpp:722-723 ("only the types read by the head of the
// model are") and non-date lists at :839 — this engine replaces those rejects.
//
// Responsibilities (reference pins: /tmp/clairic-ref/clairic_runtime/):
//  1. Finish the ar.py surface — schema() is ported (server-ar-schema.cpp);
//     missing: normalize_number (:18-47), names (:48-56), complete_spec
//     (:103-126), instruction (:127-206), typed_record (:207-228). They own
//     the per-field AR task semantics: completed spec, instruction prompt,
//     typed-record parsing.
//  2. Field routing per request: head-read types (date, time, datetime,
//     duration, compute, estimate, forecast, date-lists — the parity
//     HEAD_TYPES set) stay on typed-head rows; generated types (text,
//     number, boolean, enum, object + non-date lists) become AR task
//     descriptors: grammar params ({"json_schema"|"ebnf"} — which one the
//     reference emits per path; server-generative-decode.h:14-24 documents
//     the dispatch), cap (cap_for: 256 ordinary / 2048 inventory / 8
//     receipt-selector), stop tokens, score_ids ("null"/"false" token ids,
//     backend.py:964-966), instruction text.
//  3. Typed answer assembly matching the reference wire contract:
//     value/valid/complete/confidence/p_null/spans; p = exp(min(0.0,
//     logprob)) for null/excluded ids (backend.py:331-355) with the exact
//     omission guards (:334-335 "Transformers omitted a valid null-token log
//     probability", :344-345 "...row-exclusion log probability"); number
//     normalization via normalize_number; enum membership; object recursion;
//     text verbatim (detokenized by the decode entry).
//  4. Executor activation — server-executor.h:44-70: the DAG brain is
//     complete and battery-verified (387 assertions); it consumes INJECTED
//     stage runners. Supply the real runner over
//     server_generative_decode::generative_decode and make the generative-only
//     stage triggers live (null-recovery backend.py:1066-1098 + fold
//     :1099-1115; row-omission :1117-1120; identifier-spelling fallback
//     identifier_spelling.py:238-281). Date-supplement + receipt-totals stay
//     TEXT-ONLY gated (backend.py:1293-1370) — verify and preserve.
//  5. Usage-unit accounting inputs for server_executor::compute_usage
//     (backend.py:1584-1643): AR-unit completion tokens include EOS
//     (native.py:433); head-readout items are prefill-only (0 tokens,
//     native.py:470-504).
//
// Decode execution contract (server-generative-decode.h:77-87): the context
// handed to the decode entry has no other live sequence state, empty memory
// for seq 0, explicit positions from 0, logits requested on the last prompt
// token and each decode token. Phase-2 integration owns providing that
// context (slot-hold pass chain); this module owns task semantics.
//
// Binding rulings: paladin owns the wire wording (the reference is the
// semantic oracle); paladin==oracle GT divergence is advisory while
// paladin!=oracle is a hard FAIL; host decode is ship state.

#include "json.h"
#include "server-executor.h"

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace server_grounding {
class Source;  // the grounding seam: evidence/provenance pointers only
}  // namespace server_grounding

namespace server_extraction_generative {

using json = common_json;

// ---------------------------------------------------------------------------
// G3 phase-1 (GEN-2a, landed): AR field routing + task descriptors - the
// text-only marker path. The image path (backend.py:617-727: processor
// template, vision boundary, media evidence, the "Accompanying text:\n"
// variant) is MEDIA's; GEN-2a owns the text-only assembly (backend.py:728-
// 760) + the shared per-task semantics (caps backend.py:997-1000, score
// backend.py:962-967, stop backend.py:1001, grammar backend.py:791-798).
//
// Chat-template seam: header/footer TEXT is caller-owned - the reference
// renders apply_chat_template([{"role": "user", "content": marker}],
// tokenize=False, add_generation_prompt=True, enable_thinking=False) and
// splits at the marker (backend.py:730-735). This module assembles the
// prompt parts; the caller tokenizes (server-generative-decode.h context
// contract) and resolves token names (ar_eos, "null", "false") to vocab ids
// (decode.h:85-86).

// The marker constant the caller splits its rendered template at
// (backend.py:729; exact string).
constexpr const char * const ar_content_marker = "PARALLEL_AR_CONTENT_4A61DB";

// backend.py:402 COMPACT_LIST_PROMPTS = True (class constant, passed to
// ar_instruction by the assembly loop).
constexpr bool ar_compact_list_prompts = true;

// The instruction/source joiner (backend.py:748; the image path's
// "Accompanying text:\n" variant is MEDIA's).
constexpr const char * const ar_document_joiner = "\n\nDocument:\n";

// __init__.py:4 MAX_OUTPUT_TOKENS = 256 (the ordinary cap default; the
// receipt selector's 8 arrives via record["_ar_max_output_tokens"],
// backend.py:1220).
constexpr int64_t ar_max_output_tokens = 256;

struct ar_routing_context {
    std::string state;        // request.state - the source text
    std::string header_text;  // caller-rendered template head (marker split)
    std::string footer_text;  // caller-rendered template tail
};

// The grounding constraint provider seam (GEN-2b): the reference's
// Source.constraint path (backend.py:792-793 -> grounding.py:335-350
// constraint()/_constraint()) replaces the fallback grammar for gate-true
// fields. Null (the GEN-2a state) delivers the fallback for every field -
// the reference's else branch (backend.py:795/:1006), byte-pinned by the
// golden, never a fake value. The provider receives the field spec; the
// Source (bound to request.state, normalize_whitespace=True) is the
// provider's closure.
using ar_constraint_provider = std::function<json(const json &)>;

struct ar_task {
    std::string name;          // tasks tuple [0] - the field name
    std::string prompt_prefix; // header + ar.instruction(record, name, compact)
                               // + "\n\nDocument:\n" (backend.py:746-750)
    std::string prompt_source; // record["_source_row_inputs"][name] when the
                               // dict holds the name, else request.state
                               // (backend.py:752-759)
    std::string prompt_suffix; // the footer text (caller's encode tail)
    json grammar;              // constraint parameters (backend.py:791-798,
                               // pass 2): provider(spec) when
                               // ar_grounding_applies and a provider is set,
                               // else the fallback
    bool inventory = false;    // image_rows.is_inventory(fields[name]) - the
                               // cap dispatch flag for ar_cap_for
    std::vector<std::string> stop_tokens; // {ar_eos} (backend.py:1001 [eos]) -
                               // caller resolves the vocab id
};

// One AR task per ar_names(record) entry, fields insertion order
// (backend.py:740-760). Two passes keep the reference's phase order: pass 1
// assembles every prompt (instruction/override/inventory crash domains fire
// in field order); pass 2 evaluates the gate + constraint-or-fallback in
// task order (:790-796) - an instruction error on field N precedes any
// constraint error on field M (the typed-readout/length-check phases
// :771-786 land between the passes with GEN-3/4). The reference reads
// record["_source_row_inputs"] unguarded (:757 membership; the record
// builder always sets it, :199) - missing key -> common_json_error (KeyError
// domain). A non-object _source_row_inputs degrades to "no override" (out of
// domain; the builder always sets a dict). A non-str override value ->
// common_json_error (the reference's tokenizer.encode TypeError domain).
std::vector<ar_task> ar_route_tasks(const json & record,
                                    const ar_routing_context & ctx,
                                    const ar_constraint_provider * provider = nullptr);

// Cap resolution (backend.py:997-1000): inventory ->
// image_rows_output_limit(record, name, prompt_len, max_length); ordinary
// -> record["_ar_max_output_tokens"] when present else ar_max_output_tokens.
// prompt_len = the tokenized prompt length (caller-owned: the reference
// computes len(ids) at generate time). Present-but-wrong-type (incl. null)
// -> common_json_error (the reference's None-default crash domain).
int64_t ar_cap_for(const json & record, const std::string & name,
                   int64_t prompt_len, int64_t max_length);

// Score token names (backend.py:962-967): {"null"}; + "false" when
// record["_source_row_gates"] is a non-empty array (the reference's set()
// truthiness over the builder's list, backend.py:200-205; non-arrays are
// out of domain and degrade to no-"false"). Caller resolves the vocab ids.
std::vector<std::string> ar_score_tokens(const json & record);

// The grounding gate (grounding.py:132-143 applies(spec, media), media=None
// - the text-only condition). has_media=true pins the reference's `media is
// None` identity check (Python False would NOT satisfy it - the reference
// never passes False; the C++ bool folds the two). spec["type"] missing ->
// common_json_error (KeyError domain); a non-str type returns false (the
// reference's tuple `in` never matches it).
bool ar_grounding_applies(const json & spec, bool has_media);

// The fallback grammar parameters (backend.py:795/:1006):
// {"json_schema": json.dumps(ar_schema(spec))} - Python DEFAULT separators
// (", ", ": ") + ensure_ascii=True (\uXXXX escaping). NOT the compact
// instruction convention (ar.py:169/:189/:200) and NOT grounding's
// ensure_ascii=False variant (grounding.py:343/:408 - GEN-2b); the golden
// pins the bytes.
json ar_task_grammar_fallback(const json & spec);

// ---------------------------------------------------------------------------
// GEN-3 (landed 2026-12-17): typed answer assembly - backend.py:229-382
// scalar_result. The decode layer owns tokenization/detokenization
// (server-generative-decode.h decode_result maps onto the reference's
// result dict: .text is result["text"]; the output_ids decode path
// (:245-250) is decode-layer territory - its stop-token strip is
// already applied at decode time, so the entry consumes the text path
// only); the caller resolves ar_eos/"null"/"false" to vocab ids.
//
// Throw domains (server-ar-schema.h convention): the three omission
// guards throw std::invalid_argument with the exact reference messages
// ("Transformers omitted a valid row-exclusion log probability"
// :333-336, "Transformers omitted a valid null-token log probability"
// :348-349, "Transformers returned invalid token log probabilities"
// :356-357) - they fire OUTSIDE the value-assembly try, never swallowed.
// Inside the try the reference's except (ValueError, TypeError,
// ValidationError) -> value None (valid stays false; failure_reason -
// set before its raise - is kept): parse failures and the grounding
// instructions TypeError parity surface as common_json_error (local
// catches at their statements), the validator's pattern limit and the
// normalize crash-equivalents as logic_error/invalid_argument (the
// broad catch). KeyError-parity reads (ar_schema's spec["type"], the
// object branch's properties/children) throw common_json_error and
// PROPAGATE (the reference's KeyError is outside the except set;
// common_json_error : std::runtime_error - the broad catch misses it).
//
// Value domain: the reference re-parses raw with parse_float=Decimal
// for the literal paths. The normalize branch runs only when decimals
// is set (allowed_decimals non-None), so the top-level number token IS
// raw (schema-validated, stripped): the port feeds it to
// ar_normalize_number's string branch = the exact Decimal; the
// passthrough domain keeps the FIRST parse (int/float/str per the JSON
// token - no normalize call). Source::span's numerals lookup carries
// the same double-exact domain (int exact, double via the CPython
// repr). Pattern-bearing specs: the validator's documented logic_error
// limit (the battery never seeds pattern - grounding precedent).
// ---------------------------------------------------------------------------

// The decode-layer facts feeding one scalar_result call (the reference's
// result dict + tokenizer-resolved ids).
struct ar_answer_meta {
    std::string text;                 // decode_result.text (result["text"])
    bool finished_by_stop = false;    // finish_reason.type == "stop" domain
    int64_t matched_stop_token = -1;  // finish_reason.matched (LLAMA_TOKEN_NULL -> -1)
    int64_t eos_token_id = -1;        // caller-resolved ar_eos vocab id
    int64_t completion_tokens = 0;    // meta_info.completion_tokens (EOS included, native.py:433)
    // meta_info.output_token_logprobs: (logprob, token id) pairs, output
    // order (the reference's sum(generator) order).
    std::vector<std::pair<double, int64_t>> output_token_logprobs;
    // meta_info.output_token_ids_logprobs[0] (decode_result.first):
    // first-token scored logprobs, score_ids order. The reference's
    // truthiness checks (:330/:343) fold to non-empty.
    std::vector<std::pair<double, int64_t>> first_token_logprobs;
    int64_t null_token_id = -1;       // caller-resolved "null" vocab id (backend.py:344)
};

struct ar_answer_context {
    // grounding.Source or null (None) - the evidence/provenance pair
    // (backend.py:234/:237). Non-const: span() lazily caches the
    // collapsed source (the reference's _whitespace_source).
    server_grounding::Source * evidence = nullptr;
    server_grounding::Source * provenance = nullptr;
    // request.state for the text-span fallback (:376 `and source` -
    // None and "" both skip).
    std::optional<std::string> source;
    // The row-exclusion "false" token id (None default; the GEN-4
    // null-recovery path supplies it - backend.py:236).
    std::optional<int64_t> excluded_token_id;
};

// scalar_result (backend.py:229-382): the typed answer wire contract -
// value/valid/complete/decoder/tokens/raw/span + failure_reason +
// grounding_method/span_method + p_excluded/p_null/confidence
// (+log_probability) + the provenance/text span fallbacks. Key set and
// values = the reference's prediction dict (prediction.update keeps
// existing keys in place; key order is not asserted - test precedent).
json ar_scalar_result(const ar_answer_meta & meta, const json & spec,
                      const ar_answer_context & ctx);

// ---------------------------------------------------------------------------
// GEN-4 (landed 2026-12-17): executor activation - the real stage runners
// over the decode seam (responsibility 4 above; the server-executor.h
// stage_runner contract: the DAG brain consumes injected runners). A runner
// owns everything between the executor's pure stage half (trigger +
// repair-record shape, server-executor.cpp:759-861) and the decode binding:
// prompt surgery (stage a only), per-task parameter resolution
// (cap/grammar/stop/score), decode through the injected seam, typed
// assembly (ar_scalar_result), and the two omission guards. The executor
// keeps the fold rules (backend.py:1099-1115), the row-omission merge and
// the identifier-fallback merge; a runner supplies requery_answer{tokens,
// retry_task_len, prediction} only.
//
// Reference domain - one repair execution of _ar_all (backend.py:957-1065,
// the _null_recovery repair path). A repair run NEVER normalizes: the
// cohort-gating branch (batch_completion.py:345-350) routes _null_recovery
// records straight to _generate, and the pass-1 normalize chain is
// predict_async's own post-gather step (backend.py:1412-1414, INT
// territory) - the runner's answers are raw ar_scalar_result predictions
// plus the guards. Per task, in repair["_ar_tasks"] order (a duplicate
// name resolves last-wins, the reference's dict-comprehension semantics):
//  - cap: ar_cap_for(record, name, len(prompt), seams.max_length)
//    (backend.py:1002-1009);
//  - grammar: repair["_ar_constraints"][name] when the key holds it, else
//    ar_task_grammar_fallback(spec) (backend.py:1006-1009);
//  - stops: {token_id(ar_eos)} (backend.py:1001); score ids: the
//    ar_score_tokens names resolved through token_id (backend.py:962-967);
//  - assembly (backend.py:1027-1044): one Source per run -
//    Source(record["input"], normalize_whitespace=true), the encode-time
//    construction (backend.py:783-785); the JSON record carries the source
//    PRESENCE markers (_ar_sources[name] ?? _ar_source; the runner tests
//    non-null presence, never reads a marker value). evidence = &source
//    when ar_grounding_applies(spec, media != nullptr) and the marker is
//    present; provenance = &source when the task's media is null and the
//    spec's "knowledge" is not truthy; excluded_token_id = the "false" id
//    when the name is in _source_row_gates; ctx.source = record["input"].
//    The unused-row-proposal branch (backend.py:1027-1029) is structurally
//    absent on recovery repairs (no cohort gating reaches them).
//  - guards (backend.py:1046-1065): every assembled prediction must carry
//    "confidence", then "p_null" - a miss throws std::runtime_error with
//    the exact reference messages ("Transformers omitted generation log
//    probabilities" / "Transformers omitted null-token log
//    probabilities"; the reference's ClairInferenceError). common_json_error
//    derives from std::runtime_error, so every throw domain satisfies the
//    runner contract.
// The cache-salt/rid/frontier plumbing (backend.py:960, 1013-1020) is
// engine scheduling - the port's decode seam is sequential and per-request
// stateless; the runner reads none of it (the reference's unguarded
// _cache_salt read has no port counterpart; out-of-domain equivalence).
//
// Stage a surgery (backend.py:1123-1158): for each task whose name appears
// in repair["_null_recovery_fields"] - the executor's pure half precomputes
// the instruction rule (server-executor.cpp:843-860); the runner never
// re-derives it from the markers - replace the ar_extraction_instruction
// token subsequence in the prompt: the match is keyed on first-token
// equality plus full-sequence equality, and exactly one match is required
// (zero or many -> the task is skipped). The replacement is
// seams.encode(instruction) for the field entry's "computation"/"recovery"
// value (an unknown value -> std::runtime_error); a prompt longer than
// seams.max_length is skipped. Tasks whose name is absent from the field
// list are skipped; zero surviving tasks -> an empty answer map (the
// reference's `if repair["_ar_tasks"]:` gate, backend.py:1091).
// ---------------------------------------------------------------------------

// One task's decode request (runner -> seam). Mirrors
// server_generative_decode::decode_request plus the field name and the
// task's media payload; the binding maps onto the live-context entry.
struct runner_decode_request {
    std::string name;                    // the field name (task triple [0])
    std::vector<int64_t> prompt_tokens;  // post-surgery (stage a) / the
                                         // repair task ids (stages b, c)
    json grammar;                        // constraint-or-fallback parameters
    int64_t max_new_tokens = ar_max_output_tokens;  // the cap resolution
    std::vector<int64_t> stop_token_ids; // {ar_eos} (backend.py:1001)
    std::vector<int64_t> score_ids;      // "null" [+ "false"] (backend.py:962-967)
    const json * media = nullptr;        // task triple [2]; null = text task.
                                         // Passed through as-is (the
                                         // reference passed image_data,
                                         // backend.py:986); serving vision
                                         // or rejecting is the binding's call.
};

// The decode seam: one request -> the decode facts. The binding wraps
// generative_decode (decode_result -> ar_answer_meta: llama_token -> int64,
// LLAMA_TOKEN_NULL -> -1) and fills the six decode-fact fields; the runner
// owns the id resolution and overwrites eos_token_id/null_token_id itself.
// A seam exception propagates unchanged (the caller's stage semantics).
using runner_decode_fn = std::function<ar_answer_meta(const runner_decode_request &)>;

struct runner_seams {
    // encode(text) = tokenizer.encode(text, add_special_tokens=False)
    // (backend.py:1124/1136 - the surgery's two encodings).
    std::function<std::vector<int64_t>(const std::string &)> encode;
    // token_id(name) = tokenizer.convert_tokens_to_ids(name); the runner
    // resolves ar_eos, "null" and "false" through it (once each per run).
    std::function<int64_t(const std::string &)> token_id;
    int64_t max_length = 0;   // settings.max_length: the surgery length gate
                              // (backend.py:1150) + the cap resolution input
    runner_decode_fn decode;  // the decode binding (required)
};

// The three stage runners (server_executor::stage_runner contract:
// (repair, budget_ms) -> per-name answers; throws std::runtime_error).
// budget_ms is the executor's admission deadline - the runners decode
// synchronously per task in task order and do not inspect it (the
// binding's context enforces the deadline; the handler's own wait_for layer
// is backend.py:1419-1420's).
//
// make_null_recovery_runner - stage a: the surgery above, then the shared
// per-task core over the surviving tasks.
// make_row_omission_runner / make_identifier_fallback_runner - stages b/c:
// the shared per-task core over every repair["_ar_tasks"] entry, no surgery
// (the call sites: backend.py:1117-1120 / :1415-1420).
server_executor::stage_runner make_null_recovery_runner(runner_seams seams);
server_executor::stage_runner make_row_omission_runner(runner_seams seams);
server_executor::stage_runner make_identifier_fallback_runner(runner_seams seams);
}  // namespace server_extraction_generative