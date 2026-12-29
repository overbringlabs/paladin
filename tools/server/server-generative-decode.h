#pragma once

// D5 generative decode path (S12b; reference: clairic_runtime/native.py
// TransformersEngine._generate/_grammar/_ConstrainedScores, sha recorded in
// tests/heuristics/generative-decode.json meta). The Python reference is the
// golden oracle for the CAPTURE semantics: tests/heuristics/gen_generative_decode.py
// records its _ConstrainedScores outputs (torch replay of the ast-extracted
// class) plus the contract constants/error strings pinned from the reference
// source, and tests/test-generative-decode.cpp replays the battery against
// this port with a mock model; tests/test-generative-decode-smoke.cpp is the
// model-backed smoke (manual, never in ctest).
//
// Surface (reference line refs are to native.py @ the recorded sha):
// - grammar_to_gbnf() (_grammar, 294-306): the parameters-dict dispatch.
//   "json_schema" (string -> parsed, object -> as-is) converts via
//   json_schema_to_grammar; else "ebnf" is GBNF verbatim; else the exact
//   ValueError string at :306. json_schema takes precedence when both are
//   present (reference check order).
//   Documented divergence: the reference compiles json_schema with xgrammar
//   any_whitespace=True; paladin converts through common/json-schema-to-grammar,
//   so whitespace flexibility is not replicated.
//   "regex" parameters are outside the paladin contract (modules emit EBNF;
//   the ar fallback path emits json_schema) - a regex-only spec hits the :306
//   error like any unusable input.
// - cap_for_max_new_tokens() (caps): __init__.py:4 MAX_OUTPUT_TOKENS = 256
//   (ordinary), image_rows.py:11 INVENTORY_OUTPUT_TOKENS = 2048 (inventory),
//   backend.py:1220 "_ar_max_output_tokens": 8 (receipt selector / null
//   recovery). The reference itself does not validate the value set (the
//   caller computes image_rows.output_limit clamps); the paladin entry
//   contract enforces {256, 2048, 8} - callers apply their own context
//   clamps/gates before calling (backend.py:1205 "Receipt selector exceeds
//   the model context" is a Wave 2 gate).
// - constrained_greedy_step() (_ConstrainedScores.__call__, 84-99): mask ->
//   float32 log_softmax -> first-step score_ids capture (:92-93, only the
//   first call fills _first_values) -> argmax with torch first-index
//   tie-breaking (:94) -> chosen-token logprob via gather (:95). Rejected
//   candidates carry -INFINITY (the grammar sampler writes -INFINITY, as
//   xgrammar masks); their log_softmax entries are -INFINITY, an all-rejected
//   row is all-NaN (torch log_softmax semantics; unreachable behind the
//   extraction grammar family, whose roots always have a production).
// - run_constrained_decode() (_generate accounting, 396-445): the step loop
//   up to max_new_tokens; a generated token in stop_token_ids terminates with
//   the stop token INCLUDED in output_ids (:408-417); completion_tokens =
//   len(output) including EOS (:433); finish_reason {"type":"stop",
//   "matched": output[-1]} vs {"type":"length"} (:429-432); the consistency
//   guarantee (:420-423) throws the exact "Generated tokens differ from
//   constrained confidence scores" string on any drift between the emitted
//   token stream and the recorded logprob ids.
// - generative_decode() (entry): compiles the grammar (fail-fast), prefills
//   prompt_tokens through the context, then runs the loop with the GBNM
//   grammar sampler as mask/accept (llama_sampler_init_grammar root "root",
//   as common/sampling.cpp:282; compile failure -> "failed to parse grammar",
//   the existing convention). Greedy = do_sample=False, num_beams=1
//   (native.py:381): argmax over grammar-masked logits, no temperature -
//   the reference's "Clairic extraction uses deterministic decoding" guard
//   (:346-347) is structural here (no sampling input exists). The result
//   text detokenizes text_ids = output minus the stop token when stopped
//   (:416) with special tokens rendered (skip_special_tokens=False,
//   :424-427; clean_up_tokenization_spaces has no llama.cpp counterpart).
// - first_token_logprobs shape (backend.py:319-355): one (logprob, token_id)
//   entry per score_ids element, in score_ids order - the p_null/p_excluded
//   source data. The consumer (Wave 2, backend layer) computes
//   p = exp(min(0.0, logprob)) for the "null" / excluded id and enforces the
//   reference's omission guards ("Transformers omitted a valid null-token log
//   probability" / "...row-exclusion log probability", backend.py:334-335 /
//   344-345) - first_logprob_by_id() supplies the lookup.
// - generative_decode_batch(): the reference batches re-query chunks through
//   HF generate with one xgrammar LogitsProcessor per sequence on a single
//   worker thread (native.py:165-167, 352-395) and groups tasks by
//   (max_new_tokens, stop_token_ids) (:344-352). Paladin processes the
//   vector sequentially: greedy constrained decode is deterministic per
//   sequence and per-task grammars preclude one shared sampler instance, so
//   results are order-independent. The reference's "Extraction batch
//   arguments have inconsistent lengths" guard (:340) is inexpressible in
//   this API (every request is self-contained).
//
// Context contract (Wave 2 integration): the caller hands over a context with
// NO other live sequence state and empty memory for seq 0 (single-slot
// discipline; the reference is single-concurrency and generates from
// scratch). Positions are assigned explicitly from 0 through
// llama_batch_ext + llama_process (the fork-current decode path; the simple
// llama_batch/llama_decode pair is deprecated), logits are requested
// explicitly on the last prompt token and on each single decode token.
// Prompt + generation must fit n_ctx (process failure throws; the reference
// gates upstream). Score_ids must be valid vocab ids (the caller resolves
// "null"/"false" via the tokenizer, backend.py:964-966). An empty
// prompt_tokens mirrors native.py:327-328: no generation, empty result.
//
// Documented limits:
// - llama-grammar GBNM is exercised through the public sampler API; no
//   common/sampling.{cpp,h} or src/llama-grammar* edit was needed (no gap
//   found - the strict per-step full-vocab mask matches the xgrammar
//   LogitsProcessor pattern; the common_sampler sample-then-check shortcut
//   would NOT match it and is deliberately not used).
// - json_schema any_whitespace=True flexibility is not replicated (above).
// - detokenization whitespace follows llama.cpp piece semantics, not HF
//   clean_up_tokenization_spaces (no counterpart); special tokens render.
// - the loop core takes any positive cap; the {256, 2048, 8} set is an
//   ENTRY contract enforced by cap_for_max_new_tokens / generative_decode.

#include "json.h"
#include "llama.h"

// The KV pool (server-kv-pool.h) is forward-declared, like
// media_prompt below: the decode header keeps its include graph
// llama-only, and decode_request carries only a pointer to it.
class kv_pool;

#include <cstdint>
#include <functional>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

// The media injection descriptor lives in server-media-decode.h (mtmd-tied);
// a forward declaration keeps this header's include graph llama-only.
namespace server_media_decode { struct media_prompt; }

namespace server_generative_decode {

using json = common_json;

// native.py:294-306 _grammar(parameters) dispatch -> GBNF string.
// Throws std::runtime_error with the exact :306 string when the parameters
// carry no usable grammar; std::invalid_argument (json_schema_to_grammar's
// own wrapper) on a malformed json_schema. Compile failure of the GBNF text
// itself surfaces as "failed to parse grammar" from generative_decode().
std::string grammar_to_gbnf(const json & parameters);

// The entry cap set: 256 ordinary / 2048 inventory / 8 receipt selector.
// Returns the validated value; throws std::runtime_error on any other.
int cap_for_max_new_tokens(int max_new_tokens);

// One constrained greedy step over a raw logits row (buf), mirroring
// _ConstrainedScores.__call__ (native.py:84-99). `mask` constrains buf in
// place (nullptr = unconstrained); `first_step` gates the score_ids capture
// (:92-93, the reference fills _first_values only while no token was seen);
// capture_logprobs=false skips recording (Wave 2 affordance - the reference
// always captures). score_ids entries index buf directly (vocab ids).
struct constrained_step_output {
    llama_token token = LLAMA_TOKEN_NULL; // argmax of the masked row, first-index tie-break
    double      logprob = 0.0;            // masked-row log_softmax at the chosen token
    bool        first_captured = false;   // this step filled `first`
    std::vector<std::pair<double, llama_token>> first; // (logprob, token_id) per score_ids
};

constrained_step_output constrained_greedy_step(
              float * buf,
                int   n_logits,
    const std::function<void(float *, int)> & mask,
    const std::vector<llama_token> & score_ids,
              bool   first_step,
              bool   capture_logprobs);

// EOG tightening for xgrammar parity: llama-grammar opens ALL EOG-type
// tokens once the grammar stack empties (allow_eog, llama_grammar_apply_impl),
// while the reference's xgrammar LogitsProcessor allows EOS only after
// completion (native.py:376-378). Tokens in stop_token_ids keep their logits;
// every other EOG id is set to -INFINITY in buf. Mid-grammar this is a no-op
// (the grammar rejects EOG tokens anyway). The entry always resolves the stop
// set to at least the vocab eos, so the allowed tail is never empty behind
// the entry; a direct empty stop set masks EOG tokens including eos.
void mask_eog_outside_stops(float * buf, int n_logits, const llama_vocab * vocab,
                            const std::vector<llama_token> & stop_token_ids);

// The step-loop accounting core (native.py:396-445), model-free: `forward`
// produces the raw logits row for step i (buf sized n_logits), `mask`
// constrains it in place, `accept` advances the grammar state with the
// chosen token. Runs at most max_new_tokens steps (any positive int - the
// {256, 2048, 8} set is the entry's contract); stops after emitting a token
// in stop_token_ids (empty = never stop). Mirrors the reference ordering:
// mask -> capture -> argmax -> record -> accept -> stop-scan.
struct decode_loop_hooks {
    std::function<void(int, float *)>        forward;
    std::function<void(float *, int)>        mask;
    std::function<void(llama_token)>         accept;
};

struct decode_accounting {
    std::vector<llama_token> output_ids;               // includes the stop token when stopped (:408-417)
    std::vector<std::pair<double, llama_token>> output_token_logprobs; // consistent with output_ids (:420-423)
    std::vector<std::pair<double, llama_token>> first; // first-step score_ids capture (empty when not captured)
    int   completion_tokens = 0;                       // len(output) INCLUDING EOS (:433)
    bool  finished_by_stop = false;                    // finish_reason {"type":"stop"} vs {"type":"length"} (:429-432)
    llama_token matched_stop_token = LLAMA_TOKEN_NULL; // output[-1] when stopped
};

decode_accounting run_constrained_decode(
    const decode_loop_hooks & hooks,
              int             n_logits,
              int             max_new_tokens,
    const std::vector<llama_token> & stop_token_ids,
    const std::vector<llama_token> & score_ids,
              bool            capture_logprobs);

// The :421 consistency check alone (exposed for the battery's tamper path):
// throws std::runtime_error("Generated tokens differ from constrained
// confidence scores") - the exact string - on stream/logprob drift.
void check_token_logprob_consistency(
    const std::vector<llama_token> & output_ids,
    const std::vector<std::pair<double, llama_token>> & logprobs);

// Consumer-side lookup over first_token_logprobs (backend.py:322-330 shape):
// the logprob recorded for token_id, or nullopt when the id was not scored.
// The p = exp(min(0.0, logprob)) conversion and the omission guards stay in
// the Wave 2 prediction layer (backend.py:331-355).
std::optional<double> first_logprob_by_id(
    const std::vector<std::pair<double, llama_token>> & first, llama_token token_id);

// ---- entry (model-backed) ----

struct decode_request {
    json    grammar;                          // the task's grammar parameters dict: {"ebnf": ...} / {"json_schema": ...}
    std::vector<llama_token> prompt_tokens;   // the full prompt state (reference input_ids)
    int     max_new_tokens = 256;             // entry-enforced cap set {256, 2048, 8}
    std::vector<llama_token> stop_token_ids;  // default: [vocab eos] (native.py:349)
    std::vector<llama_token> score_ids;       // token_ids_logprob (backend.py:964-966: "null" [+ "false"])
    bool    capture_logprobs = true;
    // A1 multi-slot serving: the sequence this request decodes on. The
    // context carries n_seq_max = n_parallel sequences; the serving layer
    // pins one chain per seq (slot.id). Default 0 = the single-slot
    // behavior, byte-identical.
    llama_seq_id seq_id = 0;
    // D2 step 2: how many seqs this chain may pack fields across in
    // one wave, starting at seq_id. The server seam stamps 1 when
    // more than one slot exists (chains must not overlap seq blocks);
    // single-slot / direct callers keep the packed default (wave
    // capped only by n_seq_max inside generative_decode_batch).
    uint32_t seq_block = 0; // 0 = packed up to n_seq_max
    // D2 step 2: non-null when a server worker calls - the chain holds
    // this lock across process -> synchronize -> logits copy-out.
    // Null in the ctest / manual-smoke harnesses (single-threaded).
    std::mutex * forward_guard = nullptr;
    // D2 step 3: non-null when a server worker calls the batch path -
    // generative_decode_batch reserves each wave's footprint from
    // the shared unified pool. The serial path's reservation is
    // owned by the server seam, not this field. Null in the ctest /
    // manual-smoke harnesses (single-threaded).
    kv_pool * kv_reserve = nullptr;
    // INT-2 media injection (server-media-decode.h media_prompt): the
    // <|image_pad|> token + the chain-shared encoded rows. Null (or a null
    // images pointer) = the text-only path. The prefill REPLACES each
    // contiguous pad run with the next image's embedding rows (the scan is
    // the run of pad_token, pin 7); the position cursor advances by each
    // chunk's n_pos, NOT the token count (pin 4). A run whose length drifts
    // from the encoded image's n_tokens is template/processor drift - loud.
    const server_media_decode::media_prompt * media = nullptr;
    // Lever B1 (shared-prefix prefill): prompt_tokens[0..shared_prefix_len)
    // is the chain's common prefix - the KV cells for those tokens on
    // seq_id are already in memory (the server seam captures them as a
    // seq state snapshot after the chain's first stamped field), and
    // the prefill below SKIPS those tokens. The tail's position cursor
    // opens at shared_prefix_pos - the POSITION the prefix walk reached
    // (text advances 1/token; an injected pad run advances its chunk's
    // n_pos, NOT the run length - M-RoPE images: max(nx, ny)). The two
    // differ whenever the prefix carries an image; the capture side
    // owns that number (server-context.cpp) and passes it here.
    // The caller owns the prefix's KV lifetime: the state bytes (both
    // caches - attention + recurrent) are restored per field via
    // llama_state_seq_set_data; the seq is full-cleared only at chain
    // exit. 0 = no sharing (byte-identical to the pre-B1 path).
    // SERIAL PATH ONLY: the server routes stamped chains serial (the
    // integration layer's route_serial); the batch seam never stamps -
    // per-wave restore is technically available (whole-seq clear +
    // state replay) but out of scope for this lever, and a stamp
    // reaching the batch is a wiring bug (loud throw at the seam).
    size_t shared_prefix_len = 0;
    llama_pos shared_prefix_pos = 0;
    // Lever B1 batch extension (per-seq prefix-state replication): the
    // SERVER seam fills these on stamped batch chains - it owns the KV
    // lifetime, so the wave's prefix bytes live here, not in the batch.
    // prefix_state: the captured chain prefix state (llama_state_seq_*
    // bytes, both caches) - restored onto EVERY field seq after the
    // entry clear, so a stamped field prefills only its tail.
    // prefix_pos: the position the capture walk reached (the tail
    // cursor opens here; text 1/token, a pad run advances n_pos).
    // prefix_cells: the prefix's expanded KV cells (image rows counted
    // per row) - already accounted in the pool by the capturing field,
    // so a stamped wave reserves only tail + decode caps.
    // All three zero = unstamped (byte-identical to the pre-B1 batch).
    const uint8_t * prefix_state = nullptr;
    size_t prefix_state_size = 0;
    llama_pos prefix_pos = 0;
    size_t prefix_cells = 0;
};

struct decode_result {
    std::vector<llama_token> output_ids;  // includes the stop token when stopped
    std::string              text;        // detokenized text_ids (stop token excluded when stopped, :416)
    int                      completion_tokens = 0; // includes EOS (:433)
    bool                     finished_by_stop = false;
    llama_token              matched_stop_token = LLAMA_TOKEN_NULL;
    std::vector<std::pair<double, llama_token>> output_token_logprobs;
    std::vector<std::pair<double, llama_token>> first; // first-token logprobs, score_ids order
};

// One request against a live context (single-sequence discipline, see the
// context contract above). The grammar compiles before any decode; an empty
// prompt returns the empty result (native.py:327-328).
decode_result generative_decode(llama_context * ctx, const decode_request & request);

// Batched decode over tasks (text and/or media): fields decode on
// distinct sequences of one context in lockstep; the per-step ~248k-vocab
// CPU work runs concurrently across fields. Media requests inject their
// encoded image rows at pad runs during prefill. Greedy + deterministic, so
// parity-exact against the serial path. (The serial seam's note about
// per-task grammars precluding batching is resolved by per-field grammar
// sampler instances.)
std::vector<decode_result> generative_decode_batch(
        llama_context * ctx, const std::vector<decode_request> & requests);

// D2 step 3: the KV footprint of one decode request in pool cells -
// expanded prompt length (a pad run counts its image rows, one cell
// per row) plus the decode reserve for its max_new_tokens cap,
// clamped to llama_n_ctx_seq. The clamp is a bound on what is
// reserved, NOT a guarantee about what fits: the admission gates
// in server-context.cpp check llama_n_ctx (the whole pool), not
// n_ctx_seq, so an oversized prompt clamps here and can still
// overcommit its sequence (the batch path fails loud on that;
// the serial path reports it at prefill). The batch path sums
// this over a wave; the serial seam reserves it whole.
size_t kv_pool_reserve(llama_context * ctx, const decode_request & request);

}  // namespace server_generative_decode