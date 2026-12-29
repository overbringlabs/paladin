// D5 generative decode path (S12b) - implementation.
// Reference: clairic_runtime/native.py (_grammar 294-306, _ConstrainedScores
// 68-116, _generate 313-445) + backend.py (score_ids 964-966, p_null/p_excluded
// consumption 319-355) + __init__.py:4 / image_rows.py:11 / backend.py:1220
// (caps). Provenance shas: tests/heuristics/generative-decode.json meta.
// See the header for the full contract map and documented limits.

#include "server-generative-decode.h"
#include "server-kv-pool.h"
#include "server-media-decode.h"

#include "common.h"
#include "json-schema-to-grammar.h"
#include "llama.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>

#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <utility>

namespace server_generative_decode {

namespace {

// native.py:305-306 - the exact ValueError string.
constexpr const char * kGrammarDispatchError =
    "Extraction continuations require a JSON schema, regex, or grammar";

// native.py:420-422 - the exact RuntimeError string.
constexpr const char * kConsistencyError =
    "Generated tokens differ from constrained confidence scores";

}  // namespace

std::string grammar_to_gbnf(const json & parameters) {
    // Reference check order (native.py:295-304): json_schema, regex, ebnf.
    // "regex" is outside the paladin contract (header) and falls through to
    // the dispatch error like any unusable input.
    if (parameters.contains("json_schema")) {
        const json & value = parameters.at("json_schema");
        if (value.is_string()) {
            // json.loads(value) on the reference side; a malformed schema text
            // surfaces as the parser's own error (reference: JSONDecodeError).
            return json_schema_to_grammar(json::parse(value.get<std::string>()), false);
        }
        if (value.is_object()) {
            return json_schema_to_grammar(value, false);
        }
        // a non-string, non-object json_schema is unusable (the reference's
        // compile_json_schema would reject it downstream); fall through.
    }
    if (parameters.contains("ebnf")) {
        const json & value = parameters.at("ebnf");
        if (value.is_string() && !value.get<std::string>().empty()) {
            return value.get<std::string>();
        }
        // empty/non-string ebnf is unusable -> dispatch error (the reference
        // would fail inside xgrammar's compile_grammar).
    }
    throw std::runtime_error(kGrammarDispatchError);
}

int cap_for_max_new_tokens(int max_new_tokens) {
    // __init__.py:4 (256 ordinary), image_rows.py:11 (2048 inventory),
    // backend.py:1220 (8 receipt selector / null recovery).
    if (max_new_tokens != 256 && max_new_tokens != 2048 && max_new_tokens != 8) {
        throw std::runtime_error(
            "generative decode: max_new_tokens must be 256 (ordinary), "
            "2048 (inventory) or 8 (receipt-selector)");
    }
    return max_new_tokens;
}

size_t kv_pool_reserve(llama_context * ctx, const decode_request & request) {
    // Expanded prompt length: a pad run counts the image rows it
    // expands to (one KV cell per row), not the pad-run length -
    // the same accounting the batch wave packing uses. Plus the
    // decode reserve (max steps), clamped to the per-seq cap: a
    // field's live KV never exceeds its sequence's share, so a
    // reservation of more than llama_n_ctx_seq is unreachable.
    size_t len = 0;
    const server_media_decode::media_prompt * media = request.media;
    size_t image_index = 0;
    for (size_t ti = 0; ti < request.prompt_tokens.size(); ) {
        if (media != nullptr && media->images != nullptr
                && request.prompt_tokens[ti] == media->pad_token) {
            size_t run = 1;
            while (ti + run < request.prompt_tokens.size()
                    && request.prompt_tokens[ti + run] == media->pad_token) {
                ++run;
            }
            if (image_index < media->images->size()) {
                len += static_cast<size_t>((*media->images)[image_index].n_tokens);
            } else {
                len += run; // the prefill drift check fires first
            }
            ti += run;
            ++image_index;
        } else {
            ++len;
            ++ti;
        }
    }
    len += static_cast<size_t>(cap_for_max_new_tokens(request.max_new_tokens));
    const size_t per_seq = std::max<size_t>(llama_n_ctx_seq(ctx), 1);
    return std::min(len, per_seq);
}

constrained_step_output constrained_greedy_step(
              float * buf,
                int   n_logits,
    const std::function<void(float *, int)> & mask,
    const std::vector<llama_token> & score_ids,
              bool   first_step,
              bool   capture_logprobs) {
    if (mask) {
        mask(buf, n_logits);
    }

    constrained_step_output out;

    // torch.argmax over the masked row (native.py:94): first maximum wins.
    // NaN rows (all-rejected dead end) keep index 0 - unreachable behind the
    // extraction grammar family (header).
    int best = 0;
    for (int i = 1; i < n_logits; ++i) {
        if (buf[i] > buf[best]) {
            best = i;
        }
    }
    out.token = static_cast<llama_token>(best);

    if (!capture_logprobs) {
        return out;
    }

    // torch.log_softmax(masked.float(), dim=-1) (native.py:91). Uniform
    // float32-style arithmetic reproduces the reference's -inf rows
    // (exp(-inf) = 0) and its all-NaN dead-end row (exp(NaN) = NaN).
    float m = -INFINITY;
    for (int i = 0; i < n_logits; ++i) {
        m = std::max(m, buf[i]);
    }
    float s = 0.0f;
    for (int i = 0; i < n_logits; ++i) {
        s += std::exp(buf[i] - m);
    }
    const float lse = m + std::log(s);

    // chosen-token logprob via gather (native.py:95).
    out.logprob = static_cast<double>(buf[best] - lse);

    // first-step score_ids capture (native.py:92-93): only while no token was
    // seen yet; values at the score_ids positions of the SAME masked row.
    if (first_step) {
        out.first_captured = true;
        out.first.reserve(score_ids.size());
        for (llama_token id : score_ids) {
            out.first.emplace_back(static_cast<double>(buf[id] - lse), id);
        }
    }

    return out;
}

void mask_eog_outside_stops(float * buf, int n_logits, const llama_vocab * vocab,
                            const std::vector<llama_token> & stop_token_ids) {
    for (int i = 0; i < n_logits; ++i) {
        const llama_token tok = static_cast<llama_token>(i);
        if (!llama_vocab_is_eog(vocab, tok)) {
            continue;
        }
        if (std::find(stop_token_ids.begin(), stop_token_ids.end(), tok) == stop_token_ids.end()) {
            buf[i] = -INFINITY;
        }
    }
}

void check_token_logprob_consistency(
        const std::vector<llama_token> & output_ids,
        const std::vector<std::pair<double, llama_token>> & logprobs) {
    if (logprobs.size() != output_ids.size()) {
        throw std::runtime_error(kConsistencyError);
    }
    for (size_t i = 0; i < output_ids.size(); ++i) {
        if (logprobs[i].second != output_ids[i]) {
            throw std::runtime_error(kConsistencyError);
        }
    }
}

decode_accounting run_constrained_decode(
        const decode_loop_hooks & hooks,
                  int             n_logits,
                  int             max_new_tokens,
    const std::vector<llama_token> & stop_token_ids,
    const std::vector<llama_token> & score_ids,
        bool            capture_logprobs) {
    decode_accounting acc;
    std::vector<float> buf(static_cast<size_t>(n_logits));

    for (int step = 0; step < max_new_tokens; ++step) {
        hooks.forward(step, buf.data());

        const constrained_step_output st = constrained_greedy_step(
                buf.data(), n_logits, hooks.mask, score_ids,
                /* first_step = */ step == 0, capture_logprobs);

        acc.output_ids.push_back(st.token);
        if (capture_logprobs) {
            acc.output_token_logprobs.emplace_back(st.logprob, st.token);
            if (st.first_captured) {
                acc.first = st.first;
            }
        }

        if (hooks.accept) {
            hooks.accept(st.token);
        }

        // stop scan (native.py:404-409): the stop token is INCLUDED in the
        // output; an empty stop set never stops (loop-core semantics - the
        // entry always resolves at least the vocab eos).
        if (!stop_token_ids.empty() &&
                std::find(stop_token_ids.begin(), stop_token_ids.end(), st.token) != stop_token_ids.end()) {
            acc.finished_by_stop = true;
            acc.matched_stop_token = st.token;
            break;
        }
    }

    acc.completion_tokens = static_cast<int>(acc.output_ids.size()); // :433, including EOS
    check_token_logprob_consistency(acc.output_ids, acc.output_token_logprobs); // :420-423
    return acc;
}

std::optional<double> first_logprob_by_id(
        const std::vector<std::pair<double, llama_token>> & first,
        llama_token token_id) {
    for (const auto & entry : first) {
        if (entry.second == token_id) {
            return entry.first;
        }
    }
    return std::nullopt;
}

decode_result generative_decode(llama_context * ctx, const decode_request & request) {
    const int max_new_tokens = cap_for_max_new_tokens(request.max_new_tokens);

    // native.py:327-328: no input ids -> no generation (empty result).
    if (request.prompt_tokens.empty()) {
        return decode_result{};
    }
    // D2 step 3: the serial path's pool reservation is owned by the
    // server seam (entry seq_rm -> decode -> exit seq_rm -> release),
    // not here - releasing at this return would under-account while
    // the slot's KV lived until the next entry clear. Null in
    // single-threaded harnesses, which need no reservation.

    const llama_model * model = llama_get_model(ctx);
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    // fail-fast grammar compile before any decode (the reference compiles per
    // chunk item at native.py:376-378).
    const std::string gbnf = grammar_to_gbnf(request.grammar);
    std::unique_ptr<llama_sampler, void (*)(llama_sampler *)> grammar(
            llama_sampler_init_grammar(vocab, gbnf.c_str(), "root"), llama_sampler_free);
    if (!grammar) {
        throw std::runtime_error("failed to parse grammar");
    }

    std::vector<llama_token> stop_ids = request.stop_token_ids;
    if (stop_ids.empty()) {
        stop_ids = { llama_vocab_eos(vocab) }; // native.py:349 default
    }

    // Fork-current decode machinery: llama_batch_ext + llama_process (the
    // simple llama_batch/llama_decode pair is deprecated in this tree -
    // server-context.cpp:4663 is the established call pattern). Capacity is
    // llama_n_batch(ctx); tokens are added one at a time and flushed when
    // the batch fills. Positions are assigned from 0 on the request's seq
    // (A1: slot.id; default 0 = single-slot), so the context must be fresh
    // for that seq - the reference generates from scratch (native.py:393
    // model.generate on fresh encodings). Lever B1: shared_prefix_len > 0
    // skips the prefix tokens in the prefill below; the position cursor
    // opens at shared_prefix_pos - the POSITION the prefix walk reached
    // (text advances 1/token; an injected pad run advances its chunk's
    // n_pos, NOT the run length - M-RoPE images: max(nx, ny)). The
    // caller (server seam) computed it with the same walk the capture
    // ran, so the tail's cells line up with the restored prefix state.
    const size_t shared_prefix = std::min<size_t>(
            request.shared_prefix_len, request.prompt_tokens.size());
    if (shared_prefix > 0 && shared_prefix == request.prompt_tokens.size()) {
        throw std::runtime_error(
                "generative decode: the whole prompt is shared prefix - a "
                "field must carry a tail to prefill");
    }
    std::unique_ptr<llama_batch_ext, void (*)(llama_batch_ext *)> batch(
            llama_batch_ext_init(ctx), llama_batch_ext_free);
    llama_pos pos = request.shared_prefix_pos;
    int32_t added = 0;
    int32_t logits_idx = 0; // batch position of the token whose logits we read
    bool logits_pending = false; // a logits flag was requested in this batch
    std::vector<float> last_logits; // copied under forward_guard; see flush_batch

    // D2 step 2: forward_guard (server worker only) serializes
    // process -> synchronize -> logits copy-out against other chains
    // on the same context. Null in single-threaded harnesses.
    // 2026-12-26 lever probe: split the serial step's 26.7 ms into
    // kernel+sync (process+synchronize), logits copy-out, and the vocab
    // hooks (timed in run_constrained_decode's caller below). Behind
    // PALADIN_PERF_DUMP only; zero cost when unset (two bool reads).
    const bool step_probe = std::getenv("PALADIN_PERF_DUMP") != nullptr;
    int64_t probe_proc = 0, probe_sync = 0, probe_copy = 0;
    auto flush_batch = [&](const char * what) {
        if (added == 0) {
            return;
        }
        std::unique_lock<std::mutex> fwd;
        if (request.forward_guard != nullptr) fwd = std::unique_lock<std::mutex>(*request.forward_guard);
        const int64_t t0 = step_probe ? std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count() : 0;
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
            throw std::runtime_error(std::string("generative decode: ") + what + " failed (context size?)");
        }
        const int64_t t1 = step_probe ? std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count() : 0;
        llama_synchronize(ctx); // finalize the requested logits (server-context.cpp:4665 pattern)
        const int64_t t2 = step_probe ? std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count() : 0;
        if (logits_pending) {
            const float * src = llama_get_logits_ith(ctx, logits_idx);
            if (src == nullptr) {
                throw std::runtime_error(std::string("generative decode: ") + what + " produced no logits");
            }
            last_logits.assign(src, src + n_vocab);
            logits_pending = false;
        }
        const int64_t t3 = step_probe ? std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count() : 0;
        llama_batch_ext_clear(batch.get());
        added = 0;
        if (step_probe) {
            probe_proc += t1 - t0;
            probe_sync += t2 - t1;
            probe_copy += t3 - t2;
        }
    };

    auto add_with_pos = [&](llama_token tok, bool want_logits) -> int32_t {
        const int32_t idx = llama_batch_ext_add_token(batch.get(), request.seq_id, tok);
        if (idx == -1) {
            return -1; // batch full - caller flushes and retries
        }
        if (idx < 0) {
            throw std::runtime_error("generative decode: invalid token for the batch");
        }
        if (!llama_batch_ext_set_pos(batch.get(), idx, &pos)) {
            throw std::runtime_error("generative decode: failed to set token position");
        }
        if (want_logits) {
            if (!llama_batch_ext_set_output_logits(batch.get(), idx, true)) {
                throw std::runtime_error("generative decode: failed to request logits");
            }
            // get_logits_ith indexes the BATCH TOKEN POSITION that requested
            // output (output_resolve_row, llama-context.cpp:1085) - remember it.
            logits_idx = idx;
            logits_pending = true;
        }
        ++pos;
        ++added;
        return idx;
    };

    // INT-2 media injection (server-media-decode.h injection contract): each
    // contiguous pad run in the prompt is REPLACED by the next image's
    // embedding rows (the reference scatters the vision embeddings over the
    // <|image_pad|> positions - backend.py:948-985 image_data +
    // model.py:669-670 the media splice). Run k consumes media->images[k];
    // the run length must equal the encoded n_tokens (the encoder verified
    // the grid agreement - a drift here is the scan meeting a different
    // template). The cursor advances by the chunk's n_pos, NOT the token
    // count (pin 4; mtmd-helper.cpp:189-191). A pad-final prompt would
    // leave the logits flag unowned - outside the reachable domain: every
    // prompt in this service ends in text (the state/input span follows the
    // media, model.py:669-675; the AR media prefix is a header,
    // server-integration.cpp:1464-1469).
    const server_media_decode::media_prompt * media = request.media;
    size_t image_index = 0;

    // prefill: explicit positions from 0; logits requested on the last prompt
    // token only - step 0 reads them. Lever B1: with a shared prefix the
    // first shared_prefix tokens are skipped - their cells are already in
    // memory (the caller prefilled them once per chain), so the loop starts
    // at the prefix and the position cursor opened at shared_prefix above.
    for (size_t i = shared_prefix; i < request.prompt_tokens.size(); ) {
        if (media != nullptr && media->images != nullptr
                && request.prompt_tokens[i] == media->pad_token) {
            size_t run = 1;
            while (i + run < request.prompt_tokens.size()
                    && request.prompt_tokens[i + run] == media->pad_token) {
                ++run;
            }
            if (image_index >= media->images->size()) {
                throw std::runtime_error("generative decode: the prompt carries more pad runs than the chain encoded images");
            }
            const server_media_decode::encoded_image & image = (*media->images)[image_index];
            if (run != image.n_tokens) {
                throw std::runtime_error("generative decode: pad-run length " + std::to_string(run)
                        + " != encoded image tokens " + std::to_string(image.n_tokens)
                        + " (template/processor drift)");
            }
            for (size_t row = 0; row < image.n_tokens; ++row) {
                int32_t ridx = server_media_decode::add_image_row(
                        batch.get(), request.seq_id, image, pos, row);
                if (ridx == -1) {
                    flush_batch("prompt prefill");
                    ridx = server_media_decode::add_image_row(
                            batch.get(), request.seq_id, image, pos, row);
                    if (ridx == -1) {
                        throw std::runtime_error("generative decode: prompt prefill failed (batch capacity)");
                    }
                }
                if (ridx < 0) {
                    throw std::runtime_error("generative decode: the batch rejected an image embedding row");
                }
                ++added; // the flush gate counts embedding rows like tokens
            }
            pos += image.n_pos; // pin 4: the cursor advances by n_pos
            i += run;
            ++image_index;
            continue;
        }
        const bool last = i + 1 == request.prompt_tokens.size();
        if (add_with_pos(request.prompt_tokens[i], last) == -1) {
            flush_batch("prompt prefill");
            if (add_with_pos(request.prompt_tokens[i], last) == -1) {
                throw std::runtime_error("generative decode: prompt prefill failed (batch capacity)");
            }
        }
        ++i;
    }
    flush_batch("prompt prefill");

    // persistent candidate array for the grammar sampler; the masked logits
    // land in the loop core's contiguous buf.
    std::vector<llama_token_data> candidates(static_cast<size_t>(n_vocab));
    for (int i = 0; i < n_vocab; ++i) {
        candidates[static_cast<size_t>(i)] = llama_token_data{ static_cast<llama_token>(i), 0.0f, 0.0f };
    }
    llama_token_data_array cur_p = { candidates.data(), static_cast<size_t>(n_vocab), -1, false };

    decode_loop_hooks hooks;
    llama_token tok_pending = LLAMA_TOKEN_NULL; // the token emitted by the previous step

    int64_t probe_fwd = 0, probe_apply = 0; // forward-hook wall + sampler-apply wall
    hooks.forward = [&](int step, float * buf) {
        if (step > 0) {
            // step 0 reads the prefill logits; every later step feeds the
            // previously emitted token first.
            if (add_with_pos(tok_pending, /* want_logits = */ true) == -1) {
                throw std::runtime_error("generative decode: decode step failed (batch capacity)");
            }
            flush_batch("decode step");
        }
        // post-flush: the flush's proc/sync/copy are already counted by
        // their own probe counters; probe_fwd must not double-hold them
        const int64_t tf0 = step_probe ? std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count() : 0;
        // D2 step 2: last_logits was copied inside flush_batch under
        // forward_guard - the context buffer itself is not safe to
        // read after another chain's forward.
        if (last_logits.empty()) {
            throw std::runtime_error("generative decode: no logits captured");
        }
        for (int i = 0; i < n_vocab; ++i) {
            candidates[static_cast<size_t>(i)].logit = last_logits[static_cast<size_t>(i)];
        }
        // strict per-step full-vocab mask (the xgrammar LogitsProcessor
        // pattern, native.py:376-378) - NOT the common_sampler
        // sample-then-check shortcut, which would change the semantics.
        const int64_t ta0 = step_probe ? std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count() : 0;
        llama_sampler_apply(grammar.get(), &cur_p);
        const int64_t ta1 = step_probe ? std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count() : 0;
        for (int i = 0; i < n_vocab; ++i) {
            buf[i] = candidates[static_cast<size_t>(i)].logit;
        }
        if (step_probe) {
            const int64_t tf1 = std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::now().time_since_epoch()).count();
            probe_fwd += tf1 - tf0;
            probe_apply += ta1 - ta0;
        }
    };
    hooks.mask   = [&](float * buf, int n) {
        // grammar masking happens inside forward (grammar sampler); this hook
        // enforces the xgrammar EOS-only tail semantics (see the
        // mask_eog_outside_stops doc).
        mask_eog_outside_stops(buf, n, vocab, stop_ids);
    };
    hooks.accept = [&](llama_token token) {
        tok_pending = token;
        llama_sampler_accept(grammar.get(), token); // advance the GBNM state
    };

    const int64_t t_loop0 = step_probe ? std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count() : 0;
    const decode_accounting acc = run_constrained_decode(
            hooks, n_vocab, max_new_tokens, stop_ids, request.score_ids, request.capture_logprobs);
    const int64_t t_loop1 = step_probe ? std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count() : 0;
    if (step_probe) {
        const int64_t steps = std::max<int64_t>(acc.output_ids.size(), 1);
        // the loop wall includes every flush (process+sync+copy); the
        // vocab hooks are the remainder
        const int64_t vocab_us = (t_loop1 - t_loop0) - (probe_proc + probe_sync + probe_copy);
        const int64_t step_us = vocab_us - probe_fwd; // constrained step math
        const int64_t copies_us = probe_fwd - probe_apply; // the two strided copies
        std::fprintf(stderr, "step-probe: %lld steps | process %.1f ms | sync %.1f ms | "
                "copy %.1f ms | vocab %.1f ms [apply %.1f | copies %.1f | step %.1f] "
                "| per-step: proc %.2f sync %.2f copy %.2f vocab %.2f "
                "[apply %.2f copies %.2f step %.2f] ms\n",
                (long long) steps, probe_proc / 1000.0, probe_sync / 1000.0,
                probe_copy / 1000.0, vocab_us / 1000.0,
                probe_apply / 1000.0, copies_us / 1000.0, step_us / 1000.0,
                probe_proc / 1000.0 / steps, probe_sync / 1000.0 / steps,
                probe_copy / 1000.0 / steps, vocab_us / 1000.0 / steps,
                probe_apply / 1000.0 / steps, copies_us / 1000.0 / steps,
                step_us / 1000.0 / steps);
    }

    decode_result result;
    result.output_ids          = std::move(acc.output_ids);
    result.output_token_logprobs = std::move(acc.output_token_logprobs);
    result.first               = std::move(acc.first);
    result.completion_tokens   = acc.completion_tokens;
    result.finished_by_stop    = acc.finished_by_stop;
    result.matched_stop_token  = acc.matched_stop_token;

    // text: text_ids = output[:-1] when stopped, else the full output
    // (native.py:416); special tokens render (skip_special_tokens=False,
    // :424-427).
    std::vector<llama_token> text_ids = result.output_ids;
    if (acc.finished_by_stop && !text_ids.empty()) {
        text_ids.pop_back();
    }
    if (!text_ids.empty()) {
        result.text = common_detokenize(vocab, text_ids, /* special = */ true);
    }
    return result;
}

std::vector<decode_result> generative_decode_batch(
        llama_context * ctx, const std::vector<decode_request> & requests) {
    // Batched AR decode over a batch of tasks (text and/or media): fields
    // decode on distinct sequences of ONE context in lockstep (one multi-seq
    // forward per step), and the per-step ~248k-vocab CPU work (grammar
    // apply + mask + argmax) -- the dominant cost of an extraction
    // request, ~76% of wall -- runs concurrently across fields instead of
    // serially per field. No extra contexts are created (the GPU is
    // already saturated with the slot context + model), so batching reuses
    // the slot's sequences in waves of n_seq_max. Each field keeps its own
    // grammar sampler, so per-task grammars stay isolated (the constraint
    // the serial seam carries). Greedy + deterministic => output-identical
    // to the serial path. Media requests inject their encoded image rows
    // at pad runs during prefill (the same injection contract as the
    // serial path; per-field media surfaces ride distinct sequences).
    // Every field's prompt is still prefilled independently (each prompt
    // carries its own field instruction text - there is no common prefix
    // to share); the win is lockstep decode overlapping per-step vocab work.
    std::vector<decode_result> results(requests.size());
    if (requests.empty()) {
        return results;
    }
    // The serial path's empty-prompt short-circuit (native.py:327-328) runs
    // before any ctx dereference; the batch path must honor the same entry
    // ordering. A null ctx is only reachable with an all-empty batch (the
    // production seams always pass a live context), so fill the results and
    // return instead of dereferencing null.
    const bool all_empty = std::all_of(requests.begin(), requests.end(),
            [](const decode_request & r) { return r.prompt_tokens.empty(); });
    if (ctx == nullptr) {
        if (!all_empty) {
            throw std::runtime_error("generative_decode_batch: null context");
        }
        return results;
    }
    const llama_model * model = llama_get_model(ctx);
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    const uint32_t n_seq_max = std::max<uint32_t>(llama_n_seq_max(ctx), 1);

    struct field_state {
        size_t req = 0;
        llama_seq_id seq = 0;
        std::unique_ptr<llama_sampler, void (*)(llama_sampler *)> grammar{nullptr, llama_sampler_free};
        std::vector<llama_token_data> cands; // n_vocab, reused per step
        std::vector<float> buf;              // n_vocab, masked row
        decode_accounting acc;
        int max_steps = 0;
        llama_pos pos = 0;
        bool done = false;
        bool capture = true;
        int32_t logits_slot = -1; // batch slot of the last-token logits
        std::vector<llama_token> stop_ids;
        std::vector<llama_token> score_ids;
        // Lever B1 batch stamp: the prefill walk starts at the tail -
        // token index shared_prefix (the stamp is a TOKEN COUNT over
        // prompt_tokens) and position cursor prefix_pos; the prefix's
        // KV was restored onto this seq, so the walk skips it.
        size_t ti = 0;      // next prompt-token index
        size_t img_done = 0; // pad runs already inside the prefix
    };

    const size_t n = requests.size();
    // Wave packing by KV occupancy (the unified cache is ONE pool of
    // llama_n_ctx cells shared by all sequences): a wave's fields hold
    // their prefilled K/V for the whole lockstep decode, so the sum of
    // batch entries (a pad run expands to image.n_tokens rows - one KV
    // cell per row) plus one decode reserve per field (its max_steps)
    // must fit the pool. Fixed n_seq_max waves overflow on media chains
    // (four image fields pack ~7796 entries into one 8192 ubatch and
    // leave no decode headroom); text fields pack densely. The per-seq
    // admission gate keeps every single prompt within
    // llama_n_ctx_seq, so a lone field always fits its own wave.
    const size_t kv_pool = std::max<size_t>(llama_n_ctx(ctx), 1);
    auto expanded_len = [&](const decode_request & r) -> size_t {
        size_t len = 0;
        const server_media_decode::media_prompt * media = r.media;
        size_t image_index = 0;
        for (size_t ti = 0; ti < r.prompt_tokens.size(); ) {
            if (media != nullptr && media->images != nullptr
                    && r.prompt_tokens[ti] == media->pad_token) {
                size_t run = 1;
                while (ti + run < r.prompt_tokens.size()
                        && r.prompt_tokens[ti + run] == media->pad_token) {
                    ++run;
                }
                if (image_index < media->images->size()) {
                    // one KV cell per embedding row (n_tokens), not per
                    // position-cursor advance (n_pos, pin 4)
                    len += static_cast<size_t>((*media->images)[image_index].n_tokens);
                } else {
                    len += run; // the prefill drift check fires first
                }
                ti += run;
                ++image_index;
            } else {
                ++len;
                ++ti;
            }
        }
        return len;
    };
    // D2 step 2: each chain owns a disjoint block of seqs starting
    // at seq_id (the seam stamps seq_id = slot.id and seq_block = 1
    // when more than one slot exists). Packing k fields onto
    // seq_id+k when another chain does the same from its slot
    // overlaps blocks (slot 1 -> 1,2; slot 2 -> 2,3) and one
    // chain's seq_rm wipes another's in-flight KV. seq_block == 0
    // (direct / single-slot callers) keeps the packed wave.
    const llama_seq_id seq_base = n > 0 ? requests[0].seq_id : 0;
    const uint32_t seq_block = n > 0 && requests[0].seq_block > 0
        ? requests[0].seq_block : n_seq_max;
    const size_t per_seq_cap = std::max<size_t>(llama_n_ctx_seq(ctx), 1);
    for (size_t wstart = 0; wstart < n; ) {
        // D2 step 3: a field's footprint must fit its own sequence,
        // not just the pool. The admission gates in server-context
        // keep prompts within n_ctx_seq, but the batch entry is also
        // reachable directly - fail loud here instead of letting
        // llama report find_slot failure mid-prefill.
        const size_t first_cost = expanded_len(requests[wstart])
            + static_cast<size_t>(cap_for_max_new_tokens(requests[wstart].max_new_tokens));
        if (first_cost > per_seq_cap) {
            throw std::runtime_error("generative_decode_batch: field footprint "
                    + std::to_string(first_cost) + " exceeds the per-sequence cap "
                    + std::to_string(per_seq_cap));
        }
        size_t wcnt = 1;
        size_t occupancy = first_cost;
        while (wcnt < seq_block && wstart + wcnt < n) {
            const size_t next = expanded_len(requests[wstart + wcnt])
                + static_cast<size_t>(cap_for_max_new_tokens(requests[wstart + wcnt].max_new_tokens));
            if (next > per_seq_cap || occupancy + next > kv_pool) {
                break;
            }
            occupancy += next;
            ++wcnt;
        }
        // D2 step 3: reserve this wave's footprint from the shared
        // pool before prefill (entry hygiene below clears the seqs
        // first, but the reservation must precede any forward).
        // Sum of clamped per-field costs; held until after exit
        // hygiene at the end of the wave.
        kv_pool::reservation wave_res;
        if (requests[0].kv_reserve != nullptr) {
            size_t wave_cells = 0;
            for (size_t k = 0; k < wcnt; ++k) {
                wave_cells += kv_pool_reserve(ctx, requests[wstart + k]);
            }
            wave_res = kv_pool::reservation(requests[0].kv_reserve, wave_cells);
        }
        std::vector<field_state> fs(wcnt);
        // Entry hygiene: clear this chain's own field seqs only -
        // another chain's in-flight seqs must never be touched.
        // D2 step 2: seq_rm mutates shared llama_memory state; hold
        // the forward lock for the clear (the flush below re-takes
        // it; a non-recursive mutex cannot be held across the wave).
        // Lever B1 batch stamp: right after the clear, restore the
        // captured chain prefix onto EVERY stamped field seq (the
        // state write touches device buffers, so it rides the same
        // forward-lock window as the clear). A mixed stamped/unstamped
        // wave is a wiring bug - the stamp is a chain property, fail
        // loud rather than decode a tail over the wrong KV.
        const bool wave_stamped = requests[wstart].shared_prefix_len > 0;
        {
            std::unique_lock<std::mutex> fwd;
            if (requests[0].forward_guard != nullptr) {
                fwd = std::unique_lock<std::mutex>(*requests[0].forward_guard);
            }
            for (size_t k = 0; k < wcnt; ++k) {
                llama_memory_seq_rm(llama_get_memory(ctx), seq_base + static_cast<llama_seq_id>(k), -1, -1);
            }
            for (size_t k = 0; k < wcnt; ++k) {
                const decode_request & r = requests[wstart + k];
                if (wave_stamped != (r.shared_prefix_len > 0)) {
                    throw std::runtime_error(
                            "generative_decode_batch: a stamped wave mixed stamped and unstamped fields");
                }
                if (!wave_stamped) {
                    continue;
                }
                if (r.prefix_state == nullptr || r.prefix_state_size == 0
                        || r.shared_prefix_len != requests[wstart].shared_prefix_len) {
                    throw std::runtime_error(
                            "generative_decode_batch: a stamped field carries no comparable prefix state");
                }
                const size_t got = llama_state_seq_set_data(
                        ctx, r.prefix_state, r.prefix_state_size,
                        seq_base + static_cast<llama_seq_id>(k));
                if (got != r.prefix_state_size) {
                    throw std::runtime_error(
                            "generative_decode_batch: the chain prefix state failed to restore");
                }
            }
        }
        for (size_t k = 0; k < wcnt; ++k) {
            const size_t i = wstart + k;
            field_state & f = fs[k];
            f.req = i;
            f.seq = seq_base + static_cast<llama_seq_id>(k);
            const decode_request & r = requests[i];
            f.grammar.reset(llama_sampler_init_grammar(
                    vocab, grammar_to_gbnf(r.grammar).c_str(), "root"));
            f.cands.resize(static_cast<size_t>(n_vocab));
            f.buf.resize(static_cast<size_t>(n_vocab));
            for (int v = 0; v < n_vocab; ++v) {
                f.cands[static_cast<size_t>(v)] =
                        llama_token_data{ static_cast<llama_token>(v), 0.0f, 0.0f };
            }
            f.max_steps = cap_for_max_new_tokens(r.max_new_tokens);
            f.stop_ids = r.stop_token_ids;
            if (f.stop_ids.empty()) {
                f.stop_ids = { llama_vocab_eos(vocab) };
            }
            f.score_ids = r.score_ids;
            f.capture = r.capture_logprobs;
            if (r.prompt_tokens.empty()) {
                f.done = true; // empty result (native.py:327-328)
            }
            // Lever B1 batch stamp: a stamped field opens its prefill
            // walk at the shared-prefix TOKEN boundary (shared_prefix_len
            // is the token count) with the cursor at the POSITION the
            // capture walk reached (prefix_pos). The walk does NOT
            // consume prefix pad runs - the serial seam skips to the
            // token index and keeps image_index at 0, because a stamped
            // chain's prompt carries the image inside the prefix and the
            // tail walk's pad runs map to images[0] onward ONLY when the
            // tail is text-after-image... which is exactly the serial
            // contract (the prefix's image is never re-injected; the
            // restored state already carries its rows). Mirroring the
            // serial walk keeps batch output byte-identical.
            const size_t stamp = std::min<size_t>(
                    r.shared_prefix_len, r.prompt_tokens.size());
            if (stamp > 0) {
                f.pos = r.prefix_pos;
                f.ti = stamp;
                f.img_done = 0;
                if (stamp == r.prompt_tokens.size()) {
                    throw std::runtime_error(
                            "generative_decode_batch: a stamped field carries no tail");
                }
            }
        }

        // ---- prefill: every prompt into ONE batch (chunked by capacity),
        // reading each field's last-token logits immediately per flush.
        {
            std::unique_ptr<llama_batch_ext, void (*)(llama_batch_ext *)> batch(
                    llama_batch_ext_init(ctx), llama_batch_ext_free);
            std::vector<size_t> pending; // fields with unread last-token logits
            int32_t added = 0;
            auto flush_and_read = [&]() {
                if (added == 0) {
                    return;
                }
                // D2 step 2: hold the forward lock across process ->
                // synchronize -> every field's logits copy-out; the
                // per-field vocab work below runs lock-free.
                std::unique_lock<std::mutex> fwd;
                if (requests[0].forward_guard != nullptr) fwd = std::unique_lock<std::mutex>(*requests[0].forward_guard);
                if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
                    throw std::runtime_error("generative_decode_batch: prefill failed");
                }
                llama_synchronize(ctx);
                for (size_t fi : pending) {
                    const float * src = llama_get_logits_ith(ctx, fs[fi].logits_slot);
                    if (!src) {
                        throw std::runtime_error("generative_decode_batch: no prefill logits");
                    }
                    for (int v = 0; v < n_vocab; ++v) {
                        fs[fi].cands[static_cast<size_t>(v)].logit = src[v];
                    }
                }
                pending.clear();
                llama_batch_ext_clear(batch.get());
                added = 0;
            };
            for (size_t fi = 0; fi < wcnt; ) {
                field_state & f = fs[fi];
                if (f.done) { ++fi; continue; }
                const decode_request & req = requests[f.req];
                const std::vector<llama_token> & prompt = req.prompt_tokens;
                const server_media_decode::media_prompt * media = req.media;
                size_t image_index = f.img_done; // per-field: each prompt's pad runs map to its own media surface
                for (size_t ti = f.ti; ti < prompt.size(); ) {
                    if (media != nullptr && media->images != nullptr
                            && prompt[ti] == media->pad_token) {
                        size_t run = 1;
                        while (ti + run < prompt.size() && prompt[ti + run] == media->pad_token) {
                            ++run;
                        }
                        if (image_index >= media->images->size()) {
                            throw std::runtime_error("generative_decode_batch: the prompt carries more pad runs than the chain encoded images");
                        }
                        const server_media_decode::encoded_image & image =
                                (*media->images)[image_index];
                        if (run != image.n_tokens) {
                            throw std::runtime_error("generative_decode_batch: pad-run length "
                                    + std::to_string(run) + " != encoded image tokens "
                                    + std::to_string(image.n_tokens)
                                    + " (template/processor drift)");
                        }
                        for (size_t row = 0; row < image.n_tokens; ++row) {
                            int32_t ridx = server_media_decode::add_image_row(
                                    batch.get(), f.seq, image, f.pos, row);
                            if (ridx == -1) {
                                flush_and_read();
                                ridx = server_media_decode::add_image_row(
                                        batch.get(), f.seq, image, f.pos, row);
                                if (ridx == -1) {
                                    throw std::runtime_error("generative_decode_batch: image row failed (batch capacity)");
                                }
                            }
                            if (ridx < 0) {
                                throw std::runtime_error("generative_decode_batch: the batch rejected an image embedding row");
                            }
                            ++added; // the flush gate counts embedding rows like tokens
                        }
                        f.pos += image.n_pos; // pin 4: cursor advances by n_pos
                        ti += run;
                        ++image_index;
                        continue;
                    }
                    const bool last = (ti + 1 == prompt.size());
                    int32_t idx = llama_batch_ext_add_token(batch.get(), f.seq, prompt[ti]);
                    if (idx == -1) {
                        flush_and_read();
                        idx = llama_batch_ext_add_token(batch.get(), f.seq, prompt[ti]);
                    }
                    if (idx == -1) {
                        throw std::runtime_error("generative_decode_batch: prefill capacity");
                    }
                    if (!llama_batch_ext_set_pos(batch.get(), idx, &f.pos)) {
                        throw std::runtime_error("generative_decode_batch: prefill set_pos failed");
                    }
                    if (last) {
                        if (!llama_batch_ext_set_output_logits(batch.get(), idx, true)) {
                            throw std::runtime_error("generative_decode_batch: prefill set logits failed");
                        }
                        f.logits_slot = idx;
                        pending.push_back(fi);
                    }
                    ++added;
                    ++f.pos;
                    ++ti;
                }
                ++fi;
            }
            flush_and_read();
        }

        // ---- lockstep decode: one multi-seq forward per step, per-field
        // vocab work in parallel. Step 0 reads the prefill logits (already
        // in f.cands); later steps feed each live field's previous token.
        for (int step = 0; ; ++step) {
            size_t live = 0;
            for (const field_state & f : fs) {
                if (!f.done) {
                    ++live;
                }
            }
            if (live == 0) {
                break;
            }
            if (step > 0) {
                std::unique_ptr<llama_batch_ext, void (*)(llama_batch_ext *)> batch(
                        llama_batch_ext_init(ctx), llama_batch_ext_free);
                std::vector<int32_t> slot(wcnt, -1);
                for (size_t k = 0; k < wcnt; ++k) {
                    field_state & f = fs[k];
                    if (f.done) {
                        continue;
                    }
                    int32_t idx = llama_batch_ext_add_token(
                            batch.get(), f.seq, f.acc.output_ids.back());
                    if (idx == -1
                            || !llama_batch_ext_set_pos(batch.get(), idx, &f.pos)
                            || !llama_batch_ext_set_output_logits(batch.get(), idx, true)) {
                        throw std::runtime_error("generative_decode_batch: decode step failed");
                    }
                    slot[k] = idx;
                    ++f.pos;
                }
                // D2 step 2: forward lock across process -> sync -> all
                // fields' logits copy-out (the vocab work below is free).
                std::unique_lock<std::mutex> fwd;
                if (requests[0].forward_guard != nullptr) fwd = std::unique_lock<std::mutex>(*requests[0].forward_guard);
                if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
                    throw std::runtime_error("generative_decode_batch: decode step failed");
                }
                llama_synchronize(ctx);
                // copy each live field's logits into its cands (serial, fast)
                for (size_t k = 0; k < wcnt; ++k) {
                    field_state & f = fs[k];
                    if (f.done) {
                        continue;
                    }
                    const float * src = llama_get_logits_ith(ctx, slot[k]);
                    if (!src) {
                        throw std::runtime_error("generative_decode_batch: no decode logits");
                    }
                    for (int v = 0; v < n_vocab; ++v) {
                        f.cands[static_cast<size_t>(v)].logit = src[v];
                    }
                }
                llama_batch_ext_clear(batch.get());
            }
            // per-field vocab work, in parallel (each field's own buffers
            // and grammar; disjoint writes => race-free).
            {
                std::vector<std::thread> pool;
                pool.reserve(wcnt);
                for (size_t k = 0; k < wcnt; ++k) {
                    field_state & f = fs[k];
                    if (f.done) {
                        continue;
                    }
                    pool.emplace_back([&, &f]() {
                        llama_token_data_array cur = { f.cands.data(),
                                static_cast<size_t>(n_vocab), -1, false };
                        llama_sampler_apply(f.grammar.get(), &cur);
                        for (int v = 0; v < n_vocab; ++v) {
                            f.buf[static_cast<size_t>(v)] =
                                    f.cands[static_cast<size_t>(v)].logit;
                        }
                        const constrained_step_output st = constrained_greedy_step(
                                f.buf.data(), n_vocab,
                                [&](float * b, int m) {
                                    mask_eog_outside_stops(b, m, vocab, f.stop_ids);
                                },
                                f.score_ids, /* first_step = */ step == 0, f.capture);
                        f.acc.output_ids.push_back(st.token);
                        if (f.capture) {
                            f.acc.output_token_logprobs.emplace_back(st.logprob, st.token);
                            if (st.first_captured) {
                                f.acc.first = st.first;
                            }
                        }
                        llama_sampler_accept(f.grammar.get(), st.token);
                        if (!f.stop_ids.empty()
                                && std::find(f.stop_ids.begin(), f.stop_ids.end(), st.token)
                                   != f.stop_ids.end()) {
                            f.acc.finished_by_stop = true;
                            f.acc.matched_stop_token = st.token;
                            f.done = true;
                        } else if (static_cast<int>(f.acc.output_ids.size()) >= f.max_steps) {
                            f.done = true;
                        }
                    });
                }
                for (std::thread & t : pool) {
                    t.join();
                }
            }
        }

        // ---- finalize each field (mirrors generative_decode's tail). ----
        for (field_state & f : fs) {
            f.acc.completion_tokens = static_cast<int>(f.acc.output_ids.size());
            check_token_logprob_consistency(f.acc.output_ids, f.acc.output_token_logprobs);
            decode_result result;
            result.output_ids            = std::move(f.acc.output_ids);
            result.output_token_logprobs = std::move(f.acc.output_token_logprobs);
            result.first                 = std::move(f.acc.first);
            result.completion_tokens    = f.acc.completion_tokens;
            result.finished_by_stop     = f.acc.finished_by_stop;
            result.matched_stop_token   = f.acc.matched_stop_token;
            std::vector<llama_token> text_ids = result.output_ids;
            if (result.finished_by_stop && !text_ids.empty()) {
                text_ids.pop_back();
            }
            if (!text_ids.empty()) {
                result.text = common_detokenize(vocab, text_ids, /* special = */ true);
            }
            results[f.req] = std::move(result);
        }
        if (requests[0].forward_guard != nullptr) {
            std::lock_guard<std::mutex> fwd(*requests[0].forward_guard);
            for (field_state & f : fs) {
                llama_memory_seq_rm(llama_get_memory(ctx), f.seq, -1, -1);
            }
        } else {
            for (field_state & f : fs) {
                llama_memory_seq_rm(llama_get_memory(ctx), f.seq, -1, -1);
            }
        }
        wstart += wcnt;
    }
    return results;
}

}  // namespace server_generative_decode