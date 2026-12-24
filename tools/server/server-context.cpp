#include "server-context.h"

#include "server-common.h"
#include "server-extraction.h"
#include "server-executor.h"
#include "server-http.h"
#include "server-integration.h"
#include "server-media-decode.h"
#include "server-task.h"
#include "server-queue.h"
#include <cstdlib>

#include "common.h"
#include "../../src/llama-arch.h"
#include "../../src/llama-model.h"
#include "build-info.h"
#include "fit.h"
#include "llama.h"
#include "../../src/llama-ext.h"
#include "log.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cinttypes>
#include <deque>
#include <exception>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <utility>

constexpr int HTTP_POLLING_SECONDS = 1;
constexpr int32_t EXTRACT_MAX_POOL_SPANS = 128;

struct server_slot {
    llama_context * ctx_tgt = nullptr;
    common_memory mem;
    mtmd_context * mctx = nullptr;
    bool busy = false;
    // A1 multi-slot serving: the sequence index this slot's chain decodes
    // on (== the slot's position in slots[]; the context carries
    // n_seq_max = n_parallel sequences). 0 for the single-slot build.
    int id = 0;

    bool is_processing() const { return busy; }

    void prompt_clear() {
        mem.seq_rm(id, -1, -1);
    }
};

struct server_context_impl {
    friend struct server_context;
    friend struct server_routes;

public:
    llama_model * model_tgt = nullptr;
    mtmd_context * mctx = nullptr;
    const llama_vocab * vocab = nullptr;
    server_extraction_context extraction;
    server_queue queue_tasks;
    server_response queue_results;

    server_context_impl() {
        mtmd_helper_log_set(common_log_default_callback, nullptr);
    }

    ~server_context_impl() {
        mtmd_free(mctx);
    }

private:
    common_params params_base;
    common_init_result_ptr llama_init;
    llama_context * ctx_tgt = nullptr;
    std::vector<server_slot> slots;
    std::string model_name;
    std::set<std::string> model_aliases;
    std::set<std::string> model_tags;

    struct load_progress_data {
        server_context_impl * ctx;
        std::string stage;
        std::vector<std::string> stages;
        int64_t t_last_load_progress_ms = 0;
        load_progress_data(server_context_impl * ctx, const std::string & stage) : ctx(ctx), stage(stage) {}
    };

    static bool load_progress_callback(float progress, void * user_data) {
        auto * d = static_cast<load_progress_data *>(user_data);
        GGML_ASSERT(d);
        auto & t_last = d->t_last_load_progress_ms;
        const int64_t t_now = ggml_time_ms();
        const bool first = t_last == 0;
        const bool done = progress >= 1.0f;
        if (!first && !done && (t_now - t_last) < 200) {
            return true;
        }
        t_last = t_now;
        return true;
    }

    bool use_mixed_batch() const {
        return llm_arch_supports_mixed_batch(model_tgt->arch) && common_context_params_to_llama(params_base).ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT;
    }

    int n_ctx_slot() const {
        int res = llama_n_ctx_seq(ctx_tgt);
        if (params_base.kv_unified_per_slot > 0) {
            res = std::min(res, params_base.kv_unified_per_slot);
        }
        return std::min(res, llama_model_n_ctx_train(model_tgt));
    }

    bool load_model(common_params & params) {
        load_progress_data load_progress_text(this, "text_model");
        load_progress_data load_progress_mmproj(this, "mmproj_model");
        params_base = params;
        params_base.n_outputs_max = std::min(params_base.n_batch, params_base.n_parallel);
        params_base.n_outputs_max_per_seq = 1;

        const bool has_mmproj = !params.mmproj.path.empty();
        SRV_INF("loading model '%s'\n", params.model.get_name().c_str());
        SRV_TRC("local path '%s'\n", params.model.path.c_str());

        std::string & mmproj_path = params_base.mmproj.path;
        const std::string media_marker = get_media_marker();
        mtmd_context_params mparams = mtmd_context_params_default();
        if (has_mmproj) {
            mparams.use_gpu = params_base.mmproj_use_gpu;
            mparams.device = params_base.mmproj_device;
            mparams.print_timings = false;
            mparams.n_threads = params_base.cpuparams.n_threads;
            mparams.flash_attn_type = params_base.flash_attn_type;
            mparams.warmup = params_base.warmup;
            mparams.image_min_tokens = params_base.image_min_tokens;
            mparams.image_max_tokens = params_base.image_max_tokens;
            mparams.batch_max_tokens = params_base.mtmd_batch_max_tokens;
            mparams.media_marker = media_marker.c_str();
            mparams.progress_callback = load_progress_callback;
            mparams.progress_callback_user_data = &load_progress_mmproj;
        }

        mtmd_memory_usage mmproj_usage = {{}, -1, false};
        int64_t mmproj_usage_t_us = 0;
        if (has_mmproj) {
            const int64_t t_start = ggml_time_us();
            mmproj_usage = mtmd_get_memory_usage(mmproj_path.c_str(), mparams);
            mmproj_usage_t_us = ggml_time_us() - t_start;
        }

        if (has_mmproj && params_base.fit_params) {
            const auto & mmproj_mem = mmproj_usage.backend_mem_usage;
            if (!mmproj_mem.empty()) {
                size_t total = 0;
                for (auto & [dev, size] : mmproj_mem) {
                    total += size;
                }
                SRV_TRC("[mtmd] estimated worst-case memory usage of mmproj is %.2f MiB (took %.2f ms)\n", total / (1024.0 * 1024.0), mmproj_usage_t_us / 1000.0);
                GGML_ASSERT(!params_base.fit_params_target.empty());
                for (auto & [dev, size] : mmproj_mem) {
                    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
                        if (ggml_backend_dev_get(i) == dev) {
                            if (i < params_base.fit_params_target.size()) {
                                params_base.fit_params_target[i] += size;
                            }
                            break;
                        }
                    }
                }
            }
        }

        params_base.load_progress_callback = load_progress_callback;
        params_base.load_progress_callback_user_data = &load_progress_text;
        llama_init = common_init_from_params(params_base);
        model_tgt = llama_init->model();
        ctx_tgt = llama_init->context();
        if (model_tgt == nullptr || ctx_tgt == nullptr) {
            SRV_ERR("failed to load model, '%s'\n", params_base.model.path.c_str());
            return false;
        }

        vocab = llama_model_get_vocab(model_tgt);
        try {
            extraction.init(model_tgt);
        } catch (const std::exception & e) {
            SRV_ERR("failed to init extraction model: %s\n", e.what());
            return false;
        }

        if (has_mmproj) {
            const int n_ubatch = llama_n_ubatch(ctx_tgt);
            const bool is_mixed = use_mixed_batch();
            if (is_mixed || mmproj_usage.use_non_causal) {
                const int n_max = is_mixed ? n_ubatch / 2 : n_ubatch;
                if (mmproj_usage.image_max_tokens > n_max) {
                    SRV_WRN("cap image_max_tokens (original=%d) to %d (n_ubatch = %d)\n", mmproj_usage.image_max_tokens, n_max, n_ubatch);
                    mparams.image_max_tokens = n_max;
                    mparams.image_min_tokens = std::min(mparams.image_min_tokens, n_max);
                }
            }
            mctx = mtmd_init_from_file(mmproj_path.c_str(), model_tgt, mparams);
            if (mctx == nullptr) {
                SRV_ERR("failed to load multimodal model, '%s'\n", mmproj_path.c_str());
                return false;
            }
            SRV_INF("loaded multimodal model, '%s'\n", mmproj_path.c_str());
            params_base.ctx_shift = false;
        }

        if (!llama_memory_can_shift(llama_get_memory(ctx_tgt))) {
            params_base.ctx_shift = false;
        }
        if (llama_model_n_swa(model_tgt) == 0) {
            params_base.swa_full = false;
        }

        const int n_ctx_train = llama_model_n_ctx_train(model_tgt);
        const int n_ctx_seq = llama_n_ctx_seq(ctx_tgt);
        const int n_ctx_capped = params_base.kv_unified_per_slot > 0 ?
            std::min(n_ctx_seq, params_base.kv_unified_per_slot) : n_ctx_seq;
        if (n_ctx_capped > n_ctx_train) {
            SRV_WRN("the slot context (%d) exceeds the training context of the model (%d) - capping\n", n_ctx_capped, n_ctx_train);
        }

        // A1 multi-slot serving: one slot per parallel sequence over the
        // single context (mainline llama-server precedent, server-context.cpp
        // slot loop). The context already carries n_seq_max = n_parallel and
        // the KV pool is sized n_parallel * kv_unified_per_slot; admission
        // across slots lands with the scheduler step - today the chain runs
        // inline on whichever slot is free, exactly one at a time.
        const int n_slots = std::max(1, params_base.n_parallel);
        slots.clear();
        for (int i = 0; i < n_slots; i++) {
            slots.emplace_back();
            server_slot & slot = slots[i];
            slot.id = i;
            slot.ctx_tgt = ctx_tgt;
            slot.mem.init(ctx_tgt);
            slot.mctx = mctx;
        }



        model_name = server_get_model_name(params_base);
        model_aliases = params_base.model_alias;
        model_tags = params_base.model_tags;
        params = params_base;

        queue_tasks.on_new_task([this](server_task && task) {
            process_chain_task(std::move(task));
        });
        return true;
    }

    void send_error(const server_task & task, const std::string & error, const enum error_type type = ERROR_TYPE_SERVER) {
        SRV_ERR("task id = %d, error: %s\n", task.id, error.c_str());
        auto res = std::make_unique<server_task_result_error>();
        res->id = task.id;
        res->err_type = type;
        res->err_msg = error;
        queue_results.send(std::move(res));
    }

    void process_chain_task(server_task && task) {
        // A1 multi-slot serving: admit to the first free slot; defer only
        // when every slot is busy. The chain still runs inline to
        // completion (one chain at a time on the loop thread - the
        // interleaved scheduler is the next step), so today at most one
        // slot is busy; the N-slot structure is what the scheduler builds
        // on and what isolates each chain's KV to its own seq.
        server_slot * slot = nullptr;
        for (server_slot & s : slots) {
            if (!s.is_processing()) { slot = &s; break; }
        }
        if (slot == nullptr) {
            queue_tasks.defer(std::move(task));
            return;
        }
        slot->busy = true;
        int slot_idx = static_cast<int>(slot - slots.data());
        struct busy_guard {
            server_context_impl & ctx;
            int idx;
            ~busy_guard() { ctx.slots[idx].busy = false; ctx.queue_tasks.pop_deferred_task(0); }
        } guard{*this, slot_idx};

        auto & ctx_tgt = this->ctx_tgt;
        auto & queue_results = this->queue_results;

// GEN-5 (S1 verdict: ONE CHAIN TASK, inline): the extraction chain is
// admitted to one idle slot as a unit and runs here on the loop thread -
// run_chain owns the slot's context for its duration. Extraction passes
// serialize by design (the joint head refuses to batch span tasks; AR
// decode is sequential per task) and the reference is single-worker
// serial, so the inline chain degrades admission/queuing overlap, not
// GPU-pass throughput. A CANCEL cannot interrupt a running chain (this
// thread is the canceller); the handler's wait surfaces the result.
// the plan first: admission reads it, and the defer path
// below moves the whole task, so the chain_plan move
// stays after the defer.
if (!task.chain) {
    send_error(task, "integration chain task without a plan", ERROR_TYPE_SERVER);
    return;
}

// the ENCODE-guard-shaped admission (server-executor.h:352-356):
// the typed-item prompt within one ubatch and the pooled spans
// within the cap - a per-request 400, never a cross-slot
// failure (the S8 latent-DoS lesson; the same gate shape the
// head-only decision-extract path runs inline below).
// Admission runs BEFORE the slot selection and the seq-0
// clear: an over-limit chain is answered 400 without
// destroying any slot's cached prompt.
const int64_t n_ubatch = llama_n_ubatch(ctx_tgt);
if (!server_executor::admission_prompt_ok(
            task.chain->head_prompt_tokens, n_ubatch,
            task.chain->head_span_count, EXTRACT_MAX_POOL_SPANS)) {
    send_error(task,
            string_format(
                "the extraction input (%lld tokens, %lld spans) is too large to process "
                "in one pass. raise -b and -ub together: the effective ubatch clamps to "
                "min(n_batch, -ub) (current ubatch size: %d; pool span cap: %d)",
                (long long) task.chain->head_prompt_tokens,
                (long long) task.chain->head_span_count,
                (int) n_ubatch, (int) EXTRACT_MAX_POOL_SPANS),
            ERROR_TYPE_INVALID_REQUEST);
    return;
}

// AR-only schemas carry no head prompt (head_prompt_tokens stays 0),
// so the ubatch admission above never sees them; an overlong AR task
// instead dies as a prefill failure (a 500) where the reference answers
// the clean F3 400 (backend.py:778-781). Gate the largest pass-1 AR
// task against the served context with the exact reference message.
if (task.chain->ar_max_prompt_tokens > (int64_t) llama_n_ctx(ctx_tgt)) {
    send_error(task,
            "AR input exceeds the model context; no input was truncated",
            ERROR_TYPE_INVALID_REQUEST);
    return;
}

// the typed-context gate (backend.py:776-777): the
// reference's encode_record returns None when the typed
// record does not fit one complete context -> ValueError
// -> 400. Without it an overlong typed prompt dies in
// head_read's llama_process (ERROR_TYPE_SERVER, a 500)
// where the reference answers 400.
if (task.chain->head_prompt_tokens > (int64_t) llama_n_ctx(ctx_tgt)) {
    send_error(task,
            "Typed fields and input must fit one complete context",
            ERROR_TYPE_INVALID_REQUEST);
    return;
}


auto chain_plan = std::move(task.chain);

// INT-2 S4 gate (the deviation record): the
// reference always carries a vision encoder; paladin's
// mmproj is an optional deploy input. Media without mmproj
// joins the 501 family (the :3025 decision-model gate's
// ERROR_TYPE_NOT_SUPPORTED).
if (chain_plan->has_media && slot->mctx == nullptr) {
    send_error(task, "media extraction requires an mmproj; this server runs without one",
               ERROR_TYPE_NOT_SUPPORTED);
    return;
}

// seq-0 discipline (the generative_decode context
// contract: empty memory for seq 0, explicit positions
// from 0): for slot 0 the chain's seq IS the slot's
// seq, and prompt_clear keeps the cache-reuse tracking
// honest (slot.prompt must not claim KV that no longer
// exists).
llama_context * const ctx = slot->ctx_tgt;
common_memory   * mem     = &slot->mem;
auto clear_seq0 = [slot]() {
    slot->prompt_clear();
};
clear_seq0();

// the production seams over the slot context (server-integration.h:
// "the real integration wraps the slot context"). The extraction
// context carries the vocab-bound surface (encode / render / token_id /
// format_answers); the decode rides generative_decode.
const auto & extraction = this->extraction;

// INT-2 S4: the chain's media surface - encoded ONCE per
// chain (the ViT pass is per-image deterministic,
// backend.py:984); every decode request and the head
// readout inject the shared rows at their pad-run
// offsets (server-media-decode.h injection contract).
std::vector<server_media_decode::encoded_image> chain_encoded;
server_media_decode::media_prompt chain_media{};
const server_media_decode::media_prompt * media = nullptr;
// The S6 QA F2: this encode runs BEFORE the run_chain
// try at :3436, and the dispatch paths carry no catch of
// their own on this thread (server-queue.cpp:303-306
// start_loop - unguarded, server.cpp:650; the yield-
// worker path catches, :184-191) - an escaping throw
// would terminate the process over a single request
// while its handler waits. The encode's failure domain
// is server-error (bitmap init, tokenize, batch encode,
// chunk/token drift - the S5 join saw this throw fire):
// map it to the per-request 500 exactly like the
// run_chain catch. (The reviewer's move-inside-the-try
// variant would need the decode seam's by-value `media`
// capture at :3231 redone; the local handler achieves
// the same guarantee with a smaller blast radius.)
try {
    if (chain_plan->has_media) {
        const std::optional<int32_t> pad_id =
            extraction.token_id(server_extraction_media::image_pad_token);
        if (!pad_id.has_value()) {
            throw std::runtime_error("integration chain: the vocab lacks the image pad token");
        }
        chain_encoded = server_media_decode::encode_images(
            slot->mctx, chain_plan->media_images, chain_plan->media_grids,
            static_cast<size_t>(llama_model_n_embd_inp(llama_get_model(ctx))));
        chain_media = server_media_decode::media_prompt{
            static_cast<llama_token>(*pad_id), &chain_encoded};
        media = &chain_media;
    }
} catch (const std::exception & e) {
    clear_seq0();
    send_error(task, e.what(), ERROR_TYPE_SERVER);
    return;
}

server_integration::chain_seams seams;

seams.decode = [ctx, mem, media, slot_id = slot->id](
        const server_generative_decode::decode_request & request) {
    auto req = request;
    req.seq_id = slot_id; // A1: the chain's sequence (slot.id)
    mem->seq_rm(slot_id, -1, -1); // the contract: the slot's seq empty on entry
    if (media == nullptr && req.media == nullptr) {
        return server_generative_decode::generative_decode(ctx, req);
    }
    // the shared rows ride every request; injection is
    // pad-run driven, so the text-only prompts (dated /
    // selector / no-media chains) pass through untouched.
    // S3c: a per-task view media (request.media - set by
    // run_chain from the task_media seam) overrides the
    // shared surface: the view tasks' pad-runs map to
    // their own rasters.
    auto with_media = req;
    if (with_media.media == nullptr) {
        with_media.media = media;
    }
    return server_generative_decode::generative_decode(ctx, with_media);
};

// Parallel-AR decode over a batch of text tasks: fields decode on distinct
// sequences of the slot context in lockstep, with the CPU-bound per-step
// vocab work running concurrently across fields. Reuses the slot's
// sequences (no extra contexts -- the GPU is saturated with the slot
// context + model, so a per-field context pool cannot be created). Each
// field keeps its own grammar sampler, so per-task grammars stay isolated.
// Output-identical to serial `decode` (greedy + deterministic).
//
// Only set when the chain carries NO media surface: batched decode has no
// media injection (the image rows live on the slot's KV), so a request
// with images must ride the serial seam, which injects them. The AR loop
// additionally gates on every request.media == nullptr.
if (media == nullptr) {
    seams.decode_parallel = [ctx](
            const std::vector<server_generative_decode::decode_request> & reqs) {
        for (const server_generative_decode::decode_request & r : reqs) {
            if (r.media != nullptr) {
                throw std::runtime_error(
                    "decode_parallel: media requests are not supported "
                    "(the caller must route them through serial decode)");
            }
        }
        return server_generative_decode::generative_decode_batch(ctx, reqs);
    };
}

// S3c: the per-task view media binding - the view
// chains' rasters (the plan's task_view_* surface),
// encoded lazily per task (the ViT pass is per-image
// deterministic - the S4 precedent) and cached for the
// chain's duration. Null = the task decodes over the
// shared surface (base-media or text-only).
std::vector<std::unique_ptr<server_media_decode::media_prompt>>
    task_media_prompts(chain_plan->task_view_images.size());
std::vector<std::unique_ptr<std::vector<server_media_decode::encoded_image>>>
    task_media_rows(chain_plan->task_view_images.size());
seams.task_media =
    [&task_media_prompts, &task_media_rows, chain_plan, slot, ctx,
     &extraction](size_t i)
        -> const server_media_decode::media_prompt * {
    if (i >= task_media_prompts.size()) {
        return nullptr;
    }
    if (task_media_prompts[i] != nullptr) {
        return task_media_prompts[i].get();
    }
    if (chain_plan->task_view_images[i].empty()) {
        return nullptr; // base-media or text-only: shared
    }
    const std::optional<int32_t> pad_id =
        extraction.token_id(server_extraction_media::image_pad_token);
    if (!pad_id.has_value()) {
        throw std::runtime_error(
            "integration chain: the vocab lacks the image pad token");
    }
    task_media_rows[i] =
        std::make_unique<std::vector<server_media_decode::encoded_image>>(
            server_media_decode::encode_images(
                slot->mctx, chain_plan->task_view_images[i],
                chain_plan->task_view_grids[i],
                static_cast<size_t>(
                    llama_model_n_embd_inp(llama_get_model(ctx)))));
    task_media_prompts[i] =
        std::make_unique<server_media_decode::media_prompt>(
            server_media_decode::media_prompt{
                static_cast<llama_token>(*pad_id),
                task_media_rows[i].get()});
    return task_media_prompts[i].get();
};

seams.head_read = [ctx, mem, head_span = chain_plan->head_span, media, slot_id = slot->id](
        const std::vector<int32_t> & prompt_tokens,
        const std::vector<int32_t> & span_types) {
    // the typed-item readout: one memory-less pass - the send_decision
    // extract-branch pattern (server-context.cpp:2505-2519): batch the
    // prompt with its per-token spans, decode, read one
    // LLAMA_EXTRACT_ROW_SIZE row per extract-type span.
    mem->seq_rm(slot_id, -1, -1); // A1: the slot's seq empty on entry

    std::unique_ptr<llama_batch_ext, void (*)(llama_batch_ext *)> batch(
            llama_batch_ext_init(ctx), llama_batch_ext_free);

    llama_pos pos = 0;
    size_t image_index = 0;
    for (size_t i = 0; i < prompt_tokens.size(); ) {
        // INT-2 S4: the pad-run injection (pin 7 scan;
        // the media tokens land on span 0 - the splice's
        // own contract, server-extraction.cpp:1648-1650 -
        // so the rows carry no span).
        if (media != nullptr && media->images != nullptr
                && prompt_tokens[i] == static_cast<int32_t>(media->pad_token)) {
            size_t run = 1;
            while (i + run < prompt_tokens.size()
                    && prompt_tokens[i + run] == static_cast<int32_t>(media->pad_token)) {
                ++run;
            }
            if (image_index >= media->images->size()) {
                throw std::runtime_error("integration chain: the head prompt carries more pad runs than the chain encoded images");
            }
            const server_media_decode::encoded_image & image = (*media->images)[image_index];
            if (run != image.n_tokens) {
                throw std::runtime_error("integration chain: head pad-run length "
                        + std::to_string(run) + " != encoded image tokens "
                        + std::to_string(image.n_tokens) + " (template/processor drift)");
            }
            for (size_t row = 0; row < image.n_tokens; ++row) {
                const int32_t ridx = server_media_decode::add_image_row(
                        batch.get(), slot_id, image, pos, row);
                if (ridx == -1) {
                    throw std::runtime_error("integration chain: the head prompt does not fit one batch (admission contract)");
                }
                if (ridx < 0) {
                    throw std::runtime_error("integration chain: head_read rejected an image embedding row");
                }
            }
            pos += image.n_pos; // pin 4: the cursor advances by n_pos
            i += run;
            ++image_index;
            continue;
        }
        const int32_t idx = llama_batch_ext_add_token(batch.get(), slot_id, prompt_tokens[i]);
        if (idx == -1) {
            throw std::runtime_error("integration chain: the head prompt does not fit one batch (admission contract)");
        }
        if (!llama_batch_ext_set_pos(batch.get(), idx, &pos)) {
            throw std::runtime_error("integration chain: head_read failed to set the token position");
        }
        const int32_t span = i < head_span.size() ? head_span[i] : 0;
        if (span != 0) {
            if (!llama_batch_ext_set_pool_span(batch.get(), idx, span)
                    || !llama_batch_ext_set_pool_span_type(
                            batch.get(), span,
                            (llama_pool_span_type) span_types[span - 1])) {
                throw std::runtime_error("integration chain: head_read failed to set the pool span");
            }
        }
        pos++;
        ++i;
    }

    // the head readout is an ENCODE pass with the span
    // export on - the house pattern (the batched path
    // sets llama_set_embeddings per task and runs
    // LLAMA_PROCESS_TYPE_ENCODE for decision.extract).
    // The flag is restored before the rc check so the
    // generative_decode below rides the logits-only
    // state even on failure.
    llama_set_embeddings(ctx, true);
    const int32_t rc = llama_process(ctx, LLAMA_PROCESS_TYPE_ENCODE, batch.get());
    llama_set_embeddings(ctx, false);
    if (rc != 0) {
        throw std::runtime_error("integration chain: the head readout failed (context size?)");
    }
    llama_synchronize(ctx);

    std::vector<float> rows;
    for (size_t i = 0; i < span_types.size(); i++) {
        const int32_t type = span_types[i];
        if (type < LLAMA_POOL_SPAN_TYPE_EXTRACT_NUMBER || type > LLAMA_POOL_SPAN_TYPE_EXTRACT_ESTIMATE) {
            continue;
        }
        const float * embd = llama_get_embeddings_pool_span(ctx, (int32_t) i + 1);
        if (embd == nullptr) {
            throw std::runtime_error("integration chain: failed to get the result of the extraction head");
        }
        rows.insert(rows.end(), embd, embd + LLAMA_EXTRACT_ROW_SIZE);
    }
    return rows;
};

seams.encode = [&extraction](const std::string & text) {
    // the surgery + usage-seed surface: the oracle
    // encodes both with the default polarity (no flag
    // -> added tokens split, markers atomic: the
    // surgery instructions backend.py:1124/1136, the
    // usage-seed state :1585-1587). The surgery texts
    // are marker-free plain prose (ar.py:10-15); the
    // split matches the oracle's default at the seed.
    std::vector<int32_t> out;
    extraction.encode(text, /* add_special = */ false, /* split_special = */ true, out);
    return out;
};

seams.selector_encode = [&extraction](const std::string & prompt) {
    // backend.py:1197-1204: apply_chat_template(tokenize=False,
    // add_generation_prompt=True, enable_thinking=False) then
    // encode(add_special_tokens=False) - the rendered prompt
    // carries the chat template's markers (chat_template.jinja)
    // and the oracle encodes them with the default polarity
    // (atomic); render_chat_template is that render.
    const std::string rendered = extraction.render_chat_template(prompt);
    std::vector<int32_t> out;
    extraction.encode(rendered, /* add_special = */ false, /* split_special = */ true, out);
    return out;
};

seams.token_id = [&extraction](const std::string & name) {
    return extraction.token_id(name);
};

seams.format_answers = [&extraction](const server_extraction_request & request,
        const std::vector<float> & rows, bool & truncated) {
    return extraction.format_answers(request, rows, truncated);
};

// settings.max_length: the reference default (settings.py:8
// DEFAULT_MAX_LENGTH); paladin has no settings layer, the binding
// fills the constant (the runner_seams precedent).
seams.max_length = 65273;

// diagnostic (PALADIN_PERF_DUMP): reset the context perf counters at chain
// entry so the post-chain dump reports THIS request's prompt/eval split.
// The fork accrues from t_compute_start_us (stamped per forward, cleared
// after each accrual), so a chain-entry reset is clean - the first forward
// re-stamps it.
const bool perf_dump = std::getenv("PALADIN_PERF_DUMP") != nullptr;
if (perf_dump) {
    llama_perf_context_reset(ctx);
}
server_integration::chain_result chain_result;
try {
    chain_result = server_integration::run_chain(*chain_plan, seams);
} catch (const std::exception & e) {
    // leave the slot clean; the F3 gate error maps to the per-request
    // 400 (server-integration.h evolution (d): "the S6 admission maps
    // it to the per-request 400"), any other failure is the server
    // error domain.
    clear_seq0();
    const std::string message = e.what();
    if (message == "AR input exceeds the model context; no input was truncated") {
        send_error(task, message, ERROR_TYPE_INVALID_REQUEST);
    } else {
        send_error(task, message, ERROR_TYPE_SERVER);
    }
    return;
}

clear_seq0(); // the slot hygiene: seq 0 left empty for the next task

if (perf_dump) {
    const llama_perf_context_data pf = llama_perf_context(ctx);
    const double pp_ms = pf.t_p_eval_ms > 0 ? pf.t_p_eval_ms : 1.0;
    const double ev_ms = pf.t_eval_ms > 0 ? pf.t_eval_ms : 1.0;
    SRV_INF("perf: prompt %d tok / %.1f ms (%.0f tok/s) | eval %d runs / %.1f ms (%.0f tok/s) | graphs reused %d reallocs %d/%d\n",
            pf.n_p_eval, pf.t_p_eval_ms, 1e3 * pf.n_p_eval / pp_ms,
            pf.n_eval, pf.t_eval_ms, pf.n_eval > 0 ? 1e3 * pf.n_eval / ev_ms : 0.0,
            pf.n_reused, pf.n_reallocs_same, pf.n_reallocs_diff);
}

// the stage trace: swallow decisions are logged, never silent
// (server-executor.h:66-70)
for (const server_executor::stage_event & event : chain_result.trace) {
    if (event.fired && (event.swallowed || !event.error.empty())) {
        SRV_WRN("integration chain stage %d: %s\n", (int) event.which,
                event.error.empty() ? "swallowed" : event.error.c_str());
    }
}

auto result = std::make_unique<server_task_result_chain>();
result->id    = task.id;
result->index = task.index;
result->chain = std::make_shared<server_integration::chain_result>(std::move(chain_result));
queue_results.send(std::move(result));
    }
};

server_context::server_context() : impl(new server_context_impl()) {}
server_context::~server_context() = default;

bool server_context::load_model(common_params & params) {
    return impl->load_model(params);
}

void server_context::start_loop() {
    impl->queue_tasks.start_loop();
}

void server_context::terminate() {
    impl->queue_tasks.terminate();
    impl->queue_results.terminate();
}

llama_context * server_context::get_llama_context() const {
    return impl->ctx_tgt;
}

server_context_meta server_context::get_meta() const {
    const char * ftype_name = llama_ftype_name(llama_model_ftype(impl->model_tgt));
    return server_context_meta {
        std::string(llama_build_info()),
        impl->model_name,
        impl->model_aliases,
        impl->model_tags,
        impl->params_base.model.path,
        {"text"},
        impl->mctx != nullptr,
        impl->mctx != nullptr,
        llama_n_ctx_seq(impl->ctx_tgt),
        llama_vocab_type(impl->vocab),
        llama_vocab_n_tokens(impl->vocab),
        llama_model_n_ctx_train(impl->model_tgt),
        llama_model_n_embd(impl->model_tgt),
        llama_model_n_params(impl->model_tgt),
        llama_model_size(impl->model_tgt),
        ftype_name,
    };
}

struct server_res_generator : server_http_res {
    server_response_reader rd;
    server_res_generator(server_queue & queue_tasks, server_response & queue_results)
        : rd(queue_tasks, queue_results, HTTP_POLLING_SECONDS) {}
    void ok(const json & response_data) {
        status = 200;
        data = safe_json_to_str(response_data);
    }
    void error(const json & error_data) {
        status = json_value(error_data, "code", 500);
        data = safe_json_to_str({{ "error", error_data }});
    }
};

std::unique_ptr<server_res_generator> server_routes::create_response() {
    return std::make_unique<server_res_generator>(queue_tasks, queue_results);
}

server_routes::server_routes(const common_params & params, server_context & ctx_server)
    : params(params),
      ctx_server(*ctx_server.impl),
      queue_tasks(ctx_server.impl->queue_tasks),
      queue_results(ctx_server.impl->queue_results) {
    init_routes();
}

static json get_res_model_info(const server_context_meta & meta) {
    return {
        {"id", meta.model_name},
        {"aliases", meta.model_aliases},
        {"tags", meta.model_tags},
        {"object", "model"},
        {"architecture", server_model_architecture_json(meta.has_inp_image, false, false, meta.model_output_modalities)},
        {"created", std::time(0)},
        {"owned_by", "paladin"},
        {"meta", {
            {"vocab_type", meta.model_vocab_type},
            {"n_vocab", meta.model_vocab_n_tokens},
            {"n_ctx", meta.slot_n_ctx},
            {"n_ctx_train", meta.model_n_ctx_train},
            {"n_embd", meta.model_n_embd_inp},
            {"n_params", meta.model_n_params},
            {"size", meta.model_size},
            {"ftype", meta.model_ftype},
        }},
    };
}

static json get_res_models(const server_context_meta & meta) {
    return json{
        {"object", "list"},
        {"data", json::array({get_res_model_info(meta)})},
    };
}

void server_routes::init_routes() {
    this->get_health = [this](const server_http_req &) {
        auto res = create_response();
        res->ok({{"status", "ok"}});
        return res;
    };

    this->get_models = [this](const server_http_req &) {
        auto res = create_response();
        res->ok(get_res_models(*meta));
        return res;
    };

    this->post_extraction = [this](const server_http_req & req) {
        auto res = create_response();
        const auto & extraction = ctx_server.extraction;
        if (!extraction.supported) {
            res->error(format_error_response("This model is not an extraction model", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        const json body = server_json_parse_body(req.body);
        if (queue_tasks.pending_count() >= SERVER_QUEUE_MAX_PENDING) {
            res->error(format_error_response("Server is overloaded, try again later", ERROR_TYPE_UNAVAILABLE));
            return res;
        }

        auto plan = server_integration::plan_request(body, extraction);
        plan.admission_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count();

        auto & rd = res->rd;
        server_task task(SERVER_TASK_TYPE_CHAIN);
        task.id = rd.get_new_id();
        task.chain = std::make_shared<server_integration::chain_plan>(std::move(plan));
        rd.post_task(std::move(task));

        const int64_t wait_deadline_ms = ggml_time_ms() + (int64_t) params.timeout_read * 1000;
        auto should_stop = [&]() {
            return req.should_stop() || ggml_time_ms() > wait_deadline_ms;
        };
        auto all_results = rd.wait_for_all(should_stop);
        if (all_results.is_terminated) {
            if (req.should_stop()) {
                return res;
            }
            res->error(format_error_response("Timed out waiting for a free slot", ERROR_TYPE_UNAVAILABLE));
            return res;
        } else if (all_results.error) {
            res->error(all_results.error->to_json());
            return res;
        }

        auto * result = dynamic_cast<server_task_result_chain *>(all_results.results[0].get());
        GGML_ASSERT(result != nullptr);
        GGML_ASSERT(result->chain != nullptr);
        json content = json::object();
        content["model"] = meta->model_name;
        for (const auto & entry : result->chain->response.items()) {
            content[entry.k] = entry.v;
        }
        res->ok(content);
        return res;
    };
}
