#include "server-context.h"

#include "server-common.h"
#include "server-extraction.h"
#include "server-executor.h"
#include "server-http.h"
#include "server-integration.h"
#include "server-kv-pool.h"
#include "server-doccache.h"
#include "server-media-decode.h"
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
    bool busy = false; // guarded by server_context_impl::slots_mutex
    // A1 multi-slot serving: the sequence index this slot's chain decodes
    // on (== the slot's position in slots[]; the context carries
    // n_seq_max = n_parallel sequences). 0 for the single-slot build.
    int id = 0;
    // Lever B1 (shared-prefix prefill): the chain's end-of-prefix KV
    // state (llama_state_seq_* bytes - BOTH caches: attention cells +
    // the GDN recurrent state), its length in tokens, and the POSITION
    // the prefix walk reached (text 1/token; an injected pad run
    // advances its chunk's n_pos, NOT the run length - M-RoPE images).
    // The chain's first stamped field prefills the prefix; the seam
    // snapshots it; every later stamped field restores it and opens
    // its tail cursor at prefix_pos. Chain-lifetime: prompt_clear
    // resets it at chain entry/exit. One chain owns one slot at a
    // time (busy claim), so no locking here.
    std::vector<uint8_t> prefix_state;
    size_t prefix_len = 0;
    llama_pos prefix_pos = 0;

    bool is_processing() const { return busy; }

    void prompt_clear() {
        mem.seq_rm(id, -1, -1);
        prefix_state.clear();
        prefix_len = 0;
        prefix_pos = 0;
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
    // D2 step 2: ONE context-wide forward lock. The thread-safety probe
    // (tests/test-thread-safety-probe.cpp) segfaulted with two threads
    // calling llama_process on the single ctx_tgt concurrently -
    // llama_process is not thread-safe on one context. Every forward
    // (decode, batched decode, head_read ENCODE) takes this lock for
    // process -> synchronize -> logits/embedding copy-out, so chains
    // overlap in CPU work but never in a forward. This also covers the
    // llama_set_embeddings toggle window around head_read.
    std::mutex forward_mutex;
    // D2 step 2: one mtmd_context is shared by all slots; the mtmd_*
    // calls in encode_images are not thread-safe, so encodes serialize
    // on this lock (vision encode, not a forward - CPU work overlaps).
    std::mutex mtmd_mutex;
    // D2 step 3: one unified KV pool (llama_n_ctx cells) shared by
    // all sequences. Chains reserve their wave/request footprint
    // here so concurrent chains cannot collectively overflow the
    // pool. Constructed lazily at first seam use (llama_n_ctx is
    // only known once the context exists).
    std::unique_ptr<kv_pool> kv_pool_;
    // L3 cross-request document cache (server-doccache.h): the
    // process-scoped, content-keyed Tier-1/Tier-2 cache. Process scope
    // doubles as the model/mmproj fingerprint: both are loaded once at
    // startup, so entries can never outlive the weights that produced
    // them.
    server_doc_cache::doc_cache doc_cache_;
    std::mutex slots_mutex; // D2 step 2: guards slot busy claims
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
        // slot loop). The context already carries n_seq_max = n_parallel;
        // the unified KV pool is llama_n_ctx cells total - n_parallel *
        // kv_unified_per_slot ONLY when -c is absent (server.cpp:165-167),
        // else the explicit -c (skyline seat: 16384 total, n_ctx_seq
        // clamped to kv_unified_per_slot 4096). Admission across slots
        // lands with the scheduler step - today the chain runs inline
        // on whichever slot is free, exactly one at a time.
        // D2 step 3: the shared unified-KV pool, sized once the
        // context exists. Built here (single-threaded load) so the
        // decode seams only ever read a stable pointer - lazy
        // construction on first use raced between workers.
        kv_pool_ = std::make_unique<kv_pool>(llama_n_ctx(ctx_tgt));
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
        // D2 step 2 worker pool: N workers call this concurrently, so
        // slot admission is a locked claim - first worker to set
        // busy wins; losers defer and the busy_guard re-queues them
        // on release. Without the lock, two workers could pick the
        // same "first free" slot and decode on one seq together.
        server_slot * slot = nullptr;
        {
            std::lock_guard<std::mutex> lock(slots_mutex);
            for (server_slot & s : slots) {
                if (!s.busy) { s.busy = true; slot = &s; break; }
            }
        }
        if (slot == nullptr) {
            queue_tasks.defer(std::move(task));
            return;
        }
        int slot_idx = static_cast<int>(slot - slots.data());
        struct busy_guard {
            server_context_impl & ctx;
            int idx;
            ~busy_guard() {
                { std::lock_guard<std::mutex> lock(ctx.slots_mutex); ctx.slots[idx].busy = false; }
                ctx.queue_tasks.pop_deferred_task(0);
            }
        } guard{*this, slot_idx};

        // D2 worker pool: a chain exception that escapes this
        // function would reach server_queue's last-resort catch,
        // which cannot send a result - the handler would hang until
        // its read timeout and report a misleading "free slot"
        // timeout. Map it to a per-request 500 here, where
        // queue_results is reachable; the busy_guard above releases
        // the slot on unwind.
        try {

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
auto clear_seq0 = [&]() {
    // D2 step 2: seq_rm mutates shared llama_memory state; hold the
    // forward lock so a clear never lands between another worker's
    // process and its synchronize.
    std::lock_guard<std::mutex> fwd_guard(forward_mutex);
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
// L3: the chain's Tier-1 surface key (computed at the encode site; the
// decode seams capture it as the Tier-2 key's surface component —
// has_chain_surface_key stays false on text chains, where the Tier-2
// key carries the text marker instead).
server_doc_cache::key_t chain_surface_key{};
bool has_chain_surface_key = false;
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
        // L3 Tier 1: the ViT output is a pure function of the prepared
        // rasters + grids, so a repeated document skips the encode.
        // The chain keeps its OWN copy (an entry may be evicted
        // mid-chain). The key is also the Tier-2 surface component —
        // computed once here, captured by the decode seams below.
        chain_surface_key = server_doc_cache::vit_key(
                chain_plan->media_images, chain_plan->media_grids);
        has_chain_surface_key = true;
        auto cached = doc_cache_.vit_lookup(chain_surface_key);
        if (cached != nullptr) {
            chain_encoded = *cached;
            SRV_INF("L3 doc cache: ViT hit (%zu rasters)\n",
                    chain_plan->media_images.size());
        } else {
            chain_encoded = server_media_decode::encode_images(
                slot->mctx, chain_plan->media_images, chain_plan->media_grids,
                static_cast<size_t>(llama_model_n_embd_inp(llama_get_model(ctx))),
                &mtmd_mutex);
            doc_cache_.vit_store(chain_surface_key, chain_encoded);
        }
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

seams.decode = [ctx, mem, media, slot, slot_id = slot->id, fwd = &forward_mutex, this,
        surface_key = has_chain_surface_key ? chain_surface_key : server_doc_cache::key_t{},
        surface_valid = has_chain_surface_key](
        const server_generative_decode::decode_request & request) {
    auto req = request;
    req.seq_id = slot_id; // A1: the chain's sequence (slot.id)
    req.forward_guard = fwd; // D2 step 2: one forward at a time on ctx
    // D2 step 3: reserve from the shared unified pool, owned by the
    // seam across the whole KV lifetime (entry seq_rm -> decode ->
    // exit seq_rm -> release). Reserving inside generative_decode
    // released at its return while the slot's KV lived until the
    // next entry clear - a stale under-account window. The pool is
    // built in load_model; this only reads the stable pointer.
    kv_pool * const kv = kv_pool_.get();
    // Lever B1 (shared-prefix prefill): the chain's end-of-prefix KV
    // state, keyed by the stamped prefix SPAN (prompt_tokens[0..span)
    // - the stamp is a token COUNT, the prompt carries the whole
    // prompt). The serial seam is the chain's single owner of the slot
    // seq. A stamped request with a CAPTURED span restores the prefix
    // state instead of re-prefilling it: the state bytes carry BOTH
    // caches (llama_state_seq_* - attention cells + the GDN recurrent
    // state; a range clear CANNOT roll the recurrent state back, the
    // server runs n_rs_seq=0), and the restore is a whole-seq replace
    // - the seq is empty on entry per the contract below, so no prior
    // field's tail leaks. The capture field (the chain's FIRST
    // stamped request) decodes its FULL prompt (stamp zeroed - the
    // skip in generative_decode would open the cursor at prefix cells
    // that do not exist yet), then re-prefills the prefix span alone
    // on the cleared seq and snapshots the state for the rest of the
    // chain. The state read is serialized by the forward lock (its io
    // writes device buffers); the capture re-prefill likewise.
    const size_t prefix_span = request.shared_prefix_len;
    // L3 Tier 2 (serial): a stamped first field consults the
    // cross-request cache BEFORE degrading to capture. The key is the
    // exact stamped prefix tokens + the chain's surface key, so a hit
    // means the cached state bytes are bit-identical to what this
    // chain's own capture would produce; the prefix_len == span guard
    // is belt-and-braces (the span is hashed as a whole, so a hit
    // already implies it). On a hit the slot rides the restored prefix
    // exactly like a later field — capture AND ViT are skipped.
    if (prefix_span > 0 && slot->prefix_len == 0) {
        std::vector<llama_token> prefix_tokens(
                request.prompt_tokens.begin(),
                request.prompt_tokens.begin() + static_cast<std::ptrdiff_t>(
                        std::min(request.prompt_tokens.size(), prefix_span)));
        const server_doc_cache::key_t key = server_doc_cache::kv_key(
                prefix_tokens,
                surface_valid ? &surface_key : nullptr,
                media != nullptr ? media->pad_token : LLAMA_TOKEN_NULL);
        auto entry = doc_cache_.kv_lookup(key);
        if (entry != nullptr && entry->prefix_len == prefix_span) {
            slot->prefix_state.assign(entry->state.begin(), entry->state.end());
            slot->prefix_len = entry->prefix_len;
            slot->prefix_pos = entry->prefix_pos;
            SRV_INF("L3 doc cache: prefix hit (%zu tok, %zu MB state) - capture skipped\n",
                    prefix_span, entry->state.size() >> 20);
        }
    }
    bool share = prefix_span > 0 && slot->prefix_len == prefix_span;
    if (prefix_span > 0 && slot->prefix_len == 0) {
        // first stamped field, cache miss: decode the FULL prompt.
        req.shared_prefix_len = 0;
        req.shared_prefix_pos = 0;
    } else if (prefix_span > 0 && !share) {
        // a different span on the same chain: no comparable state.
        req.shared_prefix_len = 0;
        req.shared_prefix_pos = 0;
        SRV_WRN("lever B1: span mismatch on the slot seq (stamped %zu, captured %zu) - field rides unstamped\n",
                prefix_span, slot->prefix_len);
    }
    if (share) {
        // the tail cursor opens at the POSITION the captured prefix
        // walk reached (not the token count - an injected pad run
        // advances n_pos, not the run length).
        req.shared_prefix_pos = slot->prefix_pos;
    }
    const size_t prefix_len = slot->prefix_len;
    // D2 step 2: seq_rm mutates shared llama_memory state; hold the
    // forward lock for the clear + restore only - generative_decode
    // re-takes it (a non-recursive mutex cannot be held across the call).
    {
        std::lock_guard<std::mutex> fwd_guard(*fwd);
        mem->seq_rm(slot_id, -1, -1); // the contract: the slot's seq empty on entry
        if (share) {
            const int64_t t0 = std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now().time_since_epoch()).count();
            const size_t n = llama_state_seq_set_data(ctx, slot->prefix_state.data(),
                    slot->prefix_state.size(), slot_id);
            const int64_t t1 = std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now().time_since_epoch()).count();
            if (n == 0) {
                throw std::runtime_error(
                        "lever B1: the chain prefix state failed to restore");
            }
            if (std::getenv("PALADIN_PERF_DUMP") != nullptr) {
                SRV_INF("lever B1: state restore %zu MB in %lld ms\n",
                        slot->prefix_state.size() >> 20,
                        static_cast<long long>(t1 - t0));
            }
        }
    }
    // Resolve the media surface FIRST: the reservation must count
    // the image rows the decode will actually inject, which only
    // exist on the resolved request (chain-shared `media` or the
    // per-task view override).
    auto with_media = req;
    if (with_media.media == nullptr) {
        with_media.media = media;
    }
    // a sharing request's prefix cells are already in the pool's
    // accounting (the capture field reserved them); it reserves
    // only tail + decode cap. The capture field (stamp zeroed above)
    // reserves its full prompt like any unstamped request.
    kv_pool::reservation kv_res;
    if (kv != nullptr) {
        size_t cells = server_generative_decode::kv_pool_reserve(ctx, with_media);
        if (share) {
            auto prefix_req = with_media;
            prefix_req.prompt_tokens.resize(prefix_len);
            // keep media non-null: the prefix's pad run counts its
            // IMAGE ROWS (one cell per row), not one cell per pad
            // token - the same expansion the capture prefill injects.
            prefix_req.max_new_tokens = 256; // cap_for_max_new_tokens validates the set; the delta subtracts it below
            const size_t prefix_cells = server_generative_decode::kv_pool_reserve(ctx, prefix_req);
            cells = cells > prefix_cells ? cells - prefix_cells : 0;
        }
        kv_res = kv_pool::reservation(kv, cells);
    }
    struct kv_exit_clear {
        common_memory * mem;
        std::mutex * fwd;
        int slot_id;
        ~kv_exit_clear() {
            // Exit hygiene before release: the seq is empty again
            // before the cells re-enter the pool.
            std::lock_guard<std::mutex> fwd_guard(*fwd);
            mem->seq_rm(slot_id, -1, -1);
        }
    } exit_clear{mem, fwd, slot_id};
    // the shared rows ride every request; injection is
    // pad-run driven, so the text-only prompts (dated /
    // selector / no-media chains) pass through untouched.
    // S3c: a per-task view media (request.media - set by
    // run_chain from the task_media seam) overrides the
    // shared surface: the view tasks' pad-runs map to
    // their own rasters (resolved above, before the reserve).
    const int64_t t_dec0 = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    server_generative_decode::decode_result result =
            server_generative_decode::generative_decode(ctx, with_media);
    const int64_t t_dec1 = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    if (std::getenv("PALADIN_PERF_DUMP") != nullptr) {
        SRV_INF("seam: decode %lld ms (tail %zu tok, share %d)\n",
                static_cast<long long>(t_dec1 - t_dec0),
                with_media.prompt_tokens.size() > prefix_len
                        ? with_media.prompt_tokens.size() - prefix_len : 0,
                share ? 1 : 0);
    }
    // Lever B1 capture: the capture field (the chain's FIRST stamped
    // request) decoded its full prompt; the seq now holds prefix +
    // its tail. The state snapshot is seq-wide, so it must be taken
    // when the seq holds exactly the prefix - hence a dedicated
    // prefix-only re-prefill here, on the cleared seq, under the
    // forward lock (the state read writes device buffers), then
    // clear. The stamp was zeroed on `req`, so it is read from the
    // caller's request. The prefix may carry the shared pad run (the
    // stamp spans the image prefix): the re-prefill injects the
    // encoded rows through the SAME media surface, so the captured
    // state is row-identical to what the fields' prefills produce.
    // Cost: one prefix prefill per chain, amortized over the chain's
    // fields - the win survives.
    if (prefix_span > 0 && slot->prefix_len == 0) {
        // guard: the prefix's CELLS (expanded rows, one per image row)
        // must fit the per-seq cap, or the capture prefill and every
        // later restore fail loud inside llama. Fail here with the
        // operator-facing message instead.
        const size_t per_seq = llama_n_ctx_seq(ctx);
        size_t prefix_cells = 0;
        {
            const std::vector<llama_token> & probe = request.prompt_tokens;
            const size_t probe_len = std::min(probe.size(), prefix_span);
            const server_media_decode::media_prompt * probe_media = with_media.media;
            size_t probe_img = 0;
            for (size_t i = 0; i < probe_len; ) {
                if (probe_media != nullptr && probe_media->images != nullptr
                        && probe[i] == probe_media->pad_token) {
                    size_t run = 1;
                    while (i + run < probe_len && probe[i + run] == probe_media->pad_token) {
                        ++run;
                    }
                    prefix_cells += probe_img < probe_media->images->size()
                            ? (size_t)(*probe_media->images)[probe_img].n_tokens : run;
                    i += run;
                    ++probe_img;
                } else {
                    ++prefix_cells;
                    ++i;
                }
            }
        }
        if (prefix_cells > per_seq) {
            throw std::runtime_error(
                    "lever B1: the shared prefix (" + std::to_string(prefix_cells)
                    + " cells) exceeds the per-sequence context cap ("
                    + std::to_string(per_seq) + ") - raise --kv-unified-per-slot");
        }
        std::lock_guard<std::mutex> fwd_guard(*fwd);
        mem->seq_rm(slot_id, -1, -1);
        std::unique_ptr<llama_batch_ext, void (*)(llama_batch_ext *)> batch(
                llama_batch_ext_init(ctx), llama_batch_ext_free);
        llama_pos pos = 0;
        const std::vector<llama_token> & prompt = request.prompt_tokens;
        const size_t plen = std::min(prompt.size(), prefix_span);
        const server_media_decode::media_prompt * capture_media = with_media.media;
        size_t image_index = 0;
        // flush-and-retry: a -1 means the batch is full; flush the
        // QUEUED rows first, then re-add the current unit (a raw
        // clear + single re-add would drop the queued rows).
        auto flush = [&]() {
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
                throw std::runtime_error("lever B1: the prefix capture prefill failed");
            }
            llama_synchronize(ctx);
            llama_batch_ext_clear(batch.get());
        };
        for (size_t i = 0; i < plen; ) {
            if (capture_media != nullptr && capture_media->images != nullptr
                    && prompt[i] == capture_media->pad_token) {
                size_t run = 1;
                while (i + run < plen && prompt[i + run] == capture_media->pad_token) {
                    ++run;
                }
                if (image_index >= capture_media->images->size()) {
                    throw std::runtime_error(
                            "lever B1: the prefix carries more pad runs than the chain encoded images");
                }
                const server_media_decode::encoded_image & image =
                        (*capture_media->images)[image_index];
                if (run != image.n_tokens) {
                    throw std::runtime_error("lever B1: prefix pad-run length "
                            + std::to_string(run) + " != encoded image tokens "
                            + std::to_string(image.n_tokens) + " (template/processor drift)");
                }
                for (size_t row = 0; row < image.n_tokens; ++row) {
                    int32_t ridx = server_media_decode::add_image_row(
                            batch.get(), slot_id, image, pos, row);
                    if (ridx == -1) {
                        flush();
                        ridx = server_media_decode::add_image_row(
                                batch.get(), slot_id, image, pos, row);
                        if (ridx == -1) {
                            throw std::runtime_error(
                                    "lever B1: the prefix capture prefill failed (batch capacity)");
                        }
                    }
                    if (ridx < 0) {
                        throw std::runtime_error(
                                "lever B1: the batch rejected an image embedding row");
                    }
                }
                pos += image.n_pos; // pin 4: the cursor advances by n_pos
                i += run;
                ++image_index;
                continue;
            }
            int32_t idx = llama_batch_ext_add_token(batch.get(), slot_id, prompt[i]);
            if (idx == -1) {
                flush();
                idx = llama_batch_ext_add_token(batch.get(), slot_id, prompt[i]);
                if (idx == -1) {
                    throw std::runtime_error(
                            "lever B1: the prefix capture prefill failed (batch capacity)");
                }
            }
            if (!llama_batch_ext_set_pos(batch.get(), idx, &pos)) {
                throw std::runtime_error("lever B1: the prefix capture prefill failed (set_pos)");
            }
            ++pos;
            ++i;
        }
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
            throw std::runtime_error("lever B1: the prefix capture prefill failed");
        }
        llama_synchronize(ctx);
        const size_t n = llama_state_seq_get_size(ctx, slot_id);
        if (n == 0) {
            throw std::runtime_error("lever B1: the prefix state capture failed (empty size)");
        }
        slot->prefix_state.resize(n);
        if (llama_state_seq_get_data(ctx, slot->prefix_state.data(), n, slot_id) != n) {
            throw std::runtime_error("lever B1: the prefix state capture failed (short read)");
        }
        slot->prefix_len = plen;
        slot->prefix_pos = pos;
        // L3 Tier 2 store — guarded like the batch seam: only when the
        // capture prefilled over the CHAIN surface (with_media.media ==
        // media; stamped chains are media-uniform, so the task-view
        // override cannot have fired, but the guard is structural).
        if (with_media.media == media) {
            std::vector<llama_token> prefix_tokens(
                    request.prompt_tokens.begin(),
                    request.prompt_tokens.begin() + static_cast<std::ptrdiff_t>(plen));
            const server_doc_cache::key_t key = server_doc_cache::kv_key(
                    prefix_tokens,
                    surface_valid ? &surface_key : nullptr,
                    media != nullptr ? media->pad_token : LLAMA_TOKEN_NULL);
            doc_cache_.kv_store(key, slot->prefix_state, slot->prefix_len, slot->prefix_pos);
        }
        mem->seq_rm(slot_id, -1, -1); // the capture cells leave; the pool accounting follows the exit clear above
    }
    return result;
};

// Parallel-AR decode over a batch of tasks (text and/or media): fields decode on distinct
// sequences of the slot context in lockstep, with the CPU-bound per-step
// vocab work running concurrently across fields. Reuses the slot's
// sequences (no extra contexts -- the GPU is saturated with the slot
// context + model, so a per-field context pool cannot be created). Each
// field keeps its own grammar sampler, so per-task grammars stay isolated.
// Output-identical to serial `decode` (greedy + deterministic).
//
// Media tasks ride the same batch: generative_decode_batch injects each
// field's encoded image rows at pad runs during prefill (per-field media
// surfaces on distinct sequences - the shared-KV constraint that forced
// media onto the serial seam is gone). The AR loop gates only on
// requests.size() > 1; a single task still rides the serial seam.
seams.decode_parallel = [ctx, mem, media, slot, slot_id = slot->id, fwd = &forward_mutex, n_slots = static_cast<uint32_t>(slots.size()), this,
        surface_key = has_chain_surface_key ? chain_surface_key : server_doc_cache::key_t{},
        surface_valid = has_chain_surface_key](
        const std::vector<server_generative_decode::decode_request> & reqs) {
    // D2 step 3: the batch reserves per wave internally; the pool
    // is built in load_model, this only reads the stable pointer.
    kv_pool * const kv = kv_pool_.get();
    std::vector<server_generative_decode::decode_request> with_media = reqs;
    // Lever B1 batch stamp (B1): the serial decode seam's wave cannot
    // share a prefix, but the batch CAN - the stamp rides the captured
    // prefix state, restored per field seq in generative_decode_batch's
    // hygiene window. The chain's FIRST field captures (decodes the
    // full prompt, then re-prefills the prefix span alone and
    // snapshots); every later field rides the snapshot. Same
    // prefix-only-capture contract as the serial seam: one prefix
    // prefill per chain, amortized over the chain's fields.
    const size_t stamp_span = reqs.empty() ? 0 : reqs[0].shared_prefix_len;
    // L3 Tier 2 (batch): consult the cross-request cache before the
    // capture-vs-restore decision. Same exact key as the serial seam
    // (the capture request reqs[0]'s stamped prefix tokens + the chain
    // surface); on a hit the slot fields load and the wave restores
    // per-field below — the capture branch never fires.
    if (stamp_span > 0 && slot->prefix_len != stamp_span) {
        const std::vector<llama_token> & prompt = reqs[0].prompt_tokens;
        std::vector<llama_token> prefix_tokens(
                prompt.begin(),
                prompt.begin() + static_cast<std::ptrdiff_t>(
                        std::min(prompt.size(), stamp_span)));
        const server_doc_cache::key_t key = server_doc_cache::kv_key(
                prefix_tokens,
                surface_valid ? &surface_key : nullptr,
                media != nullptr ? media->pad_token : LLAMA_TOKEN_NULL);
        auto entry = doc_cache_.kv_lookup(key);
        if (entry != nullptr && entry->prefix_len == stamp_span) {
            slot->prefix_state.assign(entry->state.begin(), entry->state.end());
            slot->prefix_len = entry->prefix_len;
            slot->prefix_pos = entry->prefix_pos;
            SRV_INF("L3 doc cache: prefix hit (%zu tok, %zu MB state) - batch capture skipped\n",
                    stamp_span, entry->state.size() >> 20);
        }
    }
    bool stamped_capture = false;
    if (stamp_span > 0 && slot->prefix_len == stamp_span && !slot->prefix_state.empty()) {
        for (auto & req : with_media) {
            if (req.shared_prefix_len != stamp_span) {
                // a different span on the same chain: no comparable
                // state - the field rides unstamped.
                SRV_WRN("lever B1: span mismatch on the batch seq (stamped %zu, captured %zu) - field rides unstamped\n",
                        req.shared_prefix_len, slot->prefix_len);
                req.shared_prefix_len = 0;
                req.shared_prefix_pos = 0;
                req.prefix_state = nullptr;
                req.prefix_state_size = 0;
                req.prefix_pos = 0;
                req.prefix_cells = 0;
                continue;
            }
            req.prefix_state = slot->prefix_state.data();
            req.prefix_state_size = slot->prefix_state.size();
            req.prefix_pos = slot->prefix_pos;
        }
    } else if (stamp_span > 0) {
        // First stamped chain: no snapshot exists - EVERY field
        // decodes its full prompt unstamped (a half-stamped wave
        // would trip the batch's mixed-wave guard); the capture
        // snapshots after the batch for the chain's LATER fields.
        for (auto & req : with_media) {
            req.shared_prefix_len = 0;
            req.shared_prefix_pos = 0;
            req.prefix_state = nullptr;
            req.prefix_state_size = 0;
            req.prefix_pos = 0;
        }
        stamped_capture = true;
    }
    for (auto & req : with_media) {
        if (req.media == nullptr) {
            req.media = media; // chain-shared surface (null for text chains)
        }
        req.forward_guard = fwd; // D2 step 2
        req.kv_reserve = kv; // D2 step 3
        req.seq_id = slot_id; // D2 step 2: batch fields offset from this slot's seq
        // Multi-slot: one seq per chain, no packing across slots.
        // Single slot: packed wave (seq_block 0 = cap by n_seq_max).
        req.seq_block = n_slots > 1 ? 1u : 0u;
    }
    std::vector<server_generative_decode::decode_result> result =
            server_generative_decode::generative_decode_batch(ctx, with_media);
    if (stamped_capture) {
        // Capture: clear the seq, re-prefill the prefix span alone,
        // snapshot, clear. Identical mechanics to the serial seam
        // (server-context.cpp lever B1 capture); duplicated here
        // because the batch ran first and the seq held tail 0.
        std::lock_guard<std::mutex> fwd_guard(*fwd);
        mem->seq_rm(slot_id, -1, -1);
        std::unique_ptr<llama_batch_ext, void (*)(llama_batch_ext *)> batch(
                llama_batch_ext_init(ctx), llama_batch_ext_free);
        llama_pos pos = 0;
        const std::vector<llama_token> & prompt = reqs[0].prompt_tokens;
        const size_t plen = std::min(prompt.size(), stamp_span);
        const server_media_decode::media_prompt * capture_media = media;
        if (capture_media == nullptr && reqs[0].media != nullptr) {
            capture_media = reqs[0].media;
        }
        size_t image_index = 0;
        auto flush = [&]() {
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
                throw std::runtime_error("lever B1: the prefix capture prefill failed");
            }
            llama_synchronize(ctx);
            llama_batch_ext_clear(batch.get());
        };
        for (size_t i = 0; i < plen; ) {
            if (capture_media != nullptr && capture_media->images != nullptr
                    && prompt[i] == capture_media->pad_token) {
                size_t run = 1;
                while (i + run < plen && prompt[i + run] == capture_media->pad_token) {
                    ++run;
                }
                if (image_index >= capture_media->images->size()) {
                    throw std::runtime_error(
                            "lever B1: the prefix carries more pad runs than the chain encoded images");
                }
                const server_media_decode::encoded_image & image =
                        (*capture_media->images)[image_index];
                if (run != image.n_tokens) {
                    throw std::runtime_error("lever B1: prefix pad-run length "
                            + std::to_string(run) + " != encoded image tokens "
                            + std::to_string(image.n_tokens) + " (template/processor drift)");
                }
                for (size_t row = 0; row < image.n_tokens; ++row) {
                    int32_t ridx = server_media_decode::add_image_row(
                            batch.get(), slot_id, image, pos, row);
                    if (ridx == -1) {
                        flush();
                        ridx = server_media_decode::add_image_row(
                                batch.get(), slot_id, image, pos, row);
                        if (ridx == -1) {
                            throw std::runtime_error(
                                    "lever B1: the prefix capture prefill failed (batch capacity)");
                        }
                    }
                    if (ridx < 0) {
                        throw std::runtime_error(
                                "lever B1: the batch rejected an image embedding row");
                    }
                }
                pos += image.n_pos; // pin 4: the cursor advances by n_pos
                i += run;
                ++image_index;
                continue;
            }
            int32_t idx = llama_batch_ext_add_token(batch.get(), slot_id, prompt[i]);
            if (idx == -1) {
                flush();
                idx = llama_batch_ext_add_token(batch.get(), slot_id, prompt[i]);
                if (idx == -1) {
                    throw std::runtime_error(
                            "lever B1: the prefix capture prefill failed (batch capacity)");
                }
            }
            if (!llama_batch_ext_set_pos(batch.get(), idx, &pos)) {
                throw std::runtime_error("lever B1: the prefix capture prefill failed (set_pos)");
            }
            ++pos;
            ++i;
        }
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
            throw std::runtime_error("lever B1: the prefix capture prefill failed");
        }
        llama_synchronize(ctx);
        const size_t sz = llama_state_seq_get_size(ctx, slot_id);
        if (sz == 0) {
            throw std::runtime_error("lever B1: the prefix state capture failed (empty size)");
        }
        slot->prefix_state.resize(sz);
        if (llama_state_seq_get_data(ctx, slot->prefix_state.data(), sz, slot_id) != sz) {
            throw std::runtime_error("lever B1: the prefix state capture failed (short read)");
        }
        slot->prefix_len = plen;
        slot->prefix_pos = pos;
        // L3 Tier 2 store — guarded: only when the capture prefilled
        // over the CHAIN surface (capture_media == media). The reqs[0]
        // task-view fallback above is defensive and unreachable in a
        // stamped chain (media_uniform requires every request to ride
        // the shared surface), but if it ever fired, the state was
        // built over a surface this key does not name — skip the store.
        if (capture_media == media) {
            std::vector<llama_token> prefix_tokens(
                    prompt.begin(),
                    prompt.begin() + static_cast<std::ptrdiff_t>(plen));
            const server_doc_cache::key_t key = server_doc_cache::kv_key(
                    prefix_tokens,
                    surface_valid ? &surface_key : nullptr,
                    media != nullptr ? media->pad_token : LLAMA_TOKEN_NULL);
            doc_cache_.kv_store(key, slot->prefix_state, slot->prefix_len, slot->prefix_pos);
        }
        mem->seq_rm(slot_id, -1, -1);
    }
    return result;
};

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
    [&task_media_prompts, &task_media_rows, chain_plan, slot, ctx, this,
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
    // L3 Tier 1 (task views): keyed by THIS task's prepared rasters +
    // grids — the second encode_images consumer, its own exact inputs.
    // A view chain that re-runs (polling, retries) skips its ViT pass
    // too. The task keeps its own copy for the chain's lifetime.
    {
        const server_doc_cache::key_t view_key = server_doc_cache::vit_key(
                chain_plan->task_view_images[i], chain_plan->task_view_grids[i]);
        auto cached = doc_cache_.vit_lookup(view_key);
        if (cached != nullptr) {
            task_media_rows[i] =
                std::make_unique<std::vector<server_media_decode::encoded_image>>(*cached);
            SRV_INF("L3 doc cache: ViT hit on task view %zu (%zu rasters)\n",
                    i, chain_plan->task_view_images[i].size());
        } else {
            task_media_rows[i] =
                std::make_unique<std::vector<server_media_decode::encoded_image>>(
                    server_media_decode::encode_images(
                        slot->mctx, chain_plan->task_view_images[i],
                        chain_plan->task_view_grids[i],
                        static_cast<size_t>(
                            llama_model_n_embd_inp(llama_get_model(ctx))),
                        &mtmd_mutex));
            doc_cache_.vit_store(view_key, *task_media_rows[i]);
        }
    }
    task_media_prompts[i] =
        std::make_unique<server_media_decode::media_prompt>(
            server_media_decode::media_prompt{
                static_cast<llama_token>(*pad_id),
                task_media_rows[i].get()});
    return task_media_prompts[i].get();
};

seams.head_read = [ctx, mem, head_span = chain_plan->head_span, media, slot_id = slot->id, fwd = &forward_mutex](
        const std::vector<int32_t> & prompt_tokens,
        const std::vector<int32_t> & span_types) {
    // the typed-item readout: one memory-less pass - the send_decision
    // extract-branch pattern (server-context.cpp:2505-2519): batch the
    // prompt with its per-token spans, decode, read one
    // LLAMA_EXTRACT_ROW_SIZE row per extract-type span.
    // D2 step 2: seq_rm mutates shared llama_memory state; hold the
    // forward lock for the clear only - the ENCODE window below
    // re-takes it (a non-recursive mutex cannot be held across).
    {
        std::lock_guard<std::mutex> fwd_guard(*fwd);
        mem->seq_rm(slot_id, -1, -1); // A1: the slot's seq empty on entry
    }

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
    // D2 step 2: the embeddings toggle + ENCODE + synchronize +
    // span copy-out hold forward_mutex - llama_set_embeddings is
    // context-global and the embedding buffers are context-wide,
    // so this window cannot overlap any other forward (decode
    // included). The lock is taken here, around the toggle itself,
    // not by the head_read caller.
    std::lock_guard<std::mutex> fwd_guard(*fwd);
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
        } catch (const std::exception & e) {
            // Slot cleanup before the error: a half-finished chain
            // may have left KV on the slot's seq.
            try {
                std::lock_guard<std::mutex> fwd_guard(forward_mutex);
                slot->prompt_clear();
            } catch (...) {
                // the error result still goes out; the next claim
                // clears the seq on entry (the seams do it too).
            }
            send_error(task, std::string("integration chain failed: ") + e.what(),
                       ERROR_TYPE_SERVER);
        } catch (...) {
            send_error(task, "integration chain failed: unknown exception",
                       ERROR_TYPE_SERVER);
        }
    }
};

server_context::server_context() : impl(new server_context_impl()) {}
server_context::~server_context() = default;

bool server_context::load_model(common_params & params) {
    return impl->load_model(params);
}

void server_context::start_loop() {
    // D2 step 2: one worker thread per slot. Workers pop from the
    // same queue (mutex + CV, pop under lock) and run whole chains;
    // forwards serialize on forward_mutex, CPU work overlaps.
    const int n_workers = std::max(1, static_cast<int>(impl->slots.size()));
    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(n_workers));
    for (int i = 0; i < n_workers; ++i) {
        workers.emplace_back([this] { impl->queue_tasks.start_loop(); });
    }
    for (auto & w : workers) w.join();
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
