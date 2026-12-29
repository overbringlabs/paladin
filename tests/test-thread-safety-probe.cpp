// D2 step 1: llama_context thread-safety probe (plans/20261225_multislot-serving.md).
// Manual - never in ctest (loads the multi-GiB clairic-flash GGUF).
//
// usage: test-thread-safety-probe <model.gguf> [--ngl N] [--ctx N]
//            [--iters N] [--part A|B|all]
//
// Part A: two threads each run an identical greedy decode (prefill +
//   8 decode steps) on seq 0 and seq 1 of ONE context, concurrently.
//   Serial reference runs first (same prompts, same seqs).
// Part B: one thread runs the head_read embeddings-toggle window
//   (set_embeddings(true) -> llama_process ENCODE -> set_embeddings(false))
//   while another thread runs a DECODE llama_process on its own seq.
//   The ENCODE thread checks its embeddings rows are present; the
//   decode thread's sampled tokens must match its serial run.
//
// PASS = every concurrent output byte-identical to the serial reference,
// no crash/hang. FAIL = divergence, error, or timeout - D2 must then
// serialize llama_process (or the embeddings window) instead of
// running chains on worker threads.

#include "llama.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

std::vector<llama_token> tokenize(const llama_vocab * vocab, const std::string & text) {
    std::vector<llama_token> tokens(text.size() + 8);
    int32_t n = llama_tokenize(vocab, text.c_str(), static_cast<int32_t>(text.size()),
                               tokens.data(), static_cast<int32_t>(tokens.size()),
                               false, false);
    if (n < 0) {
        tokens.resize(static_cast<size_t>(-n));
        n = llama_tokenize(vocab, text.c_str(), static_cast<int32_t>(text.size()),
                           tokens.data(), static_cast<int32_t>(tokens.size()), false, false);
    }
    tokens.resize(static_cast<size_t>(std::max(n, 0)));
    return tokens;
}

llama_token argmax(const float * logits, int n_vocab) {
    llama_token best = 0;
    float best_v = logits[0];
    for (int i = 1; i < n_vocab; ++i) {
        if (logits[i] > best_v) { best_v = logits[i]; best = i; }
    }
    return best;
}

// One forward on `seq` at `pos`, logits on entry `logits_entry` (-1 = none).
// Returns the argmax of that entry's logits, sampled IMMEDIATELY after
// llama_process in this thread - output_ids / the logits buffer are
// context-wide and are rebuilt by the next forward on any thread, so
// reading logits later would resolve against the other thread's batch.
// (This is the same reason the production batch path copies logits
// into per-field buffers right after each flush.)
llama_token forward_and_sample(llama_context * ctx, const llama_vocab * vocab,
                               llama_seq_id seq, const std::vector<llama_token> & toks,
                               llama_pos pos, int logits_entry,
                               enum llama_process_type type) {
    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    for (size_t k = 0; k < toks.size(); ++k) {
        const int32_t idx = llama_batch_ext_add_token(batch, seq, toks[k]);
        if (idx < 0) { llama_batch_ext_free(batch); throw std::runtime_error("add_token failed"); }
        llama_pos p = pos + static_cast<llama_pos>(k);
        if (!llama_batch_ext_set_pos(batch, idx, &p)) { llama_batch_ext_free(batch); throw std::runtime_error("set_pos failed"); }
        if (static_cast<int>(k) == logits_entry) {
            if (!llama_batch_ext_set_output_logits(batch, idx, true)) { llama_batch_ext_free(batch); throw std::runtime_error("set_output_logits failed"); }
        }
    }
    if (llama_process(ctx, type, batch) != 0) {
        llama_batch_ext_free(batch);
        throw std::runtime_error("llama_process failed");
    }
    llama_synchronize(ctx); // finalize before reading - production pattern (server-generative-decode.cpp:586-594)
    llama_token sampled = LLAMA_TOKEN_NULL;
    if (logits_entry >= 0) {
        const float * logits = llama_get_logits_ith(ctx, logits_entry);
        if (!logits) { llama_batch_ext_free(batch); throw std::runtime_error("no logits"); }
        sampled = argmax(logits, llama_vocab_n_tokens(vocab));
    }
    llama_batch_ext_free(batch);
    return sampled;
}

// Greedy decode on one seq: prefill in chunks of 128 (logits on the
// final token), then `steps - 1` single-token forwards. Every logits
// read happens inside the calling thread immediately after its own
// forward - never after returning to the caller.
std::vector<llama_token> greedy_decode(llama_context * ctx, const llama_vocab * vocab,
                                       llama_seq_id seq, const std::vector<llama_token> & prompt,
                                       int steps) {
    llama_memory_seq_rm(llama_get_memory(ctx), seq, -1, -1);
    std::vector<llama_token> out;
    llama_pos pos = 0;
    llama_token next = LLAMA_TOKEN_NULL;
    for (size_t off = 0; off < prompt.size(); off += 128) {
        const size_t len = std::min<size_t>(128, prompt.size() - off);
        const int logits_entry = (off + len == prompt.size()) ? static_cast<int>(len) - 1 : -1;
        std::vector<llama_token> chunk(prompt.begin() + static_cast<long>(off),
                                       prompt.begin() + static_cast<long>(off + len));
        next = forward_and_sample(ctx, vocab, seq, chunk, pos, logits_entry,
                                  LLAMA_PROCESS_TYPE_DECODE);
        pos += static_cast<llama_pos>(len);
    }
    out.push_back(next);
    for (int step = 1; step < steps; ++step) {
        out.push_back(forward_and_sample(ctx, vocab, seq, {out.back()}, pos, 0,
                                         LLAMA_PROCESS_TYPE_DECODE));
        ++pos;
    }
    return out;
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <model.gguf> [--ngl N] [--ctx N] [--iters N] [--part A|B|all]\n", argv[0]);
        return 2;
    }
    const char * model_path = argv[1];
    int n_gpu_layers = 0;
    int n_ctx = 2048;
    int iters = 5;
    std::string part = "all";
    for (int i = 2; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--ngl" && i + 1 < argc) n_gpu_layers = std::atoi(argv[++i]);
        else if (arg == "--ctx" && i + 1 < argc) n_ctx = std::atoi(argv[++i]);
        else if (arg == "--iters" && i + 1 < argc) iters = std::atoi(argv[++i]);
        else if (arg == "--part" && i + 1 < argc) part = argv[++i];
        else { std::fprintf(stderr, "unknown argument: %s\n", arg.c_str()); return 2; }
    }

    llama_backend_init();
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = n_gpu_layers;
    llama_model * model = llama_model_load_from_file(model_path, mparams);
    if (!model) { std::fprintf(stderr, "model load failed\n"); return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(model);

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = static_cast<uint32_t>(n_ctx);
    cparams.n_seq_max = 2;
    cparams.n_batch = 512;
    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) { std::fprintf(stderr, "context init failed\n"); return 1; }

    const std::vector<llama_token> prompt_a = tokenize(vocab, "The receipt total is missing. Reply with null if unknown, false otherwise.");
    const std::vector<llama_token> prompt_b = tokenize(vocab, "What is the seller name on this invoice?");
    bool ok = true;

    if (part == "all" || part == "A") {
        // serial reference
        const std::vector<llama_token> ref_a = greedy_decode(ctx, vocab, 0, prompt_a, 8);
        const std::vector<llama_token> ref_b = greedy_decode(ctx, vocab, 1, prompt_b, 8);
        std::printf("part A serial: a=[");
        for (llama_token t : ref_a) std::printf(" %d", t);
        std::printf(" ] b=[");
        for (llama_token t : ref_b) std::printf(" %d", t);
        std::printf(" ]\n");
        for (int it = 0; it < iters; ++it) {
            std::vector<llama_token> got_a, got_b;
            std::atomic<bool> fail{false};
            std::thread ta([&] {
                try { got_a = greedy_decode(ctx, vocab, 0, prompt_a, 8); }
                catch (...) { fail = true; }
            });
            std::thread tb([&] {
                try { got_b = greedy_decode(ctx, vocab, 1, prompt_b, 8); }
                catch (...) { fail = true; }
            });
            ta.join(); tb.join();
            const bool match = !fail && got_a == ref_a && got_b == ref_b;
            std::printf("part A iter %d: %s\n", it, match ? "PASS" : "FAIL");
            if (!match) {
                ok = false;
                std::printf("  got a=[");
                for (llama_token t : got_a) std::printf(" %d", t);
                std::printf(" ] b=[");
                for (llama_token t : got_b) std::printf(" %d", t);
                std::printf(" ]\n");
            }
        }
    }

    if (part == "all" || part == "B") {
        // serial reference: decode on seq 1 while encode window runs alone
        const std::vector<llama_token> ref_decode = greedy_decode(ctx, vocab, 1, prompt_b, 8);
        // serial encode window on seq 0 (embeddings expected present)
        auto encode_window = [&]() -> bool {
            llama_memory_seq_rm(llama_get_memory(ctx), 0, -1, -1);
            llama_set_embeddings(ctx, true);
            forward_and_sample(ctx, vocab, 0, prompt_a, 0, -1, LLAMA_PROCESS_TYPE_ENCODE);
            llama_set_embeddings(ctx, false);
            // read the embeddings inside this thread, immediately
            // after its own forward - the buffer is context-wide
            return llama_get_embeddings_seq(ctx, 0) != nullptr;
        };
        const bool ref_encode = encode_window();
        std::printf("part B serial: decode=[");
        for (llama_token t : ref_decode) std::printf(" %d", t);
        std::printf(" ] encode_embeddings=%s\n", ref_encode ? "present" : "ABSENT");
        if (!ref_encode) { std::printf("part B serial encode produced no embeddings - probe invalid\n"); ok = false; }
        for (int it = 0; it < iters; ++it) {
            std::atomic<bool> fail{false};
            std::vector<llama_token> got;
            bool got_encode = false;
            std::thread te([&] {
                try { got_encode = encode_window(); } catch (...) { fail = true; }
            });
            std::thread td([&] {
                try { got = greedy_decode(ctx, vocab, 1, prompt_b, 8); }
                catch (...) { fail = true; }
            });
            te.join(); td.join();
            const bool match = !fail && got_encode && got == ref_decode;
            std::printf("part B iter %d: %s (encode=%s)\n", it, match ? "PASS" : "FAIL",
                        got_encode ? "present" : "ABSENT");
            if (!match) {
                ok = false;
                std::printf("  got decode=[");
                for (llama_token t : got) std::printf(" %d", t);
                std::printf(" ]\n");
            }
        }
    }

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    std::printf(ok ? "PROBE PASS\n" : "PROBE FAIL\n");
    return ok ? 0 : 1;
}
