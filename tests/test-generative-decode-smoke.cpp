// D5 generative decode MODEL-BACKED smoke (S12b). Manual - never in ctest
// (loads the multi-GiB clairic-flash GGUF). The contract batteries live in
// tests/test-generative-decode.cpp (mock-model, vocab fixture).
//
// usage: test-generative-decode-smoke <model.gguf> [--ngl N] [--ctx N]
//            [--prompt TEXT] [--ebnf GBNF] [--json-schema TEXT] [--cap N]
//
// Defaults: --cap 8 (receipt-selector), a null/false grammar, and a
// null-recovery-style prompt. Prints the decode result (ids, text,
// completion_tokens including EOS, finish, per-token logprobs, first-token
// logprobs with the p_null/p_excluded conversion the Wave 2 prediction layer
// performs: exp(min(0.0, logprob)), backend.py:331-355).
//
// GPU discipline: on hybrid-graphics desktops the iGPU is banned; --ngl > 0
// targets the discrete NVIDIA GPU only, with VK_ICD_FILENAMES=nvidia_icd.json + preflight
// --list-devices + AMD canary per the serve-log mechanism. Check VRAM with
// nvidia-smi first - if it does not fit, run --ngl 0 (CPU) or a partial
// --ngl tuned to fit (a partial offload is a CORRECTNESS smoke, not the
// serving configuration).


// --padprobe (2026-12-26, ar-hoist plan): prices the concurrent-decode
// lever's unpriced term - the per-seq cost of prefilling a full ~5.9k-tok
// pad-run prompt over CACHED embedding rows (ViT runs once per chain;
// server-media-decode.h:85). Compares serial full-prompt decodes against
// batched waves of the same requests, cap=1 (prefill-dominated), and
// reports ms/seq for each shape. Probe-only; no contract change.
// The --media mode is the batch-vs-serial parity gate for media
// injection (2026-12-25): a synthetic embedded image (deterministic
// zero rows, M-RoPE layout) rides a pad-run prompt through BOTH the
// serial generative_decode and the lockstep generative_decode_batch,
// and the outputs must be byte-identical. This guards the batch prefill
// injection (positions, row order, flush boundaries) against silent
// drift - the live server's only media path is the batch.

#include "server-generative-decode.h"
#include "server-media-decode.h"

#include "llama-grammar.h"

#include <chrono>
#include "llama.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

// --cacheprobe (2026-12-27, accept-cache plan): equivalence gate for the
// grammar accept-set cache. Seven scripted states across two independent
// grammar compiles (root; inside-greek after a complete multibyte; greek
// mid-codepoint; codepoint completed so the key RECURS on the S1 state -
// the [x-y]+ loop shape that is constant in production; invalid
// continuation, grammar-side n_remain -1; literal-prefix "ab" continuation;
// word-done empty-stack, allow_eog). Three runs over the same sequence:
// P1 cache disabled = pure-walk reference; P2 cache enabled, first visit =
// walk + store; P3 fresh independent compile = pure hits. All three must
// give bitwise-identical masked logits over the full vocab at every state,
// and P3 must show cross-object hits via the stats accessor (its grammar
// never stored anything). CPU-only: no context, no GPU.
int run_cache_probe(const llama_vocab * vocab) {
    const char * gbnf =
        "root ::= word | greek | number\n"
        "word ::= \"ab\" (\"cd\" | [x-z])\n"
        "greek ::= [\xCE\xB1-\xCF\x89]+\n"
        "number ::= [0-9]+ (\".\" [0-9])?\n";
    const size_t n_vocab = static_cast<size_t>(llama_vocab_n_tokens(vocab));

    std::vector<llama_token_data> data(n_vocab);
    for (size_t i = 0; i < n_vocab; ++i) {
        data[i] = llama_token_data{ static_cast<llama_token>(i),
                                    static_cast<float>(i % 977) * 1.0e-3f + 1.0e-4f, 0.0f };
    }

    auto apply_snapshot = [&](struct llama_grammar & g) {
        // refill: apply writes -INFINITY into the shared buffer, and stale
        // -inf from a previous apply would cumulate masks across snapshots
        for (size_t i = 0; i < n_vocab; ++i) {
            data[i].logit = static_cast<float>(i % 977) * 1.0e-3f + 1.0e-4f;
        }
        llama_token_data_array arr { data.data(), data.size(), false };
        llama_grammar_apply_impl(g, &arr);
        std::vector<float> out(n_vocab);
        for (size_t i = 0; i < n_vocab; ++i) {
            out[i] = arr.data[i].logit;
        }
        return out;
    };


    auto dump_state = [](const char * label, struct llama_grammar & g) {
        const auto & stacks = llama_grammar_get_stacks(&g);
        std::fprintf(stderr, "cacheprobe state %s: %zu stacks, partial {v=%u, r=%d}",
                     label, stacks.size(), g.partial_utf8.value, g.partial_utf8.n_remain);
        for (const auto & st : stacks) {
            if (!st.empty()) {
                std::fprintf(stderr, " [top t%d v%u d%zu]",
                    static_cast<int>(st.back()->type), st.back()->value, st.size());
            } else {
                std::fprintf(stderr, " [EMPTY]");
            }
        }
        std::fprintf(stderr, "\n");
    };
    auto run_script = [&]() {
        struct llama_grammar * g = llama_grammar_init_impl(
            vocab, gbnf, "root", false, nullptr, 0, nullptr, 0);
        if (g == nullptr) {
            std::fprintf(stderr, "cacheprobe: grammar failed to parse\n");
            std::exit(1);
        }
        std::vector<std::vector<float>> snaps;
        dump_state("S0", *g);
        snaps.push_back(apply_snapshot(*g));                // S0: root
        llama_grammar_accept_str(*g, "\xCE\xB2");           // beta: complete multibyte
        dump_state("S1", *g);
        snaps.push_back(apply_snapshot(*g));                // S1: inside greek
        llama_grammar_accept_str(*g, "\xCE");               // S2: mid-codepoint (n_remain 1)
        dump_state("S2", *g);
        snaps.push_back(apply_snapshot(*g));
        llama_grammar_accept_str(*g, "\xB1");               // S3: alpha completed - SAME
        dump_state("S3", *g);
        snaps.push_back(apply_snapshot(*g));                //     key as S1 (recurrence)
        llama_grammar_accept_str(*g, "\x80");              // S4: invalid continuation
        dump_state("S4", *g);
        snaps.push_back(apply_snapshot(*g));                //     (grammar-side n_remain -1)
        llama_grammar_free_impl(g);
        struct llama_grammar * g2 = llama_grammar_init_impl(
            vocab, gbnf, "root", false, nullptr, 0, nullptr, 0);
        if (g2 == nullptr) {
            std::fprintf(stderr, "cacheprobe: grammar failed to parse\n");
            std::exit(1);
        }
        llama_grammar_accept_str(*g2, "ab");
        dump_state("S5", *g2);
        snaps.push_back(apply_snapshot(*g2));                // S5: wants "cd" | [x-z]
        llama_grammar_accept_str(*g2, "cd");
        dump_state("S6", *g2);
        snaps.push_back(apply_snapshot(*g2));                // S6: word done, empty stack
        llama_grammar_free_impl(g2);                        //     (allow_eog = true)
        return snaps;
    };

    auto fail = [](const char * what) {
        std::fprintf(stderr, "cacheprobe FAIL: %s\n", what);
        return 1;
    };

    // P1: cache disabled - pure-walk reference
    setenv("PALADIN_GRAMMAR_CACHE", "0", 1);
    llama_grammar_accept_cache_reset();
    const auto ref = run_script();

    // vocab census (measured, 2026-12-27): clairic-flash is NOT
    // byte-clean - 944 / 248,320 token pieces end mid-codepoint, so
    // grammar-side partial_utf8 states ARE production-reachable and the
    // key's partial component is live (see facts/clairic-flash.md). The
    // probe scripts them explicitly via accept_str, including the
    // n_remain -1 state production cannot reach (accept_token throws).
    size_t n_partial_pieces = 0;
    for (llama_token t = 0; t < static_cast<llama_token>(n_vocab); ++t) {
        char buf[128];
        const int32_t n = llama_token_to_piece(vocab, t, buf, sizeof(buf), 0, true);
        if (n > 0 && buf[0] != 0) {
            const auto dec = llama_grammar_decode_utf8(
                std::string(buf, static_cast<size_t>(std::min(n, static_cast<int32_t>(sizeof(buf))))),
                llama_partial_utf8{ 0, 0 });
            if (dec.second.n_remain != 0) {
                ++n_partial_pieces;
            }
        }
    }
    std::printf("cacheprobe vocab census: %zu of %zu pieces end mid-codepoint/invalid "
                "(grammar-side partial states %s in production)\n",
                n_partial_pieces, n_vocab, n_partial_pieces ? "REACHABLE" : "unreachable");

    // sanity: real states - every state masks something, and the state set
    // is genuinely varied. S1/S3/S4 share a mask by construction (S3 recurs
    // S1's key; S4 re-decodes fresh from the same stacks), so require >= 4
    // distinct masked vectors among the 7 states.
    size_t masked_min = n_vocab + 1;
    for (const auto & snap : ref) {
        size_t masked = 0;
        for (float f : snap) {
            if (std::isinf(f) && f < 0.0f) {
                ++masked;
            }
        }
        if (masked < masked_min) {
            masked_min = masked;
        }
    }
    if (masked_min == 0 || masked_min == n_vocab + 1) {
        return fail("reference states mask nothing - probe grammar degenerate");
    }
    std::vector<size_t> distinct;
    for (size_t s = 0; s < ref.size(); ++s) {
        bool dup = false;
        for (size_t d : distinct) {
            if (std::memcmp(ref[s].data(), ref[d].data(), n_vocab * sizeof(float)) == 0) {
                dup = true;
                break;
            }
        }
        if (!dup) {
            distinct.push_back(s);
        }
    }
    if (distinct.size() < 4) {
        for (size_t s = 0; s < ref.size(); ++s) {
            size_t masked = 0;
            for (float f : ref[s]) {
                if (std::isinf(f) && f < 0.0f) {
                    ++masked;
                }
            }
            std::fprintf(stderr, "cacheprobe debug: S%zu masked %zu of %zu\n",
                         s, masked, n_vocab);
        }
        return fail("fewer than 4 distinct state masks - script too shallow");
    }

    // P2: cache enabled, first visits (miss + walk + store)
    setenv("PALADIN_GRAMMAR_CACHE", "1", 1);
    llama_grammar_accept_cache_reset();
    const auto first = run_script();
    // P2 stats: 7 applies = 6 misses (S0,S1,S2,S4,S5,S6) + 1 recurrence hit
    // (S3 revisits S1's key - the production shape the cache monetizes)
    const auto s2 = llama_grammar_accept_cache_get_stats();
    if (s2.hits != 1 || s2.misses != 6 || s2.unique_states != 6) {
        std::fprintf(stderr,
            "cacheprobe FAIL: P2 stats hits=%llu misses=%llu unique=%llu (want 1/6/6)\n",
            (unsigned long long) s2.hits, (unsigned long long) s2.misses,
            (unsigned long long) s2.unique_states);
        return 1;
    }

    // P3: 7 more applies, all hits on entries its own grammars never
    // stored (cross-object reuse): hits 1 -> 8, misses unchanged
    const auto second = run_script();
    const auto s3 = llama_grammar_accept_cache_get_stats();
    if (s3.hits != 8 || s3.misses != 6) {
        std::fprintf(stderr,
            "cacheprobe FAIL: P3 stats hits=%llu misses=%llu (want 8/6)\n",
            (unsigned long long) s3.hits, (unsigned long long) s3.misses);
        return 1;
    }

    // bitwise equivalence: P1 == P2 == P3 at every state
    for (size_t s = 0; s < ref.size(); ++s) {
        if (std::memcmp(ref[s].data(), first[s].data(), n_vocab * sizeof(float)) != 0) {
            return fail("walk+store (P2) diverges from reference walk (P1)");
        }
        if (std::memcmp(ref[s].data(), second[s].data(), n_vocab * sizeof(float)) != 0) {
            return fail("cache hit (P3) diverges from reference walk (P1)");
        }
    }

    std::printf(
        "CACHEPROBE PASS: %zu states bitwise-identical across walk/store/hit; "
        "cross-object hits=%llu misses=%llu unique=%llu bytes=%zu\n",
        ref.size(), (unsigned long long) s3.hits, (unsigned long long) s3.misses,
        (unsigned long long) s3.unique_states, s3.bytes);
    return 0;
}

namespace gd = server_generative_decode;

namespace {

std::string token_piece(const llama_vocab * vocab, llama_token token) {
    char buf[128];
    const int32_t n = llama_token_to_piece(vocab, token, buf, sizeof(buf), 0, true);
    if (n <= 0) {
        return "<special?>";
    }
    return std::string(buf, static_cast<size_t>(std::min(static_cast<int32_t>(sizeof(buf)), n)));
}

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

}  // namespace

int main(int argc, char ** argv) {
    if (argc < 2) {
        std::fprintf(stderr,
            "usage: %s <model.gguf> [--ngl N] [--ctx N] [--prompt TEXT] "
            "[--ebnf GBNF | --json-schema TEXT] [--cap N | --media]\n", argv[0]);
        return 2;
    }

    const char * model_path = argv[1];
    int n_gpu_layers = 0;
    int n_ctx = 2048;
    std::string prompt = "The receipt total is missing. Reply with null if unknown, false otherwise.";
    std::string ebnf = "root ::= \"null\" | \"false\"\n";
    std::string json_schema;
    int cap = 8;
    bool media_parity = false;
    bool pad_probe = false;
    int pad_seq_count = 4;
    bool decode_probe = false;
    bool cache_probe = false;

    for (int i = 2; i < argc; ++i) {
        const std::string arg = argv[i];
        auto next = [&](const char * name) -> const char * {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "missing value for %s\n", name);
                std::exit(2);
            }
            return argv[++i];
        };
        if (arg == "--ngl")             n_gpu_layers = std::atoi(next("--ngl"));
        else if (arg == "--ctx")        n_ctx = std::atoi(next("--ctx"));
        else if (arg == "--prompt")     prompt = next("--prompt");
        else if (arg == "--ebnf")       ebnf = next("--ebnf");
        else if (arg == "--json-schema") json_schema = next("--json-schema");
        else if (arg == "--cap")        cap = std::atoi(next("--cap"));
        else if (arg == "--media")      media_parity = true;
        else if (arg == "--padprobe")   pad_probe = true;
        else if (arg == "--pad-seqs")   pad_seq_count = std::atoi(next("--pad-seqs"));
        else if (arg == "--decodeprobe") decode_probe = true;
        else if (arg == "--cacheprobe")  cache_probe = true;
        else {
            std::fprintf(stderr, "unknown argument: %s\n", arg.c_str());
            return 2;
        }
    }

    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = n_gpu_layers;
    llama_model * model = llama_model_load_from_file(model_path, mparams);
    if (model == nullptr) {
        std::fprintf(stderr, "failed to load model: %s\n", model_path);
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);

    if (cache_probe) {
        // CPU-only: no context, no GPU
        return run_cache_probe(vocab);
    }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = static_cast<uint32_t>(n_ctx);
    cparams.n_seq_max = (media_parity || pad_probe || decode_probe)
        ? std::max(2, (pad_probe || decode_probe) ? pad_seq_count : 2) : 1;
    // force the flush-and-retry branch inside the image-row loop: the
    // default n_batch (2048) swallows the ~13-entry parity prompt whole
    cparams.n_batch = media_parity ? 5 : 2048;
    if (pad_probe) {
        // serve shape: 8192 ctx across the wave, per-seq 8192; n_batch
        // 8192 matches the production -b 8192 -ub 8192 flags (a 2048
        // batch would inflate d_batch with flush/graph rounds and price
        // the lever pessimistically)
        cparams.n_ctx = 8192u * static_cast<uint32_t>(
            std::min(pad_seq_count, 4));
        cparams.n_batch = 8192;
    }
    if (decode_probe) {
        // pure host-gap amortization: serve shape, N identical-length
        // fields, no pad - every step has N live seqs
        cparams.n_ctx = 8192u * static_cast<uint32_t>(
            std::min(pad_seq_count, 4));
        cparams.n_batch = 8192;
    }
    llama_context * ctx = llama_init_from_model(model, cparams);
    if (ctx == nullptr) {
        std::fprintf(stderr, "failed to init context (n_ctx=%d)\n", n_ctx);
        llama_model_free(model);
        return 1;
    }

    gd::decode_request request;
    request.prompt_tokens = tokenize(vocab, prompt);
    request.max_new_tokens = cap;
    request.score_ids.clear();
    for (const llama_token id : tokenize(vocab, "null")) {
        request.score_ids.push_back(id);
    }
    for (const llama_token id : tokenize(vocab, "false")) {
        request.score_ids.push_back(id);
    }
    if (!json_schema.empty()) {
        request.grammar = gd::json::object();
        request.grammar["json_schema"] = json_schema;
    } else {
        request.grammar = gd::json::object();
        request.grammar["ebnf"] = ebnf;
    }

    if (std::getenv("PALADIN_GRAMMAR_TIMING")) {
        // 2026-12-26 lever probe: price the per-task grammar compile
        // (server-generative-decode.cpp:272 compiles once per request;
        // T47 has ~18 distinct specs across 50 tasks). Times
        // grammar_to_gbnf + llama_sampler_init_grammar for a realistic
        // field grammar, 50 iterations.
        const gd::json spec = gd::json::object();
        (void) spec;
        const char * gbnf =
            "root ::= \"{\\\"value\\\": (\\\"null\\\" | [0-9.]+), "
            "\\\"confidence\\\": [0-9.]+}\"\n";
        auto ms = []() {
            return std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count();
        };
        int64_t t_compile = 0, t_gbnf = 0;
        for (int i = 0; i < 50; ++i) {
            const int64_t t0 = ms();
            const std::string g = gd::grammar_to_gbnf(
                gd::json::object({{"ebnf", gbnf}}));
            const int64_t t1 = ms();
            std::unique_ptr<llama_sampler, void (*)(llama_sampler *)> s(
                llama_sampler_init_grammar(vocab, g.c_str(), "root"),
                llama_sampler_free);
            const int64_t t2 = ms();
            t_gbnf += t1 - t0;
            t_compile += t2 - t1;
            if (!s) { std::fprintf(stderr, "GRAMMAR TIMING: init failed\n"); return 1; }
        }
        std::printf("GRAMMAR TIMING x50: gbnf %.1f ms, init_grammar %.1f ms, "
                    "total %.1f ms (%.1f ms/compile)\n",
                    t_gbnf / 1000.0, t_compile / 1000.0,
                    (t_gbnf + t_compile) / 1000.0,
                    (t_gbnf + t_compile) / 50000.0);
        return 0;
    }

    if (decode_probe) {
        // 2026-12-26 lever probe (L1 repriced): pure host-gap
        // amortization. N IDENTICAL prompts (same cap, same expected
        // steps - lockstep runs to the max, so unequal lengths
        // understate steady state), no pad. Serial n x decode vs one
        // batch wave; the ratio is the verdict.
        std::vector<gd::decode_request> reqs;
        for (int s = 0; s < pad_seq_count; ++s) {
            gd::decode_request r = request; // same prompt, same cap, same grammar
            r.seq_id = static_cast<llama_seq_id>(s);
            r.seq_block = 1;
            reqs.push_back(r);
        }
        auto ms = []() {
            return std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count();
        };
        // warm the graph on seq 0 so timed runs are steady-state
        {
            gd::decode_request w = reqs[0];
            w.seq_id = 0;
            (void) gd::generative_decode(ctx, w);
            llama_memory_seq_rm(llama_get_memory(ctx), 0, -1, -1);
        }
        const int64_t t_serial = ms();
        for (int s = 0; s < pad_seq_count; ++s) {
            gd::decode_request r = reqs[s];
            r.seq_id = 0;
            (void) gd::generative_decode(ctx, r);
            llama_memory_seq_rm(llama_get_memory(ctx), 0, -1, -1);
        }
        const int64_t d_serial = ms() - t_serial;
        const int64_t t_batch = ms();
        (void) gd::generative_decode_batch(ctx, reqs);
        const int64_t d_batch = ms() - t_batch;
        std::printf("DECODEPROBE seqs=%d cap=%d prompt=%zu tok\n",
                    pad_seq_count, cap, reqs[0].prompt_tokens.size());
        std::printf("  serial: %lld ms total, %.1f ms/seq\n",
                    (long long) d_serial, (double) d_serial / pad_seq_count);
        std::printf("  batch : %lld ms total, %.1f ms/seq effective\n",
                    (long long) d_batch, (double) d_batch / pad_seq_count);
        std::printf("  batch speedup: %.2fx\n",
                    (double) d_serial / std::max<int64_t>(d_batch, 1));
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 0;
    }

    if (pad_probe) {
        // T47-shaped probe: 5,893-tok pad run (one synthetic image whose
        // n_tokens matches the run) + ~535-tok text tail, per seq, over
        // cached rows. cap=8 (legal entry set); the ~6.4k-token prefill
        // still dominates the 8 decode steps.
        const size_t run = 5883;
        server_media_decode::encoded_image image;
        image.n_tokens = run;
        image.n_embd = static_cast<size_t>(llama_model_n_embd_inp(model));
        image.n_pos_per_embd = 4;
        image.n_pos = 46 * 46;  // A4 grid shape (cursor advance, pin 4)
        image.embd.assign(run * image.n_embd, 0.0f);
        image.rel_pos.assign(run * 4, 0);
        std::vector<server_media_decode::encoded_image> images{image};
        server_media_decode::media_prompt media;
        std::vector<llama_token> pad_buf(8);
        const int32_t n_pad = llama_tokenize(vocab, "<|image_pad|>", 13,
                                             pad_buf.data(), 8, false, true);
        media.pad_token = (n_pad == 1) ? pad_buf[0] : LLAMA_TOKEN_NULL;
        if (media.pad_token == LLAMA_TOKEN_NULL) {
            std::fprintf(stderr, "PADPROBE: vocab lacks <|image_pad|>\n");
            return 1;
        }
        media.images = &images;
        const std::vector<llama_token> tail =
            tokenize(vocab, "Extract the seller name, VAT, date, and total. "
                            "Document:\\n");
        auto make = [&](int seq) {
            gd::decode_request r;
            r.prompt_tokens.reserve(60 + run + tail.size());
            r.prompt_tokens = tokenize(vocab, "Field: ");
            r.prompt_tokens.insert(r.prompt_tokens.end(), run, media.pad_token);
            r.prompt_tokens.insert(r.prompt_tokens.end(), tail.begin(), tail.end());
            r.max_new_tokens = 8;
            r.score_ids = request.score_ids;
            r.grammar = request.grammar;
            r.media = &media;
            r.seq_id = static_cast<llama_seq_id>(seq);
            r.seq_block = 1;
            return r;
        };
        auto ms = []() {
            return std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count();
        };
        std::vector<gd::decode_request> reqs;
        for (int s = 0; s < pad_seq_count; ++s) reqs.push_back(make(s));
        // warm one seq (graph reserve) so the timed runs are steady-state
        {
            gd::decode_request w = reqs[0];
            (void) gd::generative_decode(ctx, w);
            llama_memory_seq_rm(llama_get_memory(ctx), 0, -1, -1);
        }
        // serial: n x full-prompt decode on one seq
        const int64_t t_serial = ms();
        for (int s = 0; s < pad_seq_count; ++s) {
            gd::decode_request r = reqs[s];
            r.seq_id = 0;
            (void) gd::generative_decode(ctx, r);
            llama_memory_seq_rm(llama_get_memory(ctx), 0, -1, -1);
        }
        const int64_t d_serial = ms() - t_serial;
        // batch wave: all seqs at once, no state restore (the lever's shape)
        const int64_t t_batch = ms();
        (void) gd::generative_decode_batch(ctx, reqs);
        const int64_t d_batch = ms() - t_batch;
        std::printf("PADPROBE seqs=%d prompt=%zu tok (run %zu)\n",
                    pad_seq_count, reqs[0].prompt_tokens.size(), run);
        std::printf("  serial: %lld ms total, %.1f ms/seq\n",
                    (long long) d_serial,
                    (double) d_serial / pad_seq_count);
        std::printf("  batch : %lld ms total, %.1f ms/seq effective\n",
                    (long long) d_batch,
                    (double) d_batch / pad_seq_count);
        std::printf("  batch speedup: %.2fx\n",
                    (double) d_serial / std::max<int64_t>(d_batch, 1));
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 0;
    }

    if (media_parity) {
        // Synthetic image: 8 zero embedding rows in the M-RoPE layout
        // (n_pos_per_embd=4, grid 2x4 so n_pos = 2 - the cursor advance
        // the real encoder emits for a 2x4 patch grid). The pad run
        // length equals n_tokens, so the drift check is exercised.
        server_media_decode::encoded_image image;
        image.n_tokens = 8;
        image.n_embd = static_cast<size_t>(llama_model_n_embd_inp(model));
        image.n_pos_per_embd = 4;
        image.n_pos = 2;
        image.embd.assign(image.n_tokens * image.n_embd, 0.0f);
        image.rel_pos.resize(image.n_tokens * 4);
        for (size_t r = 0; r < image.n_tokens; ++r) {
            image.rel_pos[r * 4 + 0] = 0;                    // t
            image.rel_pos[r * 4 + 1] = static_cast<llama_pos>(r / 4); // y
            image.rel_pos[r * 4 + 2] = static_cast<llama_pos>(r % 4); // x
            image.rel_pos[r * 4 + 3] = 0;                    // z (unused)
        }
        std::vector<server_media_decode::encoded_image> images{image};
        server_media_decode::media_prompt media;
        // special tokens need parse_special to surface as one vocab id
        // (the production encode path: server-extraction.cpp:1611)
        std::vector<llama_token> pad_buf(8);
        const int32_t n_pad = llama_tokenize(vocab, "<|image_pad|>", 13,
                                             pad_buf.data(), static_cast<int32_t>(pad_buf.size()),
                                             /* add_special = */ false, /* parse_special = */ true);
        media.pad_token = (n_pad == 1) ? pad_buf[0] : LLAMA_TOKEN_NULL;
        if (media.pad_token == LLAMA_TOKEN_NULL) {
            std::fprintf(stderr, "MEDIA PARITY: vocab lacks <|image_pad|>\n");
            llama_free(ctx);
            llama_model_free(model);
            llama_backend_free();
            return 1;
        }
        media.images = &images;
        // Distinct trailing text per field so each field's last-token
        // logits are independent (the real chain shape).
        auto make_media_request = [&](const char * tail) {
            gd::decode_request r;
            r.prompt_tokens = tokenize(vocab, "Field tail: ");
            r.prompt_tokens.insert(r.prompt_tokens.end(), 8, media.pad_token);
            const std::vector<llama_token> t = tokenize(vocab, tail);
            r.prompt_tokens.insert(r.prompt_tokens.end(), t.begin(), t.end());
            r.max_new_tokens = cap;
            r.score_ids = request.score_ids;
            r.grammar = request.grammar;
            r.media = &media;
            return r;
        };
        const gd::decode_request req_a = make_media_request("one");
        const gd::decode_request req_b = make_media_request("two");
        bool ok = false;
        try {
            const gd::decode_result serial_a = gd::generative_decode(ctx, req_a);
            // the serial entry assumes a fresh seq (server-context clears
            // the slot seq per chain); the batch entry clears its own.
            llama_memory_seq_rm(llama_get_memory(ctx), 0, -1, -1);
            const gd::decode_result serial_b = gd::generative_decode(ctx, req_b);
            llama_memory_seq_rm(llama_get_memory(ctx), 0, -1, -1);
            const std::vector<gd::decode_result> batch =
                gd::generative_decode_batch(ctx, {req_a, req_b});
            ok = batch.size() == 2
                && batch[0].output_ids == serial_a.output_ids
                && batch[1].output_ids == serial_b.output_ids
                && batch[0].text == serial_a.text
                && batch[1].text == serial_b.text
                && batch[0].completion_tokens == serial_a.completion_tokens
                && batch[1].completion_tokens == serial_b.completion_tokens
                && batch[0].finished_by_stop == serial_a.finished_by_stop
                && batch[1].finished_by_stop == serial_b.finished_by_stop;
            std::printf("serial_a (%d): %s\n", serial_a.completion_tokens,
                        serial_a.text.c_str());
            std::printf("batch[0] (%d): %s\n", batch[0].completion_tokens,
                        batch[0].text.c_str());
            std::printf("serial_b (%d): %s\n", serial_b.completion_tokens,
                        serial_b.text.c_str());
            std::printf("batch[1] (%d): %s\n", batch[1].completion_tokens,
                        batch[1].text.c_str());
            // Lever B1 stamped case: the synthetic image is M-RoPE
            // (n_pos 2 != run 8), so this trips the position-cursor
            // contract - the tail must open at the captured prefix
            // POSITION (text len + n_pos), not the token count.
            const std::vector<llama_token> head = tokenize(vocab, "Field tail: ");
            const size_t prefix_len = head.size() + 8;
            const size_t prefix_pos = head.size() + image.n_pos; // != prefix_len by design
            auto stamp = [&](gd::decode_request r) {
                r.shared_prefix_len = prefix_len;
                r.shared_prefix_pos = static_cast<llama_pos>(prefix_pos);
                return r;
            };
            gd::decode_request cap = req_a; // the capture field: full prompt
            const gd::decode_result serial_a_cap = gd::generative_decode(ctx, cap);
            llama_memory_seq_rm(llama_get_memory(ctx), 0, -1, -1);
            const gd::decode_result serial_b_st = gd::generative_decode(ctx, stamp(req_b));
            const bool stamped_ok = serial_b_st.output_ids == serial_b.output_ids
                    && serial_b_st.text == serial_b.text
                    && serial_b_st.completion_tokens == serial_b.completion_tokens
                    && serial_a_cap.output_ids == serial_a.output_ids;
            std::printf("stamped_b (%d): %s (prefix %zu tok / pos %zu)\n",
                        serial_b_st.completion_tokens, serial_b_st.text.c_str(),
                        prefix_len, prefix_pos);
            ok = ok && stamped_ok;
            std::printf(ok ? "MEDIA PARITY PASS\n" : "MEDIA PARITY FAIL\n");
        } catch (const std::exception & e) {
            std::fprintf(stderr, "MEDIA PARITY THREW: %s\n", e.what());
            llama_free(ctx);
            llama_model_free(model);
            llama_backend_free();
            return 1;
        }
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return ok ? 0 : 1;
    }

    std::printf("== generative decode smoke ==\n");
    std::printf("model:   %s (ngl=%d)\n", model_path, n_gpu_layers);
    std::printf("prompt:  %zu tokens\n", request.prompt_tokens.size());
    std::printf("grammar: %s\n", (!json_schema.empty() ? "json_schema" : ebnf).c_str());
    std::printf("cap:     %d\n", cap);

    int exit_code = 0;
    try {
        const gd::decode_result result = gd::generative_decode(ctx, request);

        std::printf("-- result --\n");
        std::printf("output_ids (%zu):", result.output_ids.size());
        for (const llama_token id : result.output_ids) {
            std::printf(" %d", id);
        }
        std::printf("\ntext: %s\n", result.text.c_str());
        std::printf("completion_tokens: %d (includes EOS: %s)\n",
                    result.completion_tokens, result.finished_by_stop ? "yes" : "no (length)");
        const std::string finish_reason = result.finished_by_stop
                ? "{\"type\": \"stop\", \"matched\": " + std::to_string(result.matched_stop_token) + "}"
                : std::string("{\"type\": \"length\"}");
        std::printf("finish_reason: %s\n", finish_reason.c_str());

        std::printf("output_token_logprobs:\n");
        for (size_t i = 0; i < result.output_token_logprobs.size(); ++i) {
            const auto & [lp, id] = result.output_token_logprobs[i];
            std::printf("  [%zu] %d %-12s logprob=%.6f\n", i, id,
                        token_piece(vocab, id).c_str(), lp);
        }

        std::printf("first_token_logprobs (score_ids order):\n");
        for (const auto & [lp, id] : result.first) {
            const double p = std::exp(std::min(0.0, lp)); // backend.py:338/351 conversion
            std::printf("  %d %-12s logprob=%.6f  p=%.6f\n", id,
                        token_piece(vocab, id).c_str(), lp, p);
        }

        // contract invariants the entry guarantees
        bool ok = true;
        if (result.completion_tokens != static_cast<int>(result.output_ids.size())) {
            std::printf("FAIL: completion_tokens != len(output_ids)\n");
            ok = false;
        }
        if (result.finished_by_stop &&
                (result.output_ids.empty() ||
                 result.output_ids.back() != result.matched_stop_token)) {
            std::printf("FAIL: matched stop token is not output[-1]\n");
            ok = false;
        }
        if (result.finished_by_stop && result.output_ids.empty()) {
            std::printf("FAIL: stop without output\n");
            ok = false;
        }
        if (result.output_token_logprobs.size() != result.output_ids.size()) {
            std::printf("FAIL: logprob/output size drift (consistency)\n");
            ok = false;
        }
        std::printf(ok ? "SMOKE PASS\n" : "SMOKE FAIL\n");
        exit_code = ok ? 0 : 1;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "SMOKE THREW: %s\n", e.what());
        exit_code = 1;
    }

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return exit_code;
}