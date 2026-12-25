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

// The --media mode is the batch-vs-serial parity gate for media
// injection (2026-12-25): a synthetic embedded image (deterministic
// zero rows, M-RoPE layout) rides a pad-run prompt through BOTH the
// serial generative_decode and the lockstep generative_decode_batch,
// and the outputs must be byte-identical. This guards the batch prefill
// injection (positions, row order, flush boundaries) against silent
// drift - the live server's only media path is the batch.

#include "server-generative-decode.h"
#include "server-media-decode.h"

#include "llama.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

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

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = static_cast<uint32_t>(n_ctx);
    cparams.n_seq_max = media_parity ? 2 : 1;
    // force the flush-and-retry branch inside the image-row loop: the
    // default n_batch (2048) swallows the ~13-entry parity prompt whole
    cparams.n_batch = media_parity ? 5 : 2048;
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