#pragma once

#include "llama-model.h"
#include "llama-graph.h"
#include "llama-model-loader.h"

// note: almost all graphs require at least sqrtf, so include cmath globally
#include <cmath>
#include <map>

// ref: https://github.com/ggml-org/llama.cpp/pull/28068
static inline ggml_tensor * build_gdn_l2_norm(ggml_context * ctx, ggml_tensor * x, float eps) {
    const float n = x->ne[0];

    return ggml_scale(ctx, ggml_rms_norm(ctx, x, eps/n), 1.0f/sqrtf(n));
}

//
// base classes
//

struct llm_build_delta_net_base : public llm_graph_context {
    llm_build_delta_net_base(const llm_graph_params & params);

    virtual ~llm_build_delta_net_base() = default;

    // returns pair of output and new state
    std::pair<ggml_tensor *, ggml_tensor *> build_delta_net(
                ggml_tensor * q,
                ggml_tensor * k,
                ggml_tensor * v,
                ggml_tensor * g,
                ggml_tensor * b,
                ggml_tensor * s);

    // read conv state from cache, concat with qkv_mixed, write back (single slot or per-token)
    // qkv_mixed: (qkv_dim, n_seq_tokens, n_seqs); returns conv_input: (kernel_size + n_seq_tokens - 1, channels, n_seqs)
    ggml_tensor * build_conv_state(
            llm_graph_input_rs * inp,
            ggml_tensor *        conv_states_all,
            ggml_tensor *        qkv_mixed,
            int64_t              conv_kernel_size,
            int64_t              conv_channels,
            int                  il);

    ggml_tensor * build_kda_conv1d(
            llm_graph_input_rs * inp,
            ggml_tensor *        conv_states_all,
            ggml_tensor *        conv_states_seq,
            int64_t              qkv,
            ggml_tensor *        x_proj,
            ggml_tensor *        conv_w,
            int64_t              d_conv,
            int64_t              head_dim,
            int64_t              n_heads,
            int64_t              n_seq_tokens,
            int64_t              n_seqs,
            int                  il);

    // run delta-net attention and write the new recurrent state(s) back to ssm_states_all
    // s: (head_v_dim, head_v_dim, num_v_heads, n_seqs); returns output: (head_v_dim, num_v_heads, n_seq_tokens, n_seqs)
    ggml_tensor * build_recurrent_attn(
            llm_graph_input_rs * inp,
            ggml_tensor *        ssm_states_all,
            ggml_tensor *        q,
            ggml_tensor *        k,
            ggml_tensor *        v,
            ggml_tensor *        g,
            ggml_tensor *        b,
            ggml_tensor *        s,
            int                  il);

    // rs_replay variants: replay the kept pending tokens, then keep or commit the new ones [TAG_RECURRENT_REPLAY]
    // x: [channels, n_seq_tokens, n_seqs] new conv inputs; returns [n_conv + n_seq_tokens, channels, n_seqs]
    // a row of conv_states_all can hold several histories [channels, n_conv + n_pend] one after the other (KDA: q, k, v):
    // blk picks one, and hist_rows are the rows of the ubatch cells (build_rs) shared by the blocks, nullptr gathers them
    ggml_tensor * build_conv_state_replay(
            llm_graph_input_rs * inp,
            ggml_tensor *        conv_states_all,
            ggml_tensor *        x,
            int64_t              n_conv,
            int64_t              channels,
            int                  il,
            ggml_tensor *        hist_rows = nullptr,
            int64_t              blk       = 0);

    ggml_tensor * build_recurrent_attn_replay(
            llm_graph_input_rs * inp,
            ggml_tensor *        ssm_states_all,
            ggml_tensor *        q,
            ggml_tensor *        k,
            ggml_tensor *        v,
            ggml_tensor *        g,
            ggml_tensor *        b,
            ggml_tensor *        s,
            int                  il);
};

//
// models
//

// Quant-only stub for mmproj GGUFs
// none of these are ever called, they only exist to satisfy the llama_model_base interface
struct llama_model_clip : public llama_model_base {
    llama_model_clip(const struct llama_model_params & params) : llama_model_base(params) {}

    [[noreturn]]
    void load_arch_hparams(llama_model_loader & ml) override;

    [[noreturn]]
    void load_arch_tensors(llama_model_loader & ml) override;

    [[noreturn]]
    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_qwen3vl : public llama_model_base {
    llama_model_qwen3vl(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_qwen35 : public llama_model_base {
    llama_model_qwen35(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;
    uint32_t graph_nodes_per_tensor() const override { return 32; }

    struct graph : public llm_build_delta_net_base {
        graph(const llm_graph_params & params);
    private:
        ggml_tensor * build_layer_attn(
        llm_graph_input_attn_kv * inp_attn,
                    ggml_tensor * cur,
                    ggml_tensor * inp_pos,
                    ggml_tensor * inp_out_ids,
                            int   il);

        ggml_tensor * build_layer_attn_linear(
             llm_graph_input_rs * inp,
                    ggml_tensor * cur,
                            int   il);

        ggml_tensor * build_layer_ffn(
                    ggml_tensor * cur,
                            int   il);

        ggml_tensor * build_norm_gated(
                    ggml_tensor * input,
                    ggml_tensor * weights,
                    ggml_tensor * gate,
                            int   layer);

        // returns pair of qkv, z
        std::pair<ggml_tensor *, ggml_tensor *> build_qkvz(
                    ggml_tensor * input,
                            int   il);
    };

    struct graph_mtp : public llm_graph_context {
        graph_mtp(const llm_graph_params & params);
    };

    // if false, the derived model does not use the LM head and builds its own output
    virtual bool has_lm_head() const { return true; }
    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

// Qwen3.5 backbone evaluated without memory, for the heads that read its final hidden states
struct llm_build_qwen35_no_cache : public llm_build_delta_net_base {
    llm_build_qwen35_no_cache(const llm_graph_params & params);

protected:
    // returns the final hidden states: [n_embd, n_tokens]
    ggml_tensor * build_backbone();

private:
    ggml_tensor * build_layer_attn(
    llm_graph_input_attn_no_cache * inp_attn,
                ggml_tensor * cur,
                ggml_tensor * inp_pos,
                        int   il);

    ggml_tensor * build_layer_attn_linear(
                ggml_tensor * cur,
                        int   il);

    const llama_model_qwen35 & model;
};

// the joint decision head of clef is pruned from this tree, it is not served here;
// its building blocks are kept because the clairic extraction head reuses them
struct llama_clef_head {
    struct attn {
        ggml_tensor * wq = nullptr;
        ggml_tensor * bq = nullptr;
        ggml_tensor * wk = nullptr;
        ggml_tensor * bk = nullptr;
        ggml_tensor * wv = nullptr;
        ggml_tensor * bv = nullptr;
        ggml_tensor * wo = nullptr;
        ggml_tensor * bo = nullptr;
    };

    struct norm {
        ggml_tensor * w = nullptr;
        ggml_tensor * b = nullptr;
    };

    struct head_layer {
        norm self_norm;
        attn self_attn;
        norm cross_norm;
        norm cross_norm_kv;
        attn cross_attn;
        norm ffn_norm;
        ggml_tensor * ffn_up     = nullptr;
        ggml_tensor * ffn_up_b   = nullptr;
        ggml_tensor * ffn_down   = nullptr;
        ggml_tensor * ffn_down_b = nullptr;
    };

    // causal mask by batch order, for the attention layers of the backbone
    static llm_graph_input_attn_no_cache * build_attn_inp_causal(const llm_graph_context & ctx);

    // blocks of the head, also used by the clairic head
    static ggml_tensor * build_head_norm(const llm_graph_context & ctx, ggml_tensor * cur, const norm & n);
    static ggml_tensor * build_head_attn(const llm_graph_context & ctx, ggml_tensor * q, ggml_tensor * kv, const attn & a, int64_t n_head_h, ggml_tensor * kq_mask = nullptr);
    static ggml_tensor * build_head_ffn (const llm_graph_context & ctx, ggml_tensor * cur, const head_layer & layer);
};

// extraction head of clairic, on top of the final hidden states of a backbone evaluated without memory
struct llama_clairic_head {
    uint32_t n_layer_head    = 0;
    uint32_t n_head_decision = 0;

    std::vector<llama_clef_head::head_layer> head_layers;

    llama_clef_head::norm hidden_norm; // on the hidden states that the head reads
    llama_clef_head::norm query_norm;  // on the hidden state of the query token of a field
    llama_clef_head::norm route_norm;

    ggml_tensor * proj_memory     = nullptr;
    ggml_tensor * proj_query      = nullptr;
    ggml_tensor * kind_embd       = nullptr;
    ggml_tensor * route_out       = nullptr;
    ggml_tensor * route_out_b     = nullptr;
    ggml_tensor * readout         = nullptr;
    ggml_tensor * readout_b       = nullptr;
    ggml_tensor * group_up        = nullptr;
    ggml_tensor * group_up_b      = nullptr;
    ggml_tensor * slot            = nullptr;
    ggml_tensor * slot_residual   = nullptr;
    ggml_tensor * slot_residual_b = nullptr;
    ggml_tensor * lexical         = nullptr;

    // the verbatim number copy (number_pointer): all five of these or none of them, without
    // them the copy gate stays at the reference init logit and the head never copies
    llama_clef_head::norm token_norm; // norm of the hidden states behind the pointer keys
    ggml_tensor * span_key      = nullptr; // [n_embd, 2 * pointer width]
    ggml_tensor * span_key_b    = nullptr;
    ggml_tensor * copy_query    = nullptr; // [n_embd, 2 * pointer width]
    ggml_tensor * copy_query_b  = nullptr;
    ggml_tensor * copy_gate     = nullptr; // [n_embd, 1]
    ggml_tensor * copy_gate_b   = nullptr; // [1]
    ggml_tensor * length_bias   = nullptr; // [LLAMA_EXTRACT_SPAN_WIDTH]

    class input_extract;

    void load_hparams(llama_model_loader & ml, llama_hparams & hparams);
    void load_tensors(llama_model_loader & ml, llama_model_base & model);

    // hidden: [n_embd, n_tokens]
    // set res->t_embd_span to one row of readouts per span, see llama_extract_row in llama-ext.h
    void build(const llm_graph_context & ctx, ggml_tensor * hidden) const;
};

// Qwen3.5 with the clairic extraction head: decode generates text, encode reads the fields marked by spans
struct llama_model_clairic : public llama_model_qwen35 {
    llama_model_clairic(const struct llama_model_params & params) : llama_model_qwen35(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    llama_clairic_head head;

    struct graph_head : public llm_build_qwen35_no_cache {
        graph_head(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};
