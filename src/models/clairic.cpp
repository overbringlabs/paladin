#include "models.h"

#include "llama-ext.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>

// sizes of the readouts, ref: ClairicHead in clairic_runtime/model.py of the model repo
static const int64_t CLAIRIC_N_FIXED      = LLAMA_EXTRACT_ROW_DIGITS; // linear readouts of the state of a field
static const int64_t CLAIRIC_N_GROUP_RANK = 256;
static const int64_t CLAIRIC_N_GROUP      = 10 * 1000;
static const int64_t CLAIRIC_N_SLOT       = LLAMA_EXTRACT_ROW_GROUPS - LLAMA_EXTRACT_ROW_DIGITS; // classes of the digits, month and sign
static const int64_t CLAIRIC_N_READOUT    = CLAIRIC_N_FIXED + CLAIRIC_N_GROUP_RANK;
static const int64_t CLAIRIC_N_KIND       = 10; // kinds of query, see clairic_get_spans()
static const int64_t CLAIRIC_POINTER_WIDTH = 256;   // reference POINTER_WIDTH of the span pointer
static const float   CLAIRIC_COPY_GATE_INIT = -3.0f; // reference COPY_GATE_INIT: sigmoid is below 0.5, never copies

void llama_clairic_head::load_hparams(llama_model_loader & ml, llama_hparams & hparams) {
    ml.get_key(LLM_KV_DECISION_BLOCK_COUNT, n_layer_head);
    ml.get_key(LLM_KV_DECISION_HEAD_COUNT,  n_head_decision);

    if (n_head_decision == 0 || n_layer_head > LLAMA_MAX_LAYERS) {
        throw std::runtime_error("invalid size of the extraction head");
    }

    // used by the head
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_EPS, hparams.f_norm_eps);
}

void llama_model_clairic::load_arch_hparams(llama_model_loader & ml) {
    llama_model_qwen35::load_arch_hparams(ml);
    head.load_hparams(ml, hparams);
}

void llama_clairic_head::load_tensors(llama_model_loader & ml, llama_model_base & model) {
    const auto & tn = model.tn;
    const int64_t n_embd = model.hparams.n_embd;

    auto create_tensor = [&](const LLM_TN_IMPL & name, const std::initializer_list<int64_t> & ne, int flags) {
        return model.create_tensor(ml, name, ne, flags);
    };

    const auto * w_memory = ml.get_weight(tn(LLM_TENSOR_DECISION_PROJ_MEMORY, "weight").str().c_str());
    const auto * w_ffn    = ml.get_weight(tn(LLM_TENSOR_DEC_FFN_UP, "weight", 0).str().c_str());
    const auto * w_kind   = ml.get_weight(tn(LLM_TENSOR_TOKEN_TYPES, "weight").str().c_str());
    if (w_memory == nullptr || w_ffn == nullptr || w_kind == nullptr) {
        throw std::runtime_error("the extraction head is missing");
    }
    const int64_t n_embd_h = w_memory->tensor->ne[1];
    const int64_t n_ff_h   = w_ffn->tensor->ne[1];
    const int64_t n_kind   = w_kind->tensor->ne[1];

    if (n_embd_h % n_head_decision != 0 || n_kind < CLAIRIC_N_KIND) {
        throw std::runtime_error("invalid size of the extraction head");
    }

    auto load_norm = [&](llama_clef_head::norm & n, llm_tensor type, int64_t size, int il = -1) {
        n.w = il < 0 ? create_tensor(tn(type, "weight"), {size}, 0) : create_tensor(tn(type, "weight", il), {size}, 0);
        n.b = il < 0 ? create_tensor(tn(type, "bias"),   {size}, 0) : create_tensor(tn(type, "bias",   il), {size}, 0);
    };

    auto load_attn = [&](llama_clef_head::attn & a, llm_tensor q, llm_tensor k, llm_tensor v, llm_tensor o, int il) {
        a.wq = create_tensor(tn(q, "weight", il), {n_embd_h, n_embd_h}, 0);
        a.bq = create_tensor(tn(q, "bias",   il), {n_embd_h}, 0);
        a.wk = create_tensor(tn(k, "weight", il), {n_embd_h, n_embd_h}, 0);
        a.bk = create_tensor(tn(k, "bias",   il), {n_embd_h}, 0);
        a.wv = create_tensor(tn(v, "weight", il), {n_embd_h, n_embd_h}, 0);
        a.bv = create_tensor(tn(v, "bias",   il), {n_embd_h}, 0);
        a.wo = create_tensor(tn(o, "weight", il), {n_embd_h, n_embd_h}, 0);
        a.bo = create_tensor(tn(o, "bias",   il), {n_embd_h}, 0);
    };

    head_layers.resize(n_layer_head);
    for (int il = 0; il < (int) head_layers.size(); ++il) {
        auto & layer = head_layers[il];

        load_norm(layer.self_norm, LLM_TENSOR_DEC_ATTN_NORM, n_embd_h, il);
        load_attn(layer.self_attn, LLM_TENSOR_DEC_ATTN_Q, LLM_TENSOR_DEC_ATTN_K, LLM_TENSOR_DEC_ATTN_V, LLM_TENSOR_DEC_ATTN_OUT, il);

        load_norm(layer.cross_norm, LLM_TENSOR_DEC_CROSS_ATTN_NORM, n_embd_h, il);
        load_attn(layer.cross_attn, LLM_TENSOR_DEC_CROSS_ATTN_Q, LLM_TENSOR_DEC_CROSS_ATTN_K, LLM_TENSOR_DEC_CROSS_ATTN_V, LLM_TENSOR_DEC_CROSS_ATTN_OUT, il);

        load_norm(layer.ffn_norm, LLM_TENSOR_DEC_FFN_NORM, n_embd_h, il);
        layer.ffn_up     = create_tensor(tn(LLM_TENSOR_DEC_FFN_UP,   "weight", il), {n_embd_h, n_ff_h}, 0);
        layer.ffn_up_b   = create_tensor(tn(LLM_TENSOR_DEC_FFN_UP,   "bias",   il), {n_ff_h}, 0);
        layer.ffn_down   = create_tensor(tn(LLM_TENSOR_DEC_FFN_DOWN, "weight", il), {n_ff_h, n_embd_h}, 0);
        layer.ffn_down_b = create_tensor(tn(LLM_TENSOR_DEC_FFN_DOWN, "bias",   il), {n_embd_h}, 0);
    }

    load_norm(hidden_norm, LLM_TENSOR_DECISION_HIDDEN_NORM, n_embd);
    load_norm(query_norm,  LLM_TENSOR_DECISION_QUERY_NORM,  n_embd);
    load_norm(route_norm,  LLM_TENSOR_DEC_OUTPUT_NORM,      n_embd_h);

    proj_memory = create_tensor(tn(LLM_TENSOR_DECISION_PROJ_MEMORY,   "weight"), {n_embd, n_embd_h}, 0);
    proj_query  = create_tensor(tn(LLM_TENSOR_DECISION_PROJ_QUESTION, "weight"), {n_embd, n_embd_h}, 0);
    kind_embd   = create_tensor(tn(LLM_TENSOR_TOKEN_TYPES,            "weight"), {n_embd_h, n_kind}, 0);
    route_out   = create_tensor(tn(LLM_TENSOR_DECISION_ROUTE_OUT,     "weight"), {n_embd_h, n_embd}, 0);
    route_out_b = create_tensor(tn(LLM_TENSOR_DECISION_ROUTE_OUT,     "bias"),   {n_embd}, 0);

    readout         = create_tensor(tn(LLM_TENSOR_DECISION_READOUT,       "weight"), {n_embd, CLAIRIC_N_READOUT}, 0);
    readout_b       = create_tensor(tn(LLM_TENSOR_DECISION_READOUT,       "bias"),   {CLAIRIC_N_READOUT}, 0);
    group_up        = create_tensor(tn(LLM_TENSOR_DECISION_GROUP_UP,      "weight"), {CLAIRIC_N_GROUP_RANK, CLAIRIC_N_GROUP}, 0);
    group_up_b      = create_tensor(tn(LLM_TENSOR_DECISION_GROUP_UP,      "bias"),   {CLAIRIC_N_GROUP}, 0);
    slot            = create_tensor(tn(LLM_TENSOR_DECISION_SLOT,          "weight"), {n_embd, CLAIRIC_N_SLOT}, 0);
    slot_residual   = create_tensor(tn(LLM_TENSOR_DECISION_SLOT_RESIDUAL, "weight"), {n_embd_h, CLAIRIC_N_SLOT}, 0);
    slot_residual_b = create_tensor(tn(LLM_TENSOR_DECISION_SLOT_RESIDUAL, "bias"),   {CLAIRIC_N_SLOT}, 0);
    lexical         = create_tensor(tn(LLM_TENSOR_DECISION_LEXICAL,       "weight"), {n_embd, CLAIRIC_N_SLOT}, 0);

    // the verbatim number copy (number_pointer): all of these or none of them; without
    // them the head behaves like the PR readout, the copy gate never opens
    const auto has_name = [&](const std::string & name) {
        return ml.get_weight(name.c_str()) != nullptr;
    };
    if (has_name(tn(LLM_TENSOR_DECISION_TOKEN_NORM,  "weight").str()) && has_name(tn(LLM_TENSOR_DECISION_TOKEN_NORM,  "bias").str())
            && has_name(tn(LLM_TENSOR_DECISION_SPAN_KEY,    "weight").str()) && has_name(tn(LLM_TENSOR_DECISION_SPAN_KEY,    "bias").str())
            && has_name(tn(LLM_TENSOR_DECISION_COPY_QUERY,  "weight").str()) && has_name(tn(LLM_TENSOR_DECISION_COPY_QUERY,  "bias").str())
            && has_name(tn(LLM_TENSOR_DECISION_COPY_GATE,   "weight").str()) && has_name(tn(LLM_TENSOR_DECISION_COPY_GATE,   "bias").str())
            && has_name(tn(LLM_TENSOR_DECISION_LENGTH_BIAS).str())) {
        load_norm(token_norm, LLM_TENSOR_DECISION_TOKEN_NORM, n_embd);
        span_key     = create_tensor(tn(LLM_TENSOR_DECISION_SPAN_KEY,   "weight"), {n_embd, 2 * CLAIRIC_POINTER_WIDTH}, 0);
        span_key_b   = create_tensor(tn(LLM_TENSOR_DECISION_SPAN_KEY,   "bias"),   {2 * CLAIRIC_POINTER_WIDTH}, 0);
        copy_query   = create_tensor(tn(LLM_TENSOR_DECISION_COPY_QUERY, "weight"), {n_embd, 2 * CLAIRIC_POINTER_WIDTH}, 0);
        copy_query_b = create_tensor(tn(LLM_TENSOR_DECISION_COPY_QUERY, "bias"),   {2 * CLAIRIC_POINTER_WIDTH}, 0);
        copy_gate    = create_tensor(tn(LLM_TENSOR_DECISION_COPY_GATE,  "weight"), {n_embd, 1}, 0);
        copy_gate_b  = create_tensor(tn(LLM_TENSOR_DECISION_COPY_GATE,  "bias"),   {1}, 0);
        length_bias  = create_tensor(tn(LLM_TENSOR_DECISION_LENGTH_BIAS), {LLAMA_EXTRACT_SPAN_WIDTH}, 0);
    }
}

void llama_model_clairic::load_arch_tensors(llama_model_loader & ml) {
    llama_model_qwen35::load_arch_tensors(ml);
    head.load_tensors(ml, *this);
}

std::unique_ptr<llm_graph_context> llama_model_clairic::build_arch_graph(const llm_graph_params & params) const {
    // the head reads the whole prompt in one batch, without memory
    if (params.gtype == LLM_GRAPH_TYPE_ENCODER) {
        return std::make_unique<graph_head>(params);
    }
    return llama_model_qwen35::build_arch_graph(params);
}

llama_model_clairic::graph_head::graph_head(const llm_graph_params & params) : llm_build_qwen35_no_cache(params) {
    ggml_tensor * cur = build_backbone();

    static_cast<const llama_model_clairic &>(*params.model).head.build(*this, cur);

    res->t_embd = cur;
}

// what the head reads, from the spans of the batch
struct clairic_spans {
    struct query {
        int32_t kind; // index of the kind embedding
        int32_t pos;  // last token of the span
    };
    std::vector<query>   queries;
    std::vector<int32_t> span_query; // query index of each span, -1 if not a query
    int32_t start = 0;               // first token of the input text, the keys cover [start, stop)
    int32_t stop  = 0;               // the head reads the tokens before this one
    bool    valid = false;
};

// see llama_batch_ext_set_pool_span_type()
static clairic_spans clairic_get_spans(const llama_ubatch & ubatch) {
    clairic_spans res;

    const auto spans = llama_ubatch_get_spans(ubatch);

    // TODO: support multiple sequences
    bool ok = !spans.empty() && ubatch.n_seqs_unq == 1;
    bool has_input = false;

    for (size_t i = 0; ok && i < spans.size(); i++) {
        const auto & span = spans[i];
        int32_t kind = -1;
        switch (span.type) {
            case LLAMA_POOL_SPAN_TYPE_EXTRACT_INPUT:
                ok = !has_input;
                has_input = true;
                res.start = span.start;
                res.stop  = span.end;
                break;
            // the kinds follow ROUTE_KINDS of the reference, a datetime field has the kind of a time
            case LLAMA_POOL_SPAN_TYPE_EXTRACT_NUMBER:    kind = 2; break;
            case LLAMA_POOL_SPAN_TYPE_EXTRACT_DATE:      kind = 3; break;
            case LLAMA_POOL_SPAN_TYPE_EXTRACT_TIME:      kind = 4; break;
            case LLAMA_POOL_SPAN_TYPE_EXTRACT_ESTIMATE:  kind = 5; break;
            case LLAMA_POOL_SPAN_TYPE_EXTRACT_DATE_LIST: kind = 7; break;
            case LLAMA_POOL_SPAN_TYPE_EXTRACT_DATE_ITEM: kind = 9; break;
            default:
                ok = false;
        }
        if (kind >= 0) {
            // a query comes after the tokens that the head reads
            ok = ok && has_input;
            res.span_query.push_back(res.queries.size());
            res.queries.push_back({ kind, span.end - 1 });
        } else {
            res.span_query.push_back(-1);
        }
    }

    res.valid = ok && has_input && !res.queries.empty();
    if (!res.valid) {
        res.queries.clear();
        res.span_query.assign(spans.size(), -1);
        res.stop = ubatch.n_tokens;
    }
    return res;
}

// indices and masks computed from the spans
class llama_clairic_head::input_extract : public llm_graph_input_i {
public:
    input_extract(const llama_ubatch & ubatch) : n_tokens(ubatch.n_tokens) {
        const auto spans = clairic_get_spans(ubatch);
        n_queries = std::max<size_t>(spans.queries.size(), 1);
        n_state     = spans.stop - spans.start; // the pointer keys cover the input text
        state_start = spans.start;
        n_spans   = std::max<size_t>(spans.span_query.size(), 1);
    }

    void set_input(const llama_ubatch * ubatch) override {
        auto spans = clairic_get_spans(*ubatch);
        GGML_ASSERT(spans.queries.size() <= n_queries && spans.span_query.size() <= n_spans);

        // without usable spans, there is one query that gives a row of NaN
        const float status_data = spans.valid || ubatch->span == nullptr ? 0.0f : NAN;
        ggml_backend_tensor_set(status, &status_data, 0, ggml_nbytes(status));

        spans.queries.resize(n_queries, { 0, 0 });
        spans.span_query.resize(n_spans, -1);

        std::vector<int32_t> pos(n_queries);
        std::vector<int32_t> kind(n_queries);
        for (size_t i = 0; i < n_queries; i++) {
            pos[i]  = spans.queries[i].pos;
            kind[i] = spans.queries[i].kind;
        }
        ggml_backend_tensor_set(query_pos,  pos.data(),  0, ggml_nbytes(query_pos));
        ggml_backend_tensor_set(query_kind, kind.data(), 0, ggml_nbytes(query_kind));

        // the queries read the prompt up to the end of the input text
        std::vector<float> mask(n_tokens * n_queries, -INFINITY);
        for (size_t i = 0; i < n_queries; i++) {
            std::fill(mask.begin() + i * n_tokens, mask.begin() + i * n_tokens + spans.stop, 0.0f);
        }
        ggml_backend_tensor_set(memory_mask, mask.data(), 0, ggml_nbytes(memory_mask));

        // row n_queries is 0, used by the spans that are not a query
        std::vector<int32_t> row(n_spans);
        for (size_t i = 0; i < n_spans; i++) {
            row[i] = spans.span_query[i] < 0 ? n_queries : spans.span_query[i];
        }
        ggml_backend_tensor_set(span_row, row.data(), 0, ggml_nbytes(span_row));
    }

    bool can_reuse(const llm_graph_params & params) override {
        // the values are computed again in set_input(), only the shapes must match
        const input_extract other(params.ubatch);
        return other.n_tokens == n_tokens && other.n_queries == n_queries && other.n_spans == n_spans && other.n_state == n_state && other.state_start == state_start;
    }

    ggml_tensor * query_pos   = nullptr; // I32 [n_queries]
    ggml_tensor * query_kind  = nullptr; // I32 [n_queries]
    ggml_tensor * memory_mask = nullptr; // F32 [n_tokens, n_queries], 0 if the query reads the token, else -inf
    ggml_tensor * span_row    = nullptr; // I32 [n_spans]
    ggml_tensor * status      = nullptr; // F32 [1], added to the rows: 0, or NaN on invalid input

    const int64_t n_tokens;
    int64_t n_state     = 0; // the tokens of the input text, the window of the pointer keys
    int64_t state_start = 0; // the first token of the input text
    size_t n_queries;
    size_t n_spans;
};

// rows [first, first + n) of a [n_rows, n_cols] tensor
static ggml_tensor * clairic_rows(ggml_context * ctx0, ggml_tensor * cur, int64_t first, int64_t n) {
    return ggml_cont(ctx0, ggml_view_2d(ctx0, cur, n, cur->ne[1], cur->nb[1], first * cur->nb[0]));
}

// ref: ClairicHead.forward_lexical in clairic_runtime/model.py of the model repo
void llama_clairic_head::build(const llm_graph_context & ctx, ggml_tensor * hidden) const {
    ggml_context * ctx0 = ctx.ctx0;

    const int64_t n_tokens = hidden->ne[1];

    auto inp_ptr = std::make_unique<input_extract>(ctx.ubatch);
    auto * inp   = inp_ptr.get();
    ctx.res->add_input(std::move(inp_ptr));

    const int64_t n_queries = inp->n_queries;

    inp->query_pos   = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_queries);
    inp->query_kind  = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_queries);
    inp->memory_mask = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_tokens, n_queries);
    inp->span_row    = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, inp->n_spans);
    inp->status      = ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, 1);
    for (ggml_tensor * t : { inp->query_pos, inp->query_kind, inp->memory_mask, inp->span_row, inp->status }) {
        ggml_set_input(t);
    }

    ggml_tensor * tokens = llama_clef_head::build_head_norm(ctx, hidden, hidden_norm);
    ggml_tensor * memory = ctx.build_lora_mm(proj_memory, tokens); // [n_embd_h, n_tokens]

    // one query per field: the hidden state of its query token and its kind
    ggml_tensor * raw   = ggml_get_rows(ctx0, hidden, inp->query_pos); // [n_embd, n_queries]
    ggml_tensor * state = llama_clef_head::build_head_norm(ctx, raw, query_norm);

    ggml_tensor * routed = ctx.build_lora_mm(proj_query, state);
    routed = ggml_add(ctx0, routed, ggml_get_rows(ctx0, kind_embd, inp->query_kind));

    // the queries read each other and the prompt
    for (const auto & layer : head_layers) {
        ggml_tensor * cur = llama_clef_head::build_head_norm(ctx, routed, layer.self_norm);
        routed = ggml_add(ctx0, routed, llama_clef_head::build_head_attn(ctx, cur, cur, layer.self_attn, n_head_decision));

        cur = llama_clef_head::build_head_norm(ctx, routed, layer.cross_norm);
        routed = ggml_add(ctx0, routed, llama_clef_head::build_head_attn(ctx, cur, memory, layer.cross_attn, n_head_decision, inp->memory_mask));

        routed = ggml_add(ctx0, routed, llama_clef_head::build_head_ffn(ctx, routed, layer));
    }
    routed = llama_clef_head::build_head_norm(ctx, routed, route_norm);
    ctx.cb(routed, "extract_routed", -1);

    state = ggml_add(ctx0, state, ggml_add(ctx0, ctx.build_lora_mm(route_out, routed), route_out_b));
    ctx.cb(state, "extract_state", -1);

    // linear readouts of the state
    ggml_tensor * read = ggml_add(ctx0, ctx.build_lora_mm(readout, state), readout_b); // [n_readout, n_queries]

    ggml_tensor * fixed = clairic_rows(ctx0, read, 0, CLAIRIC_N_FIXED);

    ggml_tensor * groups = ggml_gelu_erf(ctx0, clairic_rows(ctx0, read, CLAIRIC_N_FIXED, CLAIRIC_N_GROUP_RANK));
    groups = ggml_add(ctx0, ctx.build_lora_mm(group_up, groups), group_up_b); // [n_group, n_queries]

    // digits, month and sign: read from the hidden state, from its direction and from the routed query
    ggml_tensor * slots = ctx.build_lora_mm(slot, raw);
    slots = ggml_add(ctx0, slots, ctx.build_lora_mm(lexical, ggml_l2_norm(ctx0, raw, 1e-12f)));
    slots = ggml_add(ctx0, slots, ggml_add(ctx0, ctx.build_lora_mm(slot_residual, routed), slot_residual_b)); // [n_slot, n_queries]

    // one row per query, see llama_extract_row
    ggml_tensor * cur = fixed;
    cur = ggml_concat(ctx0, cur, slots,  0);
    cur = ggml_concat(ctx0, cur, groups, 0);

    // the verbatim number copy (number_pointer): the copy gate of every query and the
    // span scores of the tokens that the head reads; without the pointer tensors the gate
    // stays at the reference init logit, which never opens
    if (span_key != nullptr) {
        ggml_tensor * keys = llama_clef_head::build_head_norm(ctx, hidden, token_norm);
        keys = ctx.build_lora_mm(span_key, keys); // [2 * width, n_tokens]
        keys = ggml_view_2d(ctx0, keys, keys->ne[0], inp->n_state, keys->nb[1], inp->state_start * keys->nb[1]);

        ggml_tensor * query = ctx.build_lora_mm(copy_query, state); // [2 * width, n_queries]

        const float scale = 1.0f / std::sqrt(float(CLAIRIC_POINTER_WIDTH));
        auto span = [&](ggml_tensor * q, ggml_tensor * k) {
            ggml_tensor * m = ggml_mul_mat(ctx0, q, k); // [n_queries, n_state]
            return ggml_cont(ctx0, ggml_scale(ctx0, m, scale));
        };
        ggml_tensor * scores = ggml_extract_span_scores(ctx0,
                span(clairic_rows(ctx0, query, 0, CLAIRIC_POINTER_WIDTH),
                     clairic_rows(ctx0, keys,  0, CLAIRIC_POINTER_WIDTH)),
                span(clairic_rows(ctx0, query, CLAIRIC_POINTER_WIDTH, CLAIRIC_POINTER_WIDTH),
                     clairic_rows(ctx0, keys,  CLAIRIC_POINTER_WIDTH, CLAIRIC_POINTER_WIDTH)),
                length_bias);

        ggml_tensor * gate = ggml_add(ctx0, ctx.build_lora_mm(copy_gate, state), copy_gate_b);
        cur = ggml_concat(ctx0, cur, gate, 0);
        cur = ggml_concat(ctx0, cur, clairic_rows(ctx0, scores, 0, 1), 0);
        cur = ggml_concat(ctx0, cur, clairic_rows(ctx0, scores, 1, 1), 0);
    } else {
        ggml_tensor * gate = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 1, n_queries), CLAIRIC_COPY_GATE_INIT);
        ggml_tensor * zero = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 2, n_queries), 0.0f);
        cur = ggml_concat(ctx0, cur, gate, 0);
        cur = ggml_concat(ctx0, cur, zero,  0);
    }
    GGML_ASSERT(cur->ne[0] == LLAMA_EXTRACT_ROW_SIZE);

    // the decode runs where the head runs; PALADIN_EXTRACT_CPU_READOUT=1 keeps the raw rows
    // so that the server can decode them in double, the debug aid of the parity harness
    static const bool cpu_readout = [] {
        const char * env = std::getenv("PALADIN_EXTRACT_CPU_READOUT");
        return env != nullptr && std::atoi(env) != 0;
    }();
    if (!cpu_readout) {
        cur = ggml_extract_row_decode(ctx0, cur); // [GGML_EXTRACT_ROW_DECODE_NROWS, n_queries]
    }

    // one row per span: the readouts of a query, 0 for the other spans; the processed rows
    // are padded to the raw size so that the stride of the rows never changes
    cur = ggml_pad(ctx0, cur, cpu_readout ? 0 : (int) (LLAMA_EXTRACT_ROW_SIZE - GGML_EXTRACT_ROW_DECODE_NROWS), 1, 0, 0);
    cur = ggml_get_rows(ctx0, cur, inp->span_row);
    cur = ggml_add(ctx0, cur, inp->status);
    ctx.cb(cur, "result_extract", -1);

    ctx.res->t_embd_span = cur;

    ggml_build_forward_expand(ctx.gf, cur);
}

//
// the pieces below were in models/clef.cpp upstream: this tree does not serve the clef decision
// model, so the backbone without memory and the head blocks that clairic reuses live here
//

// causal mask by batch order: the tokens of an image share the same position
class llm_graph_input_attn_clef : public llm_graph_input_attn_no_cache {
public:
    using llm_graph_input_attn_no_cache::llm_graph_input_attn_no_cache;

    void set_input(const llama_ubatch * ubatch) override {
        const int64_t n_kv     = self_attn_mask.raw->ne[0];
        const int64_t n_tokens = ubatch->n_tokens;

        const auto fill_mask = [&](auto * data, auto zero, auto ninf) {
            for (int64_t i1 = 0; i1 < n_tokens; ++i1) {
                for (int64_t i0 = 0; i0 < n_kv; ++i0) {
                    const bool visible = i0 <= i1 && ubatch->seq_id[i0][0] == ubatch->seq_id[i1][0];
                    data[i1 * n_kv + i0] = visible ? zero : ninf;
                }
            }
        };

        GGML_ASSERT(ggml_backend_buffer_is_host(self_attn_mask.raw->buffer));
        if (self_attn_mask.raw->type == GGML_TYPE_F16) {
            fill_mask((ggml_fp16_t *) self_attn_mask.raw->data, ggml_fp32_to_fp16(0.0f), ggml_fp32_to_fp16(-INFINITY));
        } else {
            fill_mask((float *) self_attn_mask.raw->data, 0.0f, -INFINITY);
        }
    }
};

// same as build_attn_inp_no_cache(), with a causal mask even if the batch is processed by the encoder path
llm_graph_input_attn_no_cache * llama_clef_head::build_attn_inp_causal(const llm_graph_context & ctx) {
    auto inp = std::make_unique<llm_graph_input_attn_clef>(ctx.hparams, ctx.cparams);

    const auto type_mask = ctx.cparams.flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32;

    inp->self_attn_mask.raw = ggml_new_tensor_4d(ctx.ctx0, type_mask, GGML_PAD(ctx.n_tokens, 256), ctx.n_tokens, 1, 1);
    ggml_set_input(inp->self_attn_mask.raw);
    ctx.cb(inp->self_attn_mask.raw, "self_kq_mask", -1);

    return (llm_graph_input_attn_no_cache *) ctx.res->add_input(std::move(inp));
}

// the backbone is copied from llama_model_qwen35::graph, without the memory module
llm_build_qwen35_no_cache::llm_build_qwen35_no_cache(const llm_graph_params & params) :
    llm_build_delta_net_base(params), model(static_cast<const llama_model_qwen35 &>(*params.model)) {}

ggml_tensor * llm_build_qwen35_no_cache::build_backbone() {
    const int64_t n_embd_head = hparams.n_embd_head_v();

    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    ggml_tensor * cur;
    ggml_tensor * inpL;

    inpL = build_inp_embd(model.tok_embd);

    ggml_tensor * inp_pos = build_inp_pos();

    auto * inp_attn = llama_clef_head::build_attn_inp_causal(*this);

    for (int il = 0; il < n_layer; ++il) {
        ggml_tensor * inpSA = inpL;

        cur = build_norm(inpL, model.layers[il].attn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        if (hparams.is_recr(il)) {
            cur = build_layer_attn_linear(cur, il);
        } else {
            cur = build_layer_attn(inp_attn, cur, inp_pos, il);
        }

        cur = ggml_add(ctx0, cur, inpSA);
        cb(cur, "attn_residual", il);

        ggml_tensor * ffn_residual = cur;

        cur = build_norm(cur, model.layers[il].attn_post_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "attn_post_norm", il);

        cur = build_ffn(cur,
            model.layers[il].ffn_up,   NULL,
            model.layers[il].ffn_gate, NULL,
            model.layers[il].ffn_down, NULL,
            NULL,
            LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(cur, "ffn_out", il);

        cur = ggml_add(ctx0, cur, ffn_residual);
        cb(cur, "l_out", il);

        inpL = cur;
    }

    cur = build_norm(inpL, model.output_norm, nullptr, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);

    return cur;
}

ggml_tensor * llm_build_qwen35_no_cache::build_layer_attn(
        llm_graph_input_attn_no_cache * inp,
        ggml_tensor *                   cur,
        ggml_tensor *                   inp_pos,
        int                             il) {
    const int64_t n_embd_head = hparams.n_embd_head_v();

    // the Q projection outputs query + gate
    auto [Qcur_full, Kcur, Vcur] = build_qkv(model.layers[il], cur,
            n_embd_head * 2, n_head,
            n_embd_head,     n_head_kv,
            n_embd_head,     n_head_kv,
            il, false);

    ggml_tensor * Qcur = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head, 0);

    Qcur = build_norm(Qcur, model.layers[il].attn_q_norm, nullptr, LLM_NORM_RMS, il);
    cb(Qcur, "Qcur_normed", il);

    Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
    Kcur = build_norm(Kcur, model.layers[il].attn_k_norm, nullptr, LLM_NORM_RMS, il);
    cb(Kcur, "Kcur_normed", il);

    ggml_tensor * gate = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head,
        ggml_element_size(Qcur_full) * n_embd_head);

    Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);

    Qcur = build_rope(Qcur, inp_pos, il);
    Kcur = build_rope(Kcur, inp_pos, il);

    const float kq_scale = hparams.f_attention_scale == 0.0f ? 1.0f / sqrtf(float(n_embd_head)) : hparams.f_attention_scale;

    cur = build_attn(inp,
                nullptr, nullptr,
                Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
    cb(cur, "attn_pregate", il);

    // same shape as upstream 79513e8fb on the cached path: the sigmoid reads the
    // strided gate view in place, so the per-head gate is applied without the
    // contiguous copy. cur is [n_embd_head * n_head, n_tokens] out of build_attn;
    // reshape to 3D to broadcast against the view, back to 2D for wo
    cur = ggml_reshape_3d(ctx0, cur, n_embd_head, n_head, n_tokens);
    cur = ggml_mul(ctx0, cur, ggml_sigmoid(ctx0, gate));
    cur = ggml_reshape_2d(ctx0, cur, n_embd_head * n_head, n_tokens);

    cur = build_lora_mm(model.layers[il].wo, cur);
    cb(cur, "attn_output", il);

    return cur;
}

// gated delta net over the whole batch, the conv and recurrent states start from zero and are not kept
ggml_tensor * llm_build_qwen35_no_cache::build_layer_attn_linear(
        ggml_tensor * cur,
        int           il) {
    const auto & layer = model.layers[il];

    const int64_t d_inner     = hparams.ssm_d_inner;
    const int64_t head_k_dim  = hparams.ssm_d_state;
    const int64_t num_k_heads = hparams.ssm_n_group;
    const int64_t num_v_heads = hparams.ssm_dt_rank;
    const int64_t head_v_dim  = d_inner / num_v_heads;
    const int64_t n_seqs      = 1;

    // the projections of a layer can be stored fused, see llama_model_qwen35::load_arch_tensors()
    ggml_tensor * qkv_mixed;
    ggml_tensor * z;
    if (layer.wqkv_z) {
        ggml_tensor * qkvz = build_lora_mm(layer.wqkv_z, cur);

        const int64_t n_z   = hparams.ssm_d_state * hparams.ssm_dt_rank;
        const int64_t n_qkv = qkvz->ne[0] - n_z;

        qkv_mixed = ggml_cont(ctx0, ggml_view_2d(ctx0, qkvz, n_qkv, n_tokens, qkvz->nb[1], 0));
        z         = ggml_cont(ctx0, ggml_view_2d(ctx0, qkvz, n_z,   n_tokens, qkvz->nb[1], ggml_row_size(qkvz->type, n_qkv)));
    } else {
        qkv_mixed = build_lora_mm(layer.wqkv, cur);
        z         = build_lora_mm(layer.wqkv_gate, cur);
    }
    qkv_mixed = ggml_reshape_3d(ctx0, qkv_mixed, qkv_mixed->ne[0], n_tokens, n_seqs);

    ggml_tensor * beta;
    ggml_tensor * alpha;
    if (layer.ssm_beta_alpha_cat) {
        ggml_tensor * ba = build_lora_mm(layer.ssm_beta_alpha_cat, cur);

        beta  = ggml_cont(ctx0, ggml_view_2d(ctx0, ba, num_v_heads, n_tokens, ba->nb[1], 0));
        alpha = ggml_cont(ctx0, ggml_view_2d(ctx0, ba, num_v_heads, n_tokens, ba->nb[1], ggml_row_size(ba->type, num_v_heads)));
    } else {
        beta  = build_lora_mm(layer.ssm_beta, cur);
        alpha = build_lora_mm(layer.ssm_alpha, cur);
    }
    beta = ggml_reshape_4d(ctx0, beta, 1, num_v_heads, n_tokens, n_seqs);
    beta = ggml_sigmoid(ctx0, beta);

    alpha = ggml_reshape_3d(ctx0, alpha, num_v_heads, n_tokens, n_seqs);

    ggml_tensor * gate = ggml_softplus(ctx0, ggml_add(ctx0, alpha, layer.ssm_dt));
    gate = ggml_mul(ctx0, gate, layer.ssm_a);
    gate = ggml_reshape_4d(ctx0, gate, 1, num_v_heads, n_tokens, n_seqs);

    const int64_t conv_kernel_size = layer.ssm_conv1d->ne[0];
    const int64_t conv_channels    = d_inner + 2 * num_k_heads * head_k_dim;

    ggml_tensor * conv_states = ggml_fill(ctx0, ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, conv_kernel_size - 1, conv_channels, n_seqs), 0.0f);
    ggml_tensor * conv_input  = ggml_concat(ctx0, conv_states, ggml_transpose(ctx0, qkv_mixed), 0);

    ggml_tensor * conv_out = ggml_silu(ctx0, ggml_ssm_conv(ctx0, conv_input, layer.ssm_conv1d));
    cb(conv_out, "conv_output_silu", il);

    const int64_t qkv_dim = head_k_dim * num_k_heads * 2 + head_v_dim * num_v_heads;
    const int64_t nb1_qkv = ggml_row_size(conv_out->type, qkv_dim);

    ggml_tensor * q_conv = ggml_view_4d(ctx0, conv_out, head_k_dim, num_k_heads, n_tokens, n_seqs,
            ggml_row_size(conv_out->type, head_k_dim), nb1_qkv, nb1_qkv * n_tokens,
            0);
    ggml_tensor * k_conv = ggml_view_4d(ctx0, conv_out, head_k_dim, num_k_heads, n_tokens, n_seqs,
            ggml_row_size(conv_out->type, head_k_dim), nb1_qkv, nb1_qkv * n_tokens,
            head_k_dim * num_k_heads * ggml_element_size(conv_out));
    ggml_tensor * v_conv = ggml_view_4d(ctx0, conv_out, head_v_dim, num_v_heads, n_tokens, n_seqs,
            ggml_row_size(conv_out->type, head_v_dim), nb1_qkv, nb1_qkv * n_tokens,
            ggml_row_size(conv_out->type, 2 * head_k_dim * num_k_heads));

    q_conv = build_gdn_l2_norm(ctx0, q_conv, hparams.f_norm_rms_eps);
    k_conv = build_gdn_l2_norm(ctx0, k_conv, hparams.f_norm_rms_eps);

    ggml_tensor * state = ggml_fill(ctx0, ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, head_v_dim, head_v_dim, num_v_heads, n_seqs), 0.0f);

    ggml_tensor * output = build_delta_net(q_conv, k_conv, v_conv, gate, beta, state).first;
    cb(output, "attn_output", il);

    // gated normalization
    ggml_tensor * z_4d = ggml_reshape_4d(ctx0, z, head_v_dim, num_v_heads, n_tokens, n_seqs);
    output = build_norm(output, layer.ssm_norm, nullptr, LLM_NORM_RMS, il);
    output = ggml_mul(ctx0, output, ggml_silu(ctx0, z_4d));

    output = ggml_reshape_3d(ctx0, output, head_v_dim * num_v_heads, n_tokens, n_seqs);

    cur = build_lora_mm(layer.ssm_out, output);
    cb(cur, "linear_attn_out", il);

    return ggml_reshape_2d(ctx0, cur, n_embd, n_tokens);
}

ggml_tensor * llama_clef_head::build_head_norm(const llm_graph_context & ctx, ggml_tensor * cur, const norm & n) {
    return ctx.build_norm(cur, n.w, n.b, LLM_NORM, -1);
}

// q: [n_embd_h, n_q], kv: [n_embd_h, n_kv], kq_mask: [n_kv, n_q] or null
ggml_tensor * llama_clef_head::build_head_attn(const llm_graph_context & ctx, ggml_tensor * q, ggml_tensor * kv, const attn & a, int64_t n_head_h, ggml_tensor * kq_mask) {
    ggml_context * ctx0 = ctx.ctx0;

    const int64_t n_embd_h = q->ne[0];
    const int64_t d_head   = n_embd_h / n_head_h;
    const int64_t n_q      = q->ne[1];
    const int64_t n_kv     = kv->ne[1];

    ggml_tensor * Qcur = ggml_add(ctx0, ctx.build_lora_mm(a.wq, q), a.bq);
    ggml_tensor * Kcur = ggml_add(ctx0, ctx.build_lora_mm(a.wk, kv), a.bk);
    ggml_tensor * Vcur = ggml_add(ctx0, ctx.build_lora_mm(a.wv, kv), a.bv);

    Qcur = ggml_permute(ctx0, ggml_reshape_3d(ctx0, Qcur, d_head, n_head_h, n_q),  0, 2, 1, 3); // [d_head, n_q,  n_head]
    Kcur = ggml_permute(ctx0, ggml_reshape_3d(ctx0, Kcur, d_head, n_head_h, n_kv), 0, 2, 1, 3); // [d_head, n_kv, n_head]
    Vcur = ggml_permute(ctx0, ggml_reshape_3d(ctx0, Vcur, d_head, n_head_h, n_kv), 1, 2, 0, 3); // [n_kv, d_head, n_head]
    Vcur = ggml_cont(ctx0, Vcur);

    ggml_tensor * kq = ggml_mul_mat(ctx0, Kcur, Qcur); // [n_kv, n_q, n_head]
    kq = ggml_soft_max_ext(ctx0, kq, kq_mask, 1.0f / sqrtf(float(d_head)), 0.0f);

    ggml_tensor * cur = ggml_mul_mat(ctx0, Vcur, kq); // [d_head, n_q, n_head]
    cur = ggml_cont_2d(ctx0, ggml_permute(ctx0, cur, 0, 2, 1, 3), n_embd_h, n_q);

    return ggml_add(ctx0, ctx.build_lora_mm(a.wo, cur), a.bo);
}

ggml_tensor * llama_clef_head::build_head_ffn(const llm_graph_context & ctx, ggml_tensor * cur, const head_layer & layer) {
    ggml_context * ctx0 = ctx.ctx0;

    cur = build_head_norm(ctx, cur, layer.ffn_norm);
    cur = ggml_add(ctx0, ctx.build_lora_mm(layer.ffn_up, cur), layer.ffn_up_b);
    cur = ggml_gelu_erf(ctx0, cur);
    return ggml_add(ctx0, ctx.build_lora_mm(layer.ffn_down, cur), layer.ffn_down_b);
}