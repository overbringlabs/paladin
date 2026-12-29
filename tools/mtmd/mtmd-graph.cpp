#include "mtmd-graph.h"
#include "models/models.h"

#include "ggml.h"
#include "ggml-cpp.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

mtmd_graph::mtmd_graph(mtmd_subcontext * ctx, const mtmd_image_f32 & img) :
        model(ctx->model),
        hparams(model.hparams),
        proj_type(ctx->model.proj_type),
        img(img),
        patch_size(hparams.patch_size),
        n_patches_x(img.nx() / patch_size),
        n_patches_y(img.ny() / patch_size),
        n_patches(n_patches_x * n_patches_y),
        n_embd(hparams.n_embd),
        n_head(hparams.n_head),
        n_head_kv(hparams.n_head_kv),
        d_head(hparams.n_embd_head > 0 ? hparams.n_embd_head : (n_head > 0 ? n_embd / n_head : 0)),
        n_layer(hparams.n_layer),
        n_mmproj_embd(ctx->model.n_mmproj_embd()),
        eps(hparams.eps),
        kq_scale(d_head > 0 ? 1.0f / sqrtf((float) d_head) : 0.0f),
        flash_attn_type(ctx->flash_attn_type) {
    ggml_init_params params = {
        ctx->buf_compute_meta.size(),
        ctx->buf_compute_meta.data(),
        true,
    };
    ctx0_ptr.reset(ggml_init(params));
    ctx0 = ctx0_ptr.get();
    gf = ggml_new_graph_custom(ctx0, ctx->max_nodes, false);
}

mtmd_graph::mtmd_graph(const mtmd_graph & parent) :
        model(parent.model),
        hparams(parent.hparams),
        proj_type(parent.proj_type),
        img(parent.img),
        img_batch(parent.img_batch),
        patch_size(parent.patch_size),
        n_patches_x(parent.n_patches_x),
        n_patches_y(parent.n_patches_y),
        n_patches(parent.n_patches),
        n_embd(parent.n_embd),
        n_head(parent.n_head),
        n_head_kv(parent.n_head_kv),
        d_head(parent.d_head),
        n_layer(parent.n_layer),
        n_mmproj_embd(parent.n_mmproj_embd),
        eps(parent.eps),
        kq_scale(parent.kq_scale),
        flash_attn_type(parent.flash_attn_type) {
    n_batch = parent.n_batch;
    ctx0 = parent.ctx0;
    gf = parent.gf;
}

ggml_tensor * mtmd_graph::build_mm(ggml_tensor * w, ggml_tensor * x) const {
    return ggml_mul_mat(ctx0, w, x);
}

void mtmd_graph::cb(ggml_tensor * cur, const char * name, int il) const {
    if (il >= 0) {
        ggml_format_name(cur, "%s-%d", name, il);
    } else {
        ggml_set_name(cur, name);
    }
}

ggml_tensor * mtmd_graph::resize_position_embeddings(uint32_t interpolation_mode) {
    ggml_tensor * pos_embd = model.position_embeddings;
    const int height = img.ny() / patch_size;
    const int width = img.nx() / patch_size;
    const int n_per_side = (int) std::sqrt(pos_embd->ne[1]);
    GGML_ASSERT(pos_embd);
    if (height == n_per_side && width == n_per_side) {
        return pos_embd;
    }
    pos_embd = ggml_reshape_3d(ctx0, pos_embd, n_embd, n_per_side, n_per_side);
    pos_embd = ggml_permute(ctx0, pos_embd, 2, 0, 1, 3);
    pos_embd = ggml_interpolate(ctx0, pos_embd, width, height, n_embd, 1, interpolation_mode);
    pos_embd = ggml_permute(ctx0, pos_embd, 1, 2, 0, 3);
    pos_embd = ggml_cont_2d(ctx0, pos_embd, n_embd, width * height);
    return pos_embd;
}

ggml_tensor * mtmd_graph::build_inp_raw(int channels) {
    ggml_tensor * inp_raw = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, img.nx(), img.ny(), channels, n_batch);
    ggml_set_name(inp_raw, "inp_raw");
    ggml_set_input(inp_raw);
    return inp_raw;
}

ggml_tensor * mtmd_graph::build_inp_temporal_merge() {
    ggml_tensor * inp_raw = build_inp_raw();
    GGML_ASSERT(img.nx() % (patch_size * 2) == 0);
    GGML_ASSERT(img.ny() % (patch_size * 2) == 0);
    const size_t nb1 = ggml_row_size(inp_raw->type, img.nx());
    const size_t nb2 = ggml_row_size(inp_raw->type, img.nx() * img.ny());
    if (n_batch == 1) {
        return ggml_add(ctx0,
            ggml_conv_2d(ctx0, model.patch_embeddings_0, inp_raw, patch_size, patch_size, 0, 0, 1, 1),
            ggml_conv_2d(ctx0, model.patch_embeddings_1, inp_raw, patch_size, patch_size, 0, 0, 1, 1));
    }
    if (n_batch == 2) {
        ggml_tensor * inp_0 = ggml_view_3d(ctx0, inp_raw, img.nx(), img.ny(), 3, nb1, nb2, 0);
        ggml_tensor * inp_1 = ggml_view_3d(ctx0, inp_raw, img.nx(), img.ny(), 3, nb1, nb2, nb2 * 3);
        return ggml_add(ctx0,
            ggml_conv_2d(ctx0, model.patch_embeddings_0, inp_0, patch_size, patch_size, 0, 0, 1, 1),
            ggml_conv_2d(ctx0, model.patch_embeddings_1, inp_1, patch_size, patch_size, 0, 0, 1, 1));
    }
    GGML_ABORT("n_batch > 2 is not supported");
}

ggml_tensor * mtmd_graph::build_norm(ggml_tensor * cur, ggml_tensor * mw, ggml_tensor * mb,
                                     norm_type type, float norm_eps, int il) const {
    cur = type == NORM_TYPE_RMS ? ggml_rms_norm(ctx0, cur, norm_eps) : ggml_norm(ctx0, cur, norm_eps);
    if (mw) {
        cur = ggml_mul(ctx0, cur, mw);
        cb(cur, "norm_w", il);
    }
    if (mb) {
        cur = ggml_add(ctx0, cur, mb);
        cb(cur, "norm_b", il);
    }
    return cur;
}

ggml_tensor * mtmd_graph::build_ffn(ggml_tensor * cur, ggml_tensor * up, ggml_tensor * up_b,
                                    ggml_tensor * gate, ggml_tensor * gate_b,
                                    ggml_tensor * down, ggml_tensor * down_b,
                                    ffn_op_type type_op, int il) const {
    ggml_tensor * tmp = up ? build_mm(up, cur) : cur;
    cb(tmp, "ffn_up", il);
    if (up_b) {
        tmp = ggml_add(ctx0, tmp, up_b);
        cb(tmp, "ffn_up_b", il);
    }
    if (gate) {
        cur = build_mm(gate, cur);
        cb(cur, "ffn_gate", il);
        if (gate_b) {
            cur = ggml_add(ctx0, cur, gate_b);
            cb(cur, "ffn_gate_b", il);
        }
    } else {
        cur = tmp;
    }

    switch (type_op) {
        case FFN_SILU:
            if (gate) {
                cur = hparams.swiglu_clamp > 0.0f
                    ? ggml_swiglu_clamp(ctx0, cur, tmp, hparams.swiglu_clamp)
                    : ggml_swiglu_split(ctx0, cur, tmp);
                cb(cur, "ffn_swiglu", il);
            } else {
                cur = ggml_silu(ctx0, cur);
                cb(cur, "ffn_silu", il);
            }
            break;
        case FFN_GELU:
            if (gate) {
                cur = ggml_geglu_split(ctx0, cur, tmp);
                cb(cur, "ffn_geglu", il);
            } else {
                cur = ggml_gelu(ctx0, cur);
                cb(cur, "ffn_gelu", il);
            }
            break;
        case FFN_GELU_ERF:
            if (gate) {
                cur = ggml_geglu_erf_split(ctx0, cur, tmp);
                cb(cur, "ffn_geglu_erf", il);
            } else {
                cur = ggml_gelu_erf(ctx0, cur);
                cb(cur, "ffn_gelu_erf", il);
            }
            break;
        case FFN_GELU_QUICK:
            if (gate) {
                cur = ggml_geglu_quick_split(ctx0, cur, tmp);
                cb(cur, "ffn_geglu_quick", il);
            } else {
                cur = ggml_gelu_quick(ctx0, cur);
                cb(cur, "ffn_gelu_quick", il);
            }
            break;
        case FFN_RELU_SQR:
            cur = ggml_sqr(ctx0, ggml_relu(ctx0, cur));
            cb(cur, "ffn_relu_sqr", il);
            break;
    }
    if (down) {
        cur = build_mm(down, cur);
        cb(cur, "ffn_down", il);
    }
    if (down_b) {
        cur = ggml_add(ctx0, cur, down_b);
    }
    return cur;
}

ggml_tensor * mtmd_graph::build_attn(ggml_tensor * wo, ggml_tensor * wo_b,
                                     ggml_tensor * q_cur, ggml_tensor * k_cur, ggml_tensor * v_cur,
                                     ggml_tensor * kq_mask, float kq_scale, int il,
                                     ggml_tensor * sinks) const {
    ggml_build_forward_order(gf, q_cur);
    ggml_build_forward_order(gf, k_cur);
    ggml_build_forward_order(gf, v_cur);

    ggml_tensor * q = ggml_permute(ctx0, q_cur, 0, 2, 1, 3);
    ggml_tensor * k = ggml_permute(ctx0, k_cur, 0, 2, 1, 3);
    ggml_tensor * cur;
    if (flash_attn_type == MTMD_FLASH_ATTN_TYPE_ENABLED) {
        ggml_tensor * v = ggml_permute(ctx0, v_cur, 0, 2, 1, 3);
        k = ggml_cast(ctx0, k, GGML_TYPE_F16);
        v = ggml_cast(ctx0, v, GGML_TYPE_F16);
        GGML_ASSERT(!kq_mask || kq_mask->type == GGML_TYPE_F16);
        cur = ggml_flash_attn_ext(ctx0, q, k, v, kq_mask, kq_scale, 0.0f, 0.0f);
        ggml_prec_set_acc(cur, GGML_PREC_F32);
        if (sinks) {
            ggml_flash_attn_ext_set_sinks(cur, sinks);
        }
        cur = ggml_reshape_2d(ctx0, cur, cur->ne[0] * cur->ne[1], cur->ne[2] * cur->ne[3]);
    } else {
        ggml_tensor * v = ggml_cont(ctx0, ggml_permute(ctx0, v_cur, 1, 2, 0, 3));
        ggml_tensor * kq = ggml_mul_mat(ctx0, k, q);
        kq = ggml_soft_max_ext(ctx0, kq, kq_mask, kq_scale, 0.0f);
        if (sinks) {
            ggml_soft_max_add_sinks(kq, sinks);
        }
        ggml_tensor * kqv = ggml_mul_mat(ctx0, v, kq);
        cur = ggml_cont_2d(ctx0, ggml_permute(ctx0, kqv, 0, 2, 1, 3), kqv->ne[0] * kqv->ne[1], kqv->ne[2] * kqv->ne[3]);
    }
    cb(cur, "kqv_out", il);
    if (wo) {
        cur = build_mm(wo, cur);
    }
    if (wo_b) {
        cur = ggml_add(ctx0, cur, wo_b);
    }
    return cur;
}

std::unique_ptr<mtmd_graph> mtmd_get_graph_builder(mtmd_subcontext * ctx, const mtmd_image_f32_batch & imgs,
                                                   const mtmd_subctx_encode_params *) {
    if (ctx->model.proj_type != PROJECTOR_TYPE_QWEN3VL) {
        GGML_ABORT("paladin supports only the clairic-flash qwen3vl_merger projector");
    }
    auto builder = std::make_unique<mtmd_graph_qwen3vl>(ctx, imgs.entries[0]);
    builder->img_batch = &imgs;
    builder->n_batch = imgs.entries.size();
    return builder;
}
