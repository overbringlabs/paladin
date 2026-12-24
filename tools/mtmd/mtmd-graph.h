#pragma once

#include "ggml.h"
#include "ggml-cpp.h"
#include "mtmd-subcontext.h"
#include "mtmd-impl.h"
#include "mtmd-model.h"

#include <functional>
#include <vector>

#define DEFAULT_INTERPOLATION_MODE (GGML_SCALE_MODE_BILINEAR | GGML_SCALE_FLAG_ANTIALIAS)

struct mtmd_graph {
    const mtmd_model & model;
    const mtmd_hparams & hparams;
    projector_type proj_type;

    const mtmd_image_f32 & img;
    const mtmd_image_f32_batch * img_batch = nullptr;

    const int patch_size;
    const int n_patches_x;
    const int n_patches_y;
    const int n_patches;
    const int n_embd;
    const int n_head;
    const int n_head_kv;
    const int d_head;
    const int n_layer;
    const int n_mmproj_embd;
    const float eps;
    float kq_scale;
    const mtmd_flash_attn_type flash_attn_type;

    int n_batch = 1;

    ggml_context_ptr ctx0_ptr;
    ggml_context * ctx0;
    ggml_cgraph * gf;

    mtmd_graph(mtmd_subcontext * ctx, const mtmd_image_f32 & img);
    mtmd_graph(const mtmd_graph & parent);

    virtual ~mtmd_graph() = default;
    virtual ggml_cgraph * build() = 0;
    virtual ggml_tensor * build_mm(ggml_tensor * w, ggml_tensor * x) const;
    virtual bool support_batch() const { return false; }

    void cb(ggml_tensor * cur0, const char * name, int il) const;

    const mtmd_image_f32 & get_img(size_t idx) const {
        GGML_ASSERT(img_batch);
        GGML_ASSERT(idx < img_batch->entries.size());
        return img_batch->entries[idx];
    }

    ggml_tensor * resize_position_embeddings(uint32_t interpolation_mode = DEFAULT_INTERPOLATION_MODE);
    ggml_tensor * build_inp_raw(int channels = 3);
    ggml_tensor * build_inp_temporal_merge();
    ggml_tensor * build_norm(ggml_tensor * cur, ggml_tensor * mw, ggml_tensor * mb,
                             norm_type type, float norm_eps, int il) const;
    ggml_tensor * build_ffn(ggml_tensor * cur, ggml_tensor * up, ggml_tensor * up_b,
                            ggml_tensor * gate, ggml_tensor * gate_b,
                            ggml_tensor * down, ggml_tensor * down_b,
                            ffn_op_type type_op, int il) const;
    ggml_tensor * build_attn(ggml_tensor * wo, ggml_tensor * wo_b,
                             ggml_tensor * q_cur, ggml_tensor * k_cur, ggml_tensor * v_cur,
                             ggml_tensor * kq_mask, float kq_scale, int il,
                             ggml_tensor * sinks = nullptr) const;
};

static inline std::string get_attn_mask_name(int idx) {
    return idx == 0 ? "attn_mask" : "attn_mask_" + std::to_string(idx);
}

std::unique_ptr<mtmd_graph> mtmd_get_graph_builder(mtmd_subcontext * ctx, const mtmd_image_f32_batch & imgs,
                                                   const mtmd_subctx_encode_params * params = nullptr);
