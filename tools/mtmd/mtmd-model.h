#pragma once

#include "ggml.h"
#include "ggml-backend.h"
#include "mtmd-impl.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <map>
#include <unordered_set>
#include <vector>

enum mtmd_modality {
    MTMD_MODALITY_VISION,
};

enum ffn_op_type {
    FFN_GELU,
    FFN_GELU_ERF,
    FFN_SILU,
    FFN_GELU_QUICK,
    FFN_RELU_SQR,
};

enum norm_type {
    NORM_TYPE_NORMAL,
    NORM_TYPE_RMS,
};

enum resize_algo {
    RESIZE_ALGO_BILINEAR,
    RESIZE_ALGO_BICUBIC,
    RESIZE_ALGO_LANCZOS,
    RESIZE_ALGO_FLAG_TORCH = 1 << 8,
};

enum pad_style {
    PAD_NONE,
    PAD_CEIL,
    PAD_NEAREST,
};

struct mtmd_hparams {
    int32_t image_size = 0;
    int32_t patch_size = 0;
    int32_t n_embd = 0;
    int32_t n_ff = 0;
    int32_t projection_dim = 0;
    int32_t n_head = 0;
    int32_t n_head_kv = 0;
    int32_t n_embd_head = 0;
    int32_t n_layer = 0;
    int32_t n_merge = 1;

    int32_t image_longest_edge = 0;
    int32_t image_min_pixels = -1;
    int32_t image_max_pixels = -1;
    resize_algo image_resize_algo = RESIZE_ALGO_BICUBIC;
    pad_style image_resize_pad = PAD_CEIL;
    bool image_round_half_even = false;
    std::array<uint8_t, 3> image_pad_color = {0, 0, 0};
    float image_mean[3] = {0.0f, 0.0f, 0.0f};
    float image_std[3]  = {1.0f, 1.0f, 1.0f};

    int32_t warmup_image_size = 0;
    ffn_op_type ffn_op = FFN_GELU;
    float eps = 1e-6f;
    float swiglu_clamp = 0.0f;
    std::vector<int32_t> feature_layers;
    int32_t n_wa_pattern = 0;

    int32_t custom_image_min_tokens = -1;
    int32_t custom_image_max_tokens = -1;
    int32_t model_image_max_tokens = -1;

    void set_limit_image_tokens(int n_tokens_min, int n_tokens_max) {
        const int patch_area = patch_size * patch_size * n_merge * n_merge;
        image_min_pixels = (custom_image_min_tokens > 0 ? custom_image_min_tokens : n_tokens_min) * patch_area;
        image_max_pixels = (custom_image_max_tokens > 0 ? custom_image_max_tokens : n_tokens_max) * patch_area;
        warmup_image_size = static_cast<int>(std::sqrt(image_max_pixels));
    }

    void set_default_max_tokens(int n_tokens) {
        GGML_ASSERT(n_tokens > 0);
        const int merge = std::max(1, n_merge);
        const int patch_area = patch_size * patch_size * merge * merge;
        if (custom_image_max_tokens <= 0 && (image_max_pixels <= 0 || image_max_pixels > n_tokens * patch_area)) {
            if (image_max_pixels > 0) {
                model_image_max_tokens = image_max_pixels / patch_area;
            }
            image_max_pixels = n_tokens * patch_area;
        }
        image_min_pixels = std::min(image_min_pixels, image_max_pixels);
        const int n_max_tokens = image_max_pixels > 0 ? image_max_pixels / patch_area : n_tokens;
        const int n_tok_per_side = static_cast<int>(std::ceil(std::sqrt(static_cast<double>(n_max_tokens))));
        warmup_image_size = n_tok_per_side * patch_size * merge;
    }

    bool is_feature_layer(int32_t layer) const {
        return std::find(feature_layers.begin(), feature_layers.end(), layer) != feature_layers.end();
    }
};

struct mtmd_layer {
    ggml_tensor * ln_1_w = nullptr;
    ggml_tensor * ln_1_b = nullptr;
    ggml_tensor * k_w = nullptr;
    ggml_tensor * k_b = nullptr;
    ggml_tensor * q_w = nullptr;
    ggml_tensor * q_b = nullptr;
    ggml_tensor * v_w = nullptr;
    ggml_tensor * v_b = nullptr;
    ggml_tensor * qkv_w = nullptr;
    ggml_tensor * qkv_b = nullptr;
    ggml_tensor * o_w = nullptr;
    ggml_tensor * o_b = nullptr;
    ggml_tensor * k_norm = nullptr;
    ggml_tensor * q_norm = nullptr;
    ggml_tensor * k_norm_b = nullptr;
    ggml_tensor * q_norm_b = nullptr;
    ggml_tensor * ff_up_w = nullptr;
    ggml_tensor * ff_up_b = nullptr;
    ggml_tensor * ff_gate_w = nullptr;
    ggml_tensor * ff_gate_b = nullptr;
    ggml_tensor * ff_down_w = nullptr;
    ggml_tensor * ff_down_b = nullptr;
    ggml_tensor * ln_2_w = nullptr;
    ggml_tensor * ln_2_b = nullptr;

    ggml_tensor * deepstack_norm_w = nullptr;
    ggml_tensor * deepstack_norm_b = nullptr;
    ggml_tensor * deepstack_fc1_w = nullptr;
    ggml_tensor * deepstack_fc1_b = nullptr;
    ggml_tensor * deepstack_fc2_w = nullptr;
    ggml_tensor * deepstack_fc2_b = nullptr;

    bool has_deepstack() const {
        return deepstack_fc1_w != nullptr;
    }
};

struct mtmd_model {
    mtmd_modality modality = MTMD_MODALITY_VISION;
    projector_type proj_type = PROJECTOR_TYPE_QWEN3VL;
    mtmd_hparams hparams;

    int max_nodes = 8192;
    bool flash_attn_auto = true;

    ggml_context_ptr ctx_data;
    ggml_backend_buffer_ptr buf;
    std::map<ggml_backend_dev_t, size_t> mem_weights;

    ggml_tensor * class_embedding = nullptr;
    ggml_tensor * patch_embeddings_0 = nullptr;
    ggml_tensor * patch_embeddings_1 = nullptr;
    ggml_tensor * patch_bias = nullptr;
    ggml_tensor * position_embeddings = nullptr;
    ggml_tensor * pre_ln_w = nullptr;
    ggml_tensor * pre_ln_b = nullptr;
    std::vector<mtmd_layer> layers;
    int32_t n_deepstack_layers = 0;
    ggml_tensor * post_ln_w = nullptr;
    ggml_tensor * post_ln_b = nullptr;
    ggml_tensor * mm_0_w = nullptr;
    ggml_tensor * mm_0_b = nullptr;
    ggml_tensor * mm_1_w = nullptr;
    ggml_tensor * mm_1_b = nullptr;

    int n_mmproj_embd() const;
    int n_output_tokens(const mtmd_image_f32 * img) const;
    int n_output_tokens_x(const mtmd_image_f32 * img) const;
    int n_output_tokens_y(const mtmd_image_f32 * img) const;
    int image_max_tokens() const;
    int n_temporal_merge() const;
};

struct mtmd_model_params {
    int32_t image_min_tokens = -1;
    int32_t image_max_tokens = -1;
    bool no_alloc = false;
    mtmd_progress_callback progress_callback = nullptr;
    void * progress_callback_user_data = nullptr;
};

struct mtmd_models {
    std::unique_ptr<mtmd_model> v;
};

mtmd_models mtmd_model_load(const char * fname, const mtmd_model_params & params, ggml_backend_buffer_type_t buft);

struct mtmd_model_caps {
    bool has_vision;
};

mtmd_model_caps mtmd_model_get_caps(const char * fname);
