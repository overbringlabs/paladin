#include "mtmd-impl.h"
#include "mtmd-model.h"

#include "ggml.h"
#include "ggml-cpp.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <cinttypes>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <stdexcept>
#include <unordered_set>
#include <vector>

struct mtmd_model_loader {
    ggml_context_ptr ctx_meta;
    gguf_context_ptr ctx_gguf;
    std::string fname;
    size_t model_size = 0;
    bool has_vision = false;
    mtmd_progress_callback progress_callback = nullptr;
    void * progress_callback_user_data = nullptr;

    mtmd_model_loader(const char * fname, bool skip_tensors,
                      mtmd_progress_callback progress_cb, void * progress_user_data)
        : fname(fname), progress_callback(progress_cb), progress_callback_user_data(progress_user_data) {
        ggml_context * meta = nullptr;
        gguf_init_params params = { true, &meta };
        ctx_gguf = gguf_context_ptr(gguf_init_from_file(fname, params));
        if (!ctx_gguf) {
            throw std::runtime_error(mtmd_format("%s: failed to load mmproj model from %s\n", __func__, fname));
        }
        ctx_meta.reset(meta);
        get_bool(KEY_HAS_VISION_ENC, has_vision, false);
        if (!has_vision) {
            throw std::runtime_error("paladin requires a vision projector for clairic-flash");
        }
        if (!skip_tensors) {
            for (int i = 0; i < gguf_get_n_tensors(ctx_gguf.get()); ++i) {
                ggml_tensor * cur = ggml_get_tensor(meta, gguf_get_tensor_name(ctx_gguf.get(), i));
                model_size += ggml_nbytes(cur);
            }
        }
    }

    void load_hparams(mtmd_model & model) {
        auto & h = model.hparams;
        std::string proj_type;
        get_string(KEY_PROJ_TYPE, proj_type);
        if (proj_type.empty()) {
            get_string(KEY_VISION_PROJ_TYPE, proj_type);
        }
        if (proj_type != "qwen3vl_merger") {
            throw std::runtime_error(mtmd_format("paladin supports only qwen3vl_merger, got '%s'\n", proj_type.c_str()));
        }
        model.proj_type = PROJECTOR_TYPE_QWEN3VL;

        get_u32(mtmd_format(KEY_N_EMBD, "vision"), h.n_embd);
        get_u32(mtmd_format(KEY_N_HEAD, "vision"), h.n_head);
        get_u32(mtmd_format(KEY_N_EMBD_HEAD, "vision"), h.n_embd_head, false);
        get_u32(mtmd_format(KEY_N_FF, "vision"), h.n_ff);
        get_u32(mtmd_format(KEY_N_BLOCK, "vision"), h.n_layer);
        get_u32(mtmd_format(KEY_PROJ_DIM, "vision"), h.projection_dim);
        get_f32(mtmd_format(KEY_LAYER_NORM_EPS, "vision"), h.eps);
        h.n_head_kv = h.n_head;
        get_u32(mtmd_format(KEY_N_HEAD_KV, "vision"), h.n_head_kv, false);
        get_u32(KEY_IMAGE_SIZE, h.image_size);
        get_u32(KEY_PATCH_SIZE, h.patch_size);
        get_arr_int(mtmd_format(KEY_FEATURE_LAYERS, "vision"), h.feature_layers, false);

        std::vector<float> mean, std;
        get_arr_f32(KEY_IMAGE_MEAN, mean);
        get_arr_f32(KEY_IMAGE_STD, std);
        if (mean.size() < 3 || std.size() < 3) {
            throw std::runtime_error("image_mean/image_std must have at least 3 elements");
        }
        for (int i = 0; i < 3; i++) {
            h.image_mean[i] = mean[i];
            h.image_std[i] = std[i];
        }

        bool use_gelu = false, use_silu = false;
        get_bool(KEY_USE_GELU, use_gelu, false);
        get_bool(KEY_USE_SILU, use_silu, false);
        if (use_gelu && use_silu) {
            throw std::runtime_error("both use_gelu and use_silu are set");
        }
        h.ffn_op = use_silu ? FFN_SILU : use_gelu ? FFN_GELU : FFN_GELU_QUICK;

        h.n_merge = 2;
        h.image_resize_algo = RESIZE_ALGO_BICUBIC;
        h.image_resize_pad = PAD_NONE;
        h.image_round_half_even = true;
        get_u32(KEY_SPATIAL_MERGE_SIZE, h.n_merge, false);
        if (h.n_merge != 2) {
            throw std::runtime_error("qwen3vl_merger requires spatial_merge_size=2");
        }
        h.set_limit_image_tokens(8, 4096);
        if (h.custom_image_min_tokens <= 0) {
            get_u32(KEY_IMAGE_MIN_PIXELS, h.image_min_pixels, false);
        }
        if (h.custom_image_max_tokens <= 0) {
            get_u32(KEY_IMAGE_MAX_PIXELS, h.image_max_pixels, false);
        }
        h.set_default_max_tokens(46 * 46);

        if (h.image_size < 0 || h.image_size > 8192 || h.patch_size <= 0 || h.patch_size >= 65536 ||
            h.n_embd <= 0 || h.n_layer <= 0 || h.n_head <= 0 || h.n_merge != 2) {
            throw std::runtime_error("invalid qwen3vl projector hyperparameters");
        }
    }

    void load_tensors(mtmd_model & model, ggml_backend_buffer_type_t buft, bool no_alloc) {
        std::map<std::string, size_t> offsets;
        std::vector<ggml_tensor *> tensors;
        auto fin = open_ifstream_binary(fname);
        if (!fin) {
            throw std::runtime_error(mtmd_format("%s: failed to open %s\n", __func__, fname.c_str()));
        }
        for (int64_t i = 0; i < gguf_get_n_tensors(ctx_gguf.get()); ++i) {
            const char * name = gguf_get_tensor_name(ctx_gguf.get(), i);
            offsets[name] = gguf_get_data_offset(ctx_gguf.get()) + gguf_get_tensor_offset(ctx_gguf.get(), i);
        }

        ggml_init_params params = {
            (size_t) (gguf_get_n_tensors(ctx_gguf.get()) + 1) * ggml_tensor_overhead(),
            nullptr,
            true,
        };
        model.ctx_data.reset(ggml_init(params));
        if (!model.ctx_data) {
            throw std::runtime_error("failed to init ggml context");
        }

        std::unordered_set<std::string> loaded;
        auto get_tensor = [&](const std::string & name, bool required = true) {
            if (loaded.count(name)) {
                throw std::runtime_error(mtmd_format("%s: tensor already loaded: %s\n", __func__, name.c_str()));
            }
            ggml_tensor * cur = ggml_get_tensor(ctx_meta.get(), name.c_str());
            if (!cur && required) {
                throw std::runtime_error(mtmd_format("%s: unable to find tensor %s\n", __func__, name.c_str()));
            }
            if (cur) {
                tensors.push_back(cur);
                ggml_tensor * data = ggml_dup_tensor(model.ctx_data.get(), cur);
                ggml_set_name(data, cur->name);
                loaded.insert(name);
                model.mem_weights[ggml_backend_buft_get_device(buft)] += ggml_nbytes(data);
                cur = data;
            }
            return cur;
        };

        model.patch_bias = get_tensor(TN_PATCH_BIAS, false);
        model.patch_embeddings_0 = get_tensor(TN_PATCH_EMBD);
        model.patch_embeddings_1 = get_tensor(TN_PATCH_EMBD_1);
        model.position_embeddings = get_tensor(mtmd_format(TN_POS_EMBD, "v"));
        model.pre_ln_w = get_tensor(mtmd_format(TN_LN_PRE, "v", "weight"), false);
        model.pre_ln_b = get_tensor(mtmd_format(TN_LN_PRE, "v", "bias"), false);
        model.post_ln_w = get_tensor(mtmd_format(TN_LN_POST, "v", "weight"), false);
        model.post_ln_b = get_tensor(mtmd_format(TN_LN_POST, "v", "bias"), false);

        model.layers.resize(model.hparams.n_layer);
        for (int il = 0; il < model.hparams.n_layer; il++) {
            auto & layer = model.layers[il];
            layer.qkv_w = get_tensor(mtmd_format(TN_ATTN_QKV, "v", il, "weight"));
            layer.qkv_b = get_tensor(mtmd_format(TN_ATTN_QKV, "v", il, "bias"));
            layer.o_w = get_tensor(mtmd_format(TN_ATTN_OUTPUT, "v", il, "weight"));
            layer.o_b = get_tensor(mtmd_format(TN_ATTN_OUTPUT, "v", il, "bias"), false);
            layer.ln_1_w = get_tensor(mtmd_format(TN_LN_1, "v", il, "weight"));
            layer.ln_1_b = get_tensor(mtmd_format(TN_LN_1, "v", il, "bias"));
            layer.ln_2_w = get_tensor(mtmd_format(TN_LN_2, "v", il, "weight"));
            layer.ln_2_b = get_tensor(mtmd_format(TN_LN_2, "v", il, "bias"));
            layer.ff_up_w = get_tensor(mtmd_format(TN_FFN_UP, "v", il, "weight"));
            layer.ff_up_b = get_tensor(mtmd_format(TN_FFN_UP, "v", il, "bias"), false);
            layer.ff_down_w = get_tensor(mtmd_format(TN_FFN_DOWN, "v", il, "weight"));
            layer.ff_down_b = get_tensor(mtmd_format(TN_FFN_DOWN, "v", il, "bias"), false);

            layer.deepstack_norm_w = get_tensor(mtmd_format(TN_DEEPSTACK_NORM, il, "weight"), false);
            layer.deepstack_norm_b = get_tensor(mtmd_format(TN_DEEPSTACK_NORM, il, "bias"), false);
            layer.deepstack_fc1_w = get_tensor(mtmd_format(TN_DEEPSTACK_FC1, il, "weight"), false);
            layer.deepstack_fc1_b = get_tensor(mtmd_format(TN_DEEPSTACK_FC1, il, "bias"), false);
            layer.deepstack_fc2_w = get_tensor(mtmd_format(TN_DEEPSTACK_FC2, il, "weight"), false);
            layer.deepstack_fc2_b = get_tensor(mtmd_format(TN_DEEPSTACK_FC2, il, "bias"), false);
            if (layer.has_deepstack()) {
                model.n_deepstack_layers++;
            }
        }

        model.mm_0_w = get_tensor(mtmd_format(TN_LLAVA_PROJ, 0, "weight"));
        model.mm_0_b = get_tensor(mtmd_format(TN_LLAVA_PROJ, 0, "bias"));
        model.mm_1_w = get_tensor(mtmd_format(TN_LLAVA_PROJ, 2, "weight"));
        model.mm_1_b = get_tensor(mtmd_format(TN_LLAVA_PROJ, 2, "bias"));

        model.buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(model.ctx_data.get(), buft));
        ggml_backend_buffer_set_usage(model.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        if (!no_alloc) {
            std::vector<uint8_t> read_buf;
            size_t total = 0;
            for (auto * t : tensors) {
                total += ggml_nbytes(t);
            }
            size_t done = 0;
            for (auto * t : tensors) {
                ggml_tensor * cur = ggml_get_tensor(model.ctx_data.get(), t->name);
                const size_t offset = offsets.at(t->name);
                const size_t size = ggml_nbytes(cur);
                fin.seekg(offset, std::ios::beg);
                if (!fin) {
                    throw std::runtime_error(mtmd_format("%s: failed to seek for tensor %s\n", __func__, t->name));
                }
                if (ggml_backend_buft_is_host(buft)) {
                    fin.read(reinterpret_cast<char *>(cur->data), size);
                } else {
                    read_buf.resize(size);
                    fin.read(reinterpret_cast<char *>(read_buf.data()), size);
                    ggml_backend_tensor_set(cur, read_buf.data(), 0, size);
                }
                done += size;
                if (progress_callback && total > 0 && !progress_callback((float) done / (float) total, progress_callback_user_data)) {
                    throw std::runtime_error("model loading cancelled by progress_callback");
                }
            }
        }
    }

    void get_bool(const std::string & key, bool & output, bool required = true) const {
        const int i = gguf_find_key(ctx_gguf.get(), key.c_str());
        if (i < 0) {
            if (required) throw std::runtime_error("Key not found: " + key);
            return;
        }
        output = gguf_get_val_bool(ctx_gguf.get(), i);
    }

    void get_u32(const std::string & key, int & output, bool required = true) const {
        const int i = gguf_find_key(ctx_gguf.get(), key.c_str());
        if (i < 0) {
            if (required) throw std::runtime_error("Key not found: " + key);
            return;
        }
        const uint32_t val = gguf_get_val_u32(ctx_gguf.get(), i);
        if (val > (uint32_t) INT32_MAX) {
            throw std::runtime_error(mtmd_format("value %u for key '%s' exceeds INT32_MAX\n", val, key.c_str()));
        }
        output = (int) val;
    }

    void get_f32(const std::string & key, float & output, bool required = true) const {
        const int i = gguf_find_key(ctx_gguf.get(), key.c_str());
        if (i < 0) {
            if (required) throw std::runtime_error("Key not found: " + key);
            return;
        }
        output = gguf_get_val_f32(ctx_gguf.get(), i);
    }

    void get_string(const std::string & key, std::string & output, bool required = true) const {
        const int i = gguf_find_key(ctx_gguf.get(), key.c_str());
        if (i < 0) {
            if (required) throw std::runtime_error("Key not found: " + key);
            return;
        }
        output = gguf_get_val_str(ctx_gguf.get(), i);
    }

    void get_arr_f32(const std::string & key, std::vector<float> & output, bool required = true) const {
        const int i = gguf_find_key(ctx_gguf.get(), key.c_str());
        if (i < 0) {
            if (required) throw std::runtime_error("Key not found: " + key);
            return;
        }
        if (gguf_get_kv_type(ctx_gguf.get(), i) != GGUF_TYPE_ARRAY || gguf_get_arr_type(ctx_gguf.get(), i) != GGUF_TYPE_FLOAT32) {
            throw std::runtime_error("key is not a float32 array: " + key);
        }
        const size_t n = gguf_get_arr_n(ctx_gguf.get(), i);
        const float * values = (const float *) gguf_get_arr_data(ctx_gguf.get(), i);
        output.assign(values, values + n);
    }

    void get_arr_int(const std::string & key, std::vector<int> & output, bool required = true) const {
        const int i = gguf_find_key(ctx_gguf.get(), key.c_str());
        if (i < 0) {
            if (required) throw std::runtime_error("Key not found: " + key);
            return;
        }
        if (gguf_get_kv_type(ctx_gguf.get(), i) != GGUF_TYPE_ARRAY || gguf_get_arr_type(ctx_gguf.get(), i) != GGUF_TYPE_INT32) {
            throw std::runtime_error("key is not an int32 array: " + key);
        }
        const size_t n = gguf_get_arr_n(ctx_gguf.get(), i);
        const int32_t * values = (const int32_t *) gguf_get_arr_data(ctx_gguf.get(), i);
        output.assign(values, values + n);
    }
};

mtmd_models mtmd_model_load(const char * fname, const mtmd_model_params & params, ggml_backend_buffer_type_t buft) {
    mtmd_model_loader loader(fname, false, params.progress_callback, params.progress_callback_user_data);
    mtmd_models res;
    res.v = std::make_unique<mtmd_model>();
    res.v->hparams.custom_image_min_tokens = params.image_min_tokens;
    res.v->hparams.custom_image_max_tokens = params.image_max_tokens;
    loader.load_hparams(*res.v);
    loader.load_tensors(*res.v, buft, params.no_alloc);
    return res;
}

mtmd_model_caps mtmd_model_get_caps(const char * fname) {
    mtmd_model_loader loader(fname, true, nullptr, nullptr);
    return { loader.has_vision };
}

int mtmd_model::n_mmproj_embd() const {
    return mm_1_b->ne[0] * (1 + n_deepstack_layers);
}

int mtmd_model::n_output_tokens(const mtmd_image_f32 * img) const {
    const int x = img->nx() / (hparams.patch_size * 2);
    const int y = img->ny() / (hparams.patch_size * 2);
    return x * y;
}

int mtmd_model::n_output_tokens_x(const mtmd_image_f32 * img) const {
    return (img->nx() / hparams.patch_size) / 2;
}

int mtmd_model::n_output_tokens_y(const mtmd_image_f32 * img) const {
    return (img->ny() / hparams.patch_size) / 2;
}

int mtmd_model::image_max_tokens() const {
    if (hparams.image_max_pixels <= 0) {
        return -1;
    }
    const int patch_area = hparams.patch_size * hparams.patch_size * hparams.n_merge * hparams.n_merge;
    return hparams.image_max_pixels / patch_area;
}

int mtmd_model::n_temporal_merge() const {
    return 2;
}
