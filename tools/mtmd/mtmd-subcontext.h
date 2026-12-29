#pragma once

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "mtmd-impl.h"
#include "mtmd-model.h"

#include <stddef.h>
#include <stdint.h>

#include <functional>
#include <map>
#include <memory>
#include <vector>

// Internal header, used by mtmd only.

enum mtmd_flash_attn_type {
    MTMD_FLASH_ATTN_TYPE_AUTO     = -1,
    MTMD_FLASH_ATTN_TYPE_DISABLED = 0,
    MTMD_FLASH_ATTN_TYPE_ENABLED  = 1,
};

struct mtmd_subctx_params {
    enum mtmd_flash_attn_type flash_attn_type;
    bool warmup;
};

ggml_backend_dev_t mtmd_select_device(bool use_gpu, ggml_backend_dev_t device);

struct mtmd_backends {
    ggml_backend_t backend     = nullptr;
    ggml_backend_t backend_cpu = nullptr;

    std::vector<ggml_backend_t>             ptrs;
    std::vector<ggml_backend_buffer_type_t> bufts;
    std::shared_ptr<ggml_threadpool>        threadpool;
    ggml_backend_sched_ptr                  sched;

    int32_t  n_reallocs_unexpected = 0;
    uint64_t last_graph_sig        = 0;

    ggml_cgraph * alloc_graph(const std::function<ggml_cgraph * ()> & build);

    mtmd_backends(ggml_backend_dev_t device, int n_threads, int max_nodes,
                  ggml_backend_sched_eval_callback cb_eval, void * cb_eval_user_data);
    ~mtmd_backends();

    std::map<ggml_backend_dev_t, size_t> get_mem_compute() const;

    mtmd_backends(const mtmd_backends &) = delete;
    mtmd_backends & operator=(const mtmd_backends &) = delete;
};

struct mtmd_subctx_encode_params {
    int n_threads = 1;
    const mtmd_image_f32_batch * imgs = nullptr;
    std::vector<float> * out_embd = nullptr;
};

struct mtmd_subcontext {
    const mtmd_model & model;
    mtmd_backends & backends;

    std::vector<uint8_t> buf_compute_meta;

    int max_nodes = 8192;
    mtmd_flash_attn_type flash_attn_type = MTMD_FLASH_ATTN_TYPE_AUTO;
    bool is_allocated = false;
    bool debug_output_embeddings = false;
    bool support_batch = false;

    mtmd_subcontext(const mtmd_model & model, mtmd_backends & backends, const mtmd_subctx_params & params);

    bool encode(mtmd_subctx_encode_params * params);
    void warmup(const mtmd_image_f32_batch & batch);

    bool encode_image(int n_threads, const mtmd_image_f32 * img, std::vector<float> & out_vec);
    bool encode_batch(int n_threads, const mtmd_image_f32_batch * imgs, std::vector<float> & out_batch_embd);

private:
    struct support_info_op {
        ggml_tensor * op;
        bool is_accel = true;
    };

    struct support_info_graph {
        bool fattn = true;
        ggml_tensor * fattn_op = nullptr;
        std::vector<support_info_op> ops;
    };

    mtmd_image_f32_batch get_dummy_batch() const;
    support_info_graph reserve_compute_meta(const mtmd_image_f32_batch & batch);
};
