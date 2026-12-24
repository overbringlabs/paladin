#include "mtmd-subcontext.h"
#include "mtmd-graph.h"
#include "models/models.h"

#include "ggml.h"
#include "ggml-cpp.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

static void mtmd_backend_cpu_set_n_threads(ggml_backend_t backend_cpu, int n_threads) {
    ggml_backend_dev_t dev = ggml_backend_get_device(backend_cpu);
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    if (reg) {
        auto fn = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
        if (fn) {
            fn(backend_cpu, n_threads);
        }
    }
}

static std::shared_ptr<ggml_threadpool> mtmd_threadpool_init(int n_threads) {
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    if (!reg || n_threads < 2) {
        return nullptr;
    }
    auto new_fn  = (decltype(ggml_threadpool_new) *)  ggml_backend_reg_get_proc_address(reg, "ggml_threadpool_new");
    auto free_fn = (decltype(ggml_threadpool_free) *) ggml_backend_reg_get_proc_address(reg, "ggml_threadpool_free");
    if (!new_fn || !free_fn) {
        return nullptr;
    }
    ggml_threadpool_params tpp = ggml_threadpool_params_default(n_threads);
    tpp.poll = 0;
    ggml_threadpool_t threadpool = new_fn(&tpp);
    if (!threadpool) {
        throw std::runtime_error("failed to create threadpool");
    }
    return std::shared_ptr<ggml_threadpool>(threadpool, free_fn);
}

ggml_backend_dev_t mtmd_select_device(bool use_gpu, ggml_backend_dev_t device) {
    if (!use_gpu) {
        return nullptr;
    }
    if (device != nullptr) {
        return device;
    }
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    return dev ? dev : ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU);
}

mtmd_backends::mtmd_backends(ggml_backend_dev_t device, int n_threads, int max_nodes,
                             ggml_backend_sched_eval_callback cb_eval, void * cb_eval_user_data) {
    threadpool = mtmd_threadpool_init(n_threads);
    backend_cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (!backend_cpu) {
        throw std::runtime_error("failed to initialize CPU backend");
    }
    if (threadpool) {
        ggml_backend_dev_t dev = ggml_backend_get_device(backend_cpu);
        ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
        if (reg) {
            auto fn = (void (*)(ggml_backend_t, ggml_threadpool_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_set_threadpool");
            if (fn) {
                fn(backend_cpu, threadpool.get());
            }
        }
    }
    if (device != nullptr) {
        backend = ggml_backend_dev_init(device, nullptr);
        if (!backend) {
            ggml_backend_free(backend_cpu);
            throw std::runtime_error(mtmd_format("%s: failed to initialize \"%s\" backend\n",
                                                  __func__, ggml_backend_dev_name(device)));
        }
    }
    if (backend) {
        LOG_INF("%s: using %s backend\n", __func__, ggml_backend_name(backend));
        ptrs.push_back(backend);
        bufts.push_back(ggml_backend_get_default_buffer_type(backend));
    } else {
        backend = backend_cpu;
        LOG_INF("%s: using CPU backend\n", __func__);
    }
    ptrs.push_back(backend_cpu);
    bufts.push_back(ggml_backend_get_default_buffer_type(backend_cpu));

    sched.reset(ggml_backend_sched_new(ptrs.data(), bufts.data(), ptrs.size(), max_nodes, false, true));
    ggml_backend_sched_set_realloc_callback(sched.get(), [](ggml_backend_sched_t, ggml_cgraph *, bool backend_ids_changed, bool graph_size_changed, void * user_data) {
        if (!backend_ids_changed && !graph_size_changed) {
            static_cast<mtmd_backends *>(user_data)->n_reallocs_unexpected++;
        }
    }, this);
    if (cb_eval) {
        ggml_backend_sched_set_eval_callback(sched.get(), cb_eval, cb_eval_user_data);
    }
}

static uint64_t mtmd_graph_signature(ggml_cgraph * gf) {
    uint64_t sig = 0xcbf29ce484222325ull;
    auto mix = [&sig](uint64_t v) { sig = (sig ^ v) * 1099511628211ull; };
    auto mix_tensor = [&mix](const ggml_tensor * t) {
        mix((uint64_t) t->op);
        mix((uint64_t) t->type);
        for (int i = 0; i < GGML_MAX_DIMS; i++) {
            mix((uint64_t) t->ne[i]);
        }
    };
    const int n_nodes = ggml_graph_n_nodes(gf);
    mix((uint64_t) n_nodes);
    for (int i = 0; i < n_nodes; i++) {
        const ggml_tensor * node = ggml_graph_node(gf, i);
        mix_tensor(node);
        for (int j = 0; j < GGML_MAX_SRC && node->src[j]; j++) {
            mix_tensor(node->src[j]);
        }
    }
    return sig;
}

ggml_cgraph * mtmd_backends::alloc_graph(const std::function<ggml_cgraph * ()> & build) {
    ggml_cgraph * gf = build();
    const uint64_t sig = mtmd_graph_signature(gf);
    if (sig != last_graph_sig) {
        if (!ggml_backend_sched_reserve(sched.get(), gf)) {
            return nullptr;
        }
        last_graph_sig = sig;
        gf = build();
    }
    return ggml_backend_sched_alloc_graph(sched.get(), gf) ? gf : nullptr;
}

mtmd_backends::~mtmd_backends() {
    sched.reset();
    ggml_backend_free(backend);
    if (backend != backend_cpu) {
        ggml_backend_free(backend_cpu);
    }
}

std::map<ggml_backend_dev_t, size_t> mtmd_backends::get_mem_compute() const {
    std::map<ggml_backend_dev_t, size_t> res;
    for (ggml_backend_t b : ptrs) {
        res[ggml_backend_get_device(b)] += ggml_backend_sched_get_buffer_size(sched.get(), b);
    }
    return res;
}

mtmd_subcontext::mtmd_subcontext(const mtmd_model & model, mtmd_backends & backends, const mtmd_subctx_params & params) :
        model(model),
        backends(backends),
        max_nodes(model.max_nodes),
        flash_attn_type(params.flash_attn_type) {
    if (model.proj_type != PROJECTOR_TYPE_QWEN3VL) {
        throw std::runtime_error("paladin supports only the clairic-flash qwen3vl_merger projector");
    }
    if (flash_attn_type == MTMD_FLASH_ATTN_TYPE_AUTO && !model.flash_attn_auto) {
        flash_attn_type = MTMD_FLASH_ATTN_TYPE_DISABLED;
    }
    debug_output_embeddings = std::getenv("MTMD_DEBUG_EMBEDDINGS") != nullptr;
    buf_compute_meta.resize(max_nodes * ggml_tensor_overhead() + ggml_graph_overhead_custom(max_nodes, false));

    auto batch = get_dummy_batch();
    support_batch = mtmd_get_graph_builder(this, batch)->support_batch();
    if (params.warmup) {
        warmup(batch);
    }
}

mtmd_image_f32_batch mtmd_subcontext::get_dummy_batch() const {
    mtmd_image_f32_batch batch;
    mtmd_image_f32 img;
    const int sz = model.hparams.warmup_image_size;
    img.set_size({sz, sz}, false, false);
    LOG_INF("%s: warmup with image size = %d x %d\n", __func__, sz, sz);
    batch.entries.push_back(img);
    return batch;
}

void mtmd_subcontext::warmup(const mtmd_image_f32_batch & batch) {
    support_info_graph info;
    if (flash_attn_type == MTMD_FLASH_ATTN_TYPE_AUTO) {
        flash_attn_type = MTMD_FLASH_ATTN_TYPE_ENABLED;
        info = reserve_compute_meta(batch);
        if (!info.fattn && info.fattn_op) {
            LOG_WRN("%s: flash attention not supported by %s, memory usage will increase\n",
                    __func__, ggml_backend_name(backends.backend));
            flash_attn_type = MTMD_FLASH_ATTN_TYPE_DISABLED;
            reserve_compute_meta(batch);
        }
    } else {
        info = reserve_compute_meta(batch);
        if (!info.fattn && flash_attn_type == MTMD_FLASH_ATTN_TYPE_ENABLED) {
            LOG_WRN("%s: flash attention is not supported by the current backend; falling back to CPU\n", __func__);
        }
    }
    is_allocated = true;
    LOG_INF("%s: flash attention is %s\n", __func__,
            flash_attn_type == MTMD_FLASH_ATTN_TYPE_ENABLED ? "enabled" : "disabled");

    if (backends.backend != backends.backend_cpu) {
        for (const auto & op : info.ops) {
            if (!op.is_accel) {
                LOG_WRN("%s: mmproj graph uses an unsupported operator on %s: %s\n",
                        __func__, ggml_backend_name(backends.backend), ggml_op_name(op.op->op));
            }
        }
    }
}

mtmd_subcontext::support_info_graph mtmd_subcontext::reserve_compute_meta(const mtmd_image_f32_batch & batch) {
    ggml_cgraph * gf = mtmd_get_graph_builder(this, batch)->build();
    ggml_backend_sched_reserve(backends.sched.get(), gf);
    backends.last_graph_sig = 0;

    support_info_graph res;
    for (int i = 0; i < ggml_graph_n_nodes(gf); i++) {
        ggml_tensor * node = ggml_graph_node(gf, i);
        res.ops.push_back({node, true});
        if (!ggml_backend_supports_op(backends.backend, node)) {
            res.ops.back().is_accel = false;
            if (node->op == GGML_OP_FLASH_ATTN_EXT) {
                res.fattn = false;
                res.fattn_op = node;
            }
        }
    }
    return res;
}

bool mtmd_subcontext::encode_image(int n_threads, const mtmd_image_f32 * img, std::vector<float> & out_vec) {
    mtmd_image_f32_batch imgs;
    imgs.entries.push_back(*img);
    return encode_batch(n_threads, &imgs, out_vec);
}

bool mtmd_subcontext::encode_batch(int n_threads, const mtmd_image_f32_batch * imgs, std::vector<float> & out_batch_embd) {
    mtmd_subctx_encode_params params;
    params.imgs = imgs;
    params.n_threads = n_threads;
    params.out_embd = &out_batch_embd;
    return encode(&params);
}

bool mtmd_subcontext::encode(mtmd_subctx_encode_params * params) {
    const mtmd_image_f32_batch & imgs = *params->imgs;
    if (imgs.entries.empty()) {
        LOG_ERR("%s: empty image batch\n", __func__);
        return false;
    }
    if (!support_batch && imgs.entries.size() > model.n_temporal_merge()) {
        LOG_ERR("%s: batch size %zu exceeds maximum supported batch/temporal-merge size %d\n",
                __func__, imgs.entries.size(), model.n_temporal_merge());
        return false;
    }
    if (!is_allocated) {
        warmup(imgs);
    }

    ggml_backend_sched_reset(backends.sched.get());
    ggml_tensor * embeddings = nullptr;
    ggml_cgraph * gf = backends.alloc_graph([&]() {
        ggml_cgraph * g = mtmd_get_graph_builder(this, imgs, params)->build();
        embeddings = params->out_embd ? ggml_graph_node(g, -1) : nullptr;
        return g;
    });
    if (!gf) {
        LOG_ERR("%s: failed to allocate compute graph\n", __func__);
        return false;
    }

    auto get_inp_tensor = [&gf](const char * name) {
        ggml_tensor * inp = ggml_graph_get_tensor(gf, name);
        if (!inp || !(inp->flags & GGML_TENSOR_FLAG_INPUT)) {
            GGML_ABORT("Failed to get input tensor %s", name);
        }
        return inp;
    };
    auto set_input_f32 = [&get_inp_tensor](const char * name, const std::vector<float> & values) {
        ggml_tensor * cur = get_inp_tensor(name);
        GGML_ASSERT(cur->type == GGML_TYPE_F32);
        GGML_ASSERT(ggml_nelements(cur) == (int64_t) values.size());
        ggml_backend_tensor_set(cur, values.data(), 0, ggml_nbytes(cur));
    };
    auto set_input_i32 = [&get_inp_tensor](const char * name, const std::vector<int32_t> & values) {
        ggml_tensor * cur = get_inp_tensor(name);
        GGML_ASSERT(cur->type == GGML_TYPE_I32);
        GGML_ASSERT(ggml_nelements(cur) == (int64_t) values.size());
        ggml_backend_tensor_set(cur, values.data(), 0, ggml_nbytes(cur));
    };

    size_t nelem = 0;
    for (const auto & img : imgs.entries) {
        nelem += (size_t) img.nx() * (size_t) img.ny() * 3;
    }
    std::vector<float> inp_raw(nelem);
    {
        const int nx = imgs.entries[0].nx();
        const int ny = imgs.entries[0].ny();
        const int n  = nx * ny;
        for (size_t b = 0; b < imgs.entries.size(); b++) {
            const auto & buf = imgs.entries[b].get_ro_buf();
            float * dst = inp_raw.data() + b * (3 * n);
            for (int y = 0; y < ny; y++) {
                for (int x = 0; x < nx; x++) {
                    const size_t src = 3 * (y * nx + x);
                    const size_t out = y * nx + x;
                    dst[out]         = buf[src];
                    dst[n + out]     = buf[src + 1];
                    dst[2 * n + out] = buf[src + 2];
                }
            }
        }
    }
    set_input_f32("inp_raw", inp_raw);

    const int patch_size = model.hparams.patch_size;
    const int merge_ratio = model.hparams.n_merge;
    const int num_patches = (imgs.entries[0].nx() / patch_size) * (imgs.entries[0].ny() / patch_size);
    const int pw = imgs.entries[0].nx() / patch_size / merge_ratio;
    const int ph = imgs.entries[0].ny() / patch_size / merge_ratio;
    std::vector<int32_t> positions((size_t) num_patches * 4);
    int ptr = 0;
    for (int ty = 0; ty < ph; ty++) {
        for (int tx = 0; tx < pw; tx++) {
            for (int dy = 0; dy < merge_ratio; dy++) {
                for (int dx = 0; dx < merge_ratio; dx++) {
                    const int y = ty * merge_ratio + dy;
                    const int x = tx * merge_ratio + dx;
                    positions[ptr]                 = y;
                    positions[num_patches + ptr]   = x;
                    positions[2 * num_patches + ptr] = y;
                    positions[3 * num_patches + ptr] = x;
                    ptr++;
                }
            }
        }
    }
    set_input_i32("positions", positions);

    mtmd_backend_cpu_set_n_threads(backends.backend_cpu, params->n_threads);
    const auto status = ggml_backend_sched_graph_compute(backends.sched.get(), gf);
    if (status != GGML_STATUS_SUCCESS) {
        LOG_ERR("%s: ggml_backend_sched_graph_compute failed with error %d\n", __func__, status);
        return false;
    }

    if (embeddings) {
        const int n_tokens_out = embeddings->ne[1];
        const int expected = model.n_output_tokens(&imgs.entries[0]);
        if (n_tokens_out != expected) {
            LOG_ERR("%s: expected output %d tokens, got %d\n", __func__, expected, n_tokens_out);
            return false;
        }
        auto & out = *params->out_embd;
        out.resize(ggml_nelements(embeddings));
        ggml_backend_tensor_get(embeddings, out.data(), 0, ggml_nbytes(embeddings));
    }
    return true;
}
