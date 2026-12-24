#include "mtmd-helper.h"
#include "mtmd-helper-common.h"

#include "hash/hash.h"

#include <algorithm>
#include <cmath>
#include <cinttypes>
#include <climits>
#include <cstring>
#include <vector>

#define STB_IMAGE_IMPLEMENTATION
#include "stb/stb_image.h"

void mtmd_helper_log_set(ggml_log_callback log_callback, void * user_data) {
    if (!log_callback) {
        log_callback = g_logger.default_callback;
    }
    g_logger.log_callback = log_callback;
    g_logger.log_callback_user_data = user_data;
    mtmd_log_set(log_callback, user_data);
}


static mtmd_helper_bitmap_wrapper bitmap_from_buf(const mtmd_context *, const char *,
                                                  const unsigned char * buf, size_t len, bool placeholder) {
    std::string id;
    if (!placeholder) {
        id = hash_sha256_hex(buf, len);
    }
    int nx = 0, ny = 0, nc = 0;
    auto * data = stbi_load_from_memory(buf, len, &nx, &ny, &nc, 3);
    if (!data) {
        LOG_ERR("failed to decode image buffer\n");
        return {nullptr};
    }
    mtmd_bitmap * bitmap = mtmd_bitmap_init(nx, ny, placeholder ? nullptr : data);
    stbi_image_free(data);
    mtmd_bitmap_set_id(bitmap, id.empty() ? nullptr : id.c_str());
    return {bitmap};
}

mtmd_helper_bitmap_wrapper mtmd_helper_bitmap_init_from_buf(const mtmd_context * ctx,
                                                            const unsigned char * buf, size_t len,
                                                            bool placeholder, mtmd_helper_init_opt) {
    return bitmap_from_buf(ctx, nullptr, buf, len, placeholder);
}


mtmd_helper_init_opt mtmd_helper_init_opt_default() {
    return {0};
}

mtmd_helper_cap mtmd_helper_get_capabilities(const llama_model *, const mtmd_context * mctx) {
    return {
        true,
        mctx && mtmd_support_vision(mctx),
        true,
    };
}
