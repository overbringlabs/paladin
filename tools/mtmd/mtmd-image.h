#pragma once

#include "ggml.h"
#include "mtmd-model.h"

#include <string>
#include <vector>

#define MTMD_INTERNAL_HEADER

struct mtmd_image_preproc_out {
    std::vector<mtmd_image_f32> entries;

    void append(const mtmd_hparams & hparams, const mtmd_image_u8 & img, bool normalized = true);
    void append(const mtmd_hparams & hparams, mtmd_image_f32 & img, bool normalized = true);
};

struct mtmd_image_preprocessor {
    const mtmd_hparams & hparams;

    mtmd_image_preprocessor(const mtmd_model * model) : hparams(model->hparams) {}
    mtmd_image_preprocessor(const mtmd_hparams & hparams) : hparams(hparams) {}
    virtual ~mtmd_image_preprocessor() = default;
    virtual mtmd_image_preproc_out preprocess(const mtmd_image_u8 & img) const = 0;
};

struct mtmd_image_preprocessor_dyn_size : mtmd_image_preprocessor {
    mtmd_image_preprocessor_dyn_size(const mtmd_model * model) : mtmd_image_preprocessor(model) {}
    mtmd_image_preprocessor_dyn_size(const mtmd_hparams & hparams) : mtmd_image_preprocessor(hparams) {}
    static mtmd_image_size get_target_size(const mtmd_hparams & hparams, const mtmd_image_size & original_size);
    mtmd_image_preproc_out preprocess(const mtmd_image_u8 & img) const override;
    virtual mtmd_image_size target_size(const mtmd_image_size & original_size) const {
        return get_target_size(hparams, original_size);
    }
};

struct mtmd_image_preprocessor_qwen3vl : mtmd_image_preprocessor_dyn_size {
    using mtmd_image_preprocessor_dyn_size::mtmd_image_preprocessor_dyn_size;

    mtmd_image_preproc_out resize_to(const mtmd_image_u8 & img, const mtmd_image_size & size) const;
    static mtmd_image_size smart_resize(int width, int height, int factor, int64_t min_pixels, int64_t max_pixels,
                                        int n_frames = 1, int temporal_factor = 1);
};
