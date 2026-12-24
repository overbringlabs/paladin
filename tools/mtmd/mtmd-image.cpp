#include "mtmd-image.h"
#include "mtmd-resize.h"

#include <algorithm>
#include <cmath>
#include <vector>

void mtmd_image_preproc_out::append(const mtmd_hparams & hparams, const mtmd_image_u8 & img, bool normalized) {
    mtmd_image_f32 dst;
    dst.from_u8(img);
    if (normalized) {
        dst.normalize(hparams.image_mean, hparams.image_std);
    }
    entries.push_back(std::move(dst));
}

void mtmd_image_preproc_out::append(const mtmd_hparams & hparams, mtmd_image_f32 & img, bool normalized) {
    if (normalized) {
        img.normalize(hparams.image_mean, hparams.image_std);
    }
    entries.push_back(std::move(img));
}

namespace {

void resize_image(const mtmd_image_u8 & src, mtmd_image_u8 & dst, const mtmd_image_size & target,
                  resize_algo algo, pad_style padding, const std::array<uint8_t, 3> & pad_color) {
    dst.set_size(target, src.is_placeholder());
    if (src.is_placeholder()) {
        return;
    }
    if (dst.get_size() == src.get_size()) {
        dst.cpy_buf(src.get_ro_buf());
        return;
    }

    const int tw = target.width;
    const int th = target.height;
    if (padding == PAD_NONE) {
        std::vector<uint8_t> buf((size_t) tw * (size_t) th * 3);
        mtmd::resize_pillow_rgb(src.get_ro_buf().data(), src.get_size().width, src.get_size().height,
                                buf.data(), tw, th, algo);
        dst.cpy_buf(buf);
        return;
    }

    const float scale = std::min((float) tw / src.get_size().width, (float) th / src.get_size().height);
    const bool nearest = padding == PAD_NEAREST;
    const int nw = std::min(nearest ? (int) std::round(src.get_size().width * scale)
                                    : (int) std::ceil(src.get_size().width * scale), tw);
    const int nh = std::min(nearest ? (int) std::round(src.get_size().height * scale)
                                    : (int) std::ceil(src.get_size().height * scale), th);
    std::vector<uint8_t> resized((size_t) nw * (size_t) nh * 3);
    mtmd::resize_pillow_rgb(src.get_ro_buf().data(), src.get_size().width, src.get_size().height,
                            resized.data(), nw, nh, algo);

    std::vector<uint8_t> canvas((size_t) tw * (size_t) th * 3);
    for (size_t i = 0; i < (size_t) tw * (size_t) th; i++) {
        canvas[i * 3] = pad_color[0];
        canvas[i * 3 + 1] = pad_color[1];
        canvas[i * 3 + 2] = pad_color[2];
    }
    const int ox = nearest ? (int) std::round((tw - nw) / 2.0f) : (tw - nw) / 2;
    const int oy = nearest ? (int) std::round((th - nh) / 2.0f) : (th - nh) / 2;
    for (int y = 0; y < nh; y++) {
        for (int x = 0; x < nw; x++) {
            const size_t src_i = ((size_t) y * nw + x) * 3;
            const size_t dst_i = ((size_t) (y + oy) * tw + (x + ox)) * 3;
            canvas[dst_i] = resized[src_i];
            canvas[dst_i + 1] = resized[src_i + 1];
            canvas[dst_i + 2] = resized[src_i + 2];
        }
    }
    dst.cpy_buf(canvas);
}

mtmd_image_size calc_size_preserved_ratio(const mtmd_image_size & input, int align_size,
                                          int min_pixels, int max_pixels, bool round_half_even) {
    GGML_ASSERT(align_size > 0);
    const int width = input.width;
    const int height = input.height;
    if (width <= 0 || height <= 0) {
        return {0, 0};
    }
    auto round_by_factor = [&](float x) {
        const float q = x / (float) align_size;
        return (int) (round_half_even ? std::nearbyint(q) : std::round(q)) * align_size;
    };
    auto ceil_by_factor = [&](float x) { return (int) std::ceil(x / align_size) * align_size; };
    auto floor_by_factor = [&](float x) { return (int) std::floor(x / align_size) * align_size; };

    int w = std::max(align_size, round_by_factor(width));
    int h = std::max(align_size, round_by_factor(height));
    if (max_pixels > 0 && h * w > max_pixels) {
        const float beta = std::sqrt((float) height * width / max_pixels);
        h = std::max(align_size, floor_by_factor(height / beta));
        w = std::max(align_size, floor_by_factor(width / beta));
    } else if (min_pixels > 0 && h * w < min_pixels) {
        const float beta = std::sqrt((float) min_pixels / ((float) height * width));
        h = ceil_by_factor(height * beta);
        w = ceil_by_factor(width * beta);
    }
    return {w, h};
}

} // namespace

mtmd_image_size mtmd_image_preprocessor_dyn_size::get_target_size(const mtmd_hparams & hparams,
                                                                    const mtmd_image_size & original_size) {
    GGML_ASSERT(hparams.image_min_pixels > 0 && hparams.image_max_pixels > 0);
    return calc_size_preserved_ratio(original_size, hparams.patch_size * hparams.n_merge,
                                     hparams.image_min_pixels, hparams.image_max_pixels,
                                     hparams.image_round_half_even);
}

mtmd_image_preproc_out mtmd_image_preprocessor_dyn_size::preprocess(const mtmd_image_u8 & img) const {
    mtmd_image_u8 resized;
    resize_image(img, resized, target_size(img.get_size()), hparams.image_resize_algo,
                 hparams.image_resize_pad, hparams.image_pad_color);
    mtmd_image_preproc_out output;
    output.append(hparams, resized, true);
    return output;
}

mtmd_image_size mtmd_image_preprocessor_qwen3vl::smart_resize(int width, int height, int factor,
                                                                int64_t min_pixels, int64_t max_pixels,
                                                                int n_frames, int temporal_factor) {
    double h = height;
    double w = width;
    if (temporal_factor > 1 && (h < factor || w < factor)) {
        const double scale = std::max(factor / h, factor / w);
        h = (int) (h * scale);
        w = (int) (w * scale);
    }
    const int64_t t_bar = (int64_t) std::nearbyint((double) n_frames / temporal_factor) * temporal_factor;
    int h_bar = (int) std::nearbyint(h / factor) * factor;
    int w_bar = (int) std::nearbyint(w / factor) * factor;
    if (t_bar * h_bar * w_bar > max_pixels) {
        const double beta = std::sqrt(n_frames * h * w / max_pixels);
        h_bar = (int) std::floor(h / beta / factor) * factor;
        w_bar = (int) std::floor(w / beta / factor) * factor;
    } else if (t_bar * h_bar * w_bar < min_pixels) {
        const double beta = std::sqrt(min_pixels / (n_frames * h * w));
        h_bar = (int) std::ceil(h * beta / factor) * factor;
        w_bar = (int) std::ceil(w * beta / factor) * factor;
    }
    return {std::max(factor, w_bar), std::max(factor, h_bar)};
}

mtmd_image_preproc_out mtmd_image_preprocessor_qwen3vl::resize_to(const mtmd_image_u8 & img,
                                                                    const mtmd_image_size & size) const {
    mtmd_image_u8 resized;
    resize_image(img, resized, size, hparams.image_resize_algo,
                 hparams.image_resize_pad, hparams.image_pad_color);
    mtmd_image_preproc_out output;
    output.append(hparams, resized, true);
    return output;
}
