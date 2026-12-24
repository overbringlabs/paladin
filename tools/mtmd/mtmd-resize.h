#pragma once

// Pillow-compatible separable resampling core (extracted from img_tool::resize_pillow
// in mtmd-image.cpp — S12a reuse extraction; semantics preserved for the full-box
// case the existing preproc callers use).
//
// Adapted from https://github.com/python-pillow/Pillow/blob/main/src/libImaging/Resample.c
//
// Key properties:
// 1. Separable filtering: horizontal pass followed by vertical pass
// 2. Pre-computes normalized filter coefficients for each output pixel
// 3. Fixed-point integer arithmetic (22 fractional bits) for speed and determinism
//
// RESIZE_ALGO_FLAG_TORCH is the same, except for the int16 weights of torchvision
// (aten/src/ATen/native/cpu/UpSampleKernel.cpp)
//
// S12a additions (oracle = Pillow 13.0.0, the oracle provenance record):
// - optional source box (needed by the thumbnail reducing_gap path, whose
//   float coords shift with the reduce factors — mtmd-vision-pixels.cpp);
//   LIMITATION (Cluster C 2026-12-16 jidoka find): the box path is NOT
//   equivalent to Pillow crop+resize on sub-range boxes. need_horizontal/
//   need_vertical and horizontal_first below are computed from the FULL
//   source dims, and precompute_weights clamps filter windows to [0, inSize]
//   rather than [box0, box1] — so a sub-range box can skip a pass whose
//   target equals a full-src dim, pick a pass order Pillow's crop-then-
//   resize would not, or extend a window past the box edge. Callers needing
//   crop semantics (focus_document) crop explicitly and pass no box. The
//   thumbnail float-box contract is oracle-verified under the current
//   behavior — changing it demands oracle raster re-verification.
// - Pillow 13 pass-order rule: when the height shrinks by more than twice the
//   width shrink, the vertical pass runs first (13.0.0 Resample.c
//   `horizontal_first`). In the horizontal-first case the results are identical
//   to the 12.3.0-verified behavior (13.0's ybox band-limiting is an
//   optimization of the same per-row arithmetic).

#include "mtmd-model.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace mtmd {

// RGB packed buffers: src is src_width*src_height*3 bytes, dst must hold
// target_width*target_height*3 bytes (caller allocates).
// box_x0/box_y0/box_x1/box_y1 select the source region; negative values mean
// "full extent" (0 .. src_width/height). NOT Pillow crop+resize semantics on
// sub-range boxes — see the LIMITATION note above; crop-semantics callers
// must crop explicitly and pass no box.
// Throws std::runtime_error when a target dimension is out of (0, 65536].
// GGML_ABORTs on unsupported algo combinations (torch int16 + lanczos).
inline bool resize_pillow_rgb(
        const uint8_t * src,
        int src_width,
        int src_height,
        uint8_t * dst,
        int target_width,
        int target_height,
        resize_algo algo,
        double box_x0 = -1.0,
        double box_x1 = -1.0,
        double box_y0 = -1.0,
        double box_y1 = -1.0) {
    // Fixed-point precision: 22 bits = 32 (int32_t) - 8 (uint8_t pixels) - 2 (headroom for accumulation)
    // This allows encoding fractional weights as integers: weight * 2^22
    const int PRECISION_BITS = 32 - 8 - 2;

    const bool int16_weights = algo & RESIZE_ALGO_FLAG_TORCH;
    algo = static_cast<resize_algo>(algo & ~RESIZE_ALGO_FLAG_TORCH);

    if (int16_weights && algo == RESIZE_ALGO_LANCZOS) {
        GGML_ABORT("unsupported resize algo: torchvision has no lanczos");
    }

    // Filter support radius
    double filter_support;
    switch (algo) {
        case RESIZE_ALGO_BILINEAR: filter_support = 1.0; break;
        case RESIZE_ALGO_BICUBIC:  filter_support = 2.0; break;
        case RESIZE_ALGO_LANCZOS:  filter_support = 3.0; break;
        default:
            GGML_ABORT("unsupported resize algo: %d", (int) algo);
    }

    // sanity check on the target size
    if (target_width <= 0 || target_width > 65536 || target_height <= 0 || target_height > 65536) {
        throw std::runtime_error("resize target " + std::to_string(target_width) + "x" +
                                 std::to_string(target_height) + " is out of range (max 65536)");
    }

    // Pillow passes the box to C as `float in0, float in1` — mirror the float32 rounding.
    const float bx0 = box_x0 >= 0.0f ? static_cast<float>(box_x0) : 0.0f;
    const float bx1 = box_x1 >= 0.0f ? static_cast<float>(box_x1) : static_cast<float>(src_width);
    const float by0 = box_y0 >= 0.0f ? static_cast<float>(box_y0) : 0.0f;
    const float by1 = box_y1 >= 0.0f ? static_cast<float>(box_y1) : static_cast<float>(src_height);

    // Returns filter weight for distance x from pixel center
    // Note: for bicubic, Pillow (and PyTorch with antialias) uses a = -0.5 while GGML (and PyTorch without antialias) uses a = -0.75
    auto resample_filter = [algo](double x) -> double {
        if (algo == RESIZE_ALGO_LANCZOS) {
            if (-3.0 <= x && x < 3.0) {
                auto sinc = [](double v) {
                    if (v == 0.0) {
                        return 1.0;
                    }
                    const double pi_v = v * 3.141592653589793238462643383279502884;
                    return std::sin(pi_v) / pi_v;
                };
                return sinc(x) * sinc(x / 3.0);
            }
            return 0.0;
        }

        if (x < 0.0) {
            x = -x;
        }

        if (algo == RESIZE_ALGO_BILINEAR) {
            return x < 1.0 ? 1.0 - x : 0.0;
        }

        constexpr double a = -0.5;
        if (x < 1.0) {
            return ((a + 2.0) * x - (a + 3.0)) * x * x + 1;
        }
        if (x < 2.0) {
            return (((x - 5) * x + 8) * x - 4) * a;
        }
        return 0.0;  // Zero outside [-2, 2]
    };

    // Clipping function for 8-bit values
    auto clip8 = [](int val) -> uint8_t {
        if (val < 0) return 0;
        if (val > 255) return 255;
        return static_cast<uint8_t>(val);
    };

    // Precompute filter coefficients for ONE dimension (horizontal or vertical)
    //
    // Parameters:
    //   inSize  - Number of pixels in input dimension (e.g., src_width or src_height)
    //   in0/in1 - source box extent (Pillow precompute_coeffs float params)
    //   outSize - Number of pixels in output dimension
    //   bounds  - [OUTPUT] Array of size outSize*2 storing input pixel ranges:
    //             bounds[xx*2+0] = first input pixel index for output pixel xx (xmin)
    //             bounds[xx*2+1] = number of input pixels for output pixel xx (xcnt)
    //   weights - [OUTPUT] Array of size outSize*ksize storing fixed-point filter weights
    //
    // Returns: kernel size (ksize)
    auto precompute_weights = [&](int inSize, float in0, float in1, int outSize,
                                 std::vector<int> & bounds, std::vector<int32_t> & weights) -> int {
        GGML_ASSERT(inSize > 0 && outSize > 0);
        double support, scale, filterscale;
        double center, ww;
        int xx, x, ksize, xmin, xmax;

        // Calculate scaling factor: ratio of input range to output size
        filterscale = scale = static_cast<double>(in1 - in0) / outSize;
        // For upsampling (scale < 1), keep filterscale = 1 to maintain filter sharpness
        // For downsampling (scale > 1), widen filter to prevent aliasing
        if (filterscale < 1.0) {
            filterscale = 1.0;
        }

        // Determine filter support radius and kernel size
        support = filter_support * filterscale;  // Widen filter when downsampling
        ksize = static_cast<int>(std::ceil(support)) * 2 + 1;  // Total pixels in kernel

        std::vector<double> pre_weights((size_t) outSize * ksize);  // Temporary weights
        bounds.resize((size_t) outSize * 2);

        const double inv_filterscale = 1.0 / filterscale;  // invariant over the loop (Pillow 13)

        // For each output pixel, compute its filter coefficients
        for (xx = 0; xx < outSize; xx++) {
            // Calculate the center position in input space (pixel-center convention: +0.5, box-aware)
            center = static_cast<double>(in0) + (xx + 0.5) * scale;
            ww = 0.0;  // Sum of weights for normalization

            // Determine the range of input pixels that contribute to this output pixel
            xmin = static_cast<int>(center - support + 0.5);
            if (xmin < 0) {
                xmin = 0;
            }

            xmax = static_cast<int>(center + support + 0.5);
            if (xmax > inSize) {
                xmax = inSize;
            }

            xmax -= xmin;

            // Compute filter weights for each contributing input pixel
            for (x = 0; x < xmax; x++) {
                // Distance from input pixel center to output pixel center in input space
                double w = resample_filter((x + xmin - center + 0.5) * inv_filterscale);
                pre_weights[(size_t) xx * ksize + x] = w;
                ww += w;  // Accumulate for normalization
            }

            // Normalize weights to sum to 1.0 (preserves brightness)
            for (x = 0; x < xmax; x++) {
                if (ww != 0.0) {
                    pre_weights[(size_t) xx * ksize + x] /= ww;
                }
            }

            // Zero-pad remaining kernel positions
            for (; x < ksize; x++) {
                pre_weights[(size_t) xx * ksize + x] = 0;
            }

            // Store input pixel range for this output pixel
            bounds[xx * 2 + 0] = xmin;
            bounds[xx * 2 + 1] = xmax;
        }

        // Convert floating-point coefficients to fixed-point integers
        weights.resize((size_t) outSize * ksize);

        // torchvision rounds the weights to int16, with as many fractional bits as the largest weight allows;
        // scaled back to PRECISION_BITS, they give the same output in the passes below
        int precision = PRECISION_BITS;
        if (int16_weights) {
            const double weight_max = *std::max_element(pre_weights.begin(), pre_weights.end());
            for (precision = 0; precision < PRECISION_BITS; precision++) {
                if (static_cast<int>(0.5 + weight_max * (1 << (precision + 1))) >= (1 << 15)) {
                    break;
                }
            }
        }

        const double fxp_scale = std::ldexp(1.0, precision); // 1.0 * 2^precision

        for (size_t i = 0; i < (size_t) outSize * ksize; i++) {
            // Pillow adds +/- 0.5 then truncates toward zero; std::round would round twice
            const double rounded = pre_weights[i] * fxp_scale + (pre_weights[i] < 0 ? -0.5 : 0.5);
            weights[i] = static_cast<int32_t>(rounded) * (1 << (PRECISION_BITS - precision));
        }

        return ksize;
    };

    // Horizontal resampling pass
    // Resizes width from src to out_nx, preserving height (offset = first source row)
    auto resample_horizontal = [&](const uint8_t * src, int in_nx, int in_ny,
                                   int out_nx, int offset,
                                   int ksize, const std::vector<int> & bounds, const std::vector<int32_t> & weights) {
        std::vector<uint8_t> out((size_t) out_nx * in_ny * 3);

        // Process each row independently
        for (int yy = 0; yy < in_ny; yy++) {
            const uint8_t * src_row = src + (size_t) (yy + offset) * in_nx * 3;
            uint8_t * dst_row = out.data() + (size_t) yy * out_nx * 3;

            // For each output pixel in this row
            for (int xx = 0; xx < out_nx; xx++) {
                const int xmin = bounds[xx * 2 + 0];  // First input pixel index
                const int xcnt = bounds[xx * 2 + 1];  // Number of input pixels
                const int32_t * k = &weights[xx * ksize];
                const uint8_t * p = src_row + (size_t) xmin * 3;

                // Accumulators for RGB channels, with rounding bias (0.5 in fixed-point)
                int32_t ss0 = 1 << (PRECISION_BITS - 1);
                int32_t ss1 = 1 << (PRECISION_BITS - 1);
                int32_t ss2 = 1 << (PRECISION_BITS - 1);

                // Convolve: sum weighted input pixels
                for (int x = 0; x < xcnt; x++) {
                    ss0 += p[0] * k[x];
                    ss1 += p[1] * k[x];
                    ss2 += p[2] * k[x];
                    p += 3;
                }

                // Convert back from fixed-point (divide by 2^PRECISION_BITS) and clamp to [0,255]
                dst_row[xx * 3 + 0] = clip8(ss0 >> PRECISION_BITS);
                dst_row[xx * 3 + 1] = clip8(ss1 >> PRECISION_BITS);
                dst_row[xx * 3 + 2] = clip8(ss2 >> PRECISION_BITS);
            }
        }

        return out;
    };

    // Vertical resampling pass
    // Resizes height from src to out_ny, preserving width (offset = first source row)
    auto resample_vertical = [&](const uint8_t * src, int in_nx,
                                 int out_ny, int offset,
                                 int ksize, const std::vector<int> & bounds, const std::vector<int32_t> & weight) {
        const size_t row_elems = (size_t) in_nx * 3;
        std::vector<uint8_t> out(row_elems * out_ny);
        std::vector<int32_t> acc(row_elems);

        // For each output row
        for (int yy = 0; yy < out_ny; yy++) {
            const int ymin = bounds[yy * 2 + 0];  // First input row index
            const int ycnt = bounds[yy * 2 + 1];  // Number of input rows
            const int32_t * k = &weight[yy * ksize];

            // Rounding bias (0.5 in fixed-point)
            std::fill(acc.begin(), acc.end(), 1 << (PRECISION_BITS - 1));

            // Convolve: accumulate each weighted input row
            for (int y = 0; y < ycnt; y++) {
                const uint8_t * src_row = src + (size_t) (offset + ymin + y) * row_elems;
                const int32_t w = k[y];
                for (size_t i = 0; i < row_elems; i++) {
                    acc[i] += src_row[i] * w;
                }
            }

            // Convert back from fixed-point and clamp to [0,255]
            uint8_t * dst_row = out.data() + (size_t) yy * row_elems;
            for (size_t i = 0; i < row_elems; i++) {
                dst_row[i] = clip8(acc[i] >> PRECISION_BITS);
            }
        }

        return out;
    };

    // LIMITATION (header): skip/order decisions use the FULL source dims, not
    // the box span — a sub-range box whose target equals a full-src dim skips
    // its pass (the focus-crop trap, Cluster C 2026-12-16).
    bool need_horizontal = (target_width != src_width);
    bool need_vertical = (target_height != src_height);

    // Precompute filter coefficients for both dimensions
    std::vector<int> bounds_horiz, bounds_vert;
    std::vector<int32_t> weights_horiz, weights_vert;
    int ksize_horiz = 0, ksize_vert = 0;

    // Pillow 13 pass order: vertical first when the height shrinks by more than
    // twice the width shrink (Resample.c `horizontal_first`). Same LIMITATION
    // as need_horizontal above: the full-src geometry, not the box span.
    const bool horizontal_first =
            !((src_height - target_height) > 0 &&
              (src_height - target_height) > (src_width - target_width) * 2);

    if (need_horizontal) {
        ksize_horiz = precompute_weights(src_width, bx0, bx1, target_width, bounds_horiz, weights_horiz);
    }

    if ((need_horizontal && horizontal_first) || need_vertical) {
        ksize_vert = precompute_weights(src_height, by0, by1, target_height, bounds_vert, weights_vert);
    }

    // Perform the resampling
    if (need_horizontal && need_vertical && horizontal_first) {
        // 12.3.0-equivalent order (band-limiting in Pillow 13 is an optimization
        // of the same per-row arithmetic): horizontal over all rows, then vertical.
        auto temp = resample_horizontal(src, src_width, src_height, target_width, 0, ksize_horiz, bounds_horiz, weights_horiz);
        std::memcpy(dst, resample_vertical(temp.data(), target_width, target_height, 0, ksize_vert, bounds_vert, weights_vert).data(),
                    (size_t) target_width * target_height * 3);
    } else if (need_horizontal && need_vertical) {
        // Pillow 13 vertical-first: V over full columns, then H.
        auto temp = resample_vertical(src, src_width, target_height, 0, ksize_vert, bounds_vert, weights_vert);
        std::memcpy(dst, resample_horizontal(temp.data(), src_width, target_height, target_width, 0, ksize_horiz, bounds_horiz, weights_horiz).data(),
                    (size_t) target_width * target_height * 3);
    } else if (need_horizontal) {
        std::memcpy(dst, resample_horizontal(src, src_width, src_height, target_width, 0, ksize_horiz, bounds_horiz, weights_horiz).data(),
                    (size_t) target_width * src_height * 3);
    } else if (need_vertical) {
        std::memcpy(dst, resample_vertical(src, src_width, target_height, 0, ksize_vert, bounds_vert, weights_vert).data(),
                    (size_t) src_width * target_height * 3);
    } else {
        // No resizing needed - direct copy
        std::memcpy(dst, src, (size_t) src_width * src_height * 3);
    }

    return true;
}

}  // namespace mtmd