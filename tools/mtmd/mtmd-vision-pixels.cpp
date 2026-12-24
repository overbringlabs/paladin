// clairic-flash vision front-end pixel utils (S12a) — implementation cites the
// reference source for every formula; see mtmd-vision-pixels.h.

#include "mtmd-vision-pixels.h"

#include "mtmd-resize.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace clair_pix {

using clair_vision::rgb_bitmap;

// --- grayscale (Pillow Convert.c:39-42) --------------------------------------

uint8_t l24(uint8_t r, uint8_t g, uint8_t b) {
    const uint32_t v = (uint32_t) r * 19595u + (uint32_t) g * 38470u + (uint32_t) b * 7471u + 0x8000u;
    return static_cast<uint8_t>(v >> 16);
}

gray_image to_grayscale(const rgb_bitmap & image) {
    gray_image out;
    out.width  = image.width;
    out.height = image.height;
    out.pixels.resize((size_t) image.width * image.height);
    for (size_t i = 0, j = 0; j < out.pixels.size(); i += 3, j++) {
        out.pixels[j] = l24(image.pixels[i], image.pixels[i + 1], image.pixels[i + 2]);
    }
    return out;
}

// --- thumbnail (Pillow 13.0.0 Image.py thumbnail + resize(reducing_gap) + Reduce.c) ---

template <typename KeyFn>
static int round_aspect_pair(double number, KeyFn key) {
    // max(min(floor(number), ceil(number), key=key), 1) — min keeps the first
    // candidate on ties (floor), matching Python's left-to-right scan.
    const int fl = static_cast<int>(std::floor(number));
    const int ce = static_cast<int>(std::ceil(number));
    int chosen = fl;
    const double kf = key(fl);
    const double kc = key(ce);
    if (kc < kf) {
        chosen = ce;
    }
    return std::max(chosen, 1);
}

// key for the x-branch: abs(aspect - n / y)
static double key_x_branch(int n, double aspect, int y) {
    return std::abs(aspect - (double) n / y);
}
// key for the y-branch: 0 if n == 0 else abs(aspect - x / n)
static double key_y_branch(int n, double aspect, int x) {
    return n == 0 ? 0.0 : std::abs(aspect - (double) x / n);
}

static uint32_t division_uint32(int divider) {
    // Pillow Reduce.c: division_UINT32(divider, 8)
    const int max_dividend = 256 * divider;             // (1 << 8) * divider (INT)
    const double max_int = 4294967296.0;                // (1 << 30) * 4.0
    return static_cast<uint32_t>(max_int / max_dividend);
}

gray_image reduce_l(const gray_image & in, const int box[4], int xscale, int yscale) {
    // ImagingReduce: output size rounds up, minimum 1x1:
    //   ((box[2] - 1) / xscale + 1, (box[3] - 1) / yscale + 1)
    gray_image out;
    out.width  = (box[2] - 1) / xscale + 1;
    out.height = (box[3] - 1) / yscale + 1;
    out.pixels.assign((size_t) out.width * out.height, 0);

    const int ix = box[0], iy = box[1];
    const int cols = box[2] / xscale;   // interior columns (floor)
    const int rows = box[3] / yscale;   // interior rows (floor)

    // Interior cells — ImagingReduceNxN formula. Pillow pair-steps the block
    // sums; integer addition is exact and order-free, so the plain block sum
    // is identical (amend = n/2, multiplier = division_UINT32(n, 8), out =
    // (ss * multiplier) >> 24 with UINT32 wrap).
    {
        const int n = xscale * yscale;
        const uint32_t multiplier = division_uint32(n);
        const uint32_t amend = (uint32_t) (n / 2);
        for (int y = 0; y < rows; y++) {
            const int yy_from = iy + y * yscale;
            for (int x = 0; x < cols; x++) {
                const int xx_from = ix + x * xscale;
                uint32_t ss = amend;
                for (int yy = yy_from; yy < yy_from + yscale; yy++) {
                    const uint8_t * line = &in.pixels[(size_t) yy * in.width];
                    for (int xx = xx_from; xx < xx_from + xscale; xx++) {
                        ss += line[xx];
                    }
                }
                out.pixels[(size_t) y * out.width + x] = static_cast<uint8_t>((ss * multiplier) >> 24);
            }
        }
    }

    // ImagingReduceCorners — right remainder column
    if (box[2] % xscale) {
        const int n = (box[2] % xscale) * yscale;
        const uint32_t multiplier = division_uint32(n);
        const uint32_t amend = (uint32_t) (n / 2);
        const int x = cols;
        for (int y = 0; y < rows; y++) {
            uint32_t ss = amend;
            for (int yy = iy + y * yscale; yy < iy + y * yscale + yscale; yy++) {
                const uint8_t * line = &in.pixels[(size_t) yy * in.width];
                for (int xx = ix + x * xscale; xx < ix + box[2]; xx++) {
                    ss += line[xx];
                }
            }
            out.pixels[(size_t) y * out.width + x] = static_cast<uint8_t>((ss * multiplier) >> 24);
        }
    }
    // ImagingReduceCorners — bottom remainder row
    if (box[3] % yscale) {
        const int n = xscale * (box[3] % yscale);
        const uint32_t multiplier = division_uint32(n);
        const uint32_t amend = (uint32_t) (n / 2);
        const int y = rows;
        for (int x = 0; x < cols; x++) {
            uint32_t ss = amend;
            for (int yy = iy + y * yscale; yy < iy + box[3]; yy++) {
                const uint8_t * line = &in.pixels[(size_t) yy * in.width];
                for (int xx = ix + x * xscale; xx < ix + x * xscale + xscale; xx++) {
                    ss += line[xx];
                }
            }
            out.pixels[(size_t) y * out.width + x] = static_cast<uint8_t>((ss * multiplier) >> 24);
        }
    }
    // ImagingReduceCorners — bottom-right corner cell
    if (box[2] % xscale && box[3] % yscale) {
        const int n = (box[2] % xscale) * (box[3] % yscale);
        const uint32_t multiplier = division_uint32(n);
        const uint32_t amend = (uint32_t) (n / 2);
        uint32_t ss = amend;
        const int x = cols, y = rows;
        for (int yy = iy + y * yscale; yy < iy + box[3]; yy++) {
            const uint8_t * line = &in.pixels[(size_t) yy * in.width];
            for (int xx = ix + x * xscale; xx < ix + box[2]; xx++) {
                ss += line[xx];
            }
        }
        out.pixels[(size_t) y * out.width + x] = static_cast<uint8_t>((ss * multiplier) >> 24);
    }
    return out;
}

gray_image thumbnail_l(const gray_image & src, int max_w, int max_h) {
    // provided_size = tuple(map(math.floor, size)) — the orientation caller
    // passes integer (1600, 1600); floor is identity.
    const int W = src.width, H = src.height;

    gray_image copy = src;
    if (max_w >= W && max_h >= H) {
        return copy; // preserve_aspect_ratio -> None: no resize
    }

    const double aspect = (double) W / H;
    int x, y;
    if ((double) max_w / max_h >= aspect) {
        // x = round_aspect(y * aspect, key=lambda n: abs(aspect - n / y))
        const double number = max_h * aspect;
        x = round_aspect_pair(number, [&](int n) { return key_x_branch(n, aspect, max_h); });
        y = max_h;
    } else {
        // y = round_aspect(x / aspect, key=lambda n: 0 if n == 0 else abs(aspect - x / n))
        const double number = max_w / aspect;
        y = round_aspect_pair(number, [&](int n) { return key_y_branch(n, aspect, max_w); });
        x = max_w;
    }

    if (W == x && H == y) {
        return copy; // self.size == final_size -> resize returns self.copy()
    }

    // Image.resize((x, y), BICUBIC, box=(0,0,W,H), reducing_gap=2.0)
    int factor_x = (int) ((double) W / x / 2.0);
    if (factor_x == 0) factor_x = 1; // `or 1`
    int factor_y = (int) ((double) H / y / 2.0);
    if (factor_y == 0) factor_y = 1;

    const gray_image * cur = &src;
    gray_image reduced;
    double bx0 = 0.0, bx1 = (double) W, by0 = 0.0, by1 = (double) H;
    if (factor_x > 1 || factor_y > 1) {
        // _get_safe_box((x, y), BICUBIC, (0, 0, W, H)) — filter_support = 2.0 - 0.5
        const double scale_x = (double) W / x;
        const double scale_y = (double) H / y;
        const double support_x = 1.5 * scale_x;
        const double support_y = 1.5 * scale_y;
        int rb[4] = {
            std::max(0, (int) (0.0 - support_x)),
            std::max(0, (int) (0.0 - support_y)),
            std::min(W, (int) std::ceil(x + support_x)),
            std::min(H, (int) std::ceil(y + support_y)),
        };
        reduced = reduce_l(src, rb, factor_x, factor_y);
        cur = &reduced;
        // box = ((box0 - rb0)/fx, (box1 - rb1)/fy, (box2 - rb0)/fx, (box3 - rb1)/fy)
        bx0 = (0.0 - rb[0]) / factor_x;
        bx1 = ((double) W - rb[0]) / factor_x;
        by0 = (0.0 - rb[1]) / factor_y;
        by1 = ((double) H - rb[1]) / factor_y;
    }

    // Final BICUBIC resize over the (shifted) box. The core resamples RGB;
    // L data is replicated per channel — the separable filter is per-channel
    // with identical weights and quantization, so channel 0 of the result is
    // bit-identical to a single-channel resample.
    std::vector<uint8_t> replicated((size_t) cur->width * cur->height * 3);
    for (size_t i = 0, j = 0; j < cur->pixels.size(); i += 3, j++) {
        const uint8_t v = cur->pixels[j];
        replicated[i] = replicated[i + 1] = replicated[i + 2] = v;
    }
    gray_image out;
    out.width  = x;
    out.height = y;
    out.pixels.assign((size_t) x * y * 3, 0);
    mtmd::resize_pillow_rgb(replicated.data(), cur->width, cur->height, out.pixels.data(),
                            x, y, RESIZE_ALGO_BICUBIC, bx0, bx1, by0, by1);
    for (size_t i = 0, j = 0; j < out.pixels.size() / 3; i += 3, j++) {
        out.pixels[j] = out.pixels[i];
    }
    out.pixels.resize((size_t) x * y);
    return out;
}

// --- Otsu (OpenCV getThreshVal_Otsu, modules/imgproc/src/thresh.cpp) ----------

#include <cfloat>

int otsu_threshold(const uint8_t * src, size_t n) {
    std::vector<int> h(256, 0);
    for (size_t i = 0; i < n; i++) {
        h[src[i]]++;
    }
    const double scale = 1.0 / (double) n;
    double mu = 0.0;
    for (int i = 0; i < 256; i++) {
        mu += i * (double) h[i];
    }
    mu *= scale;

    double mu1 = 0.0, q1 = 0.0;
    double max_sigma = 0.0, max_val = 0.0;
    for (int i = 0; i < 256; i++) {
        const double p_i = h[i] * scale;
        mu1 *= q1;          // OpenCV's exact (quirky) accumulation order — mirrored verbatim
        q1 += p_i;
        const double q2 = 1.0 - q1;
        if (std::min(q1, q2) < (double) FLT_EPSILON || std::max(q1, q2) > 1.0 - (double) FLT_EPSILON) {
            continue;
        }
        mu1 = (mu1 + i * p_i) / q1;
        const double mu2 = (mu - q1 * mu1) / q2;
        const double sigma = q1 * q2 * (mu1 - mu2) * (mu1 - mu2);
        if (sigma > max_sigma) { // strict > -> first maximum-variance threshold
            max_sigma = sigma;
            max_val = i;
        }
    }
    return static_cast<int>(max_val);
}

void threshold_binary_inv(const uint8_t * src, size_t n, int t, uint8_t * dst) {
    // cv2 THRESH_BINARY_INV with maxval 255: dst = src > t ? 0 : 255
    for (size_t i = 0; i < n; i++) {
        dst[i] = src[i] > (uint8_t) std::max(0, std::min(255, t)) ? 0 : 255;
    }
}

// --- connected components (cv2.connectedComponentsWithStats, connectivity=8) ---

std::vector<cc_stats> connected_components_8(const uint8_t * ink, int w, int h) {
    std::vector<cc_stats> out;
    std::vector<char> visited((size_t) w * h, 0);
    std::vector<size_t> stack;
    static const int dx[8] = {-1, 0, 1, -1, 1, -1, 0, 1};
    static const int dy[8] = {-1, -1, -1, 0, 1, 0, -1, 1};

    for (int start_y = 0; start_y < h; start_y++) {
        for (int start_x = 0; start_x < w; start_x++) {
            const size_t s = (size_t) start_y * w + start_x;
            if (!ink[s] || visited[s]) {
                continue;
            }
            // BFS the 8-connected component (label order irrelevant to the
            // reference consumption; raster-scan for determinism)
            visited[s] = 1;
            stack.clear();
            stack.push_back(s);
            cc_stats st;
            st.left = st.top = INT32_MAX;
            st.width = st.height = 0;
            st.area = 0;
            for (size_t k = 0; k < stack.size(); k++) {
                const size_t p = stack[k];
                const int px = (int) (p % w), py = (int) (p / w);
                st.left  = std::min(st.left, px);
                st.top   = std::min(st.top, py);
                st.width = std::max(st.width, px + 1);
                st.height = std::max(st.height, py + 1);
                st.area++;
                for (int d = 0; d < 8; d++) {
                    const int nx = px + dx[d], ny = py + dy[d];
                    if (nx < 0 || ny < 0 || nx >= w || ny >= h) {
                        continue;
                    }
                    const size_t np = (size_t) ny * w + nx;
                    if (ink[np] && !visited[np]) {
                        visited[np] = 1;
                        stack.push_back(np);
                    }
                }
            }
            // bbox normalization (width/height are cv2 bbox extents)
            st.width  = st.width - st.left;
            st.height = st.height - st.top;
            out.push_back(st);
        }
    }
    return out;
}

// --- medians ------------------------------------------------------------------

double median_double(std::vector<double> v) {
    if (v.empty()) {
        return 0.0; // unreachable from the reference paths (guarded by counts)
    }
    const size_t n = v.size();
    std::nth_element(v.begin(), v.begin() + n / 2, v.end());
    const double hi = v[n / 2];
    if (n % 2 == 1) {
        return hi;
    }
    const double lo = *std::max_element(v.begin(), v.begin() + n / 2);
    return (lo + hi) / 2.0; // numpy: mean of the two middle values
}

std::array<int, 3> stat_median_rgb(const rgb_bitmap & image) {
    // Pillow ImageStat.median: per-band histogram walk, first bin with
    // cumulative count > count // 2 (strict); empty -> 255.
    std::array<int, 3> result = {255, 255, 255};
    const size_t count = (size_t) image.width * image.height;
    if (count == 0) {
        return result;
    }
    for (int band = 0; band < 3; band++) {
        std::vector<long> hist(256, 0);
        for (size_t i = band; i < image.pixels.size(); i += 3) {
            hist[image.pixels[i]]++;
        }
        const long half = (long) (count / 2);
        long s = 0;
        int j = 255;
        for (j = 0; j < 256; j++) {
            s += hist[j];
            if (s > half) {
                break;
            }
        }
        result[band] = j;
    }
    return result;
}

// --- numpy int8 surface ---------------------------------------------------------

std::vector<int8_t> diff_i8(const std::vector<int8_t> & a, const std::vector<int8_t> & b) {
    std::vector<int8_t> out(a.size());
    for (size_t i = 0; i < a.size(); i++) {
        out[i] = static_cast<int8_t>((int) a[i] - (int) b[i]); // int8 wrap-around
    }
    return out;
}

std::vector<int8_t> pad_row_1_1(const std::vector<int8_t> & row) {
    std::vector<int8_t> out(row.size() + 2, 0); // np.pad(x, (1, 1)) zero pad
    std::memcpy(out.data() + 1, row.data(), row.size());
    return out;
}

std::vector<size_t> flatnonzero(const std::vector<int8_t> & a) {
    std::vector<size_t> out;
    for (size_t i = 0; i < a.size(); i++) {
        if (a[i] != 0) {
            out.push_back(i);
        }
    }
    return out;
}

std::vector<bool> any_axis1(const uint8_t * mask, int w, int h) {
    std::vector<bool> out(h, false);
    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            if (mask[(size_t) y * w + x]) {
                out[y] = true;
                break;
            }
        }
    }
    return out;
}

// --- pure pixel permutations -----------------------------------------------------

rgb_bitmap flip_lr(const rgb_bitmap & in) {
    rgb_bitmap out;
    out.width = in.width; out.height = in.height;
    out.pixels.resize(in.pixels.size());
    for (int y = 0; y < in.height; y++) {
        for (int x = 0; x < in.width; x++) {
            std::memcpy(&out.pixels[((size_t) y * in.width + x) * 3],
                        &in.pixels[((size_t) y * in.width + (in.width - 1 - x)) * 3], 3);
        }
    }
    return out;
}

rgb_bitmap flip_tb(const rgb_bitmap & in) {
    rgb_bitmap out;
    out.width = in.width; out.height = in.height;
    out.pixels.resize(in.pixels.size());
    for (int y = 0; y < in.height; y++) {
        std::memcpy(&out.pixels[(size_t) y * in.width * 3],
                    &in.pixels[(size_t) (in.height - 1 - y) * in.width * 3],
                    (size_t) in.width * 3);
    }
    return out;
}

rgb_bitmap rotate_180(const rgb_bitmap & in) {
    rgb_bitmap out;
    out.width = in.width; out.height = in.height;
    out.pixels.resize(in.pixels.size());
    for (int y = 0; y < in.height; y++) {
        std::memcpy(&out.pixels[(size_t) y * in.width * 3],
                    &in.pixels[(size_t) (in.height - 1 - y) * in.width * 3],
                    (size_t) in.width * 3);
        // reverse columns (pairwise swap — a sequential copy overwrites the
        // source pixel before its mirror position is read)
        for (int x = 0; x < in.width / 2; x++) {
            uint8_t * a = &out.pixels[((size_t) y * in.width + x) * 3];
            uint8_t * b = &out.pixels[((size_t) y * in.width + (in.width - 1 - x)) * 3];
            const uint8_t t0 = a[0], t1 = a[1], t2 = a[2];
            a[0] = b[0]; a[1] = b[1]; a[2] = b[2];
            b[0] = t0;  b[1] = t1;  b[2] = t2;
        }
    }
    return out;
}

rgb_bitmap rotate_cw90(const rgb_bitmap & in) {
    // rotate(-90, expand=True): out[y'][x'] = in[H-1-x'][y']; out dims (W x H -> H wide, W tall)
    const int W = in.width, H = in.height;
    rgb_bitmap out;
    out.width = H; out.height = W;
    out.pixels.resize((size_t) W * H * 3);
    for (int yp = 0; yp < W; yp++) {          // out row
        for (int xp = 0; xp < H; xp++) {      // out col
            const uint8_t * src = &in.pixels[((size_t) (H - 1 - xp) * W + yp) * 3];
            std::memcpy(&out.pixels[((size_t) yp * H + xp) * 3], src, 3);
        }
    }
    return out;
}

rgb_bitmap rotate_ccw90(const rgb_bitmap & in) {
    // rotate(90, expand=True): out[y'][x'] = in[x'][W-1-y']; out dims (H wide, W tall)
    const int W = in.width, H = in.height;
    rgb_bitmap out;
    out.width = H; out.height = W;
    out.pixels.resize((size_t) W * H * 3);
    for (int yp = 0; yp < W; yp++) {
        for (int xp = 0; xp < H; xp++) {
            const uint8_t * src = &in.pixels[((size_t) xp * W + (W - 1 - yp)) * 3];
            std::memcpy(&out.pixels[((size_t) yp * H + xp) * 3], src, 3);
        }
    }
    return out;
}

rgb_bitmap transpose_diagonal(const rgb_bitmap & in) {
    // Transpose.TRANSPOSE: out[r][c] = in[c][r]; out dims (H wide, W tall)
    const int W = in.width, H = in.height;
    rgb_bitmap out;
    out.width = H; out.height = W;
    out.pixels.resize((size_t) W * H * 3);
    for (int r = 0; r < W; r++) {
        for (int c = 0; c < H; c++) {
            std::memcpy(&out.pixels[((size_t) r * H + c) * 3],
                        &in.pixels[((size_t) c * W + r) * 3], 3);
        }
    }
    return out;
}

rgb_bitmap transpose_anti_diagonal(const rgb_bitmap & in) {
    // Transpose.TRANSVERSE: out[r][c] = in[H-1-c][W-1-r]; out dims (H wide, W tall)
    const int W = in.width, H = in.height;
    rgb_bitmap out;
    out.width = H; out.height = W;
    out.pixels.resize((size_t) W * H * 3);
    for (int r = 0; r < W; r++) {
        for (int c = 0; c < H; c++) {
            std::memcpy(&out.pixels[((size_t) r * H + c) * 3],
                        &in.pixels[((size_t) (H - 1 - c) * W + (W - 1 - r)) * 3], 3);
        }
    }
    return out;
}

bool exif_transpose_rgb(const rgb_bitmap & in, int orientation, rgb_bitmap & out) {
    // ImageOps.exif_transpose method map (Pillow 13.0.0 ImageOps.py:760-768)
    switch (orientation) {
        case 2: out = flip_lr(in);            return true;
        case 3: out = rotate_180(in);         return true;
        case 4: out = flip_tb(in);            return true;
        case 5: out = transpose_diagonal(in); return true;
        case 6: out = rotate_cw90(in);        return true;  // ROTATE_270
        case 7: out = transpose_anti_diagonal(in); return true;
        case 8: out = rotate_ccw90(in);       return true;  // ROTATE_90
        default: out = in;                    return false; // missing/1/>8: copy, no transpose
    }
}

// --- alpha over white -----------------------------------------------------------

void alpha_over_white(const uint8_t * rgba, int w, int h, rgb_bitmap & out) {
    // PIL paste(rgba, mask=A) onto white (api.py to_pil): per channel
    // BLEND(a, dst=255, src) = DIV255(255*(255-a) + src*a); src RGB channels
    // only (alpha dropped — empirically pinned).
    out.width = w; out.height = h;
    out.pixels.resize((size_t) w * h * 3);
    for (size_t i = 0, j = 0; j < (size_t) w * h * 3; i += 4, j += 3) {
        const int a = rgba[i + 3];
        for (int c = 0; c < 3; c++) {
            const int v = 255 * (255 - a) + (int) rgba[i + c] * a;
            out.pixels[j + c] = div255(v);
        }
    }
}

// --- EXIF orientation extraction ---------------------------------------------------

static uint16_t read_u16(const uint8_t * p, bool little) {
    return little ? (uint16_t) (p[0] | ((uint16_t) p[1] << 8))
                  : (uint16_t) ((p[0] << 8) | p[1]);
}

static uint32_t read_u32(const uint8_t * p, bool little) {
    return little ? ((uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24))
                  : ((uint32_t) p[0] << 24 | (uint32_t) p[1] << 16 | (uint32_t) p[2] << 8 | (uint32_t) p[3]);
}

int exif_orientation_from_tiff(const uint8_t * tiff, size_t n) {
    // Exif.load strips an optional "Exif\0\0" prefix (JPEG APP1 payload carries
    // it; PNG eXIf / WebP EXIF chunks are raw TIFF). Then standard TIFF:
    // endian mark, 42, IFD0 offset; entries of 12 bytes; tag 0x0112 SHORT count 1.
    size_t off = 0;
    if (n >= 6 && std::memcmp(tiff, "Exif\0\0", 6) == 0) {
        off = 6;
    }
    if (off + 8 > n) {
        return -1;
    }
    const uint8_t * p = tiff + off;
    const size_t remaining = n - off;
    bool little;
    if (p[0] == 'I' && p[1] == 'I')      little = true;
    else if (p[0] == 'M' && p[1] == 'M') little = false;
    else return -1;
    if (read_u16(p + 2, little) != 42) {
        return -1; // only the original TIFF format (not Big TIFF)
    }
    const uint32_t ifd0 = read_u32(p + 4, little);
    if ((uint64_t) ifd0 + 2 > remaining) {
        return -1;
    }
    const uint8_t * entries = p + ifd0;
    const uint16_t count = read_u16(entries, little);
    for (uint16_t i = 0; i < count; i++) {
        const uint8_t * e = entries + 2 + (size_t) i * 12;
        if ((size_t) ((e - p) + 12) > remaining) {
            return -1;
        }
        const uint16_t tag = read_u16(e, little);
        if (tag != 0x0112) {
            continue;
        }
        const uint16_t type = read_u16(e + 2, little);
        const uint32_t value_count = read_u32(e + 4, little);
        if (type != 3 || value_count != 1) {
            return -1; // Orientation is SHORT[1]; anything else: not our business
        }
        // SHORT count 1 fits in the 4-byte value field (inline)
        const uint16_t value = read_u16(e + 8, little);
        return value;
    }
    return -1; // tag absent
}

int exif_orientation_jpeg(const uint8_t * data, size_t n) {
    // Scan JPEG markers for the first APP1 (0xE1) whose payload starts with
    // "Exif\0\0" (Pillow JpegImagePlugin stores the full APP1 payload;
    // subsequent APP1s append prefix-stripped — first segment wins here).
    if (n < 2) {
        return -1;
    }
    size_t i = 0;
    if (!(data[0] == 0xFF && data[1] == 0xD8)) {
        return -1; // SOI
    }
    i = 2;
    while (i + 1 < n) {
        if (data[i] != 0xFF) {
            return -1; // left the marker segment (entropy data)
        }
        // skip fill bytes
        while (i + 1 < n && data[i + 1] == 0xFF) {
            i++;
        }
        if (i + 1 >= n) {
            return -1;
        }
        const uint8_t marker = data[++i];
        if (marker == 0xD8 || marker == 0x01 || (marker >= 0xD0 && marker <= 0xD7) || marker == 0xD9) {
            i++; // standalone marker, no payload
            if (marker == 0xD9) {
                return -1;
            }
            continue;
        }
        if (i + 2 >= n) {
            return -1;
        }
        const uint16_t length = (uint16_t) ((data[i + 1] << 8) | data[i + 2]);
        // segment: marker code at i, length field at i+1..i+2 (length includes
        // itself), payload at i+3..i+length; the next FF marker follows at
        // i+length+1 — the whole segment must sit inside the buffer.
        if (length < 2 || (size_t) i + length + 1 > n) {
            return -1;
        }
        const uint8_t * payload = data + i + 3;
        const size_t payload_len = length - 2;
        if (marker == 0xE1 && payload_len >= 6 && std::memcmp(payload, "Exif\0\0", 6) == 0) {
            return exif_orientation_from_tiff(payload, payload_len);
        }
        if (marker == 0xDA) {
            return -1; // SOS: entropy-coded data follows
        }
        i += length + 1; // length field sits at i+1; the next FF marker follows the segment
    }
    return -1;
}

int exif_orientation_png(const uint8_t * data, size_t n) {
    // PNG signature + chunks; first eXIf chunk data is raw TIFF (Pillow
    // prepends "Exif\0\0" for Exif.load, which strips it — net: raw chunk).
    static const uint8_t sig[8] = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n'};
    if (n < 8 || std::memcmp(data, sig, 8) != 0) {
        return -1;
    }
    size_t i = 8;
    while (i + 12 <= n) {
        const uint32_t length = read_u32(data + i, false);
        const uint8_t * type = data + i + 4;
        const uint8_t * chunk = data + i + 8;
        if ((size_t) i + 8 + length + 4 > n) {
            return -1;
        }
        if (length > 0 && std::memcmp(type, "eXIf", 4) == 0) {
            return exif_orientation_from_tiff(chunk, length);
        }
        if (std::memcmp(type, "IEND", 4) == 0) {
            return -1;
        }
        i += 12 + length;
    }
    return -1;
}

int exif_orientation_webp(const uint8_t * data, size_t n) {
    // RIFF....WEBP container; first "EXIF" chunk payload (Pillow WebP
    // WebPImagePlugin maps the chunk tag to info["exif"] verbatim).
    if (n < 12 || std::memcmp(data, "RIFF", 4) != 0 || std::memcmp(data + 8, "WEBP", 4) != 0) {
        return -1;
    }
    size_t i = 12;
    while (i + 8 <= n) {
        const char fourcc[4] = {(char) data[i], (char) data[i + 1], (char) data[i + 2], (char) data[i + 3]};
        const uint32_t size = read_u32(data + i + 4, true);
        const uint8_t * chunk = data + i + 8;
        if ((size_t) i + 8 + size > n) {
            return -1;
        }
        if (std::memcmp(fourcc, "EXIF", 4) == 0) {
            return exif_orientation_from_tiff(chunk, size);
        }
        i += 8 + size + (size & 1); // chunks pad to even size
    }
    return -1;
}

}  // namespace clair_pix