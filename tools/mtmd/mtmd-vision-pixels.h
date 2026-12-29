#pragma once

// clairic-flash vision front-end pixel utils (S12a, recon §c-4 surface + the
// exact PIL/OpenCV/numpy semantics the orientation, focus, EXIF and alpha
// paths depend on). Every formula cites its reference source; batteries pin
// each op against oracle-recorded goldens (tests/test-vision-pipeline.cpp).

#include "mtmd-vision.h"

#include <array>
#include <vector>

namespace clair_pix {

using clair_vision::rgb_bitmap;

// --- grayscale (Pillow Convert.c:39-42) -------------------------------------
// L24 = (R*19595 + G*38470 + B*7471 + 0x8000) >> 16

// Single-channel gray image (mode "L").
struct gray_image {
    int  width  = 0;
    int  height = 0;
    std::vector<uint8_t> pixels; // width * height
};

uint8_t l24(uint8_t r, uint8_t g, uint8_t b);
gray_image to_grayscale(const rgb_bitmap & image); // convert("L")

// Pillow Image.thumbnail((max_w, max_h)) semantics for mode "L" (Pillow 13.0.0
// Image.py + Resample.c + Reduce.c): fits -> copy; else aspect-preserving
// target (round_aspect with the thumbnail key functions), optional integer
// box-reduce (reducing_gap=2.0, ImagingReduce + ImagingReduceCorners formula),
// then BICUBIC resize over the (possibly shifted) box.
gray_image thumbnail_l(const gray_image & src, int max_w, int max_h);
// ImagingReduce formula for mode "L" (box in absolute source coords; box[0]==box[1]==0
// on the thumbnail path). Unwritten remainder rows/cols do not exist here: the
// formula covers every output cell (Pillow's pair-stepping is exact integer addition).
gray_image reduce_l(const gray_image & in, const int box[4], int xscale, int yscale);

// --- Otsu threshold (OpenCV cv2.threshold THRESH_BINARY_INV | THRESH_OTSU) ---
// Exact getThreshVal_Otsu accumulation order (double, FLT_EPSILON guards,
// strict `>` scan -> first maximum-variance threshold). Returns threshold t.
int otsu_threshold(const uint8_t * src, size_t n);
// Application: dst = src > t ? 0 : 255 (BINARY_INV, maxval 255).
void threshold_binary_inv(const uint8_t * src, size_t n, int t, uint8_t * dst);

// --- connected components (cv2.connectedComponentsWithStats, connectivity=8) --
// Foreground = ink != 0. Stats per component: {left, top, width, height, area};
// label order is raster-scan (cv2 order); the reference consumes stats
// order-independently (per-stem vote sums + counts + median).
struct cc_stats { int left, top, width, height, area; };
std::vector<cc_stats> connected_components_8(const uint8_t * ink, int w, int h);

// --- medians ----------------------------------------------------------------
// numpy.median: sort; odd -> middle; even -> mean of the two middle values.
double median_double(std::vector<double> v);
// Pillow ImageStat.median semantics per band: histogram walk, first bin j with
// cumulative count > count//2 (strict); empty band -> 255.
std::array<int, 3> stat_median_rgb(const rgb_bitmap & image);

// --- numpy int8 surface (recon §c-4, shared with downstream modules) ---------
std::vector<int8_t> diff_i8(const std::vector<int8_t> & a, const std::vector<int8_t> & b); // wrap-around subtract
std::vector<int8_t> pad_row_1_1(const std::vector<int8_t> & row); // np.pad(x, (1, 1)) zeros
std::vector<size_t> flatnonzero(const std::vector<int8_t> & a);   // indices of != 0
std::vector<bool>   any_axis1(const uint8_t * mask, int w, int h); // row-any of a 2-D 0/1 mask

// --- pure pixel permutations (== PIL transpose / rotate(±90/180, expand=True)) --
rgb_bitmap flip_lr(const rgb_bitmap & in);    // Transpose.FLIP_LEFT_RIGHT (EXIF 2)
rgb_bitmap flip_tb(const rgb_bitmap & in);    // Transpose.FLIP_TOP_BOTTOM (EXIF 4)
rgb_bitmap rotate_180(const rgb_bitmap & in); // Transpose.ROTATE_180 (EXIF 3); rotate(-180, expand)
rgb_bitmap rotate_cw90(const rgb_bitmap & in);  // rotate(-90, expand=True); Transpose.ROTATE_270 (EXIF 6)
rgb_bitmap rotate_ccw90(const rgb_bitmap & in); // rotate(90, expand=True); Transpose.ROTATE_90 (EXIF 8)
rgb_bitmap transpose_diagonal(const rgb_bitmap & in);      // Transpose.TRANSPOSE (EXIF 5)
rgb_bitmap transpose_anti_diagonal(const rgb_bitmap & in); // Transpose.TRANSVERSE (EXIF 7)
// ImageOps.exif_transpose map: 2..8 -> the permutation above; anything else
// (missing/1/>8) -> out = copy of in, returns false ("no transposition").
bool exif_transpose_rgb(const rgb_bitmap & in, int orientation, rgb_bitmap & out);

// --- alpha over white (api.py to_pil paste path) ------------------------------
// PIL paste(rgba, mask=A) onto white: BLEND(mask, dst, src) per channel with
//   DIV255(v) = tmp = v + 128; ((tmp >> 8) + tmp) >> 8   (ImagingUtils.h:23-27)
//   v = dst*(255-a) + src*a, dst = 255 (white), a = alpha byte.
// Source RGB channels only (alpha dropped, empirically pinned).
void alpha_over_white(const uint8_t * rgba, int w, int h, rgb_bitmap & out);
inline uint8_t div255(int v) {
    const int tmp = v + 128;
    return static_cast<uint8_t>(((tmp >> 8) + tmp) >> 8);
}

// --- EXIF orientation extraction ---------------------------------------------
// TIFF IFD0 tag 0x0112 (Orientation), SHORT; -1 when absent/unparseable.
// TIFF blob may carry the optional "Exif\0\0" prefix (Exif.load strips it;
// JPEG APP1 payload keeps it, PNG eXIf chunk is raw TIFF, WebP EXIF chunk
// per libwebp spec — all pinned empirically in tests/test-vision-media.cpp).
int exif_orientation_from_tiff(const uint8_t * tiff, size_t n);
int exif_orientation_jpeg(const uint8_t * data, size_t n);
int exif_orientation_png(const uint8_t * data, size_t n);
int exif_orientation_webp(const uint8_t * data, size_t n);

}  // namespace clair_pix