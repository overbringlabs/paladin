// clairic-flash focus crop (S12a) — port of /tmp/clairic-ref/clairic_runtime/
// image_focus.py focus_document (reference-exact). Batteries pin against the
// oracle-recorded vision-pipeline.json focus section (oracle venv Pillow 13.0.0)
// and the Cluster C image-focus goldens (tests/goldens/image-focus.json).
// 2026-12-16 (Cluster C, jidoka find): the resize is an explicit crop + no-box
// call — the core box path is not crop-equivalent on sub-range boxes
// (mtmd-resize.h LIMITATION); crop-then-no-box reproduces all 31 focus
// goldens bit-exact (local PIL 12.3.0 + oracle PIL 13.0.0).

#include "mtmd-vision.h"
#include "mtmd-resize.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

namespace clair_vision {

bool bbox_non_white(const rgb_bitmap & image, int & left, int & top, int & right, int & bottom) {
    // ImageChops.difference(image, white).getbbox():
    //   difference is |a - b| per band — a pixel is zero iff every band equals
    //   white (255); getbbox returns the half-open box of nonzero pixels
    //   (right/bottom one past the last nonzero). Absolute value is irrelevant
    //   to the zero test, so the bbox reduces to the non-white extent.
    bool any = false;
    int x0 = std::numeric_limits<int>::max(), y0 = std::numeric_limits<int>::max();
    int x1 = -1, y1 = -1;
    for (int y = 0; y < image.height; y++) {
        const uint8_t * row = &image.pixels[(size_t) y * image.stride()];
        for (int x = 0; x < image.width; x++) {
            if (row[x * 3] != 255 || row[x * 3 + 1] != 255 || row[x * 3 + 2] != 255) {
                any = true;
                x0 = std::min(x0, x);
                y0 = std::min(y0, y);
                x1 = std::max(x1, x);
                y1 = std::max(y1, y);
            }
        }
    }
    if (!any) {
        return false; // bounds is None
    }
    left = x0; top = y0; right = x1 + 1; bottom = y1 + 1;
    return true;
}

rgb_bitmap focus_document(const rgb_bitmap & image, int64_t max_pixels, double max_scale) {
    // Reference guard: `if image.mode != "RGB": return image` — the contract
    // hands focus_document RGB already (to_pil/orient output).
    int left, top, right, bottom;
    if (!bbox_non_white(image, left, top, right, bottom)) {
        return image; // fully white -> unchanged
    }

    // +24px margin, clamped to the image
    left   = std::max(0, left - 24);
    top    = std::max(0, top - 24);
    right  = std::min(image.width,  right + 24);
    bottom = std::min(image.height, bottom + 24);

    const int width  = right - left;
    const int height = bottom - top;
    // `width * height > image.width * image.height / 2` — Python true division:
    // the right side is float64, the comparison promotes the int left side.
    if ((double) width * height > (double) image.width * image.height / 2.0) {
        return image;
    }

    // scale = min(max_scale, (max_pixels / (width * height)) ** 0.5)
    const double scale = std::min(max_scale, std::sqrt((double) max_pixels / ((double) width * height)));
    if (scale <= 1) {
        return image;
    }

    // focused = image.crop(bounds) -> resize((max(1,int(w*scale)), max(1,int(h*scale))), BICUBIC)
    // The reference crops then resizes and the port mirrors that composition
    // exactly. An earlier box-resize shortcut assumed crop-then-resize ==
    // resize(box=...) on the original, but the core's box path computes
    // pass-skip/pass-order from the FULL source dims and clamps filter windows
    // to [0, inSize] (mtmd-resize.h LIMITATION) — not crop-equivalent on
    // sub-range boxes (Cluster C battery: pass-skip + pass-order divergences).
    // The no-box path over the cropped region is the verified equivalent.
    const int tw = std::max(1, (int) ((double) width * scale));   // int() truncates toward zero
    const int th = std::max(1, (int) ((double) height * scale));
    rgb_bitmap crop;
    crop.width  = width;
    crop.height = height;
    crop.pixels.resize((size_t) width * height * 3);
    for (int y = 0; y < height; y++) {
        std::memcpy(&crop.pixels[(size_t) y * crop.stride()],
                    &image.pixels[(size_t) (top + y) * image.stride() + (size_t) left * 3],
                    (size_t) width * 3);
    }
    rgb_bitmap out;
    out.width  = tw;
    out.height = th;
    out.pixels.assign((size_t) tw * th * 3, 0);
    mtmd::resize_pillow_rgb(crop.pixels.data(), crop.width, crop.height, out.pixels.data(),
                            tw, th, RESIZE_ALGO_BICUBIC);
    return out;
}

}  // namespace clair_vision