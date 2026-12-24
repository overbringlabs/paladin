// clairic-flash document orientation heuristic (S12a) — port of
// /tmp/clairic-ref/clairic_runtime/orientation.py (document_rotation +
// orient_document), reference-exact:
//   convert("L") + thumbnail((1600,1600))  [Pillow 13.0.0 thumbnail semantics]
//   cv2.threshold(..., THRESH_BINARY_INV | THRESH_OTSU)
//   cv2.connectedComponentsWithStats(ink, connectivity=8), stats[1:]
//   gate sequence orientation.py:29-80 (stem/dot geometry + letter aspect)
// Numerics mirror numpy: int32 stats, float64 for every * / comparison that
// Python promotes (2.5*short, thin*0.6, sa*0.7, length*0.4/0.45, median
// aspect). Batteries pin against oracle-recorded goldens (oracle venv,
// tests/goldens/vision-orientation.json).

#include "mtmd-vision.h"
#include "mtmd-vision-pixels.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace clair_vision {

namespace {

struct comp_geom {
    int left, top, width, height, area;
};

}  // namespace

orientation_result document_rotation(const rgb_bitmap & image) {
    orientation_result result; // rotation 0, votes all zero — the reference default

    // page = image.convert("L"); page.thumbnail((1600, 1600))
    clair_pix::gray_image page = clair_pix::to_grayscale(image);
    page = clair_pix::thumbnail_l(page, 1600, 1600);
    if (page.pixels.empty()) {
        return result;
    }

    // _, ink = cv2.threshold(pixels, 0, 255, THRESH_BINARY_INV | THRESH_OTSU)
    const int t = clair_pix::otsu_threshold(page.pixels.data(), page.pixels.size());
    std::vector<uint8_t> ink(page.pixels.size());
    clair_pix::threshold_binary_inv(page.pixels.data(), page.pixels.size(), t, ink.data());

    // _, _, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    // stats = stats[1:] — background label dropped; the BFS returns exactly the
    // foreground components, so stats[0] (background) never appears.
    const std::vector<clair_pix::cc_stats> comps =
            clair_pix::connected_components_8(ink.data(), page.width, page.height);

    std::vector<int> votes = {0, 0, 0, 0};
    if (comps.empty() || comps.size() > 12000) {
        return result;
    }

    const size_t n = comps.size();
    std::vector<comp_geom> stats(n);
    std::vector<int> width(n), height(n), area(n), short_side(n), long_side(n);
    for (size_t i = 0; i < n; i++) {
        stats[i] = {comps[i].left, comps[i].top, comps[i].width, comps[i].height, comps[i].area};
        width[i]  = comps[i].width;
        height[i] = comps[i].height;
        area[i]   = comps[i].area;
        short_side[i] = std::min(width[i], height[i]);
        long_side[i]  = std::max(width[i], height[i]);
    }

    // stems = stats[(long >= 9) & (long <= 60) & (long >= 2.5*short) & (area >= 8)]
    std::vector<size_t> stems, dots;
    for (size_t i = 0; i < n; i++) {
        if (long_side[i] >= 9 && long_side[i] <= 60 &&
            (double) long_side[i] >= 2.5 * (double) short_side[i] &&
            area[i] >= 8) {
            stems.push_back(i);
        }
        if (width[i] <= 12 && height[i] <= 12 && area[i] >= 2 && area[i] <= 100) {
            dots.push_back(i);
        }
    }
    if (stems.empty() || dots.empty() || stems.size() > 1200 || dots.size() > 2400) {
        return result;
    }

    // dx, dy, dw, dh, da = dots.T  (columns: left, top, width, height, area)
    for (size_t si : stems) {
        const int sx = stats[si].left, sy = stats[si].top;
        const int sw = stats[si].width, sh = stats[si].height, sa = stats[si].area;
        const bool vertical = sh > sw;

        bool any_before = false, any_after = false;
        for (size_t di : dots) {
            const int dx = stats[di].left, dy = stats[di].top;
            const int dw = stats[di].width, dh = stats[di].height, da = stats[di].area;

            // across = dx + dw/2 if vertical else dy + dh/2   (float64)
            // center = sx + sw/2 if vertical else sy + sh/2   (float64)
            const double across = vertical ? (double) dx + (double) dw / 2.0
                                           : (double) dy + (double) dh / 2.0;
            const double center = vertical ? (double) sx + (double) sw / 2.0
                                           : (double) sy + (double) sh / 2.0;
            // start, length = (sy, sh) if vertical else (sx, sw)   (int)
            const int start  = vertical ? sy : sx;
            const int length = vertical ? sh : sw;
            // left, size = (dy, dh) if vertical else (dx, dw)   (int)
            const int left = vertical ? dy : dx;
            const int size = vertical ? dh : dw;
            // thin = sw if vertical else sh   (int)
            const int thin = vertical ? sw : sh;

            // aligned = (abs(across-center) <= max(1.5, thin*0.6)) & (size <= length*0.4)
            bool aligned = std::abs(across - center) <= std::max(1.5, (double) thin * 0.6)
                        && (double) size <= (double) length * 0.4;
            // aligned &= (dw <= max(3, thin*2)) if vertical else (dh <= max(3, thin*2))  (int)
            aligned = aligned && ((vertical ? dw : dh) <= std::max(3, thin * 2));
            // aligned &= da < sa*0.7   (float64)
            aligned = aligned && (double) da < (double) sa * 0.7;
            if (!aligned) {
                continue;
            }

            // before = aligned & (left+size <= start) & (start-left-size <= length*0.45)
            const bool before = (left + size <= start)
                             && (double) (start - left - size) <= (double) length * 0.45;
            // after = aligned & (left >= start+length) & (left-start-length <= length*0.45)
            const bool after = (left >= start + length)
                            && (double) (left - start - length) <= (double) length * 0.45;

            if (vertical) {
                any_before |= before; // votes[0] += int(np.any(before))
                any_after  |= after;  // votes[2] += int(np.any(after))
            } else {
                any_before |= before; // votes[1]
                any_after  |= after;  // votes[3]
            }
        }
        if (vertical) {
            votes[0] += any_before ? 1 : 0;
            votes[2] += any_after ? 1 : 0;
        } else {
            votes[1] += any_before ? 1 : 0;
            votes[3] += any_after ? 1 : 0;
        }
    }

    // letters = (area >= 10) & (short >= 3) & (long <= 60) & (long <= 4*short)
    std::vector<double> ratios;
    int letter_count = 0;
    for (size_t i = 0; i < n; i++) {
        if (area[i] >= 10 && short_side[i] >= 3 && long_side[i] <= 60 &&
            long_side[i] <= 4 * short_side[i]) {
            letter_count++;
            // width[letters] / height[letters] — float64 division
            ratios.push_back((double) width[i] / (double) height[i]);
        }
    }
    if (letter_count < 80) {
        result.votes = {votes[0], votes[1], votes[2], votes[3]};
        return result;
    }

    // aspect = float(np.median(width[letters] / height[letters]))
    const double aspect = clair_pix::median_double(std::move(ratios));
    int directions[2];
    if (aspect < 0.8) {
        directions[0] = 0; directions[1] = 2;
    } else if (aspect > 1.25) {
        directions[0] = 1; directions[1] = 3;
    } else {
        result.votes = {votes[0], votes[1], votes[2], votes[3]};
        return result;
    }

    // winner = max(directions, key=votes.__getitem__) — Python max keeps the
    // FIRST maximum on ties (tuple order), so >= picks directions[0] on ties.
    const int winner  = votes[directions[0]] >= votes[directions[1]] ? directions[0] : directions[1];
    const int runner  = votes[(winner == directions[1]) ? directions[0] : directions[1]];
    if (votes[winner] < 12
            || votes[winner] < 3 * std::max(1, runner)
            || (double) votes[winner] < 0.7 * (double) (votes[winner] + runner)) {
        result.votes = {votes[0], votes[1], votes[2], votes[3]};
        return result;
    }

    result.rotation = winner * 90;
    result.votes    = {votes[0], votes[1], votes[2], votes[3]};
    return result;
}

rgb_bitmap orient_document(const rgb_bitmap & image) {
    // rotation, _ = document_rotation(image)
    // return image.rotate(-rotation, expand=True) if rotation else image
    const int rotation = document_rotation(image).rotation;
    if (!rotation) {
        return image;
    }
    switch (rotation) {
        case 90:  return clair_pix::rotate_cw90(image);   // rotate(-90, expand=True)
        case 180: return clair_pix::rotate_180(image);    // rotate(-180, expand=True)
        case 270: return clair_pix::rotate_ccw90(image);  // rotate(-270) == rotate(90)
        default:  return image;                           // unreachable: winner*90 ∈ {0,90,180,270}
    }
}

}  // namespace clair_vision