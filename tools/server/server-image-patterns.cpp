// D7 ph2 S11f Cluster B shared pattern kit - see server-image-patterns.h
// for the precedent notes (hand-written scanners + generated Unicode
// classes + the committed py_ci_fold precedent).

#include "server-image-patterns.h"

#include <algorithm>
#include <cstring>

#include "server-unicode-classes.h"

namespace server_image_patterns {

u32 ci_fold(u32 cp) {
    if (cp >= U'A' && cp <= U'Z') {
        return cp + 32;
    }
    if (cp == 0x017f) {
        return U's';
    }
    return cp;
}

u32s ci_folded(u32s s) {
    for (u32 & c : s) {
        c = ci_fold(c);
    }
    return s;
}

bool is_word(u32 cp) {
    return unicode_classes::uc_word(cp);
}

bool word_boundary_before(u32sv s, size_t i) {
    const bool w_prev = i > 0 && is_word(s[i - 1]);
    const bool w_cur  = i < s.size() && is_word(s[i]);
    return w_prev != w_cur;
}

bool word_boundary_after(u32sv s, size_t end) {
    const bool w_prev = end > 0 && is_word(s[end - 1]);
    const bool w_cur  = end < s.size() && is_word(s[end]);
    return w_prev != w_cur;
}

std::optional<std::pair<size_t, size_t>> ci_word_search(u32sv s,
                                                        const std::vector<u32s> & words_folded) {
    for (size_t i = 0; i <= s.size(); ++i) {
        if (!word_boundary_before(s, i)) {
            continue;
        }
        for (const u32s & w : words_folded) {
            if (w.empty() || i + w.size() > s.size()) {
                continue;
            }
            size_t k = 0;
            for (; k < w.size(); ++k) {
                if (ci_fold(s[i + k]) != w[k]) {
                    break;
                }
            }
            if (k != w.size()) {
                continue;
            }
            const size_t end = i + w.size();
            if (!word_boundary_after(s, end)) {
                continue;
            }
            return std::pair<size_t, size_t>(i, end);
        }
    }
    return std::nullopt;
}

std::vector<u32s> split_first(u32sv s, u32sv chars) {
    for (size_t i = 0; i < s.size(); ++i) {
        for (u32 c : chars) {
            if (s[i] == c) {
                std::vector<u32s> out;
                out.emplace_back(s.substr(0, i));
                out.emplace_back(s.substr(i + 1));
                return out;
            }
        }
    }
    return { u32s(s) };
}

clair_vision::rgb_bitmap crop_clamped(const clair_vision::rgb_bitmap & image,
                                      int left, int top, int right, int bottom) {
    const int l = std::max(0, left);
    const int t = std::max(0, top);
    const int r = std::min(image.width, right);
    const int b = std::min(image.height, bottom);
    clair_vision::rgb_bitmap out;
    if (r <= l || b <= t) {
        return out; // 0x0
    }
    out.width  = r - l;
    out.height = b - t;
    out.pixels.resize(static_cast<size_t>(out.width) * out.height * 3);
    for (int y = 0; y < out.height; ++y) {
        std::memcpy(out.pixels.data() + static_cast<size_t>(y) * out.width * 3,
                    image.pixels.data() +
                        (static_cast<size_t>(t + y) * image.width + l) * 3,
                    static_cast<size_t>(out.width) * 3);
    }
    return out;
}

}  // namespace server_image_patterns
