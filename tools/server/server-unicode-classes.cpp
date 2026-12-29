#include "server-unicode-classes.h"

#include "server-unicode-classes-data.inc"

namespace unicode_classes {
namespace {

// Binary search over the generated ranges (sorted by lo, disjoint - the
// generator invariant pinned by test-unicode-classes "ranges"). Gaps and
// out-of-domain codepoints classify as all-false.
const uc_data::range * uc_find(uint32_t cp) {
    size_t lo = 0;
    size_t hi = uc_data::count;
    while (lo < hi) {
        const size_t mid = lo + (hi - lo) / 2;
        if (uc_data::ranges[mid].lo <= cp) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    if (lo == 0) {
        return nullptr;
    }
    const uc_data::range & r = uc_data::ranges[lo - 1];
    return cp <= r.hi ? &r : nullptr;
}

}  // namespace

bool uc_space(uint32_t cp) {
    const uc_data::range * r = uc_find(cp);
    return r != nullptr && (r->flags & uc_data::F_SPACE) != 0;
}

bool uc_word(uint32_t cp) {
    const uc_data::range * r = uc_find(cp);
    return r != nullptr && (r->flags & uc_data::F_WORD) != 0;
}

bool uc_digit(uint32_t cp) {
    const uc_data::range * r = uc_find(cp);
    return r != nullptr && (r->flags & uc_data::F_DIGIT) != 0;
}

bool uc_isdigit(uint32_t cp) {
    const uc_data::range * r = uc_find(cp);
    return r != nullptr && (r->flags & uc_data::F_ISDIGIT) != 0;
}

bool uc_scur(uint32_t cp) {
    const uc_data::range * r = uc_find(cp);
    return r != nullptr && (r->flags & uc_data::F_SCUR) != 0;
}

bool uc_alpha(uint32_t cp) {
    const uc_data::range * r = uc_find(cp);
    return r != nullptr && (r->flags & uc_data::F_ALPHA) != 0;
}

uint32_t uc_nd_value(uint32_t cp) {
    const uc_data::range * r = uc_find(cp);
    if (r == nullptr || (r->flags & uc_data::F_DIGIT) == 0) {
        return 0;
    }
    // value contiguity is a generator invariant: inside an F_DIGIT run the
    // value increases by one per codepoint (pinned by the battery's Nd
    // boundaries + samples).
    return r->nd0 + static_cast<uint32_t>(cp - r->lo);
}

bool uc_upper_map(uint32_t cp, const uint32_t *&cps, size_t &len) {
    // Same lower_bound-style binary search as uc_find (sorted-by-cp
    // generator invariant, pinned by the test's upper sweep).
    size_t lo = 0;
    size_t hi = uc_data::upper_count;
    while (lo < hi) {
        const size_t mid = lo + (hi - lo) / 2;
        if (uc_data::upper_map[mid].cp <= cp) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    if (lo == 0) {
        return false;
    }
    const uc_data::upper_entry & e = uc_data::upper_map[lo - 1];
    if (e.cp != cp) {
        return false;
    }
    cps = e.cps;
    len = e.len;
    return true;
}

}  // namespace unicode_classes
