#pragma once

#include "mtmd.h"

#include <string>
#include <vector>

#define MTMD_INTERNAL_HEADER

struct mtmd_internal_part {
    std::string text;
    const mtmd_bitmap * bitmap;
    bool parse_special = false;
};

std::vector<std::vector<const mtmd_bitmap *>> mtmd_group_mergeable_bitmaps(std::vector<mtmd_internal_part> & parts, int n_merge);
