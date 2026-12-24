#pragma once

#include "../mtmd-graph.h"

// Qwen2VL is the base implementation shared with Qwen3VL.
struct mtmd_graph_qwen2vl : mtmd_graph {
    mtmd_graph_qwen2vl(mtmd_subcontext * ctx, const mtmd_image_f32 & img) : mtmd_graph(ctx, img) {}
    ggml_cgraph * build() override;
};

// clairic-flash uses the qwen3vl_merger projector.
struct mtmd_graph_qwen3vl : mtmd_graph_qwen2vl {
    mtmd_graph_qwen3vl(mtmd_subcontext * ctx, const mtmd_image_f32 & img) : mtmd_graph_qwen2vl(ctx, img) {}
    ggml_cgraph * build() override;
};
