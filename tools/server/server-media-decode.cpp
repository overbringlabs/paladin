// INT-2 serve-side media decode (the media-serving design
// S4-redo). The implementation of the server-media-decode.h contract - the
// header carries the pipeline and the reference pins (backend.py:948-985
// image_data scatter, model.py:669-670 the media splice, mtmd.h:202 bitmap
// init / :342-352 the parts route / :364-366 the row width, mtmd-helper.cpp
// :132 n_pos_per_embd + :189-191 the n_pos cursor, the encode_mtmd_chunk
// precedent server-context.cpp:909-943, the add_mtmd_chunk precedent
// server-context.cpp:1027-1050, the pad-run scan rule
// server-integration.cpp:1439-1473).

#include "server-media-decode.h"
#include "mtmd-resize.h" // resize_pillow_rgb - Pillow-compatible resampler (the reference's BICUBIC filter)

#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>

namespace server_media_decode {

namespace {

void free_bitmap(mtmd_bitmap * bitmap) { mtmd_bitmap_free(bitmap); }
void free_chunks(mtmd_input_chunks * chunks) { mtmd_input_chunks_free(chunks); }
void free_batch(mtmd_batch * batch) { mtmd_batch_free(batch); }

using bitmap_ptr = std::unique_ptr<mtmd_bitmap, void (*)(mtmd_bitmap *)>;
using chunks_ptr = std::unique_ptr<mtmd_input_chunks, void (*)(mtmd_input_chunks *)>;
using batch_ptr  = std::unique_ptr<mtmd_batch,  void (*)(mtmd_batch *)>;

// the image chunks of one tokenize output, in order, appended to `out`.
// pin 2: the parts route emits one image chunk per bitmap part; surrounding
// template pieces (if any) are text chunks and are skipped here. A count
// mismatch is template/processor drift - loud.
void collect_image_chunks(const mtmd_input_chunks * chunks, size_t expected,
                          std::vector<const mtmd_input_chunk *> & out) {
    size_t n_images = 0;
    for (size_t k = 0; k < mtmd_input_chunks_size(chunks); k++) {
        const mtmd_input_chunk * chunk = mtmd_input_chunks_get(chunks, k);
        if (mtmd_input_chunk_get_type(chunk) == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
            out.push_back(chunk);
            n_images++;
        }
    }
    if (n_images != expected) {
        throw std::runtime_error("media decode: image chunk count drift: tokenize emitted "
                + std::to_string(n_images) + " image chunks, expected " + std::to_string(expected));
    }
}

}  // namespace

std::vector<encoded_image> encode_images(
        mtmd_context * mctx,
        const std::vector<clair_vision::rgb_bitmap> & rasters,
        const std::vector<server_extraction_media::image_grid> & grids,
        size_t n_embd,
        std::mutex * mtmd_guard) {
    // D2 step 2: the mtmd_* calls below (tokenize, batch encode) share
    // one mtmd_context and are not thread-safe. Hold the guard for the
    // whole encode so two workers never interleave mtmd state.
    std::unique_lock<std::mutex> guard;
    if (mtmd_guard != nullptr) {
        guard = std::unique_lock<std::mutex>(*mtmd_guard);
    }
    if (rasters.empty() || rasters.size() != grids.size()) {
        throw std::runtime_error("media decode: rasters and grids must be non-empty and equal in count");
    }

    // pin 1: mtmd_bitmap_init(w, h, pixels) - no file round-trip (mtmd.h:202;
    // the RGB row-major contract, mtmd-vision.h:85-91).
    //
    // S4-redo live fix (the S5 probe caught it): the reference processor
    // resamples every image to its smart_resize bars (PIL BICUBIC) before the
    // ViT, but mtmd's bitmap path patchifies the raw raster - a 32×32
    // boundary fixture came out 9 tokens against the plan grid's 64, and the
    // drift guard below threw. Resize each raster to the grid's bars first
    // with the Pillow-compatible resampler (mtmd-resize.h, oracle-verified
    // against Pillow 13): RESIZE_ALGO_BICUBIC is Pillow's a=-0.5 cubic - the
    // reference's filter (transformers qwen2_vl: BICUBIC). A raster already
    // at the bars skips the pass.
    std::vector<bitmap_ptr> bitmaps;
    bitmaps.reserve(rasters.size());
    for (size_t i = 0; i < rasters.size(); i++) {
        const auto & raster = rasters[i];
        if (raster.width <= 0 || raster.height <= 0
                || raster.pixels.size() != (size_t) raster.width * (size_t) raster.height * 3) {
            throw std::runtime_error("media decode: raster geometry / pixel-count mismatch");
        }
        std::vector<uint8_t> resized;
        const uint8_t * pixels = raster.pixels.data();
        int width  = raster.width;
        int height = raster.height;
        const int64_t bars_h = grids[i].bars_h;
        const int64_t bars_w = grids[i].bars_w;
        if (bars_h > 0 && bars_w > 0 && (raster.width != bars_w || raster.height != bars_h)) {
            resized.resize((size_t) bars_w * (size_t) bars_h * 3);
            mtmd::resize_pillow_rgb(pixels, raster.width, raster.height,
                                    resized.data(), (int) bars_w, (int) bars_h,
                                    RESIZE_ALGO_BICUBIC);
            pixels = resized.data();
            width  = (int) bars_w;
            height = (int) bars_h;
        }
        bitmap_ptr bitmap(mtmd_bitmap_init(
                static_cast<uint32_t>(width),
                static_cast<uint32_t>(height),
                pixels), free_bitmap);
        if (!bitmap) {
            throw std::runtime_error("media decode: mtmd_bitmap_init failed");
        }
        bitmaps.push_back(std::move(bitmap));
    }

    // pin 2: the parts route - bitmap-only parts (the marker-based
    // mtmd_tokenize rejects n != 0 bitmaps against empty text: the
    // marker-count check). The batch call is the serving shape; the
    // per-bitmap single-part call is the fallback (the header contract).
    // The chunks objects own the chunks: they stay alive for the whole
    // encode; the image chunk pointers are collected in request order.
    std::vector<chunks_ptr> tokenized;
    std::vector<const mtmd_input_chunk *> image_chunks;
    {
        std::vector<mtmd_input_part> parts;
        std::vector<const mtmd_input_part *> part_ptrs;
        parts.reserve(bitmaps.size());
        for (const auto & bitmap : bitmaps) {
            parts.push_back(mtmd_input_part{ /* text = */ nullptr, bitmap.get() });
        }
        for (const auto & part : parts) {
            part_ptrs.push_back(&part);
        }
        chunks_ptr chunks(mtmd_input_chunks_init(), free_chunks);
        const int32_t rc = mtmd_tokenize_from_parts(
                mctx, chunks.get(), part_ptrs.data(), part_ptrs.size(), /* add_special = */ false);
        if (rc == 0) {
            collect_image_chunks(chunks.get(), rasters.size(), image_chunks);
            tokenized.push_back(std::move(chunks));
        }
        // rc != 0: fall through to the per-bitmap fallback
    }
    if (image_chunks.empty()) {
        for (const auto & bitmap : bitmaps) {
            mtmd_input_part part{ /* text = */ nullptr, bitmap.get() };
            const mtmd_input_part * part_ptr = &part;
            chunks_ptr chunks(mtmd_input_chunks_init(), free_chunks);
            const int32_t rc = mtmd_tokenize_from_parts(
                    mctx, chunks.get(), &part_ptr, /* n_parts = */ 1, /* add_special = */ false);
            if (rc != 0) {
                throw std::runtime_error("media decode: mtmd_tokenize_from_parts failed (rc "
                        + std::to_string(rc) + ")");
            }
            collect_image_chunks(chunks.get(), /* expected = */ 1, image_chunks);
            tokenized.push_back(std::move(chunks));
        }
    }

    // n_pos_per_embd = mtmd_decode_use_mrope ? 4 : 1 (mtmd-helper.cpp:132;
    // the M-RoPE order [t, y, x, z], llama.h:1099-1106).
    const int n_pos_per_embd = mtmd_decode_use_mrope(mctx) ? 4 : 1;

    std::vector<encoded_image> out;
    out.reserve(rasters.size());
    for (size_t i = 0; i < bitmaps.size(); i++) {
        const mtmd_input_chunk * chunk = image_chunks[i];

        // the grid pin (pin 7): the encoder's chunk token count is the
        // grid's pad-run length - a mismatch is template/processor drift.
        const size_t n_tokens = mtmd_input_chunk_get_n_tokens(chunk);
        if (n_tokens != (size_t) grids[i].tokens) {
            throw std::runtime_error("media decode: image " + std::to_string(i)
                    + " chunk token count " + std::to_string(n_tokens)
                    + " != grid tokens " + std::to_string((long long) grids[i].tokens)
                    + " (template/processor drift)");
        }

        // one encoder pass per image (the ViT is per-image deterministic;
        // the reference's batched pixel_values carry no cross-image
        // attention, backend.py:984) - the encode_mtmd_chunk pattern
        // (server-context.cpp:909-943), one chunk per batch.
        batch_ptr mbatch(mtmd_batch_init(mctx), free_batch);
        if (!mbatch) {
            throw std::runtime_error("media decode: mtmd_batch_init failed");
        }
        int32_t rc = mtmd_batch_add_chunk(mbatch.get(), chunk);
        if (rc != 0) {
            throw std::runtime_error("media decode: mtmd_batch_add_chunk failed (rc "
                    + std::to_string(rc) + ")");
        }
        rc = mtmd_batch_encode(mbatch.get());
        if (rc != 0) {
            throw std::runtime_error("media decode: mtmd_batch_encode failed (rc "
                    + std::to_string(rc) + ")");
        }
        const float * embd = mtmd_batch_get_output_embd(mbatch.get(), chunk);
        if (embd == nullptr) {
            throw std::runtime_error("media decode: mtmd_batch_get_output_embd returned null");
        }

        encoded_image image;
        image.n_embd         = n_embd;
        image.n_tokens       = n_tokens;
        image.n_pos_per_embd = n_pos_per_embd;
        // the cursor advance: mtmd_input_chunk_get_n_pos, NOT the token
        // count (pin 4; mtmd-helper.cpp:189-191).
        image.n_pos          = mtmd_input_chunk_get_n_pos(chunk);
        // the row width is llama_model_n_embd_inp(model) by contract
        // (mtmd.h:364-366; mtmd-helper.cpp:130 derives it the same way) -
        // the caller passes it in (no model handle here).
        image.embd.assign(embd, embd + n_tokens * n_embd);

        // the relative decoder positions (pos_0 = 0 here; the injector
        // shifts by the absolute offset of the pad run - pins 3-4).
        const mtmd_image_tokens * image_tokens = mtmd_input_chunk_get_tokens_image(chunk);
        if (image_tokens == nullptr) {
            throw std::runtime_error("media decode: image chunk carries no image tokens");
        }
        image.rel_pos.resize(n_tokens * (size_t) n_pos_per_embd);
        for (size_t j = 0; j < n_tokens; j++) {
            const mtmd_decoder_pos rel =
                    mtmd_image_tokens_get_decoder_pos(image_tokens, /* pos_0 = */ 0, j);
            llama_pos * dst = image.rel_pos.data() + j * (size_t) n_pos_per_embd;
            dst[0] = rel.t;
            if (n_pos_per_embd > 1) {
                // the decoder order [t, y, x, z] (llama.h:1099-1106): the
                // struct carries t/x/y/z - y and x swap on the way out.
                dst[1] = rel.y;
                dst[2] = rel.x;
                dst[3] = rel.z;
            }
        }

        out.push_back(std::move(image));
    }

    return out;
}

int32_t add_image_row(
        llama_batch_ext * batch,
        llama_seq_id      seq_id,
        const encoded_image & image,
        llama_pos          pos_0,
        size_t             i) {
    if (i >= image.n_tokens || image.n_embd == 0
            || image.embd.size() < image.n_tokens * image.n_embd) {
        throw std::runtime_error("media decode: encoded image geometry mismatch");
    }

    // one embedding row (the decode_embd_batch::render pattern,
    // mtmd-helper-common.h:163-166): data row i, one row, width n_embd.
    const llama_embd embd {
        image.embd.data() + i * image.n_embd,
        /* n_rows = */ 1,
        image.n_embd,
    };
    const int32_t idx = llama_batch_ext_add_embd(batch, seq_id, embd);
    if (idx == -1) {
        return -1; // the batch is full - the caller flushes and retries
    }
    if (idx < 0) {
        throw std::runtime_error("media decode: the batch rejected the embedding row");
    }

    // the positions: the relative decoder positions shifted by pos_0 (the
    // absolute position of the pad run), n_pos_per_embd of them in
    // [t, y, x, z] order (llama.h:1099-1106; the add_mtmd_chunk precedent,
    // server-context.cpp:1035-1048 - z stays 0, "unused for now",
    // mtmd.h:313).
    const llama_pos * rel = image.rel_pos.data() + i * (size_t) image.n_pos_per_embd;
    llama_pos pos[GGML_MROPE_SECTIONS] = { 0, 0, 0, 0 };
    pos[0] = pos_0 + rel[0];
    if (image.n_pos_per_embd > 1) {
        pos[1] = pos_0 + rel[1];
        pos[2] = pos_0 + rel[2];
        pos[3] = rel[3];
    }
    if (!llama_batch_ext_set_pos(batch, idx, pos)) {
        throw std::runtime_error("media decode: failed to set the embedding row position");
    }
    return idx;
}

}  // namespace server_media_decode