#pragma once

// INT-2 serve-side media decode (the media-serving design
// S1 verdict design β: reference-faithful flat token stream + serve-time
// mtmd injection). S4.
//
// The chain plan carries the prepared rasters (clair_vision::rgb_bitmap,
// server-integration.h evolution (j)) + the per-image grids; this module
// turns them into decoder-ready embedding rows:
//
//   raster -> mtmd_bitmap_init (mtmd.h:202; pin 1: no file round-trip)
//          -> image chunk via mtmd_tokenize_from_parts with bitmap-only parts
//             (pin 2; S4 probe: the marker-based mtmd_tokenize rejects
//             n != 0 bitmaps against empty text - the marker-count check,
//             mtmd.cpp - so the parts route is the serving one, mtmd.h:342-352;
//             the per-bitmap fallback is the same call with a single part)
//          -> vision-encoder rows (mtmd_batch_init/add_chunk/encode +
//             mtmd_batch_get_output_embd, the encode_mtmd_chunk precedent,
//             server-context.cpp:909-943; one pass per image - the ViT is
//             per-image deterministic, the reference's batched pixel_values
//             carry no cross-image attention, backend.py:984)
//          -> M-RoPE positions (mtmd_image_tokens_get_decoder_pos relative
//             to pos_0 = 0 here; the injector shifts by the absolute offset -
//             pins 3-4; n_pos_per_embd = mtmd_decode_use_mrope ? 4 : 1,
//             mtmd-helper.cpp:132)
//
// Injection contract (the two prefill sites - the head_read binding and the
// generative decode seam): at each pad-run offset the run's tokens are
// REPLACED by the image's embedding rows (the reference scatters the vision
// embeddings over the <|image_pad|> positions - backend.py:948-985 image_data
// + model.py:669-670 the media splice); the position cursor advances by the
// chunk's mtmd_input_chunk_get_n_pos, NOT by the token count (pin 4;
// precedent mtmd_helper_decode_image_chunk, mtmd-helper.cpp:189-191).
//
// The pad-run scan rule mirrors the plan side (server-integration.cpp:1439-1473):
// one contiguous <|image_pad|> run per image, run length = grid tokens
// (pin 7: the pad offsets are the scan for that id).
//
// Row width: the encoder output width is llama_model_n_embd_inp(model) by
// contract (mtmd.h:364-366; mtmd-helper.cpp:130 derives it the same way) -
// the caller passes it in (encode_images has no model handle).

#include "llama.h"
#include "mtmd.h"
#include "mtmd-vision.h"
#include "server-extraction-media.h"

#include <cstddef>
#include <mutex>

namespace server_media_decode {

// One image's decoder-ready rows + positions.
struct encoded_image {
    std::vector<float>     embd;        // [n_tokens * n_embd], row-major
    std::vector<llama_pos> rel_pos;     // [n_tokens * n_pos_per_embd], per-token [t, y, x, z] (M-RoPE) or [t]
    size_t n_tokens        = 0;         // == the grid's pad-run length (verified at encode)
    size_t n_embd          = 0;         // row width (llama_model_n_embd_inp)
    int    n_pos_per_embd  = 1;         // mtmd_decode_use_mrope(mctx) ? 4 : 1
    llama_pos n_pos        = 0;         // the cursor advance: mtmd_input_chunk_get_n_pos
};

// Encode the prepared rasters (request order) through the vision encoder:
// one image chunk + one encoder pass per raster. n_embd is the decoder input
// width (llama_model_n_embd_inp). grids[i].tokens must equal the encoder's
// chunk token count for raster i (a mismatch is template/processor drift -
// loud). Throws std::runtime_error on any bitmap/tokenize/encoder failure.
//
// mtmd_guard (server worker only, D2 step 2): the shared mtmd_context is
// context-wide and the mtmd_* calls below are not thread-safe, so the
// caller holds a lock across the whole encode when workers run
// concurrently. Pass nullptr for the serial path.
std::vector<encoded_image> encode_images(
        mtmd_context * mctx,
        const std::vector<clair_vision::rgb_bitmap> & rasters,
        const std::vector<server_extraction_media::image_grid> & grids,
        size_t n_embd,
        std::mutex * mtmd_guard = nullptr);

// The decode-seam descriptor (server-generative-decode.h decode_request.media):
// the pad token id + the chain-shared encoded rows. A null descriptor (or a
// null images pointer) is the text-only path.
struct media_prompt {
    llama_token pad_token = LLAMA_TOKEN_NULL;           // the <|image_pad|> vocab id (pin 7)
    const std::vector<encoded_image> * images = nullptr; // request order, encoded once per chain
};

// Add row i of the image to the batch as an embedding entry: the positions
// are the relative decoder positions shifted by pos_0 (the absolute position
// of the pad run), n_pos_per_embd of them in [t, y, x, z] order
// (llama.h:1099-1106; the add_mtmd_chunk precedent, server-context.cpp:1035-1048).
// Returns the batch index (>= 0), or -1 when the batch is full (the caller
// flushes and retries - the generative decode prefill pattern); any other
// failure throws std::runtime_error.
int32_t add_image_row(
        llama_batch_ext * batch,
        llama_seq_id      seq_id,
        const encoded_image & image,
        llama_pos          pos_0,
        size_t             i);

}  // namespace server_media_decode
