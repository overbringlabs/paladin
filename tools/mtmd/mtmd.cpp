#include "mtmd-subcontext.h"
#include "models/models.h"
#include "mtmd-impl.h"
#include "mtmd.h"
#include "mtmd-internal.h"
#include "mtmd-image.h"

#include "llama.h"
#include "llama-cpp.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <climits>
#include <map>
#include <mutex>
#include <type_traits>
#include <vector>

std::string mtmd_format(const char * fmt, ...) {
    va_list ap, ap2;
    va_start(ap, fmt);
    va_copy(ap2, ap);
    const int size = vsnprintf(nullptr, 0, fmt, ap);
    GGML_ASSERT(size >= 0 && size < INT_MAX);
    std::vector<char> buf(size + 1);
    const int size2 = vsnprintf(buf.data(), buf.size(), fmt, ap2);
    GGML_ASSERT(size2 == size);
    va_end(ap2);
    va_end(ap);
    return std::string(buf.data(), size);
}

#define MTMD_SERIALIZATION_VERSION 5
#define MTMD_SERIALIZATION_VERSION_MIN 2

struct mtmd_serialization {
    uint64_t version = MTMD_SERIALIZATION_VERSION;
    std::vector<char> data;
    size_t read_pos = 0;

    mtmd_serialization(uint64_t version) : version(version) {
        write(version);
    }

    mtmd_serialization(uint64_t version, const char * buf, size_t len) : version(version) {
        data.assign(buf, buf + len);
        const uint64_t ver_in = read<uint64_t>();
        if (ver_in < MTMD_SERIALIZATION_VERSION_MIN || ver_in > version) {
            throw std::runtime_error("version mismatch");
        }
        this->version = ver_in;
    }

    template <typename T>
    void write(T value) {
        static_assert(std::is_trivially_copyable<T>::value);
        const char * p = reinterpret_cast<const char *>(&value);
        data.insert(data.end(), p, p + sizeof(T));
    }

    void write(bool value) {
        write<uint8_t>(value ? 1 : 0);
    }

    void write(const std::string & value) {
        write<uint64_t>(value.size());
        data.insert(data.end(), value.begin(), value.end());
    }

    template <typename T>
    T read() {
        static_assert(std::is_trivially_copyable<T>::value);
        if (read_pos + sizeof(T) > data.size()) {
            throw std::runtime_error("read OOB");
        }
        T value;
        std::memcpy(&value, data.data() + read_pos, sizeof(T));
        read_pos += sizeof(T);
        return value;
    }

    bool read_bool() {
        return read<uint8_t>() != 0;
    }

    std::string read_string() {
        const uint64_t len = read<uint64_t>();
        if (read_pos + len > data.size()) {
            throw std::runtime_error("read_string OOB");
        }
        std::string str(data.data() + read_pos, len);
        read_pos += len;
        return str;
    }
};

void mtmd_image_f32::serialize(mtmd_serialization & ser) const {
    ser.write(nx_);
    ser.write(ny_);
    ser.write(is_placeholder());
    if (!is_placeholder()) {
        ser.write<uint64_t>(buf.size());
        ser.data.insert(ser.data.end(), reinterpret_cast<const char *>(buf.data()),
                        reinterpret_cast<const char *>(buf.data() + buf.size()));
    }
}

void mtmd_image_f32::deserialize(mtmd_serialization & ser) {
    nx_ = ser.read<int>();
    ny_ = ser.read<int>();
    const bool placeholder = ser.read_bool();
    if (placeholder) {
        buf.clear();
        return;
    }
    const uint64_t n = ser.read<uint64_t>();
    if (n > (ser.data.size() - ser.read_pos) / sizeof(float)) {
        throw std::runtime_error("image data exceeds buffer size");
    }
    buf.resize(n);
    std::memcpy(buf.data(), ser.data.data() + ser.read_pos, n * sizeof(float));
    ser.read_pos += n * sizeof(float);
}

void mtmd_image_f32_batch::serialize(mtmd_serialization & ser) const {
    ser.write<uint64_t>(entries.size());
    for (const auto & entry : entries) {
        entry.serialize(ser);
    }
}

void mtmd_image_f32_batch::deserialize(mtmd_serialization & ser) {
    const uint64_t n = ser.read<uint64_t>();
    if (n > ser.data.size() - ser.read_pos) {
        throw std::runtime_error("entries count exceeds buffer size");
    }
    entries.clear();
    entries.reserve(n);
    for (uint64_t i = 0; i < n; i++) {
        mtmd_image_f32 entry;
        entry.deserialize(ser);
        entries.push_back(std::move(entry));
    }
}

struct mtmd_bitmap {
    uint32_t nx = 0;
    uint32_t ny = 0;
    std::string id;
    bool mergeable = false;

    mtmd_bitmap(const unsigned char * data, uint32_t nx, uint32_t ny) : nx(nx), ny(ny) {
        if (data) {
            data_.resize((size_t) nx * ny * 3);
            std::memcpy(data_.data(), data, data_.size());
        }
    }

    const std::vector<unsigned char> & get_ro_buf() const { return data_; }
    bool is_placeholder() const { return data_.empty(); }
    size_t n_bytes() const { return data_.size(); }

    bool can_merge_with(const mtmd_bitmap & other) const {
        return mergeable && other.mergeable && nx == other.nx && ny == other.ny;
    }

  private:
    std::vector<unsigned char> data_;
};

enum mtmd_pos_type {
    MTMD_POS_TYPE_NORMAL,
    MTMD_POS_TYPE_MROPE,
    MTMD_POS_TYPE_COUNT,
};

struct mtmd_image_tokens {
    uint32_t nx = 0;
    uint32_t ny = 0;
    mtmd_pos_type pos = MTMD_POS_TYPE_NORMAL;
    uint32_t n_temporal_merge = 1;
    mtmd_image_f32_batch batch_f32;
    std::string id;

    uint32_t n_tokens() const {
        uint32_t nz = batch_f32.entries.size();
        if (n_temporal_merge > 1) {
            nz = nz % n_temporal_merge == 0 ? nz / n_temporal_merge : nz / n_temporal_merge + 1;
        }
        return nx * ny * nz;
    }

    bool is_placeholder() const {
        for (const auto & entry : batch_f32.entries) {
            if (entry.is_placeholder()) {
                return true;
            }
        }
        return false;
    }

    bool can_batch_with(const mtmd_image_tokens & other) const {
        return nx == other.nx && ny == other.ny && pos == other.pos;
    }

    mtmd_image_tokens clone() const {
        mtmd_image_tokens copy;
        copy.nx = nx;
        copy.ny = ny;
        copy.pos = pos;
        copy.n_temporal_merge = n_temporal_merge;
        copy.batch_f32 = batch_f32.clone();
        copy.id = id;
        return copy;
    }

    void serialize(mtmd_serialization & ser) const {
        ser.write(nx);
        ser.write(ny);
        ser.write((uint32_t) pos);
        ser.write(n_temporal_merge);
        ser.write(id);
        batch_f32.serialize(ser);
    }

    void deserialize(mtmd_serialization & ser) {
        nx = ser.read<uint32_t>();
        ny = ser.read<uint32_t>();
        const uint32_t pos_raw = ser.read<uint32_t>();
        if (pos_raw >= MTMD_POS_TYPE_COUNT) {
            throw std::runtime_error("invalid pos type");
        }
        pos = (mtmd_pos_type) pos_raw;
        n_temporal_merge = ser.read<uint32_t>();
        id = ser.read_string();
        batch_f32.deserialize(ser);
    }
};
using mtmd_image_tokens_ptr = std::unique_ptr<mtmd_image_tokens>;

struct mtmd_input_chunk {
    mtmd_input_chunk_type type;
    std::vector<llama_token> tokens_text;
    mtmd_image_tokens_ptr tokens_image;

    bool can_batch_with(const mtmd_input_chunk & other) const {
        return type == other.type && tokens_image && other.tokens_image && tokens_image->can_batch_with(*other.tokens_image);
    }

    bool is_placeholder() const {
        return type == MTMD_INPUT_CHUNK_TYPE_IMAGE && tokens_image && tokens_image->is_placeholder();
    }

    void serialize(mtmd_serialization & ser) const {
        ser.write((uint32_t) type);
        ser.write<uint64_t>(tokens_text.size());
        for (llama_token tok : tokens_text) {
            ser.write((int32_t) tok);
        }
        ser.write(tokens_image != nullptr);
        if (tokens_image) {
            tokens_image->serialize(ser);
        }
    }

    void deserialize(mtmd_serialization & ser) {
        const uint32_t type_raw = ser.read<uint32_t>();
        if (type_raw >= MTMD_INPUT_CHUNK_TYPE_COUNT) {
            throw std::runtime_error("invalid chunk type");
        }
        type = (mtmd_input_chunk_type) type_raw;
        const uint64_t n = ser.read<uint64_t>();
        if (n > (ser.data.size() - ser.read_pos) / sizeof(int32_t)) {
            throw std::runtime_error("tokens_text length exceeds buffer size");
        }
        tokens_text.resize(n);
        for (uint64_t i = 0; i < n; i++) {
            tokens_text[i] = (llama_token) ser.read<int32_t>();
        }
        if (ser.read<bool>()) {
            tokens_image = std::make_unique<mtmd_image_tokens>();
            tokens_image->deserialize(ser);
        } else {
            tokens_image.reset();
        }
        if (type == MTMD_INPUT_CHUNK_TYPE_IMAGE && !tokens_image) {
            throw std::runtime_error("type is IMAGE but tokens_image is missing");
        }
    }
};

struct mtmd_input_chunks {
    std::vector<mtmd_input_chunk> entries;
};

struct mtmd_batch {
    mtmd_context * ctx;
    std::vector<const mtmd_input_chunk *> entries;
    std::vector<float> output_embd;
    mtmd_batch(mtmd_context * ctx) : ctx(ctx) {}
};

const char * mtmd_default_marker() {
    return "<__media__>";
}

static mtmd_flash_attn_type mtmd_to_flash_attn_type(enum llama_flash_attn_type type) {
    switch (type) {
        case LLAMA_FLASH_ATTN_TYPE_AUTO:     return MTMD_FLASH_ATTN_TYPE_AUTO;
        case LLAMA_FLASH_ATTN_TYPE_DISABLED: return MTMD_FLASH_ATTN_TYPE_DISABLED;
        case LLAMA_FLASH_ATTN_TYPE_ENABLED:  return MTMD_FLASH_ATTN_TYPE_ENABLED;
    }
    return MTMD_FLASH_ATTN_TYPE_AUTO;
}

mtmd_context_params mtmd_context_params_default() {
    return {
        true, nullptr, true, 4, nullptr, mtmd_default_marker(), LLAMA_FLASH_ATTN_TYPE_AUTO,
        true, -1, -1, nullptr, nullptr, 1024, nullptr, nullptr,
    };
}

struct mtmd_context {
    mtmd_models models;
    std::unique_ptr<mtmd_backends> backends;
    std::mutex compute_mutex;
    std::unique_ptr<mtmd_subcontext> ctx_v;
    std::vector<float> out_embd;

    int n_threads;
    std::string media_marker;
    const int n_embd_text = -1;
    const llama_vocab * vocab = nullptr;
    mtmd_pos_type pos_type = MTMD_POS_TYPE_NORMAL;
    std::string img_beg;
    std::string img_end;
    std::unique_ptr<mtmd_image_preprocessor> image_preproc;
    int32_t batch_max_tokens;

    mtmd_context(const char * mmproj_fname, const llama_model * text_model,
                 const mtmd_context_params & ctx_params, bool no_alloc = false)
        : n_threads(ctx_params.n_threads),
          media_marker(ctx_params.media_marker ? ctx_params.media_marker : mtmd_default_marker()),
          n_embd_text(text_model ? llama_model_n_embd_inp(text_model) : -1),
          vocab(text_model ? llama_model_get_vocab(text_model) : nullptr),
          batch_max_tokens(ctx_params.batch_max_tokens) {
        if (ctx_params.image_marker) {
            throw std::runtime_error("custom image_marker is not supported anymore, use media_marker instead");
        }
        if (media_marker.empty()) {
            throw std::runtime_error("media_marker must not be empty");
        }
        if (text_model) {
            const auto rope = llama_model_rope_type(text_model);
            if (rope == LLAMA_ROPE_TYPE_MROPE || rope == LLAMA_ROPE_TYPE_IMROPE) {
                pos_type = MTMD_POS_TYPE_MROPE;
            } else if (rope != LLAMA_ROPE_TYPE_NONE && rope != LLAMA_ROPE_TYPE_NORM && rope != LLAMA_ROPE_TYPE_NEOX) {
                throw std::runtime_error(mtmd_format("unsupported decoder rope type: %d\n", rope));
            }
        }

        ggml_backend_dev_t device = mtmd_select_device(ctx_params.use_gpu, ctx_params.device);
        mtmd_model_params model_params;
        model_params.image_min_tokens = ctx_params.image_min_tokens;
        model_params.image_max_tokens = ctx_params.image_max_tokens;
        model_params.no_alloc = no_alloc;
        model_params.progress_callback = ctx_params.progress_callback;
        model_params.progress_callback_user_data = ctx_params.progress_callback_user_data;
        ggml_backend_buffer_type_t buft = device
            ? ggml_backend_dev_buffer_type(device)
            : ggml_backend_dev_buffer_type(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU));
        models = mtmd_model_load(mmproj_fname, model_params, buft);
        if (!models.v) {
            throw std::runtime_error(mtmd_format("Failed to load mmproj model from %s\n", mmproj_fname));
        }

        backends = std::make_unique<mtmd_backends>(device, no_alloc ? 1 : ctx_params.n_threads, models.v->max_nodes,
                                                   ctx_params.cb_eval, ctx_params.cb_eval_user_data);
        mtmd_subctx_params sctx_params { mtmd_to_flash_attn_type(ctx_params.flash_attn_type), ctx_params.warmup };
        ctx_v = std::make_unique<mtmd_subcontext>(*models.v, *backends, sctx_params);

        const int n_embd_mmproj = ctx_v->model.n_mmproj_embd();
        if (n_embd_text > 0 && n_embd_text != n_embd_mmproj) {
            throw std::runtime_error(mtmd_format(
                "mismatch between text model (n_embd = %d) and mmproj (n_embd = %d)\n", n_embd_text, n_embd_mmproj));
        }
        img_beg = "<|vision_start|>";
        img_end = "<|vision_end|>";
        image_preproc = std::make_unique<mtmd_image_preprocessor_qwen3vl>(models.v.get());
    }

    int64_t n_embd_out() const {
        return ctx_v->model.n_mmproj_embd();
    }
};

mtmd_context * mtmd_init_from_file(const char * mmproj_fname, const llama_model * text_model,
                                   const mtmd_context_params ctx_params) {
    try {
        return new mtmd_context(mmproj_fname, text_model, ctx_params);
    } catch (const std::exception & e) {
        LOG_ERR("%s: error: %s\n", __func__, e.what());
        return nullptr;
    }
}

void mtmd_free(mtmd_context * ctx) {
    delete ctx;
}

std::vector<std::vector<const mtmd_bitmap *>> mtmd_group_mergeable_bitmaps(std::vector<mtmd_internal_part> & parts, int n_merge) {
    std::vector<std::vector<const mtmd_bitmap *>> output;
    for (size_t i = 0; i < parts.size(); i++) {
        if (!parts[i].bitmap) {
            continue;
        }
        const bool has_next = n_merge > 1 && i + 1 < parts.size() && parts[i + 1].bitmap;
        if (has_next && parts[i].bitmap->can_merge_with(*parts[i + 1].bitmap)) {
            output.push_back({parts[i].bitmap, parts[i + 1].bitmap});
            parts.erase(parts.begin() + i + 1);
            continue;
        }
        output.push_back({parts[i].bitmap});
    }
    return output;
}

struct mtmd_tokenizer {
    const mtmd_context * ctx;
    const llama_vocab * vocab;
    bool add_special = false;
    mtmd_input_chunks cur;

    mtmd_tokenizer(const mtmd_context * ctx, const mtmd_input_text * text,
                   const mtmd_bitmap * const * bitmaps, size_t n_bitmaps) : ctx(ctx), vocab(ctx->vocab) {
        add_special = text->add_special;
        std::string input(text->text, text->text_len);
        std::vector<mtmd_internal_part> parts;
        size_t start = 0;
        size_t bitmap_idx = 0;
        while (start <= input.size()) {
            const size_t pos = input.find(ctx->media_marker, start);
            if (pos == std::string::npos) {
                if (start < input.size()) {
                    parts.push_back({input.substr(start), nullptr, text->parse_special});
                }
                break;
            }
            if (pos > start) {
                parts.push_back({input.substr(start, pos - start), nullptr, text->parse_special});
            }
            if (bitmap_idx >= n_bitmaps) {
                throw std::runtime_error("number of media markers exceeds number of bitmaps");
            }
            parts.push_back({"", bitmaps[bitmap_idx++], true});
            start = pos + ctx->media_marker.size();
        }
        if (bitmap_idx != n_bitmaps) {
            throw std::runtime_error("number of bitmaps does not match number of media markers");
        }
        tokenize_parts(parts);
    }

    mtmd_tokenizer(const mtmd_context * ctx, const mtmd_input_part * const * input_parts,
                   size_t n_parts, bool add_special) : ctx(ctx), vocab(ctx->vocab), add_special(add_special) {
        std::vector<mtmd_internal_part> parts;
        for (size_t i = 0; i < n_parts; i++) {
            const auto * p = input_parts[i];
            if ((p->text == nullptr) == (p->bitmap == nullptr)) {
                throw std::runtime_error("each part must have either text or bitmap set, not both");
            }
            if (p->text) {
                parts.push_back({std::string(p->text->text, p->text->text_len), nullptr, p->text->parse_special});
            } else {
                parts.push_back({"", p->bitmap, true});
            }
        }
        tokenize_parts(parts);
    }

    void tokenize_parts(std::vector<mtmd_internal_part> & parts) {
        cur.entries.clear();
        const int n_merge = ctx->ctx_v->model.n_temporal_merge();
        auto merged = mtmd_group_mergeable_bitmaps(parts, n_merge);
        size_t i_bm = 0;
        for (const auto & p : parts) {
            if (p.bitmap) {
                if (i_bm >= merged.size()) {
                    throw std::runtime_error("bitmap count mismatch");
                }
                add_media(merged[i_bm++]);
            } else {
                add_text(p.text, p.parse_special);
            }
        }
        if (i_bm != merged.size()) {
            throw std::runtime_error("bitmap count mismatch");
        }
        if (vocab && add_special && llama_vocab_get_add_bos(vocab)) {
            if (!cur.entries.empty() && cur.entries[0].type == MTMD_INPUT_CHUNK_TYPE_TEXT) {
                cur.entries[0].tokens_text.insert(cur.entries[0].tokens_text.begin(), llama_vocab_bos(vocab));
            } else {
                mtmd_input_chunk chunk{ MTMD_INPUT_CHUNK_TYPE_TEXT, {llama_vocab_bos(vocab)}, nullptr };
                cur.entries.insert(cur.entries.begin(), std::move(chunk));
            }
        }
        if (vocab && add_special && llama_vocab_get_add_eos(vocab)) {
            add_text({llama_vocab_eos(vocab)});
        }
    }

    std::vector<llama_token> tokenize_text(const std::string & text, bool parse_special) {
        if (!vocab) {
            throw std::runtime_error("llama_vocab is not provided");
        }
        std::vector<llama_token> result(text.size() + 1);
        int n = llama_tokenize(vocab, text.data(), text.size(), result.data(), result.size(), false, parse_special);
        if (n == std::numeric_limits<int32_t>::min()) {
            throw std::runtime_error("tokenization result exceeds int32_t limit");
        }
        if (n < 0) {
            result.resize(-n);
            n = llama_tokenize(vocab, text.data(), text.size(), result.data(), result.size(), false, parse_special);
            GGML_ASSERT(n == (int) result.size());
        } else {
            result.resize(n);
        }
        return result;
    }

    void add_text(const std::string & text, bool parse_special) {
        add_text(tokenize_text(text, parse_special));
    }

    void add_text(const std::vector<llama_token> & tokens) {
        if (tokens.empty()) {
            return;
        }
        if (!cur.entries.empty() && cur.entries.back().type == MTMD_INPUT_CHUNK_TYPE_TEXT) {
            cur.entries.back().tokens_text.insert(cur.entries.back().tokens_text.end(), tokens.begin(), tokens.end());
        } else {
            cur.entries.push_back(mtmd_input_chunk{ MTMD_INPUT_CHUNK_TYPE_TEXT, tokens, nullptr });
        }
    }

    void add_media(const std::vector<const mtmd_bitmap *> & bitmaps) {
        if (bitmaps.empty()) {
            throw std::runtime_error("empty media group");
        }
        add_text(ctx->img_beg, true);
        mtmd_image_f32_batch batch;
        for (const auto * bitmap : bitmaps) {
            if (bitmap->nx == 0 || bitmap->ny == 0) {
                throw std::runtime_error("invalid bitmap dimensions");
            }
            mtmd_image_u8 img;
            img.set_size({(int) bitmap->nx, (int) bitmap->ny}, bitmap->is_placeholder());
            if (!bitmap->is_placeholder()) {
                img.cpy_buf(bitmap->get_ro_buf());
            }
            auto out = ctx->image_preproc->preprocess(img);
            for (auto & entry : out.entries) {
                batch.entries.push_back(std::move(entry));
            }
        }
        if (batch.entries.empty()) {
            throw std::runtime_error("no image tokens produced by preprocessor");
        }

        auto image_tokens = std::make_unique<mtmd_image_tokens>();
        image_tokens->n_temporal_merge = ctx->ctx_v->model.n_temporal_merge();
        image_tokens->pos = ctx->pos_type;
        image_tokens->nx = ctx->ctx_v->model.n_output_tokens_x(&batch.entries[0]);
        image_tokens->ny = ctx->ctx_v->model.n_output_tokens_y(&batch.entries[0]);
        image_tokens->batch_f32 = std::move(batch);
        image_tokens->id = bitmaps[0]->id;
        cur.entries.push_back(mtmd_input_chunk{ MTMD_INPUT_CHUNK_TYPE_IMAGE, {}, std::move(image_tokens) });
        add_text(ctx->img_end, true);
    }
};

int32_t mtmd_tokenize(const mtmd_context * ctx, mtmd_input_chunks * output,
                      const mtmd_input_text * text, const mtmd_bitmap * const * bitmaps, size_t n_bitmaps) {
    try {
        mtmd_tokenizer tokenizer(ctx, text, bitmaps, n_bitmaps);
        *output = std::move(tokenizer.cur);
        return 0;
    } catch (const std::exception & e) {
        LOG_ERR("%s: error: %s\n", __func__, e.what());
        return 2;
    }
}

int32_t mtmd_tokenize_from_parts(const mtmd_context * ctx, mtmd_input_chunks * output,
                                 const mtmd_input_part * const * parts, size_t n_parts, bool add_special) {
    try {
        mtmd_tokenizer tokenizer(ctx, parts, n_parts, add_special);
        *output = std::move(tokenizer.cur);
        return 0;
    } catch (const std::exception & e) {
        LOG_ERR("%s: error: %s\n", __func__, e.what());
        return 2;
    }
}

static int32_t mtmd_encode_chunk_impl(mtmd_context * ctx, const mtmd_input_chunk * chunk, std::vector<float> & out_embd) {
    if (chunk->type == MTMD_INPUT_CHUNK_TYPE_TEXT) {
        return 0;
    }
    if (chunk->type != MTMD_INPUT_CHUNK_TYPE_IMAGE || !chunk->tokens_image) {
        LOG_ERR("%s: invalid image chunk\n", __func__);
        return 1;
    }
    if (chunk->tokens_image->is_placeholder()) {
        LOG_ERR("%s: image tokens batch is placeholder\n", __func__);
        return 1;
    }
    out_embd.resize((size_t) ctx->n_embd_out() * chunk->tokens_image->n_tokens());
    return ctx->ctx_v->encode_batch(ctx->n_threads, &chunk->tokens_image->batch_f32, out_embd) ? 0 : 1;
}

int32_t mtmd_encode_chunk(mtmd_context * ctx, const mtmd_input_chunk * chunk) {
    std::lock_guard<std::mutex> lock(ctx->compute_mutex);
    try {
        return mtmd_encode_chunk_impl(ctx, chunk, ctx->out_embd);
    } catch (const std::exception & e) {
        LOG_ERR("%s: error: %s\n", __func__, e.what());
        return 1;
    }
}

float * mtmd_get_output_embd(mtmd_context * ctx) {
    return ctx->out_embd.data();
}

mtmd_batch * mtmd_batch_init(mtmd_context * ctx) {
    return new mtmd_batch(ctx);
}

void mtmd_batch_free(mtmd_batch * batch) {
    delete batch;
}

int32_t mtmd_batch_add_chunk(mtmd_batch * batch, const mtmd_input_chunk * chunk) {
    if (chunk->type == MTMD_INPUT_CHUNK_TYPE_TEXT) {
        return 1;
    }
    if (batch->entries.empty()) {
        batch->entries.push_back(chunk);
        return 0;
    }
    if (!batch->ctx->ctx_v->support_batch) {
        return 2;
    }
    int32_t n_tokens = 0;
    for (const auto * c : batch->entries) {
        n_tokens += mtmd_input_chunk_get_n_tokens(c);
    }
    if (n_tokens + (int32_t) mtmd_input_chunk_get_n_tokens(chunk) > batch->ctx->batch_max_tokens) {
        return 2;
    }
    if (batch->entries[0]->can_batch_with(*chunk)) {
        batch->entries.push_back(chunk);
        return 0;
    }
    return 3;
}

int32_t mtmd_batch_encode(mtmd_batch * batch) {
    std::lock_guard<std::mutex> lock(batch->ctx->compute_mutex);
    try {
        if (batch->entries.empty()) {
            return 1;
        }
        mtmd_input_chunk combined{ batch->entries[0]->type, batch->entries[0]->tokens_text, nullptr };
        combined.tokens_image = std::make_unique<mtmd_image_tokens>(batch->entries[0]->tokens_image->clone());
        for (size_t i = 1; i < batch->entries.size(); i++) {
            auto other = batch->entries[i]->tokens_image->batch_f32.clone();
            for (auto & entry : other.entries) {
                combined.tokens_image->batch_f32.entries.push_back(std::move(entry));
            }
        }
        return mtmd_encode_chunk_impl(batch->ctx, &combined, batch->output_embd);
    } catch (const std::exception & e) {
        LOG_ERR("%s: error: %s\n", __func__, e.what());
        return 1;
    }
}

float * mtmd_batch_get_output_embd(mtmd_batch * batch, const mtmd_input_chunk * chunk) {
    if (batch->output_embd.empty()) {
        return nullptr;
    }
    size_t offset = 0;
    const size_t n_embd = batch->ctx->n_embd_out();
    for (const auto * c : batch->entries) {
        const size_t previous = offset;
        offset += mtmd_input_chunk_get_n_tokens(c) * n_embd;
        if (c == chunk) {
            return batch->output_embd.data() + previous;
        }
    }
    return nullptr;
}

bool mtmd_decode_use_non_causal(const mtmd_context *, const mtmd_input_chunk *) {
    return false;
}

bool mtmd_decode_use_mrope(const mtmd_context * ctx) {
    return ctx->pos_type == MTMD_POS_TYPE_MROPE;
}

bool mtmd_support_vision(const mtmd_context * ctx) {
    return ctx->ctx_v != nullptr;
}

const char * mtmd_get_marker(const mtmd_context * ctx) {
    return ctx->media_marker.c_str();
}

mtmd_bitmap * mtmd_bitmap_init(uint32_t nx, uint32_t ny, const unsigned char * data) {
    return new mtmd_bitmap(data, nx, ny);
}

uint32_t mtmd_bitmap_get_nx(const mtmd_bitmap * bitmap) { return bitmap->nx; }
uint32_t mtmd_bitmap_get_ny(const mtmd_bitmap * bitmap) { return bitmap->ny; }
const unsigned char * mtmd_bitmap_get_data(const mtmd_bitmap * bitmap) {
    return bitmap->is_placeholder() ? nullptr : bitmap->get_ro_buf().data();
}
size_t mtmd_bitmap_get_n_bytes(const mtmd_bitmap * bitmap) { return bitmap->n_bytes(); }
void mtmd_bitmap_free(mtmd_bitmap * bitmap) { delete bitmap; }
const char * mtmd_bitmap_get_id(const mtmd_bitmap * bitmap) { return bitmap->id.c_str(); }
void mtmd_bitmap_set_id(mtmd_bitmap * bitmap, const char * id) { bitmap->id = id ? id : ""; }
void mtmd_bitmap_set_mergeable(mtmd_bitmap * bitmap, bool mergeable) { bitmap->mergeable = mergeable; }

mtmd_input_chunks * mtmd_input_chunks_init() { return new mtmd_input_chunks; }
size_t mtmd_input_chunks_size(const mtmd_input_chunks * chunks) { return chunks->entries.size(); }
const mtmd_input_chunk * mtmd_input_chunks_get(const mtmd_input_chunks * chunks, size_t idx) {
    return idx < chunks->entries.size() ? &chunks->entries[idx] : nullptr;
}
void mtmd_input_chunks_free(mtmd_input_chunks * chunks) { delete chunks; }

mtmd_input_chunk_type mtmd_input_chunk_get_type(const mtmd_input_chunk * chunk) { return chunk->type; }
const llama_token * mtmd_input_chunk_get_tokens_text(const mtmd_input_chunk * chunk, size_t * n) {
    if (chunk->type != MTMD_INPUT_CHUNK_TYPE_TEXT) {
        *n = 0;
        return nullptr;
    }
    *n = chunk->tokens_text.size();
    return chunk->tokens_text.data();
}
const mtmd_image_tokens * mtmd_input_chunk_get_tokens_image(const mtmd_input_chunk * chunk) {
    return chunk->type == MTMD_INPUT_CHUNK_TYPE_IMAGE ? chunk->tokens_image.get() : nullptr;
}
size_t mtmd_input_chunk_get_n_tokens(const mtmd_input_chunk * chunk) {
    return chunk->type == MTMD_INPUT_CHUNK_TYPE_TEXT ? chunk->tokens_text.size() : chunk->tokens_image->n_tokens();
}
llama_pos mtmd_input_chunk_get_n_pos(const mtmd_input_chunk * chunk) {
    return chunk->type == MTMD_INPUT_CHUNK_TYPE_TEXT ? chunk->tokens_text.size() : mtmd_image_tokens_get_n_pos(chunk->tokens_image.get());
}
const char * mtmd_input_chunk_get_id(const mtmd_input_chunk * chunk) {
    return chunk->type == MTMD_INPUT_CHUNK_TYPE_IMAGE ? chunk->tokens_image->id.c_str() : nullptr;
}

mtmd_input_chunk * mtmd_input_chunk_copy(const mtmd_input_chunk * chunk) {
    auto * copy = new mtmd_input_chunk{ chunk->type, chunk->tokens_text, nullptr };
    if (chunk->tokens_image) {
        copy->tokens_image = std::make_unique<mtmd_image_tokens>(chunk->tokens_image->clone());
    }
    return copy;
}
void mtmd_input_chunk_free(mtmd_input_chunk * chunk) { delete chunk; }

mtmd_input_chunk * mtmd_input_chunk_get_placeholder(const mtmd_input_chunk * chunk) {
    std::vector<char> buf;
    mtmd_serialization ser(MTMD_SERIALIZATION_VERSION);
    chunk->serialize(ser);
    buf = std::move(ser.data);
    return mtmd_input_chunk_load(buf.data(), buf.size());
}

int32_t mtmd_input_chunk_save(const mtmd_input_chunk * chunk, char * out_buf, size_t out_len, size_t * expected_out_len) {
    try {
        mtmd_serialization ser(MTMD_SERIALIZATION_VERSION);
        chunk->serialize(ser);
        if (expected_out_len) {
            *expected_out_len = ser.data.size();
        }
        if (!out_buf) {
            return 0;
        }
        if (out_len < ser.data.size()) {
            return -1;
        }
        std::memcpy(out_buf, ser.data.data(), ser.data.size());
        return 0;
    } catch (const std::exception &) {
        return -1;
    }
}

mtmd_input_chunk * mtmd_input_chunk_load(const char * buf, size_t len) {
    try {
        mtmd_serialization ser(MTMD_SERIALIZATION_VERSION, buf, len);
        auto chunk = std::make_unique<mtmd_input_chunk>();
        chunk->deserialize(ser);
        return chunk.release();
    } catch (const std::exception & e) {
        LOG_ERR("%s: %s\n", __func__, e.what());
        return nullptr;
    }
}

size_t mtmd_image_tokens_get_n_tokens(const mtmd_image_tokens * image_tokens) { return image_tokens->n_tokens(); }
const char * mtmd_image_tokens_get_id(const mtmd_image_tokens * image_tokens) { return image_tokens->id.c_str(); }
llama_pos mtmd_image_tokens_get_n_pos(const mtmd_image_tokens * image_tokens) {
    return image_tokens->pos == MTMD_POS_TYPE_MROPE
        ? std::max(image_tokens->nx, image_tokens->ny)
        : image_tokens->n_tokens();
}

mtmd_decoder_pos mtmd_image_tokens_get_decoder_pos(const mtmd_image_tokens * image_tokens, llama_pos pos_0, size_t i) {
    mtmd_decoder_pos pos;
    if (image_tokens->pos == MTMD_POS_TYPE_MROPE) {
        pos.t = pos_0;
        pos.x = pos_0 + (i % image_tokens->nx);
        pos.y = pos_0 + (i / image_tokens->nx);
        pos.z = 0;
    } else {
        pos.t = pos_0 + i;
        pos.x = pos_0 + i;
        pos.y = pos_0 + i;
        pos.z = pos_0 + i;
    }
    return pos;
}

mtmd_input_chunks * mtmd_test_create_input_chunks() {
    auto * chunks = mtmd_input_chunks_init();
    chunks->entries.push_back(mtmd_input_chunk{ MTMD_INPUT_CHUNK_TYPE_TEXT, {1, 2, 3, 4, 5}, nullptr });
    auto image = std::make_unique<mtmd_image_tokens>();
    image->nx = 4;
    image->ny = 4;
    image->batch_f32.entries.resize(16);
    image->id = "image_1";
    chunks->entries.push_back(mtmd_input_chunk{ MTMD_INPUT_CHUNK_TYPE_IMAGE, {}, std::move(image) });
    return chunks;
}

struct mtmd_logger_state g_logger_state = {mtmd_log_callback_default, nullptr};

void mtmd_log_set(ggml_log_callback log_callback, void * user_data) {
    g_logger_state.log_callback = log_callback ? log_callback : mtmd_log_callback_default;
    g_logger_state.log_callback_user_data = user_data;
}

mtmd_caps mtmd_get_cap_from_file(const char * fname) {
    try {
        const auto caps = mtmd_model_get_caps(fname);
        return { caps.has_vision };
    } catch (const std::exception & e) {
        LOG_ERR("%s: failed to get capabilities from file '%s': %s\n", __func__, fname, e.what());
        return { false };
    }
}

size_t mtmd_get_compute_buffer_size(const mtmd_context * ctx) {
    size_t res = 0;
    for (const auto & [dev, size] : ctx->backends->get_mem_compute()) {
        (void) dev;
        res += size;
    }
    return res;
}

int32_t mtmd_get_n_reallocs_unexpected(const mtmd_context * ctx) {
    return ctx->backends->n_reallocs_unexpected;
}

mtmd_memory_usage mtmd_get_memory_usage(const char * mmproj_fname, mtmd_context_params ctx_params) {
    ctx_params.progress_callback = nullptr;
    try {
        mtmd::context_ptr ctx(new mtmd_context(mmproj_fname, nullptr, ctx_params, true));
        auto total = ctx->backends->get_mem_compute();
        for (const auto & [dev, size] : ctx->models.v->mem_weights) {
            total[dev] += size;
        }
        return { std::move(total), ctx->ctx_v->model.image_max_tokens(), false };
    } catch (const std::exception & e) {
        LOG_ERR("%s: error: %s\n", __func__, e.what());
        return {{}, -1, false};
    }
}
