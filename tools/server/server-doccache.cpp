// server-doccache.cpp — L3 cross-request document cache implementation.
// See server-doccache.h for the design contract and key rationale.

#include "server-doccache.h"

#include "hash/hash.h"

#include <cstdlib>
#include <limits>

namespace server_doc_cache {

namespace {

// Domain separation: every serialized key opens with a tag so a Tier-1
// input buffer can never collide with a Tier-2 one.
constexpr uint8_t TAG_VIT = 0x01;
constexpr uint8_t TAG_KV = 0x02;

// Simple length-prefixed byte sink: unambiguous serialization (no
// concatenation-ambiguity collisions), one hash over the whole buffer.
struct key_builder {
    std::vector<uint8_t> buf;

    void raw(const void * data, size_t len) {
        const uint8_t * p = static_cast<const uint8_t *>(data);
        buf.insert(buf.end(), p, p + len);
    }

    void u8(uint8_t v) { buf.push_back(v); }

    void u64(uint64_t v) {
        for (int i = 0; i < 8; ++i) {
            buf.push_back(static_cast<uint8_t>(v & 0xff));
            v >>= 8;
        }
    }

    void i64(int64_t v) { u64(static_cast<uint64_t>(v)); }

    void token(llama_token v) { u64(static_cast<uint64_t>(static_cast<int64_t>(v))); }
};

}  // namespace

key_t vit_key(const std::vector<clair_vision::rgb_bitmap> & rasters,
              const std::vector<server_extraction_media::image_grid> & grids) {
    key_builder kb;
    kb.u8(TAG_VIT);
    kb.u64(rasters.size());
    for (const clair_vision::rgb_bitmap & r : rasters) {
        // rgb_bitmap is row-major RGB (mtmd-vision.h) — w, h, then the
        // pixel bytes. A raster with mismatched pixels.size() (w*h*3)
        // hashes its actual bytes, so two malformed-but-different rasters
        // still get different keys.
        kb.u64(static_cast<uint64_t>(static_cast<int64_t>(r.width)));
        kb.u64(static_cast<uint64_t>(static_cast<int64_t>(r.height)));
        kb.u64(r.pixels.size());
        kb.raw(r.pixels.data(), r.pixels.size());
    }
    kb.u64(grids.size());
    for (const server_extraction_media::image_grid & g : grids) {
        kb.i64(g.grid_h);
        kb.i64(g.grid_w);
        kb.i64(g.tokens);
        kb.i64(g.bars_h);
        kb.i64(g.bars_w);
    }
    return hash_sha256(kb.buf.data(), kb.buf.size());
}

key_t kv_key(const std::vector<llama_token> & prefix_tokens,
             const key_t * surface, llama_token pad_token) {
    key_builder kb;
    kb.u8(TAG_KV);
    kb.u64(prefix_tokens.size());
    for (llama_token t : prefix_tokens) {
        kb.token(t);
    }
    kb.u8(surface != nullptr ? 1 : 0);
    if (surface != nullptr) {
        kb.raw(surface->data(), surface->size());
    }
    kb.token(pad_token);
    return hash_sha256(kb.buf.data(), kb.buf.size());
}

doc_cache::doc_cache() {
    const char * env = std::getenv("PALADIN_DOC_CACHE_MB");
    long mb = 1024;
    if (env != nullptr) {
        char * end = nullptr;
        const long parsed = std::strtol(env, &end, 10);
        // reject partial/garbage: fall back to the default
        if (end != nullptr && *end == '\0' && parsed >= 0) {
            mb = parsed;
        }
    }
    if (mb > 0 && static_cast<unsigned long long>(mb) >
            std::numeric_limits<unsigned long long>::max() / (1024ULL * 1024ULL)) {
        mb = 1024; // implausible: clamp back to the default
    }
    budget_ = static_cast<size_t>(mb) * 1024ULL * 1024ULL;
}

static size_t images_bytes(const std::vector<server_media_decode::encoded_image> & images) {
    size_t b = 0;
    for (const auto & img : images) {
        b += img.embd.size() * sizeof(float) + img.rel_pos.size() * sizeof(llama_pos)
             + sizeof(img);
    }
    return b;
}

void doc_cache::evict_for(size_t incoming_bytes) {
    // LRU by clock_; the map holds a handful of entries at 1 GB budget
    // (~3-4 T47-shape docs), so a linear scan is the boring-correct tool.
    while (stats_.bytes_held + incoming_bytes > budget_) {
        // find the least-recently-used entry across both tiers
        bool evicted = false;
        uint64_t best_clock = std::numeric_limits<uint64_t>::max();
        key_t best_key{};
        int tier = 0; // 1 = vit, 2 = kv

        for (const auto & kv : kv_map_) {
            if (kv.second->last_used < best_clock) {
                best_clock = kv.second->last_used;
                best_key = kv.first;
                tier = 2;
                evicted = true;
            }
        }
        for (const auto & kv : vit_map_) {
            if (kv.second->last_used < best_clock) {
                best_clock = kv.second->last_used;
                best_key = kv.first;
                tier = 1;
                evicted = true;
            }
        }
        if (!evicted) {
            break; // nothing left: the insert over budget is refused upstream
        }
        if (tier == 2) {
            const auto it = kv_map_.find(best_key);
            stats_.bytes_held -= it->second->bytes;
            kv_map_.erase(it);
        } else {
            const auto it = vit_map_.find(best_key);
            stats_.bytes_held -= it->second->bytes;
            vit_map_.erase(it);
        }
        ++stats_.evictions;
    }
}

std::shared_ptr<const std::vector<server_media_decode::encoded_image>>
doc_cache::vit_lookup(const key_t & key) {
    if (!enabled()) {
        ++stats_.vit_misses;
        return nullptr;
    }
    std::lock_guard<std::mutex> guard(mutex_);
    const auto it = vit_map_.find(key);
    if (it == vit_map_.end()) {
        ++stats_.vit_misses;
        return nullptr;
    }
    it->second->last_used = ++clock_;
    ++stats_.vit_hits;
    return it->second->images;
}

void doc_cache::vit_store(
        const key_t & key,
        const std::vector<server_media_decode::encoded_image> & images) {
    if (!enabled()) {
        return;
    }
    const size_t bytes = images_bytes(images);
    if (bytes == 0 || bytes > budget_) {
        return; // a single over-budget artifact never evicts healthy entries
    }
    std::lock_guard<std::mutex> guard(mutex_);
    if (vit_map_.find(key) != vit_map_.end()) {
        return; // another request stored the same surface first
    }
    evict_for(bytes);
    auto entry = std::make_shared<vit_entry>();
    entry->images = std::make_shared<const std::vector<server_media_decode::encoded_image>>(images);
    entry->bytes = bytes;
    entry->last_used = ++clock_;
    stats_.bytes_held += bytes;
    vit_map_.emplace(key, std::move(entry));
}

std::shared_ptr<const prefix_entry> doc_cache::kv_lookup(const key_t & key) {
    if (!enabled()) {
        ++stats_.kv_misses;
        return nullptr;
    }
    std::lock_guard<std::mutex> guard(mutex_);
    const auto it = kv_map_.find(key);
    if (it == kv_map_.end()) {
        ++stats_.kv_misses;
        return nullptr;
    }
    it->second->last_used = ++clock_;
    ++stats_.kv_hits;
    return it->second->payload;
}

void doc_cache::kv_store(const key_t & key, const std::vector<uint8_t> & state,
                         size_t prefix_len, llama_pos prefix_pos) {
    if (!enabled()) {
        return;
    }
    const size_t bytes = state.size();
    if (bytes == 0 || bytes > budget_) {
        return; // same single-artifact rule as vit_store
    }
    std::lock_guard<std::mutex> guard(mutex_);
    if (kv_map_.find(key) != kv_map_.end()) {
        return; // the capture of another slot stored this prefix first
    }
    evict_for(bytes);
    auto entry = std::make_shared<kv_entry>();
    auto payload = std::make_shared<prefix_entry>();
    payload->state = state;
    payload->prefix_len = prefix_len;
    payload->prefix_pos = prefix_pos;
    entry->payload = std::move(payload);
    entry->bytes = bytes;
    entry->last_used = ++clock_;
    stats_.bytes_held += bytes;
    kv_map_.emplace(key, std::move(entry));
}

doc_cache::stats_t doc_cache::stats() const {
    std::lock_guard<std::mutex> guard(mutex_);
    return stats_;
}

}  // namespace server_doc_cache
