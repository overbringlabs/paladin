// server-doccache.h — L3 cross-request document cache (two tiers).
//
// Part of paladin (https://github.com/overbringlabs/paladin); the llama.cpp
// portions carry their upstream license (see README.md#credits).
//
// Scope: promote the chain-scoped lever-B1 prefix snapshot and the ViT
// encode output to cross-request, content-keyed caches so a repeated
// extraction of the same document (agent polling, retries, multi-schema)
// skips the capture phase (ViT + shared-prefix prefill, ~6.6 s on T47 shape
// under Mesa 26.1.6) and pays one ~50 ms state restore instead.
//
// Keys are EXACT BY CONSTRUCTION (plans/20261227_l3-cross-request-cache.md,
// both design-review amendments):
//
//   Tier 1 (ViT):   sha256 over the PREPARED rasters (w, h, pixels) and
//                   grids (grid_h/w, tokens, bars) fed to encode_images —
//                   the only inputs that determine its output.
//
//   Tier 2 (KV):    sha256 over the FULL stamped prefix token sequence
//                   (prompt_tokens[0..shared_prefix_len)), the Tier-1 key
//                   of the chain's media surface (null for text chains),
//                   and the image pad token id. The pad-run token ids are
//                   content-free (any same-size image yields the same
//                   sequence), so the surface key is what pins the image
//                   rows the cached KV cells actually carry.
//
// Model/mmproj/n_embd are process constants (loaded once at startup, and
// mtmd contexts are built from the same mmproj), and the cache is
// process-scoped, so they need no key component: the process IS the scope.
//
// Eligibility mirrors B1's capture precondition: only a chain whose stamp
// fired (shared_prefix_len > 0 — which implies requests>1, media_uniform,
// every-task-has-a-tail) consults Tier 2; the lookup site passes exactly the
// stamped span and the capture request's prefix tokens, and a hit is
// accepted only when entry->prefix_len == span. Any mismatch is a miss.
//
// Budget: host RAM only. PALADIN_DOC_CACHE_MB (default 1024, 0 = off)
// bounds both tiers; LRU eviction; std::mutex with shared_ptr payloads so
// lookups return without holding the lock. Restores write into the slot's
// own kv_pool accounting — no VRAM change.

#pragma once

#include "llama.h"
#include "server-extraction-media.h"
#include "server-media-decode.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace server_doc_cache {

using key_t = std::array<uint8_t, 32>;

// Tier-1 key: the exact encode_images inputs. Hash order: raster count,
// then per raster (w, h, pixel bytes); then grid count, then per grid
// (grid_h, grid_w, tokens, bars_h, bars_w). Length-prefixed fields make
// the serialization unambiguous.
key_t vit_key(const std::vector<clair_vision::rgb_bitmap> & rasters,
              const std::vector<server_extraction_media::image_grid> & grids);

// Tier-2 key: the stamped prefix tokens + the chain surface's Tier-1 key
// (null = text chain) + the image pad token. The domain tag separates the
// tiers, so a Tier-1 key can never alias a Tier-2 key.
key_t kv_key(const std::vector<llama_token> & prefix_tokens,
             const key_t * surface, llama_token pad_token);

// Tier-2 payload: the B1 snapshot — llama_state_seq bytes (BOTH caches:
// attention cells + GDN recurrent state) + the prefix bookkeeping the
// capture set on the slot.
struct prefix_entry {
    std::vector<uint8_t> state;
    size_t prefix_len = 0;
    llama_pos prefix_pos = 0;
};

// Bucket spreader for the unordered_map keys — NOT a content hash (the
// sha256 key already is one); collisions resolve by key_t::operator==,
// so FNV-1a over the 32 bytes is plenty.
struct key_hasher {
    size_t operator()(const key_t & k) const {
        size_t h = 1469598103934665603ULL;
        for (uint8_t b : k) {
            h ^= b;
            h *= 1099511628211ULL;
        }
        return h;
    }
};

class doc_cache {
public:
    struct stats_t {
        size_t vit_hits = 0;
        size_t vit_misses = 0;
        size_t kv_hits = 0;
        size_t kv_misses = 0;
        size_t evictions = 0;
        size_t bytes_held = 0;
    };

    // Reads PALADIN_DOC_CACHE_MB once at construction (default 1024 MB;
    // 0 disables both tiers).
    doc_cache();

    bool enabled() const { return budget_ > 0; }
    size_t budget() const { return budget_; }

    // Tier 1. Lookup returns a null shared_ptr on miss. The caller keeps
    // its own copy for the chain's lifetime (an entry may be evicted
    // while the chain still runs).
    std::shared_ptr<const std::vector<server_media_decode::encoded_image>>
    vit_lookup(const key_t & key);
    void vit_store(const key_t & key,
                   const std::vector<server_media_decode::encoded_image> & images);

    // Tier 2. Same lifetime contract: the caller copies the state bytes
    // into the slot before use.
    std::shared_ptr<const prefix_entry> kv_lookup(const key_t & key);
    void kv_store(const key_t & key, const std::vector<uint8_t> & state,
                  size_t prefix_len, llama_pos prefix_pos);

    stats_t stats() const;

private:
    struct entry_base {
        size_t   bytes = 0;
        uint64_t last_used = 0;
    };
    struct vit_entry : entry_base {
        std::shared_ptr<const std::vector<server_media_decode::encoded_image>> images;

    };
    struct kv_entry : entry_base {
        std::shared_ptr<const prefix_entry> payload;
    };

    void evict_for(size_t incoming_bytes); // caller holds mutex_

    size_t   budget_ = 0;
    uint64_t clock_ = 0; // monotonic use counter for LRU
    mutable std::mutex mutex_;
    std::unordered_map<key_t, std::shared_ptr<vit_entry>, key_hasher> vit_map_;
    std::unordered_map<key_t, std::shared_ptr<kv_entry>, key_hasher> kv_map_;
    stats_t stats_;
};

}  // namespace server_doc_cache
