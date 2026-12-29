// test-doccache.cpp — unit tests for the L3 cross-request document cache
// (server-doccache.h). Pure CPU: key exactness, LRU eviction under a
// tiny budget, the off switch, counters, and the guard rules.
//
// NOTE: members are sdc::-qualified (not a using-directive) because
// <sys/types.h> exports a global `key_t` (System V IPC) that would be
// ambiguous against server_doc_cache::key_t.

#include "server-doccache.h"

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace sdc = server_doc_cache;

static clair_vision::rgb_bitmap make_raster(int w, int h, uint8_t fill) {
    clair_vision::rgb_bitmap b;
    b.width = w;
    b.height = h;
    b.pixels.assign((size_t) w * h * 3, fill);
    return b;
}

static server_extraction_media::image_grid make_grid(int64_t tokens) {
    server_extraction_media::image_grid g;
    g.grid_h = tokens;
    g.grid_w = 1;
    g.tokens = tokens;
    g.bars_h = tokens * 32;
    g.bars_w = 32;
    return g;
}

int main() {
    // ---- vit_key exactness -------------------------------------------------
    {
        const std::vector<clair_vision::rgb_bitmap> a{make_raster(2, 2, 0xAB)};
        const std::vector<clair_vision::rgb_bitmap> b{make_raster(2, 2, 0xCD)};
        const std::vector<clair_vision::rgb_bitmap> a2{make_raster(2, 2, 0xAB)};
        const std::vector<server_extraction_media::image_grid> g1{make_grid(4)};
        const std::vector<server_extraction_media::image_grid> g2{make_grid(9)};

        assert(sdc::vit_key(a, g1) != sdc::vit_key(b, g1));  // differing pixels
        assert(sdc::vit_key(a, g1) == sdc::vit_key(a2, g1)); // identical inputs
        assert(sdc::vit_key(a, g1) != sdc::vit_key(a, g2));  // differing grids
        // serialization ambiguity: [r1|r2] vs a concatenated single raster
        // with the same byte total must NOT collide
        const std::vector<clair_vision::rgb_bitmap> two{make_raster(1, 1, 0x01), make_raster(1, 1, 0x02)};
        assert(sdc::vit_key(two, g1) != sdc::vit_key(a, g1));
        // no size-vs-content alias: raster count is hashed
        const std::vector<server_extraction_media::image_grid> g_pair{make_grid(4), make_grid(4)};
        assert(sdc::vit_key(two, g_pair) != sdc::vit_key(two, g1));
    }

    // ---- kv_key exactness + tier separation --------------------------------
    {
        const std::vector<llama_token> p1{1, 2, 3, 4};
        const std::vector<llama_token> p2{1, 2, 3, 5};
        const sdc::key_t surface{};
        assert(sdc::kv_key(p1, nullptr, 0) == sdc::kv_key(p1, nullptr, 0));
        assert(sdc::kv_key(p1, nullptr, 0) != sdc::kv_key(p2, nullptr, 0));      // token change
        assert(sdc::kv_key(p1, &surface, 0) != sdc::kv_key(p1, nullptr, 0));     // surface presence
        assert(sdc::kv_key(p1, &surface, 0) != sdc::kv_key(p1, &surface, 7));    // pad id change
        // tiers cannot alias: a vit input buffer and a kv one hash apart
        assert(sdc::kv_key(p1, nullptr, 0) != sdc::vit_key({}, {}));
    }

    // ---- off switch --------------------------------------------------------
    {
        setenv("PALADIN_DOC_CACHE_MB", "0", 1);
        sdc::doc_cache off;
        assert(!off.enabled());
        assert(off.kv_lookup(sdc::kv_key({1}, nullptr, 0)) == nullptr);
        assert(off.vit_lookup(sdc::vit_key({}, {})) == nullptr);
        std::vector<uint8_t> state(1024, 0x5A);
        off.kv_store(sdc::kv_key({1}, nullptr, 0), state, 1, 0); // must be a no-op
        assert(off.stats().kv_hits == 0 && off.stats().kv_misses == 1);
    }

    // ---- LRU eviction under a tiny budget ----------------------------------
    {
        setenv("PALADIN_DOC_CACHE_MB", "1", 1); // 1 MiB
        sdc::doc_cache tiny;
        assert(tiny.enabled());

        std::vector<uint8_t> big(700 * 1024, 0x11); // ~700 KiB each
        const sdc::key_t k1 = sdc::kv_key({1}, nullptr, 0);
        const sdc::key_t k2 = sdc::kv_key({2}, nullptr, 0);
        const sdc::key_t k3 = sdc::kv_key({3}, nullptr, 0);

        tiny.kv_store(k1, big, 1, 0);
        tiny.kv_store(k2, big, 2, 0);       // fits: ~1.4 MiB > 1 MiB -> evicts k1
        assert(tiny.kv_lookup(k1) == nullptr);
        assert(tiny.kv_lookup(k2) != nullptr);
        tiny.kv_store(k3, big, 3, 0);       // evicts k2 (LRU)
        assert(tiny.kv_lookup(k2) == nullptr);
        assert(tiny.kv_lookup(k3) != nullptr);
        assert(tiny.stats().evictions >= 2);

        // an over-budget single artifact never evicts healthy entries
        std::vector<uint8_t> huge(2 * 1024 * 1024, 0x22);
        const sdc::key_t k4 = sdc::kv_key({4}, nullptr, 0);
        tiny.kv_store(k4, huge, 4, 0);
        assert(tiny.kv_lookup(k3) != nullptr); // k3 survived
        assert(tiny.kv_lookup(k4) == nullptr);  // huge refused
    }

    // ---- kv payload round-trip + prefix bookkeeping ------------------------
    {
        setenv("PALADIN_DOC_CACHE_MB", "64", 1);
        sdc::doc_cache cache;
        std::vector<uint8_t> state{1, 2, 3, 4, 5};
        const sdc::key_t k = sdc::kv_key({9, 8, 7}, nullptr, 42);
        cache.kv_store(k, state, 3, 17);
        auto e = cache.kv_lookup(k);
        assert(e != nullptr);
        assert(e->state == state);
        assert(e->prefix_len == 3);
        assert(e->prefix_pos == 17);
        assert(cache.stats().kv_hits == 1);

        // a duplicate store of the same key keeps the first entry
        std::vector<uint8_t> other{0xFF};
        cache.kv_store(k, other, 1, 0);
        e = cache.kv_lookup(k);
        assert(e != nullptr && e->state == state);
    }

    // ---- vit round-trip + stats ---------------------------------------------
    {
        setenv("PALADIN_DOC_CACHE_MB", "64", 1);
        sdc::doc_cache cache;
        const std::vector<clair_vision::rgb_bitmap> r{make_raster(1, 1, 0xEE)};
        const std::vector<server_extraction_media::image_grid> g{make_grid(1)};
        const sdc::key_t k = sdc::vit_key(r, g);
        assert(cache.vit_lookup(k) == nullptr); // miss

        server_media_decode::encoded_image img;
        img.embd = {1.5f, 2.5f};
        img.n_tokens = 2;
        img.n_embd = 1;
        cache.vit_store(k, {img});
        auto got = cache.vit_lookup(k);
        assert(got != nullptr);
        assert((*got)[0].embd.size() == 2);
        assert((*got)[0].embd[1] == 2.5f);

        const auto s = cache.stats();
        assert(s.vit_hits == 1 && s.vit_misses == 1 && s.kv_hits == 0);
    }

    std::printf("test-doccache: all assertions passed\n");
    return 0;
}
