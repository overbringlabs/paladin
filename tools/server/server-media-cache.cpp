// D7 ph3 S11 Cluster C port of clairic_runtime/media_cache.py.
//
// Transcription oracle: /tmp/clairic-ref/clairic_runtime/media_cache.py
// (sha256 80b830c262c2dd654f9624a4354a6edeb5f5d04372b8882576269cf4b3a4e367,
// recorded in tests/goldens/media-cache.json meta). The reference runtime
// imports are stdlib-only; the port mirrors its semantics on the paladin
// value types (header contract: type mappings, domain limits, error
// contract).

#include "server-media-cache.h"

#include <algorithm>
#include <random>

#include "hash/hash.h"

namespace server_media_cache {

namespace {

// uuid.uuid4().hex (34, 91): 32 lowercase hex chars. Consumers treat the
// value as an opaque unique string (_cache_salt / feature_namespace -
// header contract); the RFC-4122 version/variant nibbles carry no meaning
// there and are not reproduced.
std::string uuid_hex() {
    static thread_local std::mt19937_64 rng{std::random_device{}()};
    static const char digits[] = "0123456789abcdef";
    std::uniform_int_distribution<int> dist(0, 15);
    std::string out(32, '0');
    for (char & c : out) {
        c = digits[dist(rng)];
    }
    return out;
}

// Linear lookup over the insertion-ordered entries (front = LRU, end =
// MRU); the vector is at most max_entries long (8 default).
using entries_t = std::vector<std::pair<std::string, entry>>;

entries_t::iterator find_entry(entries_t & entries, const std::string & key) {
    return std::find_if(entries.begin(), entries.end(),
                        [&](const std::pair<std::string, entry> & e) {
                            return e.first == key;
                        });
}

}  // namespace

image_cache::image_cache() { cache_namespace = uuid_hex(); }  // (34)

void image_cache::clear() {
    entries.clear();  // (39)
    size = 0;         // (40)
}

std::string image_cache::key(const std::vector<cache_source> & images) {
    // (44-51) the sequential digest.update() parts concatenated - sha256
    // is sequential, so the one-shot hash over the buffer is the same
    // digest.
    std::string digest;
    for (const cache_source & image : images) {
        const std::string & content = image.base64;  // (46) UTF-8 bytes
        digest += image.content_type;                // (47) UTF-8
        digest += std::to_string(image.rotation);    // (48) str(int) decimal
        digest += static_cast<char>(image.rotation_explicit ? 1 : 0);  // (49)
        const uint64_t len = content.size();         // (50) len(content)
        for (int shift = 56; shift >= 0; shift -= 8) {
            digest += static_cast<char>((len >> shift) & 0xFF);  // big-endian
        }
        digest += content;  // (51)
    }
    return hash_sha256_hex(digest.data(), digest.size());  // (52) hexdigest
}

entry image_cache::get(const std::string & key) {
    // (55-58) found -> move_to_end + the entry; else None (null).
    auto it = find_entry(entries, key);
    if (it == entries.end()) {
        return nullptr;
    }
    entry hit = it->second;
    entries.erase(it);
    entries.emplace_back(key, hit);  // move_to_end (57)
    return hit;
}

entry image_cache::find(const std::string & key) {
    // The backend.py:570 entries.get pattern: no LRU touch.
    auto it = find_entry(entries, key);
    return it == entries.end() ? nullptr : it->second;
}

entry image_cache::put(const std::string & key,
                       std::vector<std::shared_ptr<clair_vision::rgb_bitmap>> images,
                       encoded_media media,
                       std::vector<json> payload,
                       std::optional<std::vector<std::shared_ptr<clair_vision::rgb_bitmap>>>
                           source_images) {
    // (69-73) the reference's torch-tensor walk has no paladin
    // counterpart: json values never carry numel, so the tensor term of
    // the size sum is structurally empty (header contract).
    // (74) source_images resolves to images when absent - the reference
    // aliases the same list object; the port keeps the same element
    // pointers.
    std::vector<std::shared_ptr<clair_vision::rgb_bitmap>> resolved_source =
        source_images.has_value() ? *source_images : images;
    // (75-78) identity dedup over [*images, *source_images] (Python id()
    // <-> shared_ptr identity); size = the retained width*height*3 sum.
    std::vector<const clair_vision::rgb_bitmap *> retained;
    retained.reserve(images.size() + resolved_source.size());
    for (const auto & image : images) {
        retained.push_back(image.get());
    }
    for (const auto & image : resolved_source) {
        retained.push_back(image.get());
    }
    std::sort(retained.begin(), retained.end());
    retained.erase(std::unique(retained.begin(), retained.end()),
                   retained.end());
    int64_t entry_size = 0;
    for (const clair_vision::rgb_bitmap * image : retained) {
        entry_size += static_cast<int64_t>(image->width) * image->height * 3;
    }
    // (79-89) pixel_values replacement; the gates carry the header's
    // domain limits (truthy non-empty object media.media, exactly one
    // object payload dict, both sides carry the key).
    encoded_media media_out = media;  // (85) copy.copy - the struct copy
    if (media.media.has_value() && media.media->is_object() &&
        !media.media->empty() && payload.size() == 1 &&
        payload[0].is_object() && media.media->contains("pixel_values") &&
        payload[0].contains("pixel_values")) {
        json merged = *media.media;  // (86-88) {**old, "pixel_values": new}
        merged["pixel_values"] = payload[0].at("pixel_values");
        media_out.media = std::move(merged);
    }
    // (90-92) the entry: fresh salt, the resolved size + source list.
    auto result = std::make_shared<prepared_images>();
    result->images = images;  // copies preserve element identity (header)
    result->media = std::move(media_out);
    result->payload = std::move(payload);
    result->salt = uuid_hex();
    result->size = entry_size;
    result->source_images = std::move(resolved_source);
    // (93-94) oversized: return WITHOUT caching.
    if (entry_size > max_bytes) {
        return result;
    }
    // (95-97) an existing key is popped and its size subtracted.
    auto old_it = find_entry(entries, key);
    if (old_it != entries.end()) {
        this->size -= old_it->second->size;
        entries.erase(old_it);
    }
    // (98-102) LRU eviction from the front while non-empty and the new
    // entry does not fit - strict > against the limits, checked before
    // the insert.
    while (!entries.empty() &&
           (this->size + entry_size > max_bytes ||
            static_cast<int64_t>(entries.size()) >= max_entries)) {
        this->size -= entries.front().second->size;
        entries.erase(entries.begin());
    }
    // (103-104) insert at the MRU end + add.
    entries.emplace_back(key, result);
    this->size += entry_size;
    // (105)
    return result;
}

}  // namespace server_media_cache