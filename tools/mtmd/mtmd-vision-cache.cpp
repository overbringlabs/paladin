// clairic-flash media cache (S12a) — port of /tmp/clairic-ref/clairic_runtime/
// media_cache.py ImageCache.key (media_cache.py:42-52) + backend.py:533-543
// view-key suffixes. LRU put/get/clear semantics live in mtmd-vision.h
// (media_lru mirrors media_cache.py:54-107 exactly: oversize entries return
// uncached, replacement pops the old entry first, eviction
// `while entries and (size + new > max_bytes or len(entries) >= max_entries)`
// pops oldest, get moves to end).

#include "mtmd-vision.h"

#include "hash/hash.h"

#include <cstdint>
#include <string>
#include <vector>

namespace clair_vision {

std::string media_cache_key(const std::vector<cache_entry_key> & entries) {
    // Python (media_cache.py:44-52), per entry, in order:
    //   digest.update(getattr(image, "content_type", "image").encode())
    //   digest.update(str(getattr(image, "rotation", 0)).encode())
    //   digest.update(bytes(["rotation" in getattr(image, "model_fields_set", ())]))
    //   digest.update(len(content).to_bytes(8, "big"))   # content = base64.encode()
    //   digest.update(content)
    // One-shot sha256 over the concatenated feed is byte-identical to the
    // incremental updates.
    std::vector<uint8_t> feed;
    for (const cache_entry_key & entry : entries) {
        // getattr default "image" fires for entries without a content_type
        // attribute — the empty-string sentinel in cache_entry_key.
        const std::string ctype = entry.content_type.empty() ? "image" : entry.content_type;
        feed.insert(feed.end(), ctype.begin(), ctype.end());
        const std::string rotation = std::to_string(entry.rotation); // str(int), non-negative domain
        feed.insert(feed.end(), rotation.begin(), rotation.end());
        feed.push_back(entry.rotation_set ? 1 : 0); // bytes([True/False])
        const uint64_t len = entry.base64.size();   // len(base64.encode()) — ASCII bytes
        for (int shift = 56; shift >= 0; shift -= 8) {
            feed.push_back(static_cast<uint8_t>(len >> shift));
        }
        feed.insert(feed.end(), entry.base64.begin(), entry.base64.end());
    }
    return hash_sha256_hex(feed.data(), feed.size());
}

std::string image_cache_view_key(const std::string & source_key, bool identifier_view) {
    // backend.py:536-540: image_key += ":identifier:" + VIEW_ID if identifier_view
    //                                          else ":default"
    return source_key + (identifier_view ? std::string(":identifier:") + IMAGE_IDENTIFIER_VIEW_ID
                                         : std::string(":default"));
}

std::string image_cache_view_key_with_view(const std::string & source_key, bool identifier_view,
                                           const std::string & view_key) {
    // backend.py:541-542: if image_view_key is not None: image_key += ":view:" + image_view_key
    // The reference None maps to the empty string here (Wave 2 passes the
    // party-names VIEW_ID where a further view key applies, backend.py:911).
    std::string key = image_cache_view_key(source_key, identifier_view);
    if (!view_key.empty()) {
        key += ":view:" + view_key;
    }
    return key;
}

}  // namespace clair_vision