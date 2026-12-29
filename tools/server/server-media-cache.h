#pragma once

// D7 ph3 S11 Cluster C port of clairic_runtime/media_cache.py (reference
// sha256 80b830c262c2dd654f9624a4354a6edeb5f5d04372b8882576269cf4b3a4e367,
// recorded in tests/goldens/media-cache.json meta): the prepared-media LRU
// cache. The runtime imports are stdlib-only (copy/hashlib/uuid/
// collections/dataclasses, 10-14); api/documents/model/PIL sit behind
// TYPE_CHECKING (5-9), so the port has no runtime dependency on the other
// Cluster C modules - the types below mirror their shapes.
//
// Surface (reference line refs @ the recorded sha):
//   prepared_images    - (17-24) the frozen-dataclass mirror: images, media,
//                        payload, salt, size, source_images (None default)
//   image_cache        - (27-105):
//     max_bytes        - (31) default 128*1024*1024
//     max_entries      - (31) default 8
//     cache_namespace  - (34) uuid.uuid4().hex, one per cache instance
//     share_image_row_description - (28) annotation-only class attribute;
//                        the backend sets it per instance and reads it with
//                        a False default (backend.py:521/875) - the port is
//                        a plain bool member, default false
//     entries          - (35) insertion-ordered key -> entry map; front =
//                        LRU, end = MRU (OrderedDict semantics)
//     size             - (36) running total of the cached entries' sizes
//     clear()          - (38-40) entries + size reset; namespace/limits kept
//     key(images)      - (42-52) static sha256 hex over the images+documents
//                        union (backend.py:935): per item, in order -
//                          (46) content = base64 UTF-8 bytes
//                          (47) content_type UTF-8 (getattr default "image")
//                          (48) str(rotation) decimal UTF-8 (getattr default 0)
//                          (49) one byte: 1 iff "rotation" was explicitly
//                               supplied ("rotation" in model_fields_set;
//                               api.py:57-73 - the validator re-injects
//                               rotation only for an explicit input key)
//                          (50) len(content) as 8 bytes big-endian
//                          (51) content bytes
//     get(key)         - (54-58) LRU lookup: found -> move_to_end + the
//                        entry; else null (None)
//     find(key)        - the backend's direct entries.get pattern
//                        (backend.py:570, the identifier unfocused-image
//                        reuse): lookup WITHOUT the LRU touch
//     put(key, images, media, payload, source_images) - (60-105):
//                          (74) source_images resolves to images when absent
//                            (the reference aliases the same list object; the
//                            port keeps the same element pointers)
//                          (75-78) size = sum(width*height*3) over the
//                            identity-deduplicated [*images, *source_images]
//                          (79-89) pixel_values replacement: when media.media
//                            is truthy, payload has exactly one dict and both
//                            it and media.media carry "pixel_values", the
//                            entry's media is a shallow copy whose media dict
//                            merges {**old, "pixel_values": payload[0]'s}
//                          (90-92) entry = (images, media, payload, fresh
//                            uuid4().hex salt, size, resolved source_images)
//                          (93-94) size > max_bytes -> return WITHOUT caching
//                          (95-97) an existing key is popped and its size
//                            subtracted
//                          (98-102) LRU eviction from the front while the
//                            cache is non-empty and (total + new > max_bytes
//                            OR len >= max_entries) - both checks are strict
//                            against the limits BEFORE the insert
//                          (103-105) insert at the MRU end, add, return
//
// Type mappings (the reference's object world -> the port's value world):
//   - PIL Image <-> std::shared_ptr<clair_vision::rgb_bitmap>: Python object
//     identity (the retained dict at 75, the backend's `images[0] is
//     source_images[0]` at backend.py:577-578) <-> shared_ptr identity. The
//     cache SHARES bitmaps (get hands the stored entry out; the reference
//     shares the PIL objects) - hence shared_ptr, not values.
//   - EncodedMedia (model.py:314-321) <-> encoded_media: ids, media
//     (dict|None), expansion + the length property.
//   - list[dict[str, Any]] payload <-> std::vector<json>.
//   - OrderedDict <-> the entries vector (front = LRU); linear scans are
//     fine: len <= max_entries (8 default).
//   - uuid.uuid4().hex <-> uuid_hex(): 32 lowercase hex chars from
//     random_device-seeded mt19937_64 (the in-tree RNG pattern,
//     mtmd-helper-gen.cpp:1984). Consumers treat the value as an opaque
//     unique hex string (_cache_salt backend.py:798, feature_namespace
//     :603/:931) - the RFC-4122 version/variant nibbles carry no meaning
//     here and are not reproduced.
//   - torch tensors (72-73: value.numel() * value.element_size()) <-> NO
//     counterpart: the port's payload/media values are json and never carry
//     numel, so the tensor term of the size sum is structurally empty and
//     size = the retained-image term only. (The local oracle has no torch
//     either - the goldens pin exactly this formula.)
//
// Domain limits (the battery pins every in-domain case):
//   - put() is keyword-only for source_images in the reference (66); the port
//     takes it as a trailing std::optional parameter.
//   - Reference aliasing: entry.images/payload/source_images alias the
//     caller's objects (90-92); the port stores copies - element pointers
//     (identity) are preserved, and no in-domain caller mutates a prepared
//     list after put.
//   - media.media None (70): the reference's tensor walk raises AttributeError
//     on None.values(); the port has no tensor walk (mapping above) and does
//     not raise. Out of domain: encode_media always produces a dict.
//   - media.media / payload[0] non-object truthy values (79-84): the
//     reference's `in` raises or mis-members; the port gates on is_object and
//     skips. Out of domain: EncodedMedia.media is dict|None and the payload
//     is list[dict].
//   - rotation (48): str(int) decimal; the domain is 0/90/180/270 or the
//     getattr default 0 (api.py:61-65 validation; ClairDocument has no
//     rotation field - documents.py:19-23). std::to_string matches.
//   - base64 (46): validated ASCII charset, so the UTF-8 encoding is the
//     string bytes; len(content) = the string byte count matches the
//     reference's UTF-8 length even out of charset.
//   - size arithmetic: Python int is unbounded; the port is int64_t - the
//     domain (image bytes, 128 MiB caps) is nowhere near the bound.
//   - key(): len(content).to_bytes(8, "big") overflows above 2^64 bytes -
//     unreachable (MAX_IMAGE_BYTES caps); the port writes the same 8 bytes.
//
// Error contract:
//   - The reference raises nothing in-domain: key/get/clear never raise and
//     put's only in-domain exits are the returns above. The port mirrors
//     that (no throws); the out-of-domain divergences are listed above.

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "json.h"
#include "mtmd-vision.h"

namespace server_media_cache {

using json = common_json;

// One (ClairImage | ClairDocument) union member as key() reads it (43-51).
// Wiring mapping: base64 <- image.base64; content_type <- getattr(image,
// "content_type", "image") (both types always carry it; the default is the
// reference's fallback, mirrored); rotation <- getattr(image, "rotation", 0)
// (ClairDocument has none -> 0); rotation_explicit <- "rotation" in
// model_fields_set (api.py:57-73: true iff the input dict carried the key).
struct cache_source {
    std::string base64;
    std::string content_type = "image";
    int64_t     rotation = 0;
    bool        rotation_explicit = false;
};

// The model.py:314-321 EncodedMedia mirror.
struct encoded_media {
    std::vector<int64_t> ids;
    std::optional<json>  media; // dict[str, Any] | None
    int64_t              expansion = 0;

    int64_t length() const { return static_cast<int64_t>(ids.size()) + expansion; }
};

// The PreparedImages frozen-dataclass mirror (17-24).
struct prepared_images {
    std::vector<std::shared_ptr<clair_vision::rgb_bitmap>> images; // (19)
    encoded_media media;                                           // (20)
    std::vector<json> payload;                                     // (21)
    std::string salt;            // (22) uuid4().hex per entry (91)
    int64_t size = 0;            // (23) the put() accounting (74-78)
    std::optional<std::vector<std::shared_ptr<clair_vision::rgb_bitmap>>>
        source_images;           // (24) list | None; put always resolves it (74)
};

using entry = std::shared_ptr<prepared_images>;

struct image_cache {
    int64_t max_bytes   = 128 * 1024 * 1024; // (31)
    int64_t max_entries = 8;                 // (31)
    std::string cache_namespace;             // (34) uuid4().hex per instance
    bool share_image_row_description = false; // (28) backend-set, see above
    // (35) insertion order: front = LRU, end = MRU.
    std::vector<std::pair<std::string, entry>> entries;
    int64_t size = 0; // (36)

    // (34) per-instance namespace: uuid4().hex at construction.
    image_cache();

    // (38-40)
    void clear();

    // (42-52) the images+documents union digest, hex.
    static std::string key(const std::vector<cache_source> & images);

    // (54-58) LRU lookup (move-to-end on hit); null = None.
    entry get(const std::string & key);

    // The backend.py:570 entries.get pattern: no LRU touch.
    entry find(const std::string & key);

    // (60-105). source_images is the reference's keyword-only argument
    // (66-67) as a trailing optional; nullopt resolves to images (74).
    entry put(const std::string & key,
              std::vector<std::shared_ptr<clair_vision::rgb_bitmap>> images,
              encoded_media media,
              std::vector<json> payload,
              std::optional<std::vector<std::shared_ptr<clair_vision::rgb_bitmap>>>
                  source_images = std::nullopt);
};

}  // namespace server_media_cache