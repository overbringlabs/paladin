#pragma once

// clairic-flash vision front-end (S12a) — the encode-time media pipeline for
// /v1/extraction: PDF raster (vendored PDFium), WebP decode (vendored libwebp),
// orientation heuristic, focus crop, media cache, pixel utils, EXIF, alpha.
//
// Reference contract (oracle, read-only): /tmp/clairic-ref/clairic_runtime/
//   documents.py   — ClairDocument.parse_document / render (PDF gate + raster spec)
//   embedded.py    — normalize_embedded_image strict validation + error strings
//   api.py         — ClairImage.parse_image / to_pil (EXIF, alpha-over-white, rotation)
//   orientation.py — document_rotation / orient_document (stem+dot geometry heuristic)
//   image_focus.py — focus_document (non-white bbox crop + bicubic upscale)
//   media_cache.py — ImageCache.key / get / put (LRU 128 MiB / 8 entries)
// Oracle pins (the oracle provenance records, S12 prereq recon):
//   pypdfium2 5.15.2 / PDFium 159.0.8149.0 (libpdfium.so sha256 c76dc0f7...427f9),
//   Pillow 13.0.0, cv2 5.1.0 (THRESH_OTSU + connectedComponentsWithStats semantics),
//   numpy median semantics. Batteries pin every measured surface (tests/test-vision-*).
//
// Wave 2 (server extraction wiring) consumes exactly the entries below.

#include <array>
#include <cstddef>
#include <cstdint>
#include <list>
#include <iterator>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace clair_vision {

// embedded.py:17-19
inline constexpr int     MAX_IMAGES       = 4;
inline constexpr size_t  MAX_IMAGE_BYTES  = 4ull * 1024 * 1024;
inline constexpr size_t  MAX_IMAGES_BYTES = 8ull * 1024 * 1024;
inline constexpr int64_t MAX_PIXELS       = 16000000; // embedded.py normalize max_pixels

// image_focus.py:21 defaults
inline constexpr int64_t FOCUS_MAX_PIXELS = 1600000;
inline constexpr double  FOCUS_MAX_SCALE  = 2.0;

// Exact reference error strings (ValueError messages / EmbeddedImageError messages).
// The serving layer surfaces these verbatim; embedded.py EmbeddedImageError codes
// are returned alongside via `error_code` where the reference distinguishes them
// (empty string = plain ValueError in the reference).
namespace error {
// documents.py — ClairDocument
inline constexpr const char * DOCUMENT_DATA_URI  = "document must be an embedded PDF data URI";
inline constexpr const char * DOCUMENT_FIELDS    = "document object must contain content_type and base64";
inline constexpr const char * DOCUMENT_CTYPE     = "document content type must be application/pdf";
inline constexpr const char * DOCUMENT_B64       = "document base64 is malformed";
inline constexpr const char * DOCUMENT_PDF       = "document must be a PDF within the decoded byte limit";
inline constexpr const char * PDF_OPEN           = "PDF cannot be opened or rendered; encrypted PDFs are unsupported";
// Platform without a vendored PDFium (MTMD_NO_PDFIUM): distinct from PDF_OPEN,
// which is the reference's genuine open-failure message (goldens pin it).
inline constexpr const char * PDF_NO_PLATFORM    = "PDF support is not available on this platform (no vendored PDFium; linux-x64 and linux-arm64 ship one)";
inline constexpr const char * PDF_PAGE_DIMS      = "PDF page has invalid dimensions";
// documents.py render() page gate: f"PDF pages and images together must not exceed {MAX_IMAGES}"
inline constexpr const char * PDF_PAGE_GATE_MESSAGE = "PDF pages and images together must not exceed 4";
// embedded.py — normalize_embedded_image (strict mode)
inline constexpr const char * IMAGE_DATA_URI      = "image must be an embedded base64 data URI";
inline constexpr const char * IMAGE_FIELDS        = "image object has invalid fields";
inline constexpr const char * IMAGE_STRINGS       = "image fields must be strings";
inline constexpr const char * IMAGE_CTYPE         = "image content type is not supported";
inline constexpr const char * IMAGE_B64           = "image base64 is malformed";
inline constexpr const char * IMAGE_EMPTY         = "image payload is empty";
inline constexpr const char * IMAGE_TOO_LARGE     = "image exceeds the decoded byte limit";
inline constexpr const char * IMAGE_TYPE_MISMATCH = "image payload does not match its content type";
inline constexpr const char * IMAGE_DIMS          = "image dimensions are too large";
inline constexpr const char * IMAGE_INVALID       = "image payload is invalid";
// api.py parse_image — explicit rotation domain (EmbeddedImageError invalid_image)
inline constexpr const char * IMAGE_ROTATION      = "rotation must be 0, 90, 180 or 270 clockwise degrees";
// embedded.py — validate_image_count / validate_total_image_bytes
inline constexpr const char * IMAGE_COUNT_LIMIT   = "request exceeds the image count limit";
inline constexpr const char * IMAGES_TOO_LARGE    = "images exceed the aggregate decoded byte limit";
}  // namespace error

// embedded.py EmbeddedImageError codes (stable serving-layer codes)
namespace code {
inline constexpr const char * INVALID_IMAGE    = "invalid_image";
inline constexpr const char * TOO_LARGE_IMAGE  = "image_too_large";
inline constexpr const char * TOO_MANY_IMAGES  = "too_many_images";
inline constexpr const char * IMAGES_TOO_LARGE = "images_too_large";
}  // namespace code

// Row-major RGB bitmap, 3 bytes per pixel, top-down.
struct rgb_bitmap {
    int  width  = 0;
    int  height = 0;
    std::vector<uint8_t> pixels; // width * height * 3

    bool   empty()  const { return pixels.empty(); }
    size_t stride() const { return (size_t) width * 3; }
};

// ---------------------------------------------------------------------------
// Validation (documents.py parse_document / embedded.py normalize_embedded_image /
// api.py parse_image). One input struct mirrors the Python value space:
//   - str branch:    is_string=true, text=raw value
//   - object branch: content_type/base64 (+ image-only rotation fields);
//     keys_exact=false mirrors set(value) != {"content_type","base64"}
//     (images: checked AFTER the rotation pop — embedded.py:52).
//     rotation_ok=false mirrors `type(rotation) is not int` (bool/float/str all
//     fail) or a value outside {0,90,180,270}.
struct media_input {
    bool        is_string    = false;
    std::string text;              // str branch payload
    std::string content_type;      // object branch
    std::string base64;            // object branch
    bool        keys_exact   = true;
    bool        has_rotation = false; // "rotation" in value (image object only)
    int         rotation     = 0;     // popped value (meaningful when rotation_ok)
    bool        rotation_ok  = true;  // type + domain check passed
};

struct media {
    std::string content_type; // canonical: lowercased, image/jpg -> image/jpeg
    std::string base64;       // canonical re-encode of the decoded bytes
    int         rotation     = 0;
    bool        rotation_set = false; // "rotation" in model_fields_set
};

// Returns false + exact reference message in `error` (+ embedded.py code in
// `error_code`, empty for plain ValueErrors).
bool validate_document(const media_input & in, media & out, std::string & error, std::string & error_code);
bool validate_image   (const media_input & in, media & out, std::string & error, std::string & error_code);
// embedded.py aggregate guards (the list/tuple type check lives in the JSON
// layer — Wave 2; counts/sums are checked here).
bool validate_image_count(size_t count, std::string & error, std::string & error_code);
bool validate_total_image_bytes(const std::vector<size_t> & sizes, std::string & error, std::string & error_code);

// ---------------------------------------------------------------------------
// Strict base64 — Python base64.b64decode(s, validate=True) semantics
// (charset + padding rules pinned empirically; tests/test-vision-media.cpp).
bool strict_b64_decode(const std::string & encoded, std::vector<uint8_t> & out);
// Canonical re-encode (base64.b64encode of the decoded bytes).
std::string b64_encode(const uint8_t * data, size_t size);

// ---------------------------------------------------------------------------
// PDF raster (documents.py render).
// Page-gate helper: 0 < page_count <= available_pages (available_pages is
// MAX_IMAGES - len(images) per backend.py:589; endpoint wiring is Wave 2).
bool pdf_page_gate(int page_count, int available_pages);
const char * pdf_page_gate_message(); // error::PDF_PAGE_GATE_MESSAGE

// Page count of a canonical PDF (error: PDF_OPEN string on load failure).
bool pdf_page_count(const std::string & base64_canonical, int & count, std::string & error);

// Render every page to an oriented RGB bitmap. Measured spec (documents.py:75 +
// pypdfium2 Page.render internals, oracle provenance): per page w_pt/h_pt from
// FPDF_GetPageWidthF/HeightF (float32); scale = min(2.0, sqrt(4e6/(w*h)));
// w = ceil(w_pt*scale), h = ceil(h_pt*scale); FPDFBitmap_CreateEx BGR +
// FillRect(0xFFFFFFFF) white + FPDF_RenderPageBitmap(0,0,w,h,0,FPDF_ANNOT);
// buffer BGR -> RGB per pixel; then orient_document per page. Forms are NOT
// drawn (init_forms is never called). Errors: PDF_PAGE_GATE / PDF_OPEN / PDF_PAGE_DIMS.
bool render_document_pages(const std::string & base64_canonical, int available_pages,
                           std::vector<rgb_bitmap> & pages, std::string & error);

// ---------------------------------------------------------------------------
// Image -> RGB (api.py ClairImage.to_pil). Decodes the canonical base64 by
// canonical content_type (PNG/JPEG via stb, WebP via vendored libwebp), applies
// ImageOps.exif_transpose, then alpha-over-white (paste(rgba, mask=A) onto
// white — exact PIL BLEND/DIV255 formula) or convert("RGB"); finally explicit
// rotation (rotate(-deg, expand=True)) when rotation_set, else orient_document.
// Decode failure after successful validation returns false + IMAGE_INVALID
// (the reference would raise from PIL; should not happen post-validation).
bool image_to_rgb(const std::string & content_type_canonical, const std::string & base64_canonical,
                  bool rotation_set, int rotation, rgb_bitmap & out, std::string & error);

// Raw decode of encoded image bytes: RGBA (alpha=255 when the format has none),
// dimensions, and format tag ("PNG"/"JPEG"/"WEBP") — shared by validation
// (_verify_raster dimension/format checks) and image_to_rgb.
bool decode_image_rgba(const std::string & content_type_canonical, const uint8_t * data, size_t size,
                       int & width, int & height, std::vector<uint8_t> & rgba, std::string & format_out);

// ---------------------------------------------------------------------------
// Orientation (orientation.py document_rotation / orient_document).
struct orientation_result {
    int rotation = 0;              // 0/90/180/270 clockwise degrees
    std::array<int, 4> votes = {0, 0, 0, 0}; // stem/dot vote counters (diagnostics)
};
// Full heuristic on an RGB image: convert("L") + thumbnail((1600,1600))
// (Pillow 13 thumbnail semantics: BICUBIC, reducing_gap=2.0 box-reduce first),
// Otsu inverse threshold, 8-connected components, gate sequence, vote.
orientation_result document_rotation(const rgb_bitmap & image);
// rotate(-rotation, expand=True) when rotation != 0, else identity copy.
rgb_bitmap orient_document(const rgb_bitmap & image);

// ---------------------------------------------------------------------------
// Focus crop (image_focus.py focus_document; RGB input only — non-RGB callers
// pass RGB already). Non-white bbox (ImageChops.difference vs white .getbbox()),
// +24px margin clamped, abort if crop > half image area, scale =
// min(max_scale, sqrt(max_pixels/crop_area)), <=1 -> original, else crop +
// BICUBIC resize to (max(1,int(w*scale)), max(1,int(h*scale))).
rgb_bitmap focus_document(const rgb_bitmap & image, int64_t max_pixels = FOCUS_MAX_PIXELS,
                          double max_scale = FOCUS_MAX_SCALE);
// Non-white bbox of an RGB image vs white background (getbbox semantics);
// false when the image is fully white (bounds None).
bool bbox_non_white(const rgb_bitmap & image, int & left, int & top, int & right, int & bottom);

// ---------------------------------------------------------------------------
// Media cache (media_cache.py ImageCache.key + backend.py:533-543 view suffixes).
struct cache_entry_key {
    std::string content_type; // empty -> "image" (getattr default)
    std::string base64;       // canonical string
    int         rotation     = 0;
    bool        rotation_set = false; // "rotation" in model_fields_set
};
// sha256 hex over, per entry: content_type bytes + str(rotation) bytes +
// rotation-present byte (0/1) + 8-byte BE base64 length + base64 bytes.
std::string media_cache_key(const std::vector<cache_entry_key> & entries);

inline constexpr const char * IMAGE_IDENTIFIER_VIEW_ID = "identifier-content-band-v2";
// source_key + ":default" | ":identifier:<VIEW_ID>" (+ ":view:<key>" when a
// further view key applies) — backend.py:533-543.
std::string image_cache_view_key(const std::string & source_key, bool identifier_view);
std::string image_cache_view_key_with_view(const std::string & source_key, bool identifier_view,
                                           const std::string & view_key);

// LRU with the reference put/get/clear semantics: oversized entries (size >
// max_bytes) are returned uncached; eviction pops oldest while
// size + new > max_bytes or entries >= max_entries; get moves to end.
// `size` accounting is the caller's (reference: tensor bytes + retained
// width*height*3 per image). Pointers from get() stay valid across further
// operations (std::list node stability); keys are compared by value.
template <typename V>
class media_lru {
public:
    explicit media_lru(size_t max_bytes = 128ull * 1024 * 1024, size_t max_entries = 8)
            : m_max_bytes(max_bytes), m_max_entries(max_entries) {}

    // Reference get(): hit -> move_to_end; miss -> None.
    const V * get(const std::string & key) {
        auto it = m_index.find(key);
        if (it == m_index.end()) {
            return nullptr;
        }
        m_entries.splice(m_entries.begin(), m_entries, it->second);
        return &it->second->value;
    }

    // Reference put(): false when the entry was NOT cached (oversized).
    bool put(const std::string & key, V value, size_t size) {
        if (size > m_max_bytes) {
            return false;
        }
        auto old = m_index.find(key);
        if (old != m_index.end()) {
            m_size -= old->second->size;
            m_entries.erase(old->second); // reference: entries.pop(key) removes the whole entry
            m_index.erase(old);
        }
        while (!m_entries.empty() &&
               (m_size + size > m_max_bytes || m_entries.size() >= m_max_entries)) {
            auto victim = std::prev(m_entries.end()); // front = most recently used; oldest lives at back
            m_size -= victim->size;
            m_index.erase(victim->key);
            m_entries.erase(victim);
        }
        m_entries.push_front({key, std::move(value), size});
        m_index[key] = m_entries.begin();
        m_size += size;
        return true;
    }

    void clear() {
        m_entries.clear();
        m_index.clear();
        m_size = 0;
    }

    size_t size()    const { return m_size; }
    size_t entries() const { return m_entries.size(); }
    bool   contains(const std::string & key) const { return m_index.count(key) != 0; }

private:
    struct entry {
        std::string key;
        V           value;
        size_t      size = 0;
    };
    using list_t = std::list<entry>;

    size_t m_max_bytes;
    size_t m_max_entries;
    list_t m_entries; // front = most recently used
    std::unordered_map<std::string, typename list_t::iterator> m_index;
    size_t m_size = 0;
};

}  // namespace clair_vision