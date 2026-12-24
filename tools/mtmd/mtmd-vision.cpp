// clairic-flash vision front-end core (S12a): strict base64, reference-exact
// validation (documents.py parse_document / embedded.py normalize_embedded_image
// / api.py parse_image), raster decode (stb PNG/JPEG + vendored libwebp
// WEBP), EXIF/alpha/rotation composition (api.py to_pil) and the aggregate
// byte/count validators. Every error string is the reference's verbatim
// ValueError/EmbeddedImageError message; codes mirror EmbeddedImageError.code.

#include "mtmd-vision.h"

#include "mtmd-vision-pixels.h"

#include "stb/stb_image.h" // declarations only — STB_IMAGE_IMPLEMENTATION lives in mtmd-helper.cpp
#include <webp/decode.h>
#include <webp/demux.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace clair_vision {

namespace {

// Pillow DecompressionBombError threshold: Image.open raises when
// width*height > 2 * Image.MAX_IMAGE_PIXELS (Pillow 13.0.0; the default
// MAX_IMAGE_PIXELS is probe-pinned in tests/goldens/vision-media.json).
constexpr int64_t PIL_MAX_IMAGE_PIXELS = 178956970;
constexpr int64_t PIL_BOMB_PIXELS     = PIL_MAX_IMAGE_PIXELS * 2;

bool is_b64_data_char(uint8_t c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
           (c >= '0' && c <= '9') || c == '+' || c == '/';
}

int b64_value(uint8_t c) {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+') return 62;
    return 63; // '/'
}

std::string to_lower_ascii(std::string s) {
    for (char & c : s) {
        if (c >= 'A' && c <= 'Z') c += 32;
    }
    return s;
}

// str.replace(old, new) — replaces ALL occurrences (embedded.py:57)
void replace_all(std::string & s, const std::string & from, const std::string & to) {
    if (from.empty() || from == to) {
        return;
    }
    size_t pos = 0;
    while ((pos = s.find(from, pos)) != std::string::npos) {
        s.replace(pos, from.size(), to);
        pos += to.size();
    }
}

bool match_ci(const std::string & s, size_t & pos, const char * literal) {
    // case-insensitive ASCII literal (re.IGNORECASE) at pos; advances pos
    const size_t n = std::strlen(literal);
    if (pos + n > s.size()) {
        return false;
    }
    for (size_t k = 0; k < n; k++) {
        char c = s[pos + k];
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c + 32);
        if (c != literal[k]) {
            return false;
        }
    }
    pos += n;
    return true;
}

// ([A-Za-z0-9+/]*={0,2}) to end-of-string (fullmatch tail); captures data
// characters AND padding — strict_b64_decode's length rule is total-length-based.
bool match_b64_tail(const std::string & s, size_t & pos, std::string & captured) {
    const size_t start = pos;
    while (pos < s.size() && is_b64_data_char(static_cast<uint8_t>(s[pos]))) {
        pos++;
    }
    size_t eq = pos;
    while (eq < s.size() && s[eq] == '=') {
        eq++;
    }
    if (eq - pos > 2 || eq != s.size()) {
        return false;
    }
    captured = s.substr(start, eq - start);
    return true;
}

// documents.py:29-34 — re.fullmatch(r"data:application/pdf;base64,([A-Za-z0-9+/]*={0,2})", value, re.IGNORECASE)
bool match_document_data_uri(const std::string & s, std::string & b64_out) {
    size_t pos = 0;
    if (!match_ci(s, pos, "data:"))          return false;
    if (!match_ci(s, pos, "application/pdf")) return false;
    if (!match_ci(s, pos, ";"))              return false;
    if (!match_ci(s, pos, "base64"))         return false;
    if (!match_ci(s, pos, ","))              return false;
    return match_b64_tail(s, pos, b64_out);
}

// embedded.py:21-23 — ^data:(image/(?:png|jpe?g|webp));base64,([A-Za-z0-9+/]*={0,2})$ IGNORECASE
// ctype_out keeps the source casing of group(1) ("IMAGE/PNG"); normalization
// lowercases it downstream exactly like the reference.
bool match_image_data_uri(const std::string & s, std::string & ctype_out, std::string & b64_out) {
    size_t pos = 0;
    if (!match_ci(s, pos, "data:")) return false;
    const size_t ctype_start = pos;
    if (!match_ci(s, pos, "image/")) return false;
    const size_t token_start = pos;
    while (pos < s.size() &&
           ((s[pos] >= 'a' && s[pos] <= 'z') || (s[pos] >= 'A' && s[pos] <= 'Z'))) {
        pos++;
    }
    const std::string token = to_lower_ascii(s.substr(token_start, pos - token_start));
    if (token != "png" && token != "jpg" && token != "jpeg" && token != "webp") {
        return false;
    }
    const size_t ctype_end = pos; // group(1) ends before ";base64,"
    if (!match_ci(s, pos, ";"))      return false;
    if (!match_ci(s, pos, "base64")) return false;
    if (!match_ci(s, pos, ","))      return false;
    ctype_out = s.substr(ctype_start, ctype_end - ctype_start); // source casing
    return match_b64_tail(s, pos, b64_out);
}

// --- WebP decode (vendored libwebp 1.6.0; oracle Pillow 13.0.0 pins the same) ---

bool riff_has_anim(const uint8_t * data, size_t size) {
    size_t i = 12; // skip RIFF + size + "WEBP"
    while (i + 8 <= size) {
        const uint64_t csz = (uint64_t) data[i + 4] | ((uint64_t) data[i + 5] << 8) |
                             ((uint64_t) data[i + 6] << 16) | ((uint64_t) data[i + 7] << 24);
        if (std::memcmp(data + i, "ANIM", 4) == 0) {
            return true;
        }
        i += 8 + csz + (csz & 1); // chunks pad to even size
    }
    return false;
}

bool decode_webp(const uint8_t * data, size_t size, int & width, int & height,
                 std::vector<uint8_t> & rgba) {
    if (riff_has_anim(data, size)) {
        // Animated WebP: the reference (Pillow WebPImagePlugin) opens the file
        // through WebPAnimDecoder and to_pil/exif_transpose consume frame 0 —
        // the fully reconstructed canvas. Mirror with the same decoder.
        WebPData webp = {data, size};
        WebPAnimDecoderOptions opts;
        if (!WebPAnimDecoderOptionsInit(&opts)) {
            return false;
        }
        // OptionsInit defaults: MODE_RGBA + use_threads 0 — the same defaults
        // the reference Pillow build runs with; 1.6.0's struct has no bgcolor
        // field (ANIM bgcolor surfaces via WebPAnimInfo, not decode options).
        WebPAnimDecoder * dec = WebPAnimDecoderNew(&webp, &opts);
        if (!dec) {
            return false;
        }
        WebPAnimInfo info;
        if (!WebPAnimDecoderGetInfo(dec, &info)) {
            WebPAnimDecoderDelete(dec);
            return false;
        }
        uint8_t * buf = nullptr;
        int timestamp = 0;
        if (!WebPAnimDecoderGetNext(dec, &buf, &timestamp)) {
            WebPAnimDecoderDelete(dec);
            return false;
        }
        width  = (int) info.canvas_width;
        height = (int) info.canvas_height;
        rgba.assign(buf, buf + (size_t) width * height * 4);
        WebPAnimDecoderDelete(dec);
        return true;
    }
    // Still image (VP8 / VP8L / VP8X+ALPH): buffer_dec handles all of them.
    uint8_t * buf = WebPDecodeRGBA(data, size, nullptr, 0);
    if (!buf) {
        return false;
    }
    int w = 0, h = 0;
    if (!WebPGetInfo(data, size, &w, &h)) {
        WebPFree(buf);
        return false;
    }
    width  = w;
    height = h;
    rgba.assign(buf, buf + (size_t) w * h * 4);
    WebPFree(buf);
    return true;
}

// Header-only geometry (reference _verify_raster opens before decoding; the
// decompression-bomb check fires at open time on the header dimensions).
bool image_header_info(const uint8_t * data, size_t size, std::string & format,
                       int & width, int & height) {
    width = height = 0;
    if (size >= 24 && std::memcmp(data, "\x89PNG\r\n\x1a\n", 8) == 0 &&
        std::memcmp(data + 12, "IHDR", 4) == 0) {
        format = "PNG";
        width  = (int) ((uint32_t) data[16] << 24 | (uint32_t) data[17] << 16 |
                        (uint32_t) data[18] << 8 | data[19]);
        height = (int) ((uint32_t) data[20] << 24 | (uint32_t) data[21] << 16 |
                        (uint32_t) data[22] << 8 | data[23]);
        return true;
    }
    if (size >= 3 && data[0] == 0xFF && data[1] == 0xD8 && data[2] == 0xFF) {
        // JPEG: scan markers to the first SOF (Pillow JpegImagePlugin opens
        // this way); SOF payload: precision(1), height BE16, width BE16.
        format = "JPEG";
        size_t i = 2;
        while (i + 1 < size) {
            if (data[i] != 0xFF) {
                return false; // left the marker stream
            }
            while (i + 1 < size && data[i + 1] == 0xFF) {
                i++;
            }
            if (i + 1 >= size) {
                return false;
            }
            const uint8_t marker = data[++i];
            if (marker == 0x01 || (marker >= 0xD0 && marker <= 0xD7)) {
                i++; // standalone
                continue;
            }
            if (marker == 0xD8 || marker == 0xD9) {
                return false;
            }
            if (i + 2 >= size) {
                return false;
            }
            const size_t length = ((size_t) data[i + 1] << 8) | data[i + 2];
            if (length < 2 || i + length > size) {
                return false;
            }
            const bool sof = (marker >= 0xC0 && marker <= 0xC3) ||
                             (marker >= 0xC5 && marker <= 0xC7) ||
                             (marker >= 0xC9 && marker <= 0xCB) ||
                             (marker >= 0xCD && marker <= 0xCF);
            if (sof) {
                if (length < 8 || i + 8 > size) {
                    return false;
                }
                // SOF payload after the 2 length bytes: precision, height, width
                height = (data[i + 4] << 8) | data[i + 5];
                width  = (data[i + 6] << 8) | data[i + 7];
                return width > 0 && height > 0;
            }
            if (marker == 0xDA) {
                return false; // SOS: no SOF seen
            }
            i += length + 1; // length field sits at i+1; next FF follows the segment
        }
        return false;
    }
    if (size >= 12 && std::memcmp(data, "RIFF", 4) == 0 && std::memcmp(data + 8, "WEBP", 4) == 0) {
        format = "WEBP";
        int w = 0, h = 0;
        if (!WebPGetInfo(data, size, &w, &h)) {
            return false;
        }
        width  = w;
        height = h;
        return true;
    }
    return false; // UnidentifiedImageError
}

}  // namespace

// ---------------------------------------------------------------------------
// Strict base64 — Python base64.b64decode(s, validate=True)
// ---------------------------------------------------------------------------

bool strict_b64_decode(const std::string & encoded, std::vector<uint8_t> & out) {
    // 1. re.fullmatch(b'[A-Za-z0-9+/]*={0,2}', s) — anything else
    //    (whitespace, '-', non-ASCII, '===' , data after '=') -> False.
    size_t i = 0;
    while (i < encoded.size() && is_b64_data_char(static_cast<uint8_t>(encoded[i]))) {
        i++;
    }
    size_t eq = i;
    while (eq < encoded.size() && encoded[eq] == '=') {
        eq++;
    }
    if (eq != encoded.size() || eq - i > 2) {
        return false;
    }

    // 2. strict-mode length rule (recorded oracle golden, 50 cases): the total
    //    length must be a multiple of 4. This rejects padding-only ("=" / "=="),
    //    padding after a complete quad ("ABCD=" / "QUJD=") and partial quads
    //    with the wrong padding count ("AA=" / "AAA"); trailing bits beyond the
    //    byte boundary stay ignored ("AB==" -> 0x00).
    if (encoded.size() % 4 != 0) {
        return false;
    }

    // 3. a2b_base64 over the clean charset (pinned empirically 2026-12-16,
    //    CPython base64/binascii via the recorded golden; callers map every
    //    false to their own exact message, so binascii's text never surfaces):
    //      '=' with 1 buffered data char -> invalid;
    //      '=' with 2 buffered chars waits for a second '=' (quad complete,
    //      2 data + 2 padding -> 1 byte); end-of-data with 2 buffered -> invalid;
    //      '=' with 3 buffered chars completes the quad (3 data + 1 padding
    //      -> 2 bytes); end-of-data with 3 buffered -> invalid;
    //      complete quads -> 3 bytes; trailing bits beyond the byte boundary
    //      are ignored (non-canonical padding accepted: 'AB==' -> 0x00).
    out.clear();
    uint32_t bits = 0;
    int nbits = 0;    // buffered data chars in the partial quad (0..3)
    int pad2 = 0;     // '=' seen while nbits == 2
    for (size_t j = 0; j < encoded.size(); j++) {
        const uint8_t c = static_cast<uint8_t>(encoded[j]);
        if (c == '=') {
            if (nbits == 1) {
                return false;
            }
            if (nbits == 2) {
                pad2++;
                if (pad2 == 2) {
                    out.push_back(static_cast<uint8_t>((bits >> 4) & 0xFF));
                    nbits = 0;
                    pad2 = 0;
                    bits = 0;
                }
                continue;
            }
            if (nbits == 3) {
                out.push_back(static_cast<uint8_t>((bits >> 10) & 0xFF));
                out.push_back(static_cast<uint8_t>((bits >> 2) & 0xFF));
                nbits = 0;
                bits = 0;
            }
            break; // nbits == 0: padding-only end (or after a complete quad)
        }
        if (pad2) {
            return false; // data after padding — unreachable post-regex, guarded
        }
        bits = (bits << 6) | (uint32_t) b64_value(c);
        nbits++;
        if (nbits == 4) {
            out.push_back(static_cast<uint8_t>((bits >> 16) & 0xFF));
            out.push_back(static_cast<uint8_t>((bits >> 8) & 0xFF));
            out.push_back(static_cast<uint8_t>(bits & 0xFF));
            nbits = 0;
            bits = 0;
        }
    }
    return nbits == 0; // end-of-data with a partial quad (1/2/3 chars) -> invalid
}

std::string b64_encode(const uint8_t * data, size_t size) {
    // base64.b64encode — standard alphabet with '=' padding.
    static const char tbl[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve((size + 2) / 3 * 4);
    size_t i = 0;
    for (; i + 3 <= size; i += 3) {
        const uint32_t v = ((uint32_t) data[i] << 16) | ((uint32_t) data[i + 1] << 8) | data[i + 2];
        out += tbl[(v >> 18) & 63];
        out += tbl[(v >> 12) & 63];
        out += tbl[(v >> 6) & 63];
        out += tbl[v & 63];
    }
    const size_t rem = size - i;
    if (rem == 1) {
        const uint32_t v = (uint32_t) data[i] << 16;
        out += tbl[(v >> 18) & 63];
        out += tbl[(v >> 12) & 63];
        out += "==";
    } else if (rem == 2) {
        const uint32_t v = ((uint32_t) data[i] << 16) | ((uint32_t) data[i + 1] << 8);
        out += tbl[(v >> 18) & 63];
        out += tbl[(v >> 12) & 63];
        out += tbl[(v >> 6) & 63];
        out += '=';
    }
    return out;
}

// ---------------------------------------------------------------------------
// Validation — documents.py parse_document / embedded.py normalize_embedded_image
// / api.py parse_image
// ---------------------------------------------------------------------------

bool validate_document(const media_input & in, media & out, std::string & error,
                       std::string & error_code) {
    error_code.clear(); // plain ValueError in the reference — no EmbeddedImageError code
    std::string content_type;
    std::string encoded;

    if (in.is_string) {
        // str branch: data-URI regex; on match the value becomes the exact
        // {content_type, base64} dict below, which passes the dict checks by
        // construction (documents.py:28-37).
        if (!match_document_data_uri(in.text, encoded)) {
            error = error::DOCUMENT_DATA_URI;
            return false;
        }
        content_type = "application/pdf";
    } else {
        // type(value) is not dict or set(value) != {"content_type", "base64"}
        if (!in.keys_exact) {
            error = error::DOCUMENT_FIELDS;
            return false;
        }
        content_type = in.content_type;
        encoded = in.base64;
        // value["content_type"] != "application/pdf" (case-sensitive) or
        // base64 not a str (Wave 2 contract: strings).
        if (content_type != "application/pdf") {
            error = error::DOCUMENT_CTYPE;
            return false;
        }
    }

    std::vector<uint8_t> data;
    if (!strict_b64_decode(encoded, data)) {
        error = error::DOCUMENT_B64;
        return false;
    }
    // not data.startswith(b"%PDF-") or len(data) > MAX_IMAGE_BYTES
    if (data.size() < 5 || std::memcmp(data.data(), "%PDF-", 5) != 0 ||
        data.size() > MAX_IMAGE_BYTES) {
        error = error::DOCUMENT_PDF;
        return false;
    }

    out.content_type = "application/pdf";
    out.base64 = b64_encode(data.data(), data.size()); // canonical re-encode
    out.rotation = 0;
    out.rotation_set = false;
    return true;
}

bool validate_image(const media_input & in, media & out, std::string & error,
                    std::string & error_code) {
    error_code = code::INVALID_IMAGE; // EmbeddedImageError default

    // api.py parse_image: rotation is popped BEFORE normalization; the type
    // check is `type(rotation) is not int or rotation not in (0,90,180,270)`
    // (bool fails — type identity; float/str fail).
    if (in.has_rotation && !in.rotation_ok) {
        error = error::IMAGE_ROTATION;
        return false;
    }

    std::string content_type;
    std::string encoded;
    if (in.is_string) {
        if (!match_image_data_uri(in.text, content_type, encoded)) {
            error = error::IMAGE_DATA_URI;
            return false;
        }
    } else {
        // set(value) != {"content_type", "base64"} AFTER the rotation pop
        if (!in.keys_exact) {
            error = error::IMAGE_FIELDS;
            return false;
        }
        content_type = in.content_type;
        encoded = in.base64;
    }
    // type(content_type) is not str or type(encoded) is not str — Wave 2
    // contract guarantees strings; non-strings surface as FIELD errors there.

    // canonical_type = content_type.lower().replace("image/jpg", "image/jpeg")
    std::string canonical = to_lower_ascii(content_type);
    replace_all(canonical, "image/jpg", "image/jpeg");
    if (canonical != "image/png" && canonical != "image/jpeg" && canonical != "image/webp") {
        error = error::IMAGE_CTYPE;
        return false;
    }

    std::vector<uint8_t> data;
    if (!strict_b64_decode(encoded, data)) {
        error = error::IMAGE_B64;
        return false;
    }
    if (data.empty()) {
        error = error::IMAGE_EMPTY;
        return false;
    }
    if (data.size() > MAX_IMAGE_BYTES) {
        error = error::IMAGE_TOO_LARGE;
        error_code = code::TOO_LARGE_IMAGE;
        return false;
    }

    // strict _verify_raster (embedded.py:88-108), in reference order:
    //   Image.open (header sniff; DecompressionBombError at open) ->
    //   format compare -> dimension limit -> verify()/full raster.
    std::string format;
    int width = 0, height = 0;
    if (!image_header_info(data.data(), data.size(), format, width, height)) {
        error = error::IMAGE_INVALID; // UnidentifiedImageError / OSError
        return false;
    }
    const int64_t pixels = (int64_t) width * height;
    if (pixels > PIL_BOMB_PIXELS) {
        error = error::IMAGE_INVALID; // DecompressionBombError
        return false;
    }
    const std::string expected = canonical == "image/png"  ? "PNG"
                               : canonical == "image/jpeg" ? "JPEG"
                                                           : "WEBP";
    if (format != expected) {
        error = error::IMAGE_TYPE_MISMATCH;
        return false;
    }
    if (pixels > MAX_PIXELS) {
        error = error::IMAGE_DIMS;
        return false;
    }

    // image.verify() — paladin's equivalent is the full raster decode below
    // (a payload that survives complete decoding has passed verify()).
    int dw = 0, dh = 0;
    std::vector<uint8_t> rgba;
    std::string fmt2;
    if (!decode_image_rgba(canonical, data.data(), data.size(), dw, dh, rgba, fmt2)) {
        error = error::IMAGE_INVALID;
        return false;
    }

    out.content_type = canonical;
    out.base64 = b64_encode(data.data(), data.size()); // canonical re-encode
    out.rotation = in.has_rotation ? in.rotation : 0;
    out.rotation_set = in.has_rotation; // "rotation" in model_fields_set
    return true;
}

bool validate_image_count(size_t count, std::string & error, std::string & error_code) {
    // embedded.py validate_image_count — the list/tuple type check belongs to
    // the JSON layer (Wave 2); the count limit is here.
    error_code = code::INVALID_IMAGE;
    if (count > (size_t) MAX_IMAGES) {
        error = error::IMAGE_COUNT_LIMIT;
        error_code = code::TOO_MANY_IMAGES;
        return false;
    }
    return true;
}

bool validate_total_image_bytes(const std::vector<size_t> & sizes, std::string & error,
                                std::string & error_code) {
    // embedded.py validate_total_image_bytes
    error_code = code::INVALID_IMAGE;
    uint64_t sum = 0;
    for (const size_t s : sizes) {
        sum += s;
    }
    if (sum > MAX_IMAGES_BYTES) {
        error = error::IMAGES_TOO_LARGE;
        error_code = code::IMAGES_TOO_LARGE;
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Raster decode + to_pil composition
// ---------------------------------------------------------------------------

bool decode_image_rgba(const std::string & content_type_canonical, const uint8_t * data,
                       size_t size, int & width, int & height, std::vector<uint8_t> & rgba,
                       std::string & format_out) {
    // The reference sniffs the format from the payload (Image.open), never
    // trusting the declared content type — the declared type is only compared
    // against the sniffed one in _verify_raster.
    std::string format;
    if (size >= 8 && std::memcmp(data, "\x89PNG\r\n\x1a\n", 8) == 0) {
        format = "PNG";
    } else if (size >= 3 && data[0] == 0xFF && data[1] == 0xD8 && data[2] == 0xFF) {
        format = "JPEG";
    } else if (size >= 12 && std::memcmp(data, "RIFF", 4) == 0 &&
               std::memcmp(data + 8, "WEBP", 4) == 0) {
        format = "WEBP";
    } else {
        return false; // UnidentifiedImageError
    }
    format_out = format;

    if (format == "WEBP") {
        return decode_webp(data, size, width, height, rgba);
    }

    // PNG/JPEG via stb: 4-channel output. Palette PNGs get tRNS applied by
    // stb (alpha channel); JPEG/grayscale get alpha=255 — both make the
    // alpha-over-white step below an exact identity when no real alpha exists.
    int ch = 0;
    unsigned char * px = stbi_load_from_memory(data, (int) size, &width, &height, &ch, 4);
    if (!px) {
        return false;
    }
    rgba.assign(px, px + (size_t) width * height * 4);
    stbi_image_free(px);
    return true;
}

bool image_to_rgb(const std::string & content_type_canonical, const std::string & base64_canonical,
                  bool rotation_set, int rotation, rgb_bitmap & out, std::string & error) {
    // api.py ClairImage.to_pil, reference order:
    //   open -> exif_transpose -> alpha-over-white / convert("RGB") ->
    //   explicit rotate(-rotation, expand) when "rotation" in model_fields_set
    //   (rotation != 0) else orient_document.
    std::vector<uint8_t> data;
    if (!strict_b64_decode(base64_canonical, data)) {
        error = error::IMAGE_B64; // canonical input: unreachable post-validation
        return false;
    }
    int width = 0, height = 0;
    std::vector<uint8_t> rgba;
    std::string format;
    if (!decode_image_rgba(content_type_canonical, data.data(), data.size(), width, height,
                           rgba, format)) {
        error = error::IMAGE_INVALID;
        return false;
    }

    // Alpha over white FIRST, EXIF transpose SECOND: the reference transposes
    // before compositing, but a transpose is a pixel permutation and the
    // composite is per-pixel — they commute (paste(rgba, mask=A) onto white).
    // alpha_over_white is the exact identity when every alpha is 255 (no-A
    // formats, palette PNGs without tRNS), matching convert("RGB").
    rgb_bitmap base;
    clair_pix::alpha_over_white(rgba.data(), width, height, base);

    // ImageOps.exif_transpose: orientation from the format's EXIF carrier
    // (JPEG APP1 / PNG eXIf / WebP EXIF chunk); missing/1/>8 -> unchanged.
    const int orientation = format == "JPEG" ? clair_pix::exif_orientation_jpeg(data.data(), data.size())
                          : format == "PNG"  ? clair_pix::exif_orientation_png(data.data(), data.size())
                          : format == "WEBP" ? clair_pix::exif_orientation_webp(data.data(), data.size())
                                             : -1;
    rgb_bitmap oriented;
    if (orientation >= 2 && orientation <= 8) {
        if (!clair_pix::exif_transpose_rgb(base, orientation, oriented)) {
            error = error::IMAGE_INVALID; // unreachable: 2..8 always maps
            return false;
        }
    } else {
        oriented = std::move(base);
    }

    // Explicit rotation vs heuristic orientation (mutually exclusive).
    if (rotation_set) {
        // result.rotate(-rotation, expand=True) if rotation else result
        if (rotation == 90) {
            oriented = clair_pix::rotate_cw90(oriented);
        } else if (rotation == 180) {
            oriented = clair_pix::rotate_180(oriented);
        } else if (rotation == 270) {
            oriented = clair_pix::rotate_ccw90(oriented); // rotate(-270) == rotate(90)
        }
        // rotation 0: unchanged
    } else {
        oriented = orient_document(oriented);
    }

    out = std::move(oriented);
    return true;
}

}  // namespace clair_vision