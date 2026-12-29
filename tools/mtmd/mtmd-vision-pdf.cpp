// clairic-flash PDF raster front-end (S12a) — port of the render path in
// /tmp/clairic-ref/clairic_runtime/documents.py (ClairDocument.render) on the
// oracle-exact vendored PDFium (vendor/pdfium/libpdfium.so,
// PDFIUM_INFO 159.0.8149.0@sourcebuild-toolchained, sha256-enforced).
//
// Measured spec (the pypdfium2 5.15.2 source read
// in the oracle env 2026-12-16, _helpers/page.py:353-495 + _helpers/bitmap.py):
//   per page: w_pt = FPDF_GetPageWidthF(page), h_pt = FPDF_GetPageHeightF(page)
//             (C float -> double, exactly as pypdfium2 hands Python floats)
//             scale = min(2.0, sqrt(4_000_000 / (w_pt * h_pt)))
//             W = ceil(w_pt * scale), H = ceil(h_pt * scale)      [page.py:462-463]
//             bitmap = FPDFBitmap_CreateEx(W, H, FPDFBitmap_BGR(2), scan0, W*3)
//                      (pypdfium2 new_native: packed stride = width*3, caller
//                      buffer — bitmap.py:169-179)
//             FPDFBitmap_FillRect(bmp, 0, 0, W, H, white)          [_parse_renderopts
//                      default fill_color=(255,255,255,255); page.py:474]
//             FPDF_RenderPageBitmap(bmp, page, 0, 0, W, H, 0, FPDF_ANNOT(0x01))
//                      [page.py:476-486; draw_annots default True; rotation 0;
//                      crop (0,0,0,0); forms NOT drawn — formenv is never
//                      initialized, may_draw_forms short-circuits]
//   buffer byte order: pdfium writes true B,G,R into FPDFBitmap_BGR;
//             pypdfium2 to_pil() does frombuffer(dest="RGB", rawmode="BGR")
//             (bitmap.py:68-71 + 287-295) -> per-pixel BGR->RGB swap. Verified
//             empirically in the oracle env (blue-rect probe: buffer [255,0,0] -> PIL
//             (0,0,255)). documents.py then .convert("RGB") (clean per-channel).
//   then orient_document per page (documents.py:75).
//
// Error mapping (documents.py:78-80): any PdfiumError -> the exact string
// error::PDF_OPEN. PdfiumError fires on: document load failure (null from
// FPDF_LoadMemDocument64 — encrypted-with-password PDFs), page load failure,
// bitmap creation failure, FillRect failure.
//
// Threading: the PDFium C API is NOT thread-safe (fpdfview.h header note). All
// calls below are serialized behind one mutex; Wave 2 must not call pdfium
// from concurrent threads without going through these entry points.
//
// MTMD_NO_PDFIUM (non linux-x64 / artifact absent): entry points report the
// exact reference error strings without rasterizing.

#include "mtmd-vision.h"

#include <cmath>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

#ifndef MTMD_NO_PDFIUM
#include "fpdfview.h"
#endif

namespace clair_vision {

bool pdf_page_gate(int page_count, int available_pages) {
    // documents.py:63: if not 0 < len(pdf) <= available_pages: raise
    return page_count > 0 && page_count <= available_pages;
}

const char * pdf_page_gate_message() {
    // documents.py:64-65: f"PDF pages and images together must not exceed {MAX_IMAGES}"
    // — the message quotes MAX_IMAGES (4), not available_pages.
    return error::PDF_PAGE_GATE_MESSAGE;
}

#ifdef MTMD_NO_PDFIUM

// No vendored PDFium on this platform: report the platform gap honestly.
// Deliberately NOT error::PDF_OPEN — that string is the reference's genuine
// open-failure message and the goldens pin it (documents.json render_replay);
// reusing it here would blame the user's PDF for a missing build feature.

bool pdf_page_count(const std::string &, int & count, std::string & error) {
    count = 0;
    error = error::PDF_NO_PLATFORM;
    return false;
}

bool render_document_pages(const std::string &, int, std::vector<rgb_bitmap> & pages, std::string & error) {
    pages.clear();
    error = error::PDF_NO_PLATFORM;
    return false;
}

#else  // MTMD_NO_PDFIUM

namespace {

std::mutex & pdfium_mutex() {
    // PDFium API thread-safety boundary (fpdfview.h: "None of the PDFium APIs
    // are thread-safe").
    static std::mutex m;
    return m;
}

void ensure_pdfium_library() {
    // Mirror of pypdfium2 _library_scope.init_lib: FPDF_LIBRARY_CONFIG
    // version=2, no platform/font/isolate hooks.
    static std::once_flag flag;
    std::call_once(flag, [] {
        FPDF_LIBRARY_CONFIG config = {};
        config.version = 2;
        config.m_pUserFontPaths = nullptr;
        config.m_pIsolate = nullptr;
        config.m_v8EmbedderSlot = 0;
        FPDF_InitLibraryWithConfig(&config);
    });
}

struct doc_guard {
    FPDF_DOCUMENT doc = nullptr;
    ~doc_guard() { if (doc) FPDF_CloseDocument(doc); }
};

struct page_guard {
    FPDF_PAGE page = nullptr;
    ~page_guard() { if (page) FPDF_ClosePage(page); }
};

}  // namespace

bool pdf_page_count(const std::string & base64_canonical, int & count, std::string & error) {
    std::vector<uint8_t> data;
    if (!strict_b64_decode(base64_canonical, data)) {
        count = 0;
        error = error::DOCUMENT_B64; // render() re-decodes the canonical string; unreachable post-validation
        return false;
    }
    std::lock_guard<std::mutex> lock(pdfium_mutex());
    ensure_pdfium_library();
    doc_guard guard;
    guard.doc = FPDF_LoadMemDocument64(data.data(), data.size(), nullptr);
    if (!guard.doc) {
        count = 0;
        error = error::PDF_OPEN;
        return false;
    }
    count = FPDF_GetPageCount(guard.doc);
    if (count < 0) {
        count = 0;
        error = error::PDF_OPEN;
        return false;
    }
    return true;
}

bool render_document_pages(const std::string & base64_canonical, int available_pages,
                           std::vector<rgb_bitmap> & pages, std::string & error) {
    pages.clear();
    std::vector<uint8_t> data;
    if (!strict_b64_decode(base64_canonical, data)) {
        error = error::DOCUMENT_B64;
        return false;
    }

    std::lock_guard<std::mutex> lock(pdfium_mutex());
    ensure_pdfium_library();

    doc_guard doc;
    doc.doc = FPDF_LoadMemDocument64(data.data(), data.size(), nullptr);
    if (!doc.doc) {
        error = error::PDF_OPEN; // includes encrypted-with-password PDFs
        return false;
    }

    const int count = FPDF_GetPageCount(doc.doc);
    if (!pdf_page_gate(count, available_pages)) {
        error = error::PDF_PAGE_GATE_MESSAGE;
        return false;
    }

    for (int index = 0; index < count; index++) {
        page_guard page;
        page.page = FPDF_LoadPage(doc.doc, index);
        if (!page.page) {
            error = error::PDF_OPEN;
            return false;
        }
        const double width  = (double) FPDF_GetPageWidthF(page.page);
        const double height = (double) FPDF_GetPageHeightF(page.page);
        // math.isfinite(width * height) and width > 0 and height > 0
        if (!std::isfinite(width * height) || !(width > 0) || !(height > 0)) {
            error = error::PDF_PAGE_DIMS;
            return false;
        }

        // scale = min(2.0, math.sqrt(4_000_000 / (width * height)))
        const double scale = std::min(2.0, std::sqrt(4e6 / (width * height)));
        // src_width/src_height = math.ceil(get_width/Height() * scale)  (rotation 0: no swap)
        const int src_width  = (int) std::ceil(width * scale);
        const int src_height = (int) std::ceil(height * scale);
        // crop (0,0,0,0): width/height == src_width/src_height

        std::vector<uint8_t> buffer((size_t) src_width * src_height * 3, 0);
        FPDF_BITMAP bitmap = FPDFBitmap_CreateEx(src_width, src_height, FPDFBitmap_BGR,
                                                 buffer.data(), src_width * 3);
        if (!bitmap) {
            error = error::PDF_OPEN;
            return false;
        }
        // fill_rect((255,255,255,255), 0, 0, W, H) — white; all-channels-255
        // makes the RGBA->format color mapping order irrelevant.
        if (!FPDFBitmap_FillRect(bitmap, 0, 0, src_width, src_height, 0xFFFFFFFFu)) {
            FPDFBitmap_Destroy(bitmap);
            error = error::PDF_OPEN; // "Failed to fill bitmap rectangle."
            return false;
        }
        // FPDF_RenderPageBitmap(bitmap, page, 0, 0, src_width, src_height, 0, FPDF_ANNOT)
        FPDF_RenderPageBitmap(bitmap, page.page, 0, 0, src_width, src_height, 0, FPDF_ANNOT);
        FPDFBitmap_Destroy(bitmap); // caller buffer survives (scan0 was provided)
        // page_guard closes the page at each iteration end (documents.py finally: page.close())

        // buffer B,G,R -> RGB per pixel (to_pil frombuffer rawmode="BGR" -> "RGB")
        rgb_bitmap raster;
        raster.width  = src_width;
        raster.height = src_height;
        raster.pixels.resize((size_t) src_width * src_height * 3);
        for (size_t i = 0, j = 0; j < raster.pixels.size(); i += 3, j += 3) {
            raster.pixels[j]     = buffer[i + 2]; // R
            raster.pixels[j + 1] = buffer[i + 1]; // G
            raster.pixels[j + 2] = buffer[i + 0]; // B
        }
        // orient_document(bitmap.to_pil().convert("RGB"))
        pages.push_back(orient_document(raster));
    }
    return true;
}

#endif  // MTMD_NO_PDFIUM

}  // namespace clair_vision