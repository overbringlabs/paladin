#pragma once

// D7 ph3 S11 Cluster C port of clairic_runtime/documents.py (91 lines;
// reference sha256 58c9437b67292bbc5742970e8ca8ebd172acfacbfb1baac09bbaeb27a650adfa
// - identical to the vision-pdf.json provenance entry - recorded in
// tests/goldens/documents.json meta): the embedded-PDF validation model and
// its render entry.
//
// Surface (reference line refs @ the recorded sha):
//   clair_document  - (17-24) the frozen pydantic model mirror (extra=forbid,
//                     StrictStr content_type/base64): the canonical POST-parse
//                     form only - the frozen/forbid semantics live in the
//                     serving layer's schema, the port carries the value.
//   parse_document  - (26-53) the mode="before" validator:
//                     (27-35) str branch: data-URI regex
//                       data:application/pdf;base64,([A-Za-z0-9+/]*={0,2})
//                       IGNORECASE fullmatch -> {content_type: application/pdf,
//                       base64: match[1]} (miss -> DOCUMENT_DATA_URI)
//                     (36-37) type(value) is not dict or set(value) !=
//                       {"content_type", "base64"} -> DOCUMENT_FIELDS
//                     (38-41) content_type != "application/pdf" (case-
//                       sensitive) or base64 not a str -> DOCUMENT_CTYPE
//                     (42-45) strict b64 (b64decode validate=True;
//                       binascii.Error/ValueError) -> DOCUMENT_B64
//                     (46-47) %PDF- magic or len > MAX_IMAGE_BYTES ->
//                       DOCUMENT_PDF
//                     (48-51) canonical re-encode: b64encode(decoded)
//   render          - (55-91): available_pages default MAX_IMAGES (57);
//                     page gate 0 < len(pdf) <= available_pages (58-63,
//                     message "PDF pages and images together must not
//                     exceed 4"); per page get_size + finite/positive dims
//                     (66-72, "PDF page has invalid dimensions"); scale
//                     min(2.0, sqrt(4e6/(w*h))) (73); render ->
//                     to_pil().convert("RGB") -> orient_document ONLY
//                     (75-79 - no EXIF transpose, no alpha-over-white;
//                     those are the api.py:77-95 ClairImage path, images
//                     only); PdfiumError -> PDF_OPEN (86-89).
//
// Delegation (S12a-verified, never re-derived):
//   validation  clair_vision::validate_document (mtmd-vision.h:123) - the
//               exact DOCUMENT_* error strings, strict_b64_decode ==
//               b64decode(validate=True), b64_encode canonical re-encode
//   raster      clair_vision::render_document_pages (mtmd-vision-pdf.cpp) -
//               the oracle-MEASURED spec (oracle provenance):
//               ceil-derived bitmap sizes, explicit white fill_rect
//               (255,255,255,255) before render, BGR auto-format, flags =
//               FPDF_ANNOT only, rotation 0, crop (0,0,0,0), color_scheme
//               None, forms NOT drawn; orient_document per page. Wrapper
//               pin: pypdfium2 5.15.2 / PDFium 159.0.8149.0; libpdfium.so
//               sha256 c76dc0f7...427f9 enforced at configure (S12a).
//   constants   clair_vision::MAX_IMAGE_BYTES / MAX_IMAGES (embedded.py
//               17-19; mtmd-vision.h:33-34) - do-not-redefine.
//
// json -> media_input wiring (the reference validator's type gates, 27-41;
// the extraction module carries a file-local static twin at
// server-extraction.cpp:525 for its endpoint flow - this module is the
// canonical documents.py server surface):
//   - json string -> is_string branch (27-35).
//   - json non-object, non-string -> keys_exact=false (36: type(value) is
//     not dict -> DOCUMENT_FIELDS).
//   - object -> keys_exact = key set == {content_type, base64} (36-37; no
//     rotation pop - that is image-only, embedded.py:52).
//   - content_type or base64 non-str -> DOCUMENT_CTYPE directly (38-41: a
//     non-str content_type can never equal "application/pdf"; a non-str
//     base64 fails the isinstance arm - same message either way).
//
// Error contract (the reference raises ValueError; pydantic wraps it as
// ValidationError "Value error, <message>" - probed local py3.10 / pydantic
// 2.14.1; the serving layer surfaces the bare message):
//   - parse_document / render return false + the reference's exact message
//     (the mtmd validation-surface convention: validate_document /
//     render_document_pages already deliver them verbatim; no throws).
//
// Domain limits (the battery pins every in-domain case):
//   - pypdfium2 is absent locally (no-download rule): the render goldens
//     replay the committed oracle record (tests/goldens/vision-pdf.json
//     renders/errors/gate sections, embedded verbatim with their provenance
//     - oracle venv py3.13.5 / pypdfium2 5.15.2 / PDFium sha c76dc0f7...).
//     The parse goldens generate fresh locally (the validator never touches
//     pdfium; pydantic 2.14.1 available).
//   - available_pages: backend.py:589 computes MAX_IMAGES - len(images);
//     the endpoint wiring is Wave 2 (mtmd-vision.h note) - the port takes
//     it as a parameter with the reference default (57).
//   - oversized inputs are synthetic-spec driven (both sides build the same
//     deterministic bytes from the spec; the goldens carry spec +
//     length/sha256, never multi-megabyte strings).

#include <cstdint>
#include <string>
#include <vector>

#include "json.h"
#include "mtmd-vision.h"

using json = common_json;

namespace server_documents {

// The canonical post-parse form (48-51): content_type is always
// "application/pdf"; base64 is the canonical re-encode of the decoded bytes.
struct clair_document {
    std::string content_type;
    std::string base64;
};

// parse_document(value) (26-53). true + the canonical form on success;
// false + the reference's exact ValueError message on failure.
bool parse_document(const json & value, clair_document & out,
                    std::string & error);

// render(document, available_pages) (55-91): the page gate + the per-page
// raster + orient_document delegation. true + pages on success; false + the
// message (gate / open / dims) on failure. available_pages has no port-side
// default - the reference default (57) is MAX_IMAGES; the endpoint wiring
// computes MAX_IMAGES - len(images) (backend.py:589, Wave 2).
bool render(const clair_document & document, int available_pages,
            std::vector<clair_vision::rgb_bitmap> & pages,
            std::string & error);

}  // namespace server_documents