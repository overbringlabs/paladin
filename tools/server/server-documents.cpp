// D7 ph3 S11 Cluster C port of clairic_runtime/documents.py.
//
// Transcription oracle: /tmp/clairic-ref/clairic_runtime/documents.py
// (sha256 58c9437b67292bbc5742970e8ca8ebd172acfacbfb1baac09bbaeb27a650adfa,
// recorded in tests/goldens/documents.json meta). The validation and raster
// surfaces are the S12a-verified clair_vision primitives (header contract:
// validate_document / render_document_pages - never re-derived); this file
// is the documents.py wiring: the json -> media_input type gates (27-41) and
// the two entry points.

#include "server-documents.h"

#include <set>
#include <utility>

namespace server_documents {

bool parse_document(const json & value, clair_document & out,
                    std::string & error) {
    error.clear();

    // The reference validator's type gates (27-41), wired onto the
    // media_input mirror. The str branch (27-35) delegates the data-URI
    // regex to validate_document; the dict gates run here so the exact key
    // set and the str-ness of both fields are decided before it.
    clair_vision::media_input in;
    if (value.is_string()) {
        in.is_string = true;
        in.text = value.get<std::string>();
    } else if (!value.is_object()) {
        // (36) type(value) is not dict -> DOCUMENT_FIELDS.
        in.keys_exact = false;
    } else {
        // (36-37) set(value) != {"content_type", "base64"} - no rotation
        // pop: that is image-only (embedded.py:52).
        std::set<std::string> keys;
        for (const auto & [key, item] : value.items()) {
            (void) item;
            keys.insert(key);
        }
        in.keys_exact = keys.size() == 2 && keys.count("content_type") == 1 &&
                        keys.count("base64") == 1;
        if (in.keys_exact) {
            const json & content_type = value.at("content_type");
            const json & base64 = value.at("base64");
            if (!content_type.is_string() || !base64.is_string()) {
                // (38-41) a non-str content_type can never equal
                // "application/pdf"; a non-str base64 fails the isinstance
                // arm - the same DOCUMENT_CTYPE message either way.
                error = clair_vision::error::DOCUMENT_CTYPE;
                return false;
            }
            in.content_type = content_type.get<std::string>();
            in.base64 = base64.get<std::string>();
        }
    }

    // (27-35 data-URI regex / 42-45 strict b64 / 46-47 magic + size cap /
    // 48-51 canonical re-encode) - the S12a-verified surface.
    clair_vision::media validated;
    std::string error_code;
    if (!clair_vision::validate_document(in, validated, error, error_code)) {
        return false;
    }
    out.content_type = validated.content_type;
    out.base64 = validated.base64;
    return true;
}

bool render(const clair_document & document, int available_pages,
            std::vector<clair_vision::rgb_bitmap> & pages,
            std::string & error) {
    // (58-89) the lazy pypdfium2 import + the page gate + the per-page
    // raster + orient_document per page - all inside render_document_pages
    // (the measured spec; header contract). The reference decodes
    // self.base64 (the canonical re-encode) before PdfDocument; the
    // delegation takes the canonical string directly (strict_b64_decode
    // inside).
    return clair_vision::render_document_pages(document.base64, available_pages,
                                               pages, error);
}

}  // namespace server_documents