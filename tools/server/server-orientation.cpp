// D7 ph3 S11 Cluster C port of clairic_runtime/orientation.py.
//
// Transcription oracle: /tmp/clairic-ref/clairic_runtime/orientation.py
// (sha256 85fe917c56f14a84a80b628500424ffd36357a3cf48bffa16f51f903ca0db49f,
// recorded in tests/goldens/vision-pipeline.json meta.provenance). The
// heuristic is the S12a-verified hand-rolled clair_vision surface
// (mtmd-vision-orientation.cpp, the S3 orientation ruling) - delegated, never
// re-derived (header contract).

#include "server-orientation.h"

namespace server_orientation {

clair_vision::orientation_result document_rotation(const clair_vision::rgb_bitmap & image) {
    // (15-80) the S12a-verified port; the gate sequence and the
    // numpy-mirrored float64 arithmetic live in mtmd-vision-orientation.cpp.
    return clair_vision::document_rotation(image);
}

clair_vision::rgb_bitmap orient_document(const clair_vision::rgb_bitmap & image) {
    // (83-85) rotate(-rotation, expand=True) when rotation != 0, else the
    // identity copy (the reference's `image` return, reduced to value
    // equality - header contract).
    return clair_vision::orient_document(image);
}

}  // namespace server_orientation