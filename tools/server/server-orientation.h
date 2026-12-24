#pragma once

// D7 ph3 S11 Cluster C port of clairic_runtime/orientation.py (reference
// sha256 85fe917c56f14a84a80b628500424ffd36357a3cf48bffa16f51f903ca0db49f,
// recorded in tests/goldens/vision-pipeline.json meta.provenance):
// conservative page orientation from detached dots beside Latin letter
// stems. Glyph geometry only - the reference performs no text readout (1-5).
//
// Surface (reference line refs @ the recorded sha):
//   document_rotation()  - (15-80) the vote pipeline, returning
//                          (rotation, votes):
//                            (19-20) convert("L") + thumbnail((1600,1600))
//                            (22)    Otsu THRESH_BINARY_INV ink mask
//                            (23-24) 8-connected components, stats[1:]
//                                    (background label dropped)
//                            (26-27) component count 0 or > 12000 -> (0, votes)
//                            (30)    stem gate: 9 <= long <= 60,
//                                    long >= 2.5*short, area >= 8
//                            (31)    dot gate: w <= 12, h <= 12,
//                                    2 <= area <= 100
//                            (32-33) no stems or no dots, or stems > 1200 or
//                                    dots > 2400 -> (0, votes)
//                            (35-60) per-stem voting: vertical = sh > sw (36);
//                                    alignment |across-center| <= max(1.5,
//                                    thin*0.6) (42-44); dot size <= length*0.4
//                                    (43-44); dot dim <= max(3, thin*2) (45);
//                                    dot area < stem area*0.7 (46); before:
//                                    dot ends at/above the stem start with gap
//                                    <= length*0.45 (47-49); after: dot starts
//                                    at/below the stem end with the same gap
//                                    (50-54); a vertical stem votes votes[0]
//                                    (before) / votes[2] (after), a horizontal
//                                    stem votes votes[1] / votes[3] (55-60)
//                            (61-63) letter gate: area >= 10, short >= 3,
//                                    long <= 60, long <= 4*short; count < 80
//                                    -> (0, votes)
//                            (64-70) aspect = median(width/height over
//                                    letters); < 0.8 -> directions (0,2);
//                                    > 1.25 -> (1,3); else (0, votes)
//                            (71-79) winner = max(directions, votes), runner =
//                                    the other; (0, votes) unless winner >= 12,
//                                    winner >= 3*max(1, runner) and
//                                    winner >= 0.7*(winner+runner)
//                            (80)    return winner*90 (clockwise degrees)
//                          votes order: [vertical-before, horizontal-before,
//                          vertical-after, horizontal-after] (55-60).
//   orient_document()    - (83-85) image.rotate(-rotation, expand=True) when
//                          rotation != 0 (PIL rotates counter-clockwise;
//                          -rotation = clockwise winner*90), else identity.
//
// Pixel primitive is the S12a-verified hand-rolled surface, never re-derived
// (the S3 orientation ruling: orientation Otsu + 8-connected CC + voting gates, no
// cv2/ffmpeg binary in paladin; Otsu tie-break pinned at port time):
//   clair_vision::document_rotation / clair_vision::orient_document
//   (mtmd-vision-orientation.cpp: to_grayscale + thumbnail_l (Pillow
//   thumbnail semantics), otsu_threshold + threshold_binary_inv,
//   connected_components_8, the full gate sequence, numpy-mirrored float64
//   arithmetic for every promoted comparison)
//
// Domain limits (the battery pins every in-domain case):
//   - The reference imports cv2 + numpy inside the function (16-17); the
//     port is hand-rolled per the S3 orientation ruling - no cv2 in paladin, and
//     the local oracle cannot run the reference (no-download rule), so the
//     goldens are the committed oracle-recorded set (battery header).
//   - thumbnail((1600,1600)) (20) is Pillow semantics: BICUBIC +
//     reducing_gap=2.0 box-reduce first (mtmd thumbnail_l).
//   - Identity: the reference (85) returns the SAME image object when
//     rotation == 0; the port returns an identity copy - value equality over
//     (width, height, pixels), the reduction documented in the image_focus
//     precedent.
//   - rotate at 90-degree multiples is an exact pixel permutation (PIL
//     default NEAREST resample) - version-independent, so the recorded
//     out_sha256 replays on any Pillow.
//   - rgb_bitmap is RGB by construction; the reference convert("L") (19)
//     accepts any mode - out of domain, never re-checked (image_focus
//     precedent).
//   - Empty bitmap: the mtmd guard returns (0, {0,0,0,0}) / identity -
//     out of domain for serving, documented not re-checked.
//
// Error contract:
//   - The reference raises nothing in-domain: every gate exit returns
//     (0, votes) (26-79). No PORT_ERROR_MAP entries.

#include "mtmd-vision.h"

namespace server_orientation {

// document_rotation(image) (15-80) - delegates to the S12a-verified
// clair_vision::document_rotation; orientation_result mirrors the reference
// tuple (rotation: 0/90/180/270 clockwise degrees; votes: the 4 counters).
clair_vision::orientation_result document_rotation(const clair_vision::rgb_bitmap & image);

// orient_document(image) (83-85) - delegates to the S12a-verified
// clair_vision::orient_document (rotate(-rotation, expand=True), else the
// identity copy).
clair_vision::rgb_bitmap orient_document(const clair_vision::rgb_bitmap & image);

}  // namespace server_orientation