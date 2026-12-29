// D7 ph3 S11 Cluster C golden replay for the orientation port
// (tools/server/server-orientation).
//
// The reference document_rotation imports cv2 (orientation.py:16) and the
// no-download rule forbids installing it locally, so this battery replays
// the committed oracle-recorded goldens: tests/goldens/vision-pipeline.json
// section "orientation" (24 cases; oracle oracle venv py3.13.5 / PIL 13.0.0 /
// cv2 5.1.0 / numpy 2.5.5, provenance recorded in the golden meta) through
// the SERVER surface - the delegation contract (server_orientation::* ==
// clair_vision::*) with the gate arithmetic pinned per case. Rotation and
// votes are integer gate outcomes and the 90-multiple rotate is an exact
// pixel permutation (PIL default NEAREST), so the recorded values replay
// version-independently on any Pillow.
//
// The committed 20-case set exercises rotation-0 outcomes + the vote
// arithmetic + degenerate pages (white/noise/tiny/bars). T-20261216-01
// appended 4 synthetic tittle-grid cases (orient-synth-tittles-r0/r90/
// r180/r270; tests/heuristics/gen_orientation_rotation_ext.py,
// oracle provenance in provenance.orientation_rotation_extension) whose
// dominant 60-vote evidence drives the gate to every rotation value, so
// the vote->winner->rotate chain replays against non-zero winners too -
// section-level pins in test_rotation_chain below.
//
// usage: test-orientation <goldens.json> [filter-regex]

#include "testing.h"

#include "server-orientation.h"

#include "test-vision-common.h"

#include <algorithm>
#include <string>

using json = common_json;
using clair_vision::rgb_bitmap;

namespace {

void check_int(testing & t, const std::string & name, int64_t got,
               int64_t want) {
    ++t.assertions;
    if (got == want) {
        return;
    }
    ++t.failures;
    t.out << t.indent() << "INT MISMATCH : " << name << " got " << got
          << " want " << want << "\n";
}

void check_str(testing & t, const std::string & name, const std::string & got,
               const std::string & want) {
    ++t.assertions;
    if (got == want) {
        return;
    }
    ++t.failures;
    t.out << t.indent() << "STRING MISMATCH : " << name << "\n  got :  "
          << got << "\n  want: " << want << "\n";
}

// T-20261216-01 section-level pins for the extension cases: the recorded
// votes must arithmetically select the recorded rotation through the gate's
// winner thresholds (orientation.py:71-79), and the rotate step must be the
// exact clockwise-winner pixel permutation (PIL NEAREST at 90-multiples -
// version-independent). 3 coverage pins + 2 assertions per non-zero case.
void test_rotation_chain(testing & t, const std::string & root,
                         const json & cases) {
    // (1) coverage: the committed set had zero non-zero rotations; the
    // extension contributes exactly one case per non-zero value.
    for (int rot : {90, 180, 270}) {
        int n = 0;
        for (size_t k = 0; k < cases.size(); ++k) {
            n += cases.at(k).at("rotation").get<int64_t>() == rot ? 1 : 0;
        }
        check_int(t, "orientation: cases with rotation " + std::to_string(rot),
                  n, 1);
    }
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        const int64_t rot = c.at("rotation").get<int64_t>();
        if (rot == 0) {
            continue;
        }
        const std::string name = c.at("case").get<std::string>();
        // (2) winner replay over the recorded votes: the aspect gate picks
        // the direction pair (0/180 -> vertical (0,2), 90/270 -> horizontal
        // (1,3)) (orientation.py:64-70); winner = max(directions,
        // key=votes) with the first-maximal tiebreak (71); the three exit
        // thresholds (73-78) must not fire on the recorded votes.
        const json & v = c.at("votes");
        const int a = (rot == 90 || rot == 270) ? 1 : 0;
        const int b = (rot == 90 || rot == 270) ? 3 : 2;
        const int64_t va = v.at(a).get<int64_t>();
        const int64_t vb = v.at(b).get<int64_t>();
        const int winner = (int) (rot / 90);
        const int64_t vw = (winner == a) ? va : vb;
        const int64_t vr = (winner == a) ? vb : va;
        const bool replay = ((va >= vb) ? a : b) == winner &&
                            vw >= 12 && vw >= 3 * std::max<int64_t>(1, vr) &&
                            vw >= 0.7 * (double) (vw + vr);
        t.assert_true(name + ": winner replay (orientation.py:71-79)", replay);
        // (3) exact pixel permutation: out == clockwise rot degrees of in
        // (rotate(-rotation, expand=True), orientation.py:85):
        //     90:  in(x,y) -> out(H-1-y, x);  180: in(x,y) ->
        //     (W-1-x, H-1-y);  270: in(x,y) -> out(y, W-1-x);  the out dims
        //     swap for 90/270. Every pixel must match (NEAREST).
        const rgb_bitmap in = vision_test::load_rgb(
            root, c.at("input").at("path").get<std::string>());
        const rgb_bitmap out = server_orientation::orient_document(in);
        const int W = in.width;
        const int H = in.height;
        bool perm = out.width == (rot == 180 ? W : H) &&
                    out.height == (rot == 180 ? H : W);
        for (int y = 0; perm && y < H; ++y) {
            for (int x = 0; perm && x < W; ++x) {
                int ox, oy;
                if (rot == 90) {
                    ox = H - 1 - y;
                    oy = x;
                } else if (rot == 180) {
                    ox = W - 1 - x;
                    oy = H - 1 - y;
                } else {
                    ox = y;
                    oy = W - 1 - x;
                }
                const uint8_t *po = &out.pixels[
                    ((size_t) oy * (size_t) out.width + (size_t) ox) * 3];
                const uint8_t *pi = &in.pixels[
                    ((size_t) y * (size_t) W + (size_t) x) * 3];
                perm = po[0] == pi[0] && po[1] == pi[1] && po[2] == pi[2];
            }
        }
        t.assert_true(name + ": exact clockwise-" + std::to_string(rot) +
                      "-permutation", perm);
    }
}

// The orientation section, replayed through the server module: rotation +
// the 4 votes (per-index, type-strict ints) from document_rotation, then
// out dims + raw-RGB sha256 from orient_document. 8 assertions per case.
void test_orientation(testing & t, const std::string & golden_path) {
    const std::string root = vision_test::tests_root(golden_path);
    const json goldens = json::parse(vision_test::read_file_bytes(golden_path));
    const json & cases = goldens.at("orientation");
    // 20 committed (S12a) + 4 extension cases (T-20261216-01).
    check_int(t, "orientation: case count", (int64_t) cases.size(), 24);
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        const std::string name = c.at("case").get<std::string>();
        const rgb_bitmap rgb =
            vision_test::load_rgb(root, c.at("input").at("path").get<std::string>());
        const clair_vision::orientation_result res =
            server_orientation::document_rotation(rgb);
        check_int(t, name + ": rotation", res.rotation,
                  c.at("rotation").get<int64_t>());
        const json & want_votes = c.at("votes");
        for (size_t i = 0; i < res.votes.size(); ++i) {
            check_int(t, name + ": votes[" + std::to_string(i) + "]",
                      res.votes[i], want_votes.at(i).get<int64_t>());
        }
        const rgb_bitmap out = server_orientation::orient_document(rgb);
        const json & out_dims = c.at("out_dims");
        check_int(t, name + ": out width", out.width,
                  out_dims.at(0).get<int64_t>());
        check_int(t, name + ": out height", out.height,
                  out_dims.at(1).get<int64_t>());
        check_str(t, name + ": out rgb sha256", vision_test::sha256_rgb(out),
                  c.at("out_sha256").get<std::string>());
    }
    test_rotation_chain(t, root, cases);
}

}  // namespace

int main(int argc, char ** argv) {
    testing t;

    const char * verbose = getenv("LLAMA_TEST_VERBOSE");
    if (verbose) {
        t.verbose = std::string(verbose) == "1";
    }

    if (argc < 2) {
        std::cerr << "usage: test-orientation <goldens.json> [filter-regex]\n";
        return 2;
    }
    if (argc > 2) {
        t.set_filter(argv[2]);
    }

    const std::string golden_path = argv[1];
    t.test("orientation", [&](testing &) { test_orientation(t, golden_path); });

    return t.summary();
}