// S12a golden replay for the vision pixel pipeline
// (tools/mtmd/mtmd-vision-{pixels,orientation,focus}.cpp + the resize core).
//
// Replays the battery recorded by the Python reference oracle:
//   python3 tests/heuristics/gen_vision_pipeline.py --ref <clairic_runtime dir>
//       --fixtures <boundary payloads> --out-dir <dir>
// (run AFTER gen_vision_pdf.py — orientation cases consume its renders),
// writes goldens/vision-pipeline.json: L24 grayscale, Pillow thumbnail
// semantics, Otsu (cv2 THRESH_BINARY_INV|THRESH_OTSU), 8-connected components
// (cv2 connectedComponentsWithStats), numpy surface (median/diff/pad/
// flatnonzero/any), document orientation (stem+dot votes), focus crop, EXIF
// carriers (JPEG/PNG eXIf/WebP), alpha-over-white to_pil, rotate permutations,
// non-white bbox, and the Pillow-13.0.0 bicubic resize re-verification.
//
// Pixel-exact comparisons use PNG (lossless) and WebP (vendored libwebp 1.6.0
// == oracle Pillow's decoder) carriers; JPEG cases pin tags/dims only
// (stb IDCT vs libjpeg-turbo divergence — golden provenance "limits").
//
// usage: test-vision-pipeline <goldens.json> [filter-regex]

#include "testing.h"
#include "test-vision-common.h"

#include "mtmd-resize.h"

#include <algorithm>
#include <array>
#include <string>
#include <vector>

namespace {

std::string jstr(const json & v) { return v.get<std::string>(); }

std::vector<int> jarray_ints(const json & a) {
    std::vector<int> out;
    for (size_t i = 0; i < a.size(); ++i) {
        out.push_back((int) a.at(i).get<double>());
    }
    return out;
}

void check_gray(testing & t, const std::string & name, const clair_pix::gray_image & got,
                const json & expect_rec, const std::string & root) {
    const std::vector<int> dims = jarray_ints(expect_rec.at("expect_dims"));
    t.assert_equal(name + ": expected dims", dims.size() >= 2 ? dims[0] : -1, got.width);
    t.assert_equal(name + ": expected dims (h)", dims.size() >= 2 ? dims[1] : -1, got.height);
    if (expect_rec.contains("expect") && expect_rec.at("expect").is_object()) {
        const std::string rel = jstr(expect_rec.at("expect").at("path"));
        const clair_pix::gray_image want = vision_test::load_gray(root, rel);
        t.assert_equal(name + ": pixel count", want.pixels.size(), got.pixels.size());
        t.assert_true(name + ": pixels exact", want.pixels == got.pixels);
        if (expect_rec.at("expect").contains("sha256")) {
            t.assert_equal(name + ": expected file sha256", jstr(expect_rec.at("expect").at("sha256")),
                           vision_test::sha256_file(vision_test::resolve(root, rel)));
        }
    }
}

void test_l24(testing & t, const json & goldens, const std::string & root) {
    const json & cases = goldens.at("l24");
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        const std::string name = jstr(c.at("case"));
        const std::string in_rel = jstr(c.at("input").at("path"));
        t.assert_equal(name + ": input sha256", jstr(c.at("input").at("sha256")),
                       vision_test::sha256_file(vision_test::resolve(root, in_rel)));
        const clair_vision::rgb_bitmap rgb = vision_test::load_rgb(root, in_rel);
        const clair_pix::gray_image gray = clair_pix::to_grayscale(rgb);
        check_gray(t, name, gray, c, root);
    }
}

void test_thumbnail(testing & t, const json & goldens, const std::string & root) {
    const json & cases = goldens.at("thumbnail");
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        const std::string name = jstr(c.at("case"));
        const std::string in_rel = jstr(c.at("input").at("path"));
        t.assert_equal(name + ": input sha256", jstr(c.at("input").at("sha256")),
                       vision_test::sha256_file(vision_test::resolve(root, in_rel)));
        const clair_pix::gray_image src = vision_test::load_gray(root, in_rel);
        const clair_pix::gray_image got = clair_pix::thumbnail_l(src, 1600, 1600);
        check_gray(t, name, got, c, root);
    }
}

void test_otsu(testing & t, const json & goldens, const std::string & root) {
    const json & cases = goldens.at("otsu");
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        const std::string name = jstr(c.at("case"));
        const std::string in_rel = jstr(c.at("input").at("path"));
        const clair_pix::gray_image src = vision_test::load_gray(root, in_rel);
        const int want_t = c.at("otsu_t").get<int>();
        const int got_t = clair_pix::otsu_threshold(src.pixels.data(), src.pixels.size());
        t.assert_equal(name + ": otsu threshold", want_t, got_t);
        std::vector<uint8_t> ink(src.pixels.size());
        clair_pix::threshold_binary_inv(src.pixels.data(), src.pixels.size(), got_t, ink.data());
        clair_pix::gray_image got;
        got.width = src.width;
        got.height = src.height;
        got.pixels = std::move(ink);
        check_gray(t, name, got, c, root);
    }
}

void test_cc(testing & t, const json & goldens, const std::string & root) {
    const json & cases = goldens.at("cc");
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        const std::string name = jstr(c.at("case"));
        const std::string in_rel = jstr(c.at("input").at("path"));
        const clair_pix::gray_image src = vision_test::load_gray(root, in_rel);
        const std::vector<clair_pix::cc_stats> got =
                clair_pix::connected_components_8(src.pixels.data(), src.width, src.height);
        t.assert_equal(name + ": component count", c.at("components").get<int>(),
                       static_cast<int>(got.size()));
        // stats rows [left, top, width, height, area]; order-invariant compare
        // (the reference consumes stats order-independently — orientation.py)
        std::vector<std::array<int, 5>> want_rows;
        for (const json & row : c.at("stats")) {
            want_rows.push_back({row.at(0).get<int>(), row.at(1).get<int>(),
                                 row.at(2).get<int>(), row.at(3).get<int>(),
                                 row.at(4).get<int>()});
        }
        std::vector<std::array<int, 5>> got_rows;
        for (const auto & s : got) {
            got_rows.push_back({s.left, s.top, s.width, s.height, s.area});
        }
        std::sort(want_rows.begin(), want_rows.end());
        std::sort(got_rows.begin(), got_rows.end());
        t.assert_true(name + ": stats rows exact", want_rows == got_rows);
    }
}

void test_numpyops(testing & t, const json & goldens) {
    const json & ops = goldens.at("numpyops");

    const json & median = ops.at("median");
    for (size_t k = 0; k < median.size(); ++k) {
        const json & c = median.at(k);
        std::vector<double> v;
        for (const json & x : c.at("input")) {
            v.push_back(x.get<double>());
        }
        t.assert_equal("median[" + std::to_string(k) + "]", c.at("expect").get<double>(),
                       clair_pix::median_double(std::move(v)));
    }

    const json & diff = ops.at("diff_i8");
    for (size_t k = 0; k < diff.size(); ++k) {
        const json & c = diff.at(k);
        std::vector<int8_t> a, b;
        for (const json & x : c.at("a")) a.push_back((int8_t) x.get<int>());
        for (const json & x : c.at("b")) b.push_back((int8_t) x.get<int>());
        const std::vector<int8_t> got = clair_pix::diff_i8(a, b);
        const std::vector<int> want = jarray_ints(c.at("expect"));
        bool same = got.size() == want.size();
        for (size_t i = 0; same && i < got.size(); ++i) same = (uint8_t) got[i] == (uint8_t) want[i]; // golden stores unsigned byte views of int8 values
        t.assert_true("diff_i8[" + std::to_string(k) + "]", same);
    }

    const json & pad = ops.at("pad_row_1_1");
    for (size_t k = 0; k < pad.size(); ++k) {
        const json & c = pad.at(k);
        std::vector<int8_t> in;
        for (const json & x : c.at("input")) in.push_back((int8_t) x.get<int>());
        const std::vector<int8_t> got = clair_pix::pad_row_1_1(in);
        const std::vector<int> want = jarray_ints(c.at("expect"));
        bool same = got.size() == want.size();
        for (size_t i = 0; same && i < got.size(); ++i) same = (uint8_t) got[i] == (uint8_t) want[i];
        t.assert_true("pad_row_1_1[" + std::to_string(k) + "]", same);
    }

    const json & fnz = ops.at("flatnonzero");
    for (size_t k = 0; k < fnz.size(); ++k) {
        const json & c = fnz.at(k);
        std::vector<int8_t> in;
        for (const json & x : c.at("input")) in.push_back((int8_t) x.get<int>());
        const std::vector<size_t> got = clair_pix::flatnonzero(in);
        const std::vector<int> want = jarray_ints(c.at("expect"));
        bool same = got.size() == want.size();
        for (size_t i = 0; same && i < got.size(); ++i) same = (int) got[i] == want[i];
        t.assert_true("flatnonzero[" + std::to_string(k) + "]", same);
    }

    const json & any1 = ops.at("any_axis1");
    for (size_t k = 0; k < any1.size(); ++k) {
        const json & c = any1.at(k);
        const int w = c.at("w").get<int>();
        const int h = c.at("h").get<int>();
        std::vector<uint8_t> mask((size_t) w * h, 0);
        const json & rows = c.at("mask");
        for (int y = 0; y < h; ++y) {
            const json & row = rows.at(y);
            for (int x = 0; x < w; ++x) {
                mask[(size_t) y * w + x] = row.at(x).get<int>() != 0 ? 1 : 0;
            }
        }
        const std::vector<bool> got = clair_pix::any_axis1(mask.data(), w, h);
        bool same = got.size() == (size_t) h;
        for (size_t y = 0; same && y < (size_t) h; ++y) {
            same = got[y] == c.at("expect").at(y).get<bool>();
        }
        t.assert_true("any_axis1[" + std::to_string(k) + "]", same);
    }
}

void test_orientation(testing & t, const json & goldens, const std::string & root) {
    const json & cases = goldens.at("orientation");
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        const std::string name = jstr(c.at("case"));
        const std::string in_rel = jstr(c.at("input").at("path"));
        const clair_vision::rgb_bitmap rgb = vision_test::load_rgb(root, in_rel);
        const clair_vision::orientation_result res = clair_vision::document_rotation(rgb);
        t.assert_equal(name + ": rotation", c.at("rotation").get<int>(), res.rotation);
        const std::vector<int> want_votes = jarray_ints(c.at("votes"));
        bool votes_same = want_votes.size() == res.votes.size();
        for (size_t i = 0; votes_same && i < res.votes.size(); ++i) {
            votes_same = res.votes[i] == want_votes[i];
        }
        t.assert_true(name + ": votes", votes_same);
        const clair_vision::rgb_bitmap out = clair_vision::orient_document(rgb);
        const std::vector<int> out_dims = jarray_ints(c.at("out_dims"));
        t.assert_equal(name + ": out width", out_dims[0], out.width);
        t.assert_equal(name + ": out height", out_dims[1], out.height);
        t.assert_equal(name + ": out rgb sha256", jstr(c.at("out_sha256")),
                       vision_test::sha256_rgb(out));
    }
}

void test_focus(testing & t, const json & goldens, const std::string & root) {
    const json & cases = goldens.at("focus");
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        const std::string name = jstr(c.at("case"));
        const std::string in_rel = jstr(c.at("input").at("path"));
        const clair_vision::rgb_bitmap rgb = vision_test::load_rgb(root, in_rel);
        const clair_vision::rgb_bitmap out = clair_vision::focus_document(rgb);
        const std::vector<int> out_dims = jarray_ints(c.at("expect_dims"));
        t.assert_equal(name + ": out width", out_dims[0], out.width);
        t.assert_equal(name + ": out height", out_dims[1], out.height);
        if (c.contains("expect_sha256")) {
            t.assert_equal(name + ": out rgb sha256", jstr(c.at("expect_sha256")),
                           vision_test::sha256_rgb(out));
        }
        if (c.contains("expect") && c.at("expect").is_object()) {
            const std::string exp_rel = jstr(c.at("expect").at("path"));
            const clair_vision::rgb_bitmap want = vision_test::load_rgb(root, exp_rel);
            t.assert_true(name + ": pixels exact", want.pixels == out.pixels);
        }
    }
}

void test_exif(testing & t, const json & goldens, const std::string & root) {
    const json & cases = goldens.at("exif");
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        const std::string name = jstr(c.at("case"));
        const std::string in_rel = jstr(c.at("input").at("path"));
        const std::string data = vision_test::read_file_bytes(vision_test::resolve(root, in_rel));
        t.assert_equal(name + ": input sha256", jstr(c.at("input").at("sha256")),
                       vision_test::sha256_hex(data));

        // tag extraction per carrier
        int tag = -1;
        const std::string ext = in_rel.substr(in_rel.find_last_of('.') + 1);
        if (ext == "jpg" || ext == "jpeg") {
            tag = clair_pix::exif_orientation_jpeg(reinterpret_cast<const uint8_t *>(data.data()), data.size());
        } else if (ext == "png") {
            tag = clair_pix::exif_orientation_png(reinterpret_cast<const uint8_t *>(data.data()), data.size());
        } else if (ext == "webp") {
            tag = clair_pix::exif_orientation_webp(reinterpret_cast<const uint8_t *>(data.data()), data.size());
        }
        const int want_tag = c.contains("orientation") && !c.at("orientation").is_null()
                           ? c.at("orientation").get<int>() : -1;
        t.assert_equal(name + ": orientation tag", want_tag, tag);

        // transpose dims — reliable even for JPEG (decode divergence is raster-only)
        const clair_vision::rgb_bitmap rgb = vision_test::load_rgb(root, in_rel);
        clair_vision::rgb_bitmap out;
        const bool transposed = clair_pix::exif_transpose_rgb(rgb, tag, out);
        if (want_tag == 1 || want_tag == -1) {
            t.assert_true(name + ": identity for tag<=1", !transposed && out.pixels == rgb.pixels);
        }
        const std::vector<int> dims = jarray_ints(c.at("expect_dims"));
        t.assert_equal(name + ": expect width", dims[0], out.width);
        t.assert_equal(name + ": expect height", dims[1], out.height);

        const bool pixel_exact = c.contains("pixel_exact") && c.at("pixel_exact").get<bool>();
        if (pixel_exact) {
            if (c.contains("expect_sha256")) {
                t.assert_equal(name + ": out rgb sha256", jstr(c.at("expect_sha256")),
                               vision_test::sha256_rgb(out));
            }
            if (c.contains("expect") && c.at("expect").is_object()) {
                const std::string exp_rel = jstr(c.at("expect").at("path"));
                const clair_vision::rgb_bitmap want = vision_test::load_rgb(root, exp_rel);
                t.assert_true(name + ": pixels exact", want.pixels == out.pixels);
            }
        }
    }
}

void test_alpha_to_pil(testing & t, const json & goldens, const std::string & root) {
    const json & cases = goldens.at("alpha_to_pil");
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        const std::string name = jstr(c.at("case"));
        const std::string in_rel = jstr(c.at("input").at("path"));
        const std::string b64 = vision_test::b64_of_file(root, in_rel);
        const bool has_rotation = c.contains("rotation") && !c.at("rotation").is_null();
        const int rotation = has_rotation ? c.at("rotation").get<int>() : 0;
        clair_vision::rgb_bitmap out;
        std::string error;
        const bool ok = clair_vision::image_to_rgb(jstr(c.at("ctype")), b64, has_rotation, rotation,
                                                   out, error);
        if (!t.assert_true(name + ": to_pil ok (" + error + ")", ok)) {
            continue;
        }
        const std::vector<int> dims = jarray_ints(c.at("dims"));
        t.assert_equal(name + ": width", dims[0], out.width);
        t.assert_equal(name + ": height", dims[1], out.height);
        t.assert_equal(name + ": rgb sha256", jstr(c.at("expect_sha256")),
                       vision_test::sha256_rgb(out));
        if (c.contains("expect") && c.at("expect").is_object()) {
            const std::string exp_rel = jstr(c.at("expect").at("path"));
            const clair_vision::rgb_bitmap want = vision_test::load_rgb(root, exp_rel);
            t.assert_true(name + ": pixels exact", want.pixels == out.pixels);
        }
    }
}

void test_rotate(testing & t, const json & goldens, const std::string & root) {
    const json & cases = goldens.at("rotate");
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        const std::string name = jstr(c.at("case"));
        const std::string in_rel = jstr(c.at("input").at("path"));
        const clair_vision::rgb_bitmap src = vision_test::load_rgb(root, in_rel);
        // rotate(-deg, expand=True): 90 -> cw90, 180 -> rotate_180, 270 -> ccw90
        const int deg = std::stoi(name.substr(name.rfind('-') + 1));
        clair_vision::rgb_bitmap got;
        if (deg == 90)       got = clair_pix::rotate_cw90(src);
        else if (deg == 180) got = clair_pix::rotate_180(src);
        else                 got = clair_pix::rotate_ccw90(src);
        const std::vector<int> dims = jarray_ints(c.at("expect_dims"));
        t.assert_equal(name + ": expect width", dims[0], got.width);
        t.assert_equal(name + ": expect height", dims[1], got.height);
        const std::string exp_rel = jstr(c.at("expect").at("path"));
        const clair_vision::rgb_bitmap want = vision_test::load_rgb(root, exp_rel);
        t.assert_true(name + ": pixels exact", want.pixels == got.pixels);
    }
}

void test_bbox(testing & t, const json & goldens, const std::string & root) {
    const json & cases = goldens.at("bbox");
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        const std::string name = jstr(c.at("case"));
        const std::string in_rel = jstr(c.at("input").at("path"));
        const clair_vision::rgb_bitmap rgb = vision_test::load_rgb(root, in_rel);
        int l = -1, tp = -1, r = -1, b = -1;
        const bool found = clair_vision::bbox_non_white(rgb, l, tp, r, b);
        if (c.at("expect_bbox").is_null()) {
            t.assert_true(name + ": fully white -> no bbox", !found);
            continue;
        }
        if (!t.assert_true(name + ": bbox found", found)) {
            continue;
        }
        const std::vector<int> want = jarray_ints(c.at("expect_bbox"));
        t.assert_equal(name + ": left",   want[0], l);
        t.assert_equal(name + ": top",    want[1], tp);
        t.assert_equal(name + ": right",  want[2], r);
        t.assert_equal(name + ": bottom", want[3], b);
    }
}

void test_resize(testing & t, const json & goldens, const std::string & root) {
    const json & cases = goldens.at("resize");
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        const std::string name = jstr(c.at("case"));
        const std::string in_rel = jstr(c.at("input").at("path"));
        const clair_vision::rgb_bitmap src = vision_test::load_rgb(root, in_rel);
        const std::vector<int> target = jarray_ints(c.at("target"));
        const int tw = target[0], th = target[1];
        std::vector<uint8_t> dst((size_t) tw * th * 3, 0);
        const bool ok = mtmd::resize_pillow_rgb(src.pixels.data(), src.width, src.height,
                                                dst.data(), tw, th, RESIZE_ALGO_BICUBIC);
        if (!t.assert_true(name + ": resize core ok", ok)) {
            continue;
        }
        clair_vision::rgb_bitmap got;
        got.width = tw;
        got.height = th;
        got.pixels = std::move(dst);
        const std::vector<int> dims = jarray_ints(c.at("expect_dims"));
        t.assert_equal(name + ": expect width", dims[0], got.width);
        t.assert_equal(name + ": expect height", dims[1], got.height);
        // Pillow 13.0.0 oracle reference — pixel-exact is the re-verification
        const std::string exp_rel = jstr(c.at("expect").at("path"));
        const clair_vision::rgb_bitmap want = vision_test::load_rgb(root, exp_rel);
        t.assert_true(name + ": pixels exact (Pillow 13.0.0 bicubic)", want.pixels == got.pixels);
        if (c.contains("expect") && c.at("expect").contains("sha256")) {
            t.assert_equal(name + ": expected file sha256", jstr(c.at("expect").at("sha256")),
                           vision_test::sha256_file(vision_test::resolve(root, exp_rel)));
        }
    }
}

}  // namespace

int main(int argc, char ** argv) {
    testing t;

    const char * verbose = getenv("LLAMA_TEST_VERBOSE");
    if (verbose) {
        t.verbose = std::string(verbose) == "1";
    }

    if (argc < 2) {
        std::cerr
            << "usage: test-vision-pipeline <goldens.json> [filter-regex]\n"
            << "goldens: tests/goldens/vision-pipeline.json "
               "(regenerate: tests/heuristics/gen_vision_pipeline.py, after gen_vision_pdf.py)\n";
        return 2;
    }
    if (argc > 2) {
        t.set_filter(argv[2]);
    }

    const json goldens = json::parse(vision_test::read_file_bytes(argv[1]));
    const std::string root = vision_test::tests_root(argv[1]);

    t.test("l24",          [&](testing &) { test_l24(t, goldens, root); });
    t.test("thumbnail",    [&](testing &) { test_thumbnail(t, goldens, root); });
    t.test("otsu",         [&](testing &) { test_otsu(t, goldens, root); });
    t.test("cc",           [&](testing &) { test_cc(t, goldens, root); });
    t.test("numpyops",     [&](testing &) { test_numpyops(t, goldens); });
    t.test("orientation",  [&](testing &) { test_orientation(t, goldens, root); });
    t.test("focus",        [&](testing &) { test_focus(t, goldens, root); });
    t.test("exif",         [&](testing &) { test_exif(t, goldens, root); });
    t.test("alpha_to_pil", [&](testing &) { test_alpha_to_pil(t, goldens, root); });
    t.test("rotate",       [&](testing &) { test_rotate(t, goldens, root); });
    t.test("bbox",         [&](testing &) { test_bbox(t, goldens, root); });
    t.test("resize",       [&](testing &) { test_resize(t, goldens, root); });

    return t.summary();
}