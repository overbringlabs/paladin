// S12a golden replay for the vision front-end PDF path (tools/mtmd/mtmd-vision-pdf).
//
// Replays the battery recorded by the Python reference oracle:
//   python3 tests/heuristics/gen_vision_pdf.py --ref <clairic_runtime dir>
//       --fixtures <boundary payloads> --out-dir <dir>
// writes goldens/vision-pdf.json: per-doc reference renders (the FULL
// ClairDocument.render() path: gate + measured scale spec + white fill +
// FPDF_ANNOT + BGR->RGB + orient_document), load-failure error strings, and
// page-gate cases. Raster equality is pixel-exact by construction: the vendored
// libpdfium.so IS the oracle binary (sha256 enforced at configure time).
//
// Doc bytes: pdf-* resolve under fixtures/boundary/payloads/, synth-* under
// fixtures/vision/inputs/doc-<name>.pdf (generator saves them).
//
// usage: test-vision-pdf <goldens.json> [filter-regex]

#include "testing.h"
#include "test-vision-common.h"

#include <cmath>
#include <string>
#include <vector>

namespace {

std::string doc_path(const std::string & root, const std::string & name) {
    if (name.compare(0, 4, "pdf-") == 0) {
        return root + "/fixtures/boundary/payloads/" + name + ".pdf";
    }
    return root + "/fixtures/vision/inputs/doc-" + name + ".pdf";
}

std::string jstr(const json & v) { return v.get<std::string>(); }

void test_renders(testing & t, const json & goldens, const std::string & root) {
    const json & cases = goldens.at("renders");
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        const std::string name = jstr(c.at("name"));
        const std::string path = doc_path(root, name);
        const std::string b64 = vision_test::b64_of_abs(path);

        std::vector<clair_vision::rgb_bitmap> pages;
        std::string error;
        const bool ok = clair_vision::render_document_pages(
                b64, clair_vision::MAX_IMAGES, pages, error);
        if (!t.assert_true(name + ": render succeeded (" + error + ")", ok)) {
            continue;
        }
        t.assert_equal(name + ": page count", c.at("page_count").get<int>(),
                       static_cast<int>(pages.size()));

        const json & gpages = c.at("pages");
        for (size_t i = 0; i < gpages.size() && i < pages.size(); ++i) {
            const json & gp = gpages.at(i);
            const std::string pg = name + "[page " + std::to_string(i) + "]";
            t.assert_equal(pg + ": width",  gp.at("dims").at(0).get<int>(), pages[i].width);
            t.assert_equal(pg + ": height", gp.at("dims").at(1).get<int>(), pages[i].height);
            // pixel-exact raster: sha256 over the rendered RGB bytes
            t.assert_equal(pg + ": rgb sha256", jstr(gp.at("rgb_sha256")),
                           vision_test::sha256_rgb(pages[i]));
            // reference PNG integrity (fixture drift guard)
            if (gp.contains("png") && gp.at("png").is_string()) {
                const std::string png_path = vision_test::resolve(root, jstr(gp.at("png")));
                t.assert_equal(pg + ": reference png sha256", jstr(gp.at("png_sha256")),
                               vision_test::sha256_file(png_path));
            }
        }

        // geometry: the measured scale spec min(2.0, sqrt(4e6/(w*h))) + ceil dims
        const json & geo = c.at("geometry");
        for (size_t i = 0; i < geo.size() && i < pages.size(); ++i) {
            const json & g = geo.at(i);
            const double w = g.at("size_pt").at(0).get<double>();
            const double h = g.at("size_pt").at(1).get<double>();
            const double scale = std::min(2.0, std::sqrt(4e6 / (w * h)));
            const std::string gs = name + "[geo " + std::to_string(i) + "]";
            t.assert_true(gs + ": scale formula", std::fabs(scale - g.at("scale").get<double>()) <= 1e-12);
            t.assert_equal(gs + ": ceil width",
                           static_cast<int>(std::ceil(w * scale)),
                           g.at("render_dims").at(0).get<int>());
            t.assert_equal(gs + ": ceil height",
                           static_cast<int>(std::ceil(h * scale)),
                           g.at("render_dims").at(1).get<int>());
        }
    }
}

void test_errors(testing & t, const json & goldens) {
    const json & cases = goldens.at("errors");
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        const std::string name = jstr(c.at("case"));
        const std::string b64 = jstr(c.at("input_b64"));

        std::vector<clair_vision::rgb_bitmap> pages;
        std::string error;
        const bool ok = clair_vision::render_document_pages(b64, clair_vision::MAX_IMAGES, pages, error);
        if (c.contains("raised")) {
            t.assert_true(name + ": load/render rejected", !ok);
            t.assert_equal(name + ": exact message", jstr(c.at("message")), error);
        } else {
            // pdfium repaired the payload — reference recorded the truth
            t.assert_true(name + ": repaired payload renders", ok);
            t.assert_equal(name + ": repaired page count", c.at("ok_pages").get<int>(),
                           static_cast<int>(pages.size()));
        }
    }
}

void test_gate(testing & t, const json & goldens, const std::string & root) {
    const json & cases = goldens.at("gate");
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        const std::string case_name = jstr(c.at("case"));
        const auto slash = case_name.find('/');
        const std::string name = case_name.substr(0, slash);
        const int avail = c.at("available_pages").get<int>();
        const std::string b64 = vision_test::b64_of_abs(doc_path(root, name));

        int count = 0;
        std::string error;
        const bool loaded = clair_vision::pdf_page_count(b64, count, error);
        if (!t.assert_true(case_name + ": page count loaded", loaded)) {
            continue;
        }
        // helper: 0 < len(pdf) <= available_pages
        const bool gate_ok = clair_vision::pdf_page_gate(count, avail);
        const bool expect_gate = c.contains("ok_pages");
        t.assert_equal(case_name + ": pdf_page_gate", expect_gate, gate_ok);
        t.assert_equal(case_name + ": gate message",
                       std::string(clair_vision::error::PDF_PAGE_GATE_MESSAGE),
                       std::string(clair_vision::pdf_page_gate_message()));
        if (gate_ok != expect_gate) {
            continue;
        }

        std::vector<clair_vision::rgb_bitmap> pages;
        const bool ok = clair_vision::render_document_pages(b64, avail, pages, error);
        if (expect_gate) {
            if (!t.assert_true(case_name + ": render ok", ok)) {
                continue;
            }
            t.assert_equal(case_name + ": ok_pages", c.at("ok_pages").get<int>(),
                           static_cast<int>(pages.size()));
            const json & dims = c.at("dims");
            for (size_t i = 0; i < dims.size() && i < pages.size(); ++i) {
                t.assert_equal(case_name + "[page " + std::to_string(i) + "] w",
                               dims.at(i).at(0).get<int>(), pages[i].width);
                t.assert_equal(case_name + "[page " + std::to_string(i) + "] h",
                               dims.at(i).at(1).get<int>(), pages[i].height);
            }
        } else {
            t.assert_true(case_name + ": render rejected", !ok);
            t.assert_equal(case_name + ": exact message", jstr(c.at("message")), error);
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
            << "usage: test-vision-pdf <goldens.json> [filter-regex]\n"
            << "goldens: tests/goldens/vision-pdf.json "
               "(regenerate: tests/heuristics/gen_vision_pdf.py)\n";
        return 2;
    }
    if (argc > 2) {
        t.set_filter(argv[2]);
    }

    const json goldens = json::parse(vision_test::read_file_bytes(argv[1]));
    const std::string root = vision_test::tests_root(argv[1]);

    t.test("renders",   [&](testing &) { test_renders(t, goldens, root); });
    t.test("errors",    [&](testing &) { test_errors(t, goldens); });
    t.test("gate",      [&](testing &) { test_gate(t, goldens, root); });

    return t.summary();
}