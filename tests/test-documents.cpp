// D7 ph3 S11 Cluster C golden battery for the documents port
// (tools/server/server-documents).
//
// The parse section replays a fresh local oracle corpus (the reference
// validator never touches pdfium, so pydantic 2.14.1 runs it on python3.10
// - tests/heuristics/gen_documents.py): valid dict / data-URI forms, the
// IGNORECASE scheme, the non-canonical padding re-encode, and every reject
// branch (data-URI miss, dict-exact, ctype, strict b64, magic, size cap,
// the boundary accept at exactly MAX_IMAGE_BYTES). Oversized inputs are
// synthetic specs - both sides build the same deterministic bytes.
//
// The render section REPLAYS the committed oracle record (pypdfium2 is
// absent locally, no-download rule): tests/goldens/vision-pdf.json
// renders/errors/gate sections, embedded verbatim in
// tests/goldens/documents.json render_replay with their provenance
// (oracle venv py3.13.5 / pypdfium2 5.15.2 / PDFium 159.0.8149.0 /
// libpdfium.so sha256 c76dc0f7...427f9). The battery drives them through
// the SERVER surface (server_documents::render): dims + rgb sha256 per
// page, the error-message identity, and the page-gate arithmetic.
// Fixture resolution follows test-vision-pdf.cpp:28-30: pdf-* under
// fixtures/boundary/payloads/, synth-* under fixtures/vision/inputs/doc-*.
//
// Error contract: the port returns false + the reference's exact bare
// message (the pydantic "Value error, " wrap is the serving layer's;
// the mtmd validation surface and this battery compare bare strings).
//
// usage: test-documents <goldens.json> [filter-regex]

#include "testing.h"

#include "server-documents.h"

#include "test-vision-common.h"
#include <string>
#include <vector>

using json = common_json;

namespace {

// The reference fixture rule (test-vision-pdf.cpp:28-30).
std::string doc_fixture_path(const std::string & root,
                             const std::string & name) {
    if (name.rfind("pdf-", 0) == 0) {
        return root + "/fixtures/boundary/payloads/" + name + ".pdf";
    }
    return root + "/fixtures/vision/inputs/doc-" + name + ".pdf";
}

// The deterministic synthetic bytes (gen_documents.py synthetic_data):
// prefix + fill_byte to total_bytes.
std::string synthetic_b64(const json & spec) {
    const int64_t total = spec.at("total_bytes").get<int64_t>();
    const std::string prefix = spec.at("prefix").get<std::string>();
    const int fill = spec.at("fill_byte").get<int>();
    std::string data = prefix;
    data.append(static_cast<size_t>(total - static_cast<int64_t>(prefix.size())),
                static_cast<char>(fill));
    return clair_vision::b64_encode(
        reinterpret_cast<const uint8_t *>(data.data()), data.size());
}

void test_parse(testing & t, const json & goldens) {
    const json & cases = goldens.at("parse");
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        const std::string name = c.at("name").get<std::string>();
        const std::string label = "parse/" + name;

        json value = c.at("input");
        if (value.is_object() && value.contains("synthetic")) {
            // The golden carries the spec, not the multi-megabyte string.
            value = json::object();
            value["content_type"] = "application/pdf";
            value["base64"] = synthetic_b64(c.at("input").at("synthetic"));
        }

        server_documents::clair_document doc;
        std::string error;
        const bool ok = server_documents::parse_document(value, doc, error);

        const json & exp = c.at("expected");
        if (exp.contains("error")) {
            if (!t.assert_true(label + ": rejected", !ok)) {
                continue;
            }
            t.assert_equal(label + ": message",
                           exp.at("error").get<std::string>(), error);
            continue;
        }
        if (!t.assert_true(label + ": accepted (" + error + ")", ok)) {
            continue;
        }
        const json & ok_exp = exp.at("ok");
        t.assert_equal(label + ": content_type",
                       ok_exp.at("content_type").get<std::string>(),
                       doc.content_type);
        if (ok_exp.contains("base64")) {
            t.assert_equal(label + ": base64",
                           ok_exp.at("base64").get<std::string>(), doc.base64);
        } else {
            // Synthetic: recorded as length + sha256 (never the raw string).
            t.assert_equal(label + ": base64 length",
                           ok_exp.at("base64_len").get<int64_t>(),
                           static_cast<int64_t>(doc.base64.size()));
            t.assert_equal(label + ": base64 sha256",
                           ok_exp.at("base64_sha256").get<std::string>(),
                           vision_test::sha256_hex(doc.base64));
        }
    }
}

void test_render_replay(testing & t, const json & goldens,
                        const std::string & root) {
    const json & rr = goldens.at("render_replay");

    // ---- renders: dims + rgb sha256 per page (the raster + orient result)
    for (const auto & r : rr.at("renders")) {
        const std::string name = r.at("name").get<std::string>();
        const std::string b64 =
            vision_test::b64_of_abs(doc_fixture_path(root, name));
        server_documents::clair_document doc{"application/pdf", b64};
        std::vector<clair_vision::rgb_bitmap> pages;
        std::string error;
        const bool ok = server_documents::render(doc, clair_vision::MAX_IMAGES,
                                                 pages, error);
        if (!t.assert_true(name + ": render succeeded (" + error + ")", ok)) {
            continue;
        }
        t.assert_equal(name + ": page count",
                       r.at("page_count").get<int>(),
                       static_cast<int>(pages.size()));
        const json & gpages = r.at("pages");
        for (size_t i = 0; i < gpages.size() && i < pages.size(); ++i) {
            const json & gp = gpages.at(i);
            const std::string pg = name + "[page " + std::to_string(i) + "]";
            t.assert_equal(pg + ": width", gp.at("dims").at(0).get<int>(),
                           pages[i].width);
            t.assert_equal(pg + ": height", gp.at("dims").at(1).get<int>(),
                           pages[i].height);
            t.assert_equal(pg + ": rgb sha256",
                           gp.at("rgb_sha256").get<std::string>(),
                           vision_test::sha256_rgb(pages[i]));
        }
    }

    // ---- errors: the reference's exact messages (open failures)
    for (const auto & e : rr.at("errors")) {
        const std::string name = e.at("case").get<std::string>();
        server_documents::clair_document doc{
            "application/pdf", e.at("input_b64").get<std::string>()};
        std::vector<clair_vision::rgb_bitmap> pages;
        std::string error;
        const bool ok = server_documents::render(doc, clair_vision::MAX_IMAGES,
                                                 pages, error);
        t.assert_true(name + ": rejected", !ok);
        t.assert_equal(name + ": message",
                       e.at("message").get<std::string>(), error);
    }

    // ---- gate: the page-gate arithmetic (0 < len(pdf) <= available_pages)
    for (const auto & g : rr.at("gate")) {
        const std::string case_name = g.at("case").get<std::string>();
        const auto slash = case_name.find('/');
        const std::string doc_name = case_name.substr(0, slash);
        const int avail = g.at("available_pages").get<int>();
        const std::string b64 =
            vision_test::b64_of_abs(doc_fixture_path(root, doc_name));
        server_documents::clair_document doc{"application/pdf", b64};
        std::vector<clair_vision::rgb_bitmap> pages;
        std::string error;
        const bool ok = server_documents::render(doc, avail, pages, error);
        if (g.contains("message")) {
            t.assert_true(case_name + ": rejected", !ok);
            t.assert_equal(case_name + ": message",
                           g.at("message").get<std::string>(), error);
            continue;
        }
        if (!t.assert_true(case_name + ": render succeeded (" + error + ")",
                           ok)) {
            continue;
        }
        t.assert_equal(case_name + ": page count",
                       g.at("ok_pages").get<int>(),
                       static_cast<int>(pages.size()));
        const json & gdims = g.at("dims");
        for (size_t i = 0; i < gdims.size() && i < pages.size(); ++i) {
            t.assert_equal(case_name + "[page " + std::to_string(i) + "]: width",
                           gdims.at(i).at(0).get<int>(), pages[i].width);
            t.assert_equal(case_name + "[page " + std::to_string(i) + "]: height",
                           gdims.at(i).at(1).get<int>(), pages[i].height);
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
        std::cerr << "usage: test-documents <goldens.json> [filter-regex]\n";
        return 2;
    }
    if (argc > 2) {
        t.set_filter(argv[2]);
    }

    const std::string golden_path = argv[1];
    const json goldens = json::parse(vision_test::read_file_bytes(golden_path));
    const std::string root = vision_test::tests_root(golden_path);
    t.test("documents/parse", [&](testing &) { test_parse(t, goldens); });
    t.test("documents/render-replay",
           [&](testing &) { test_render_replay(t, goldens, root); });

    return t.summary();
}