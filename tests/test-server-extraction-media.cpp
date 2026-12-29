// MEDIA-3 golden replay: the server-extraction-media engine surface
// (tools/server/server-extraction-media.{h,cpp}) against the reference-
// recorded battery in tests/goldens/server-extraction-media.json.
//
// The golden is written by the Python oracle generator:
//   python3 tests/heuristics/gen_server_extraction_media.py --ref <repo root>
// which imports the real clairic_runtime ar/grounding modules, renders the
// real chat_template.jinja through transformers apply_chat_template (stub
// tokenizer - render only), and computes the resize pins through the real
// Qwen2VL smart_resize. This test replays the engine construction functions
// against those pins:
//   - template:  boundary-offset rule + the missing-vision-terminator error;
//   - grid_rule: smart_resize_grid pins (fixture/oracle/raster/guard-boundary
//     cases + the two aspect-guard errors);
//   - raster:    prepared dimensions per fixture (PNG IHDR / MediaBox+scale,
//     orientation identity per S12a);
//   - marker:    the backend.py:614-727 string-level construction replay -
//     boundary, prefix (pad expansion), tails (evidence/separator/footer
//     branches), state-variant task texts - on 3 fixture + 3 synthetic
//     cases, plus the prefix-surplus error (StopIteration domain ->
//     std::logic_error);
//   - usage:     image_tokens pins recomputed from the constructed prefix
//     (pad count) with the per-item grid consistency check. The path split
//     (tasks[0][1] vs the typed-item branch) and the stale 5984 pdf pin are
//     recorded in the golden's derivation/stale_golden fields, not re-tested
//     here - end-to-end accounting lands with GEN-3/INT-2.
//
// Media construction mirrors the intake: the S12a media_item_input layer
// (server-extraction.cpp:525-571, copied below as a file-local static) +
// validate_image/validate_document, then engine prepare(). Fixture "$file"
// document references resolve to canonical base64 via clair_vision::
// b64_encode. Fixture root derives from the goldens path (argv[1]):
// <...>/tests/goldens/x.json -> <...>/tests/fixtures/boundary.
//
// usage: test-server-extraction-media <goldens.json> [filter-regex]

#include "testing.h"

#include "server-extraction-media.h"

#include <cstdlib>
#include <functional>
#include <fstream>
#include <iostream>
#include <set>
#include <sstream>
#include <string>
#include <vector>

using json = common_json;
namespace sem = server_extraction_media;

namespace {

std::string read_file(const char * path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        std::cerr << "test-server-extraction-media: cannot open file: " << path << "\n";
        std::exit(2);
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

std::string clip(const std::string & s, size_t max_len = 120) {
    return s.size() <= max_len ? s : s.substr(0, max_len) + "...(" + std::to_string(s.size()) + " bytes)";
}

std::string case_name(const json & c, size_t k, const char * section) {
    std::string name = std::string(section) + "[" + std::to_string(k) + "] ";
    if (c.contains("name") && c.at("name").is_string()) {
        return name + c.at("name").get<std::string>();
    }
    return name + clip(c.dump_safe(), 60);
}

void check_str(testing & t, const std::string & what, const std::string & got,
               const std::string & want) {
    ++t.assertions;
    if (got == want) {
        return;
    }
    ++t.failures;
    t.out << t.indent() << "STRING MISMATCH : " << what << "\n";
    t.out << t.indent() << "  got :  " << clip(got, 200) << "\n";
    t.out << t.indent() << "  want:  " << clip(want, 200) << "\n";
}

// Error-path assertion: the call must throw the recorded reference
// exception. Type map (server-ar-schema.h convention extended): ValueError
// -> std::invalid_argument with the exact message; StopIteration (the
// reference's replacement-drain domain) -> std::logic_error.
void check_raises(testing & t, const std::string & name, const json & err,
                  const std::function<void()> & call) {
    ++t.assertions;
    const std::string want_type = err.at("type").get<std::string>();
    const std::string want_msg = err.at("message").get<std::string>();
    std::string got_desc = "no exception";
    bool ok = false;
    try {
        call();
    } catch (const std::invalid_argument & e) {
        got_desc = std::string("invalid_argument: ") + e.what();
        ok = want_type == "ValueError" && std::string(e.what()) == want_msg;
    } catch (const std::logic_error & e) {
        got_desc = std::string("logic_error: ") + e.what();
        ok = (want_type == "TypeError" || want_type == "StopIteration") &&
             std::string(e.what()) == want_msg;
    } catch (const std::exception & e) {
        got_desc = std::string("unexpected exception: ") + e.what();
    }
    if (ok) {
        return;
    }
    ++t.failures;
    t.out << t.indent() << "ERROR MISMATCH : " << name << "\n";
    t.out << t.indent() << "  want:  " << want_type << ": " << clip(want_msg, 200) << "\n";
    t.out << t.indent() << "  got :  " << clip(got_desc, 200) << "\n";
}

// ---- fixture plumbing ----------------------------------------------------

// <...>/tests/goldens/x.json -> <...>/tests/fixtures/boundary
std::string fixture_root(const std::string & goldens_path) {
    const size_t pos = goldens_path.find("/goldens/");
    if (pos == std::string::npos) {
        std::cerr << "test-server-extraction-media: goldens path has no /goldens/ segment: "
                  << goldens_path << "\n";
        std::exit(2);
    }
    return goldens_path.substr(0, pos) + "/fixtures/boundary";
}

// The S12a intake layer (server-extraction.cpp:525-571) as a file-local
// copy - the production static is not exportable; the fixtures never reach
// the throw branches (string fields + valid rotations), the copy keeps the
// value-space semantics identical.
static clair_vision::media_input media_item_input(const json & item, bool is_image) {
    clair_vision::media_input in;
    if (item.is_string()) {
        in.is_string = true;
        in.text = item.get<std::string>();
        return in;
    }
    if (!item.is_object()) {
        in.keys_exact = false;
        return in;
    }
    if (is_image && item.contains("rotation")) {
        in.has_rotation = true;
        const json & rotation = item.at("rotation");
        in.rotation_ok = rotation.is_number_integer()
                && (rotation == 0 || rotation == 90 || rotation == 180 || rotation == 270);
        if (in.rotation_ok) {
            in.rotation = rotation.get<int>();
        }
    }
    std::set<std::string> keys;
    for (const auto & [key, value] : item.items()) {
        (void) value;
        if (key != "rotation") {
            keys.insert(key);
        }
    }
    in.keys_exact = keys.size() == 2 && keys.count("content_type") == 1 && keys.count("base64") == 1;
    if (in.keys_exact) {
        const json & content_type = item.at("content_type");
        const json & base64 = item.at("base64");
        if (!content_type.is_string() || !base64.is_string()) {
            if (is_image) {
                if (!in.has_rotation || in.rotation_ok) {
                    throw std::invalid_argument(clair_vision::error::IMAGE_STRINGS);
                }
            } else {
                throw std::invalid_argument(clair_vision::error::DOCUMENT_CTYPE);
            }
        } else {
            in.content_type = content_type.get<std::string>();
            in.base64 = base64.get<std::string>();
        }
    }
    return in;
}

struct fixture_media {
    std::vector<clair_vision::media> images;
    std::vector<clair_vision::media> documents;
};

// Validate one request item into the media vectors. Document "$file"
// references (the fixture-level indirection the S9 oracle runner resolved)
// resolve against the fixture root to canonical base64.
void validate_into(testing & t, const std::string & root, const std::string & source,
                   const json & item, bool is_image, fixture_media & out) {
    std::string error, code;
    if (is_image) {
        clair_vision::media validated;
        if (!clair_vision::validate_image(media_item_input(item, true), validated, error, code)) {
            ++t.failures;
            t.out << t.indent() << "VALIDATE IMAGE FAILED (" << source << "): " << error
                  << " [" << code << "]\n";
            return;
        }
        out.images.push_back(std::move(validated));
        return;
    }
    clair_vision::media_input in;
    if (item.is_object() && item.contains("$file")) {
        const std::string path = root + "/" + item.at("$file").get<std::string>();
        const std::string raw = read_file(path.c_str());
        in.content_type = item.at("content_type").get<std::string>();
        in.base64 =
            clair_vision::b64_encode(reinterpret_cast<const uint8_t *>(raw.data()), raw.size());
    } else {
        in = media_item_input(item, false);
    }
    clair_vision::media validated;
    if (!clair_vision::validate_document(in, validated, error, code)) {
        ++t.failures;
        t.out << t.indent() << "VALIDATE DOCUMENT FAILED (" << source << "): " << error
              << " [" << code << "]\n";
        return;
    }
    out.documents.push_back(std::move(validated));
}

// Build validated media from a boundary case request.json.
fixture_media load_case_media(testing & t, const std::string & root,
                              const std::string & case_name_str) {
    const json request =
        json::parse(read_file((root + "/cases/" + case_name_str + "/request.json").c_str()));
    fixture_media out;
    const char * fields[2] = {"images", "documents"};
    for (int kind = 0; kind < 2; ++kind) {
        if (!request.contains(fields[kind]) || !request.at(fields[kind]).is_array()) {
            continue;
        }
        const json & list = request.at(fields[kind]);
        for (size_t i = 0; i < list.size(); ++i) {
            validate_into(t, root, case_name_str + "[" + std::to_string(i) + "]", list.at(i),
                          kind == 0, out);
        }
    }
    return out;
}

// Build media per a marker case's "media" spec ({images_from, documents_from}
// with {case, indices}).
fixture_media build_media_spec(testing & t, const std::string & root, const json & media) {
    fixture_media out;
    const char * spec_keys[2] = {"images_from", "documents_from"};
    for (int kind = 0; kind < 2; ++kind) {
        if (!media.contains(spec_keys[kind]) || !media.at(spec_keys[kind]).is_object()) {
            continue;
        }
        const json & spec = media.at(spec_keys[kind]);
        const std::string source_case = spec.at("case").get<std::string>();
        const json request =
            json::parse(read_file((root + "/cases/" + source_case + "/request.json").c_str()));
        const char * field = kind == 0 ? "images" : "documents";
        const json & indices = spec.at("indices");
        for (size_t k = 0; k < indices.size(); ++k) {
            const size_t index = (size_t) indices.at(k).get<int>();
            validate_into(t, root, source_case + "[" + std::to_string(index) + "]",
                          request.at(field).at(index), kind == 0, out);
        }
    }
    return out;
}

sem::prepared_set run_prepare(testing & t, const fixture_media & media) {
    // prepare_input carries reference members - aggregate-init only.
    const sem::prepare_input in{media.images, media.documents};
    sem::prepared_set out;
    std::string error;
    ++t.assertions;
    if (!sem::prepare(in, out, error)) {
        ++t.failures;
        t.out << t.indent() << "PREPARE FAILED: " << error << "\n";
    }
    return out;
}

std::vector<sem::image_grid> grids_from_json(const json & grids) {
    std::vector<sem::image_grid> out;
    out.reserve(grids.size());
    for (size_t i = 0; i < grids.size(); ++i) {
        out.push_back(sem::image_grid{(int64_t) grids.at(i).at("grid_h").get<int>(),
                                      (int64_t) grids.at(i).at("grid_w").get<int>(),
                                      (int64_t) grids.at(i).at("tokens").get<int>()});
    }
    return out;
}

void check_grids(testing & t, const std::string & name, const std::vector<sem::image_grid> & got,
                 const json & want) {
    ++t.assertions;
    if (got.size() != want.size()) {
        ++t.failures;
        t.out << t.indent() << "GRID COUNT MISMATCH : " << name << " (got " << got.size()
              << ", want " << want.size() << ")\n";
        return;
    }
    for (size_t i = 0; i < got.size(); ++i) {
        if (got[i].grid_h != (int64_t) want.at(i).at("grid_h").get<int>() ||
            got[i].grid_w != (int64_t) want.at(i).at("grid_w").get<int>() ||
            got[i].tokens != (int64_t) want.at(i).at("tokens").get<int>()) {
            ++t.failures;
            t.out << t.indent() << "GRID MISMATCH : " << name << "[" << i << "] got ("
                  << got[i].grid_h << "," << got[i].grid_w << ")=" << got[i].tokens << " want ("
                  << want.at(i).at("grid_h").get<int>() << "," << want.at(i).at("grid_w").get<int>()
                  << ")=" << want.at(i).at("tokens").get<int>() << "\n";
        }
    }
}

size_t count_pad(const std::string & s) {
    const std::string pad(sem::image_pad_token);
    size_t count = 0;
    for (size_t pos = s.find(pad); pos != std::string::npos; pos = s.find(pad, pos + pad.size())) {
        ++count;
    }
    return count;
}

// ---- sections -------------------------------------------------------------

void test_template_section(testing & t, const json & goldens) {
    const json & tpl = goldens.at("sections").at("template");
    const json & images = tpl.at("images");
    for (const auto & [n, entry] : images.items()) {
        const std::string header = entry.at("header").get<std::string>();
        const size_t offset = sem::media_vision_boundary(header);
        t.assert_equal("template n=" + n + " boundary offset",
                       (size_t) entry.at("boundary_offset").get<int>(), offset);
        // render invariant the construction depends on: nothing after the
        // last terminator (the marker follows the final vision block).
        check_str(t, "template n=" + n + " tail after boundary", header.substr(offset), "");
    }
    const json & error_case = tpl.at("error_case");
    check_raises(t, error_case.at("name").get<std::string>(), error_case.at("error"), [&] {
        sem::media_vision_boundary(error_case.at("header").get<std::string>());
    });
}

void test_grid_rule_section(testing & t, const json & goldens) {
    const json & section = goldens.at("sections").at("grid_rule");
    const json & cases = section.at("cases");
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        const std::string name = case_name(c, k, "grid_rule");
        const sem::image_grid g = sem::smart_resize_grid((int64_t) c.at("height").get<int>(),
                                                         (int64_t) c.at("width").get<int>());
        t.assert_equal(name + " grid_h", (int64_t) c.at("grid_h").get<int>(), g.grid_h);
        t.assert_equal(name + " grid_w", (int64_t) c.at("grid_w").get<int>(), g.grid_w);
        t.assert_equal(name + " tokens", (int64_t) c.at("tokens").get<int>(), g.tokens);
    }
    const json & errors = section.at("errors");
    for (size_t k = 0; k < errors.size(); ++k) {
        const json & c = errors.at(k);
        const int64_t h = (int64_t) c.at("height").get<int>();
        const int64_t w = (int64_t) c.at("width").get<int>();
        check_raises(t, "grid_rule error " + std::to_string(h) + "x" + std::to_string(w),
                     c.at("error"), [&] { sem::smart_resize_grid(h, w); });
    }
}

void test_raster_section(testing & t, const json & goldens, const std::string & root) {
    const json & cases = goldens.at("sections").at("raster").at("cases");
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        const std::string name = case_name(c, k, "raster");
        const fixture_media media = load_case_media(t, root, c.at("name").get<std::string>());
        const sem::prepared_set prepared = run_prepare(t, media);
        const size_t want_images = c.at("images").size();
        const size_t want_pages = c.at("pages").size();
        ++t.assertions;
        if (prepared.images.size() != want_images + want_pages) {
            ++t.failures;
            t.out << t.indent() << "RASTER COUNT MISMATCH : " << name << " (got "
                  << prepared.images.size() << ", want " << (want_images + want_pages) << ")\n";
            continue;
        }
        for (size_t i = 0; i < prepared.images.size(); ++i) {
            const json & want =
                i < want_images ? c.at("images").at(i) : c.at("pages").at(i - want_images);
            ++t.assertions;
            if ((size_t) prepared.images[i].width != (size_t) want.at("w").get<int>() ||
                (size_t) prepared.images[i].height != (size_t) want.at("h").get<int>()) {
                ++t.failures;
                t.out << t.indent() << "RASTER DIM MISMATCH : " << name << "[" << i << "] got ("
                      << prepared.images[i].width << "," << prepared.images[i].height << ") want ("
                      << want.at("w").get<int>() << "," << want.at("h").get<int>() << ")\n";
            }
        }
    }
}

void test_marker_section(testing & t, const json & goldens, const std::string & root) {
    const json & section = goldens.at("sections").at("marker");
    const json & template_section = goldens.at("sections").at("template");
    const json & cases = section.at("cases");
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        const std::string name = case_name(c, k, "marker");
        const fixture_media media = build_media_spec(t, root, c.at("media"));
        const sem::prepared_set prepared = run_prepare(t, media);
        const std::vector<sem::image_grid> grids = sem::prepared_grids(prepared);
        check_grids(t, name + " grids", grids, c.at("grids"));

        const json & tpl_entry = template_section.at("images")
                                          .at(std::to_string(c.at("n_images").get<int>()));
        const std::string header = tpl_entry.at("header").get<std::string>();
        const std::string footer = tpl_entry.at("footer").get<std::string>();

        const size_t boundary = sem::media_vision_boundary(header);
        t.assert_equal(name + " boundary offset",
                       (size_t) c.at("expected").at("boundary_offset").get<int>(), boundary);

        const std::string prefix = sem::media_prefix_text(header, grids);
        check_str(t, name + " prefix_text", prefix,
                  c.at("expected").at("prefix_text").get<std::string>());

        // tails: record = {"fields": <fields>} (backend.py:616 reads
        // record["fields"]); the engine takes record + fields + state +
        // template parts (server-extraction-media.h contract).
        const std::string record_text = R"({"fields":)" + c.at("fields").dump_safe() + "}";
        const json record = json::parse(record_text);
        const sem::media_tail_context ctx{record,  c.at("fields"),
                                          c.at("state").get<std::string>(), header, footer};
        const std::vector<sem::media_tail> tails = sem::media_tail_texts(ctx);
        const json & want_tails = c.at("expected").at("tails");
        ++t.assertions;
        if (tails.size() != want_tails.size()) {
            ++t.failures;
            t.out << t.indent() << "TAIL COUNT MISMATCH : " << name << " (got " << tails.size()
                  << ", want " << want_tails.size() << ")\n";
        } else {
            for (size_t i = 0; i < tails.size(); ++i) {
                check_str(t, name + " tail[" + std::to_string(i) + "] name", tails[i].name,
                          want_tails.at(i).at("name").get<std::string>());
                check_str(t, name + " tail[" + std::to_string(i) + "] text", tails[i].tail_text,
                          want_tails.at(i).at("tail_text").get<std::string>());
            }
        }

        // state variants (backend.py:690-727): text_header from the text-
        // variant render; NO rstrip on this branch.
        const std::string text_header =
            template_section.at("text_variant").at("header").get<std::string>();
        const std::vector<sem::media_state_variant> variants =
            sem::media_state_variant_tasks(record, c.at("fields"), text_header);
        const json & want_variants = c.at("expected").at("variants");
        ++t.assertions;
        if (variants.size() != want_variants.size()) {
            ++t.failures;
            t.out << t.indent() << "VARIANT COUNT MISMATCH : " << name << " (got " << variants.size()
                  << ", want " << want_variants.size() << ")\n";
        } else {
            for (size_t i = 0; i < variants.size(); ++i) {
                check_str(t, name + " variant[" + std::to_string(i) + "] name", variants[i].name,
                          want_variants.at(i).at("name").get<std::string>());
                check_str(t, name + " variant[" + std::to_string(i) + "] text", variants[i].task_text,
                          want_variants.at(i).at("task_text").get<std::string>());
            }
        }
    }

    // prefix surplus: more pad occurrences than prepared grids - the
    // reference's StopIteration domain.
    const json & error_case = section.at("error_case");
    const json & tpl_entry = template_section.at("images")
                                      .at(std::to_string(error_case.at("header_n").get<int>()));
    std::vector<sem::image_grid> grids = grids_from_json(cases.at(0).at("grids"));
    grids.resize(error_case.at("grids").get<size_t>());
    check_raises(t, error_case.at("name").get<std::string>(), error_case.at("error"), [&] {
        sem::media_prefix_text(tpl_entry.at("header").get<std::string>(), grids);
    });
}

void test_usage_section(testing & t, const json & goldens, const std::string & root) {
    const json & usage = goldens.at("sections").at("usage");
    const json & marker_cases = goldens.at("sections").at("marker").at("cases");
    const json & template_section = goldens.at("sections").at("template");
    for (size_t k = 0; k < usage.at("cases").size(); ++k) {
        const json & c = usage.at("cases").at(k);
        if (!c.contains("scope") || c.at("scope").get<std::string>() != "pin") {
            continue; // informational notes only
        }
        const std::string name = c.at("case").get<std::string>();
        const json * marker = nullptr;
        for (size_t i = 0; i < marker_cases.size(); ++i) {
            if (marker_cases.at(i).at("name").get<std::string>() == name) {
                marker = &marker_cases.at(i);
                break;
            }
        }
        if (marker == nullptr) {
            ++t.failures;
            t.out << t.indent() << "USAGE CASE WITHOUT MARKER: " << name << "\n";
            continue;
        }
        const fixture_media media = build_media_spec(t, root, marker->at("media"));
        const sem::prepared_set prepared = run_prepare(t, media);
        const std::vector<sem::image_grid> grids = sem::prepared_grids(prepared);
        const json & tpl_entry = template_section.at("images")
                                          .at(std::to_string(marker->at("n_images").get<int>()));
        const std::string prefix =
            sem::media_prefix_text(tpl_entry.at("header").get<std::string>(), grids);
        const size_t pads = count_pad(prefix);
        const int64_t want = (int64_t) c.at("image_tokens").get<int>();
        ++t.assertions;
        if ((int64_t) pads != want) {
            ++t.failures;
            t.out << t.indent() << "IMAGE TOKENS MISMATCH : " << name << " (prefix pad count "
                  << pads << ", pin " << want << ")\n";
        }
        // per-item consistency: grids == per_item_tokens, sum == pin
        const json & per_item = c.at("per_item_tokens");
        const json & want_grids = marker->at("grids");
        ++t.assertions;
        if (grids.size() != per_item.size() || grids.size() != want_grids.size()) {
            ++t.failures;
            t.out << t.indent() << "PER-ITEM SIZE MISMATCH : " << name << " (grids "
                  << grids.size() << ", per_item " << per_item.size() << ", golden grids "
                  << want_grids.size() << ")\n";
        } else {
            int64_t sum = 0;
            for (size_t i = 0; i < grids.size(); ++i) {
                if (grids[i].tokens != (int64_t) per_item.at(i).get<int>() ||
                    grids[i].grid_h != (int64_t) want_grids.at(i).at("grid_h").get<int>() ||
                    grids[i].grid_w != (int64_t) want_grids.at(i).at("grid_w").get<int>()) {
                    ++t.failures;
                    t.out << t.indent() << "PER-ITEM MISMATCH : " << name << "[" << i << "] (tokens "
                          << grids[i].tokens << " vs " << per_item.at(i).get<int>() << ")\n";
                }
                sum += (int64_t) per_item.at(i).get<int>();
            }
            t.assert_equal(name + " per-item sum == pin", want, sum);
        }
    }
}

}  // namespace

int main(int argc, char ** argv) {
    testing t;

    const char * verbose = std::getenv("LLAMA_TEST_VERBOSE");
    if (verbose) {
        t.verbose = std::string(verbose) == "1";
    }

    if (argc < 2) {
        std::cerr << "usage: test-server-extraction-media <goldens.json> [filter-regex]\n"
                  << "goldens: tests/goldens/server-extraction-media.json "
                     "(regenerate: tests/heuristics/gen_server_extraction_media.py)\n";
        return 2;
    }
    if (argc > 2) {
        t.set_filter(argv[2]);
    }

    const std::string goldens_path = argv[1];
    const json goldens = json::parse(read_file(goldens_path.c_str()));
    const std::string root = fixture_root(goldens_path);

    t.test("template",
           [&](testing &) { test_template_section(t, goldens); });
    t.test("grid_rule",
           [&](testing &) { test_grid_rule_section(t, goldens); });
    t.test("raster",
           [&](testing &) { test_raster_section(t, goldens, root); });
    t.test("marker",
           [&](testing &) { test_marker_section(t, goldens, root); });
    t.test("usage",
           [&](testing &) { test_usage_section(t, goldens, root); });

    return t.summary();
}