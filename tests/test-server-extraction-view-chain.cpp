// S5 view-chain golden replay: the plan-assembly view surface of
// plan_request (tools/server/server-integration.{h,cpp}) against the
// reference-recorded battery.
//
// Regenerate the golden:
//   python3 tests/heuristics/gen_server_extraction_view_chain.py \
//       --ref <clairic repo root>
// writes tests/goldens/server-extraction-view-chain.json. The oracle is
// the REAL clairic_runtime backend (base ClairicFlashModel; the tensor/
// token boundaries faked - see the generator header). Every case rebuilds
// the chain_plan from the golden's request body via plan_request and
// deep-compares the projected surface.
//
// The surface under test is the S3c view association (plan file
// the paladin design): the child encodes' rasters ride the
// payload-slot handles (the adapter stamp, server-integration.cpp:1741-
// 1760; the rebuild resolution, :2151-2187) and project onto
// chain_plan::task_view_images - index-aligned with tasks. The golden
// compares, per case:
//   - task_names / task_has_media (the record's _ar_tasks triples: the
//     payload slot null <=> the oracle's None payload; the state-variant
//     skip path rides it);
//   - has_head (the typed head readout: the compute field);
//   - answer_fields (the body-order (name, type) domain);
//   - record: the whitelist - fields, _meta, _ar_constraints (the
//     {"json_schema": "<dump>"} strings canonicalised on both sides: the
//     schema CONTENT is the contract, its serialization is not - the
//     reference dumps via json.dumps, paladin via common_json),
//     _ar_source (null under media / true text-only with tasks -
//     server-integration.cpp:1647-1649), _ar_sources (sorted keys),
//     _list_source_bounds, _source_row_names, _source_row_inputs,
//     _source_row_gates, _first_item_list_gating;
//   - task_view: task name -> [{width, height, sha256(pixels)}] (last
//     wins on duplicate names - the generator's map semantics);
//   - originals: the pre-focus raster dims (the view-chain fidelity
//     surface).
//
// EXCLUDED (the generator's exclusion list, meta): task ids / prefixes /
// tails / eos (the media battery pins the template + grid + usage
// surface); the salt surface (_cache_salt / _ar_task_salts /
// _ar_media_groups - the salt deviation); predictions /
// forecasts; record["input"] (the chat-template surface); task_view_grids
// (the grid rule is pinned by the media battery).
//
// The context initializes from the vocabulary-only GGUF (argv[2]:
// models/ggml-vocab-clairic.gguf): init() takes the vocab and the chat
// template from the GGUF metadata (the template rides
// tokenizer.chat_template - server-extraction.cpp:510). date_role_guidance
// stays false (n_embd is absent from a vocab-only load -
// server-extraction.cpp:513: n_embd == 4096) and the battery carries no
// date fields - the guidance suffix (server-integration.cpp:1102-1115)
// cannot fire. The integration battery covers the date path.
//
// JSON comparisons are type-strict (the pattern:
// test-server-extraction-integration.cpp): Python int vs float
// distinctions are part of the contract; object key order is not (the
// generator emits json.dumps insertion order; common_json keeps
// insertion order, strict_eq compares objects order-free).
//
// usage: test-server-extraction-view-chain <goldens.json> <vocab.gguf> [filter-regex]

#include "testing.h"

#include "server-integration.h"

#include "hash/hash.h"  // hash_sha256_hex (vendor/hash/hash.h:14)

#include "llama.h"      // the vocab-only load (test-generative-decode precedent)

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using json = common_json;

namespace {

std::string read_file(const char * path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        std::cerr << "test-server-extraction-view-chain: cannot open goldens: "
                  << path << "\n";
        std::exit(2);
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

std::string clip(const std::string & s, size_t max_len = 120) {
    return s.size() <= max_len ? s : s.substr(0, max_len) + "...(" + std::to_string(s.size()) + " bytes)";
}

std::string case_name(const json & c, size_t k) {
    std::string name = "view_chain[" + std::to_string(k) + "] ";
    if (c.contains("name") && c.at("name").is_string()) {
        return name + c.at("name").get<std::string>();
    }
    return name + clip(c.dump_safe(), 60);
}

// == folds int/float via numeric promotion; Python's json distinguishes 14
// from 14.0 (the integration precedent, test-server-extraction-integration.cpp).
bool strict_eq(const json & a, const json & b) {
    if (a.is_null() != b.is_null() || a.is_boolean() != b.is_boolean() ||
        a.is_string() != b.is_string() || a.is_object() != b.is_object() ||
        a.is_array() != b.is_array()) {
        return false;
    }
    if (a.is_number()) {
        if (!b.is_number() || a.is_number_integer() != b.is_number_integer() ||
            a.is_number_float() != b.is_number_float()) {
            return false;
        }
    }
    if (a.is_object()) {
        if (a.size() != b.size()) {
            return false;
        }
        for (const auto & [key, val] : a.items()) {
            if (!b.contains(key) || !strict_eq(val, b.at(key))) {
                return false;
            }
        }
        return true;
    }
    if (a.is_array()) {
        if (a.size() != b.size()) {
            return false;
        }
        for (size_t i = 0; i < a.size(); ++i) {
            if (!strict_eq(a.at(i), b.at(i))) {
                return false;
            }
        }
        return true;
    }
    return a == b;
}

void check_eq(testing & t, const std::string & name, const json & got,
              const json & want) {
    ++t.assertions;
    if (strict_eq(got, want)) {
        return;
    }
    ++t.failures;
    t.out << t.indent() << "JSON MISMATCH : " << name << "\n";
    t.out << t.indent() << "  got :  " << clip(got.dump_safe(), 400) << "\n";
    t.out << t.indent() << "  want:  " << clip(want.dump_safe(), 400) << "\n";
}

// The _ar_constraints surface: grammar objects ride verbatim; the
// {"json_schema": "<dump>"} strings are parsed on both sides so the
// comparison is structural (the reference dumps via json.dumps, paladin
// via common_json - the serialization is not the contract).
json canonical_constraints(const json & constraints) {
    json out = json::object();
    for (const auto & entry : constraints.items()) {
        const json & value = entry.v;
        if (value.is_object() && value.contains("json_schema")
                && value.at("json_schema").is_string()) {
            out[entry.k] =
                json::parse(value.at("json_schema").get<std::string>());
        } else {
            out[entry.k] = value;
        }
    }
    return out;
}

// The view flags of the golden's "flags" object -> the plan_request
// input (server-integration.h:235-244).
server_integration::view_flags flags_from_json(const json & flags) {
    server_integration::view_flags out;
    auto read_bool = [&flags](const char * key, bool & dst) {
        if (flags.contains(key) && flags.at(key).is_boolean()) {
            dst = flags.at(key).get<bool>();
        }
    };
    read_bool("identifier_view", out.identifier_view);
    read_bool("party_name_view", out.party_name_view);
    read_bool("physical_row_view", out.physical_row_view);
    read_bool("identifier_spelling_disabled", out.identifier_spelling_disabled);
    read_bool("po_detail_view", out.po_detail_view);
    read_bool("pdf_spelling_view", out.pdf_spelling_view);
    if (flags.contains("image_view_key") && flags.at("image_view_key").is_string()) {
        out.image_view_key = flags.at("image_view_key").get<std::string>();
    }
    return out;
}

// The projected surface (the generator's project_case shape).
json project_plan(const server_integration::chain_plan & plan) {
    json got = json::object();

    // task_names / task_has_media: the record's _ar_tasks triples
    // ([name, ids, payload], server-executor.h:373) - index-aligned with
    // plan.tasks; the payload slot null <=> the oracle's None payload.
    const json & ar_tasks = plan.record.at("_ar_tasks");
    json names = json::array();
    json has_media = json::array();
    for (size_t i = 0; i < plan.tasks.size(); ++i) {
        names.push_back(json(plan.tasks.at(i).name));
        has_media.push_back(json(!ar_tasks.at(i).at(2).is_null()));
    }
    got["task_names"] = std::move(names);
    got["task_has_media"] = std::move(has_media);

    got["has_head"] = json(plan.has_head);

    // the body-order answer domain (evolution (h)).
    json answer_fields = json::array();
    for (const auto & field : plan.answer_fields) {
        json row = json::array();
        row.push_back(json(field.first));
        row.push_back(json(field.second));
        answer_fields.push_back(std::move(row));
    }
    got["answer_fields"] = std::move(answer_fields);

    // the record whitelist.
    const json & src = plan.record;
    json record = json::object();
    record["fields"] = src.at("fields");
    record["_meta"] = src.at("_meta");
    record["_ar_constraints"] = canonical_constraints(src.at("_ar_constraints"));
    record["_ar_source"] = src.at("_ar_source");
    std::vector<std::string> source_keys;
    for (const auto & entry : src.at("_ar_sources").items()) {
        source_keys.push_back(entry.k);
    }
    std::sort(source_keys.begin(), source_keys.end());
    json keys = json::array();
    for (const std::string & key : source_keys) {
        keys.push_back(json(key));
    }
    record["_ar_sources_keys"] = std::move(keys);
    for (const char * key : {"_list_source_bounds", "_source_row_names",
                             "_source_row_inputs", "_source_row_gates",
                             "_first_item_list_gating"}) {
        record[key] = src.contains(key) ? src.at(key) : json();
    }
    got["record"] = std::move(record);

    // task_view: name -> [{width, height, sha256(pixels)}]; the rebuild
    // leaves the unassociated tasks' vectors empty. Last wins on
    // duplicate names (the generator's map semantics).
    json task_view = json::object();
    for (size_t i = 0; i < plan.tasks.size(); ++i) {
        if (i >= plan.task_view_images.size()) {
            break;
        }
        const std::vector<clair_vision::rgb_bitmap> & rasters =
            plan.task_view_images.at(i);
        if (rasters.empty()) {
            continue;
        }
        json entries = json::array();
        for (const clair_vision::rgb_bitmap & raster : rasters) {
            json entry = json::object();
            entry["width"] = json(raster.width);
            entry["height"] = json(raster.height);
            entry["sha256"] = json(
                hash_sha256_hex(raster.pixels.data(), raster.pixels.size()));
            entries.push_back(std::move(entry));
        }
        task_view[plan.tasks.at(i).name] = std::move(entries);
    }
    got["task_view"] = std::move(task_view);

    // the pre-focus originals.
    json originals = json::array();
    for (const clair_vision::rgb_bitmap & image : plan.media_original_images) {
        json entry = json::object();
        entry["width"] = json(image.width);
        entry["height"] = json(image.height);
        originals.push_back(std::move(entry));
    }
    got["originals"] = std::move(originals);

    return got;
}

void test_case(testing & t, const json & goldens,
               const server_extraction_context & ctx, size_t k) {
    const json & c = goldens.at("cases").at(k);
    const std::string name = case_name(c, k);
    t.test(name, [&](testing &) {
        const json & body = c.at("body");
        const json & expected = c.at("expected");
        const server_integration::view_flags flags =
            flags_from_json(c.contains("flags") ? c.at("flags") : json::object());

        const server_integration::chain_plan plan =
            server_integration::plan_request(body, ctx, flags);
        const json got = project_plan(plan);

        for (const char * key : {"task_names", "task_has_media", "has_head",
                                 "answer_fields", "task_view", "originals"}) {
            check_eq(t, name + " " + key, got.at(key), expected.at(key));
        }
        // the record: per-key comparison for clean failure output; the
        // constraints canonicalise on both sides.
        const json & want_record = expected.at("record");
        const json got_record = got.at("record");
        check_eq(t, name + " record.fields", got_record.at("fields"),
                 want_record.at("fields"));
        check_eq(t, name + " record._meta", got_record.at("_meta"),
                 want_record.at("_meta"));
        check_eq(t, name + " record._ar_constraints",
                 canonical_constraints(got_record.at("_ar_constraints")),
                 canonical_constraints(want_record.at("_ar_constraints")));
        check_eq(t, name + " record._ar_source", got_record.at("_ar_source"),
                 want_record.at("_ar_source"));
        check_eq(t, name + " record._ar_sources_keys",
                 got_record.at("_ar_sources_keys"),
                 want_record.at("_ar_sources_keys"));
        for (const char * key : {"_list_source_bounds", "_source_row_names",
                                 "_source_row_inputs", "_source_row_gates",
                                 "_first_item_list_gating"}) {
            check_eq(t, name + std::string(" record.") + key,
                     got_record.at(key), want_record.at(key));
        }
    });
}

} // namespace

int main(int argc, char ** argv) {
    testing t;

    const char * verbose = getenv("LLAMA_TEST_VERBOSE");
    if (verbose) {
        t.verbose = std::string(verbose) == "1";
    }

    if (argc < 3) {
        std::cerr << "usage: test-server-extraction-view-chain <goldens.json> <vocab.gguf> [filter-regex]\n"
                  << "goldens: tests/goldens/server-extraction-view-chain.json "
                     "(regenerate: tests/heuristics/gen_server_extraction_view_chain.py)\n"
                  << "vocab:   models/ggml-vocab-clairic.gguf (clairic architecture)\n";
        return 2;
    }
    if (argc > 3) {
        t.set_filter(argv[3]);
    }

    const json goldens = json::parse(read_file(argv[1]));

    llama_backend_init();

    // vocab-only model load (test-generative-decode precedent): plan_request
    // needs the vocab (the task ids) and the chat template (the header/
    // footer render) - both ride the GGUF metadata, no model weights.
    llama_model_params mparams = llama_model_default_params();
    mparams.vocab_only = true;
    llama_model * model = llama_model_load_from_file(argv[2], mparams);
    if (model == nullptr) {
        std::cerr << "test-server-extraction-view-chain: failed to load vocab '"
                  << argv[2] << "'\n";
        return 2;
    }

    server_extraction_context ctx;
    ctx.init(model);
    if (!ctx.supported) {
        std::cerr << "test-server-extraction-view-chain: the vocab GGUF carries no "
                     "clairic extraction head\n";
        llama_model_free(model);
        return 2;
    }

    const json & cases = goldens.at("cases");
    for (size_t k = 0; k < cases.size(); ++k) {
        test_case(t, goldens, ctx, k);
    }

    llama_model_free(model);

    return t.summary();
}