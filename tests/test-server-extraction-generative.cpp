// G3 phase-1 golden replay: the GEN-1 ar.py scalar/record surface
// (tools/server/server-ar-schema.{h,cpp}) + the GEN-2a routing/task-
// descriptor surface (tools/server/server-extraction-generative.{h,cpp}).
//
// Replays the battery recorded by the Python reference oracle:
//   python3 tests/heuristics/gen_server_extraction_generative.py --ref <clairic_runtime dir>
// writes tests/goldens/server-extraction-generative.json (normalize_number /
// names / complete_spec / instruction / typed_record branch matrices + the
// seeded fuzz grid); every case here deep-compares port output against the
// recorded reference output. JSON comparisons are type-strict (Python int vs
// float distinctions the == operator would otherwise fold - the
// normalize_number int/double split is part of the contract; pattern:
// test-server-executor.cpp). Error cases carry the reference exception type
// and the exact reference message: ValueError -> std::invalid_argument,
// TypeError -> std::logic_error (the shared convention documented in
// server-ar-schema.h). Object key order is not asserted here (strict_eq is
// order-free by convention); the typed_record wire-order contract is
// covered by the GEN-3 assembly battery.
//
// GEN-2a sections (server-extraction-generative): the reference's encode()
// is method-internal (it owns the tokenizer), so the generator replicates
// the ~15-line assembly loop with placeholder template parts - the golden
// pins the assembly AROUND the caller-owned header/footer (backend.py:740-
// 760); caps/score replicate one dispatch line each over direct-oracle
// imports (backend.py:997-1000 / :962-967); the applies gate and the
// fallback-grammar dumps are direct oracle expressions.
//
// GEN-4 section (stage runners): the three executor-activation runners
// (make_null_recovery_runner / make_row_omission_runner /
// make_identifier_fallback_runner) replayed over SCRIPTED decode seams -
// the golden replicates backend.py:957-1065 + :1123-1158 (surgery, cap/
// grammar/stop/score, assembly gating, guards, requery envelope) with the
// decode scripted per fixture (the reference's decode is model-bound; the
// decode entry itself is battery-verified with the model smoke).
//
// usage: test-server-extraction-generative <goldens.json> [filter-regex]

#include "testing.h"

#include "server-ar-schema.h"

#include "server-extraction-generative.h"

#include "server-grounding.h"  // Source (evidence/provenance) for the GEN-3 assembly section

#include <cstdlib>
#include <functional>
#include <fstream>
#include <iostream>
#include <map>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>

using json = common_json;

namespace {

std::string read_file(const char * path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        std::cerr << "test-server-extraction-generative: cannot open goldens: " << path << "\n";
        std::exit(2);
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

std::string clip(const std::string & s, size_t max_len = 60) {
    return s.size() <= max_len ? s : s.substr(0, max_len) + "...";
}

std::string case_name(const json & c, size_t k, const char * section) {
    std::string name = std::string(section) + "[" + std::to_string(k) + "] ";
    if (c.contains("name") && c.at("name").is_string()) {
        return name + c.at("name").get<std::string>();
    }
    return name + clip(c.dump_safe(), 60);
}

// Type-strict deep equality (pattern: test-server-executor.cpp): common_json's
// == folds int/float via numeric promotion; Python's json distinguishes 14
// from 14.0, and the normalize_number int (decimals == 0) vs double split is
// part of the reference contract.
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

// Error-path assertion: the call must throw the recorded reference
// exception. Type map (server-ar-schema.h convention): ValueError ->
// std::invalid_argument with the exact message; TypeError -> std::logic_error.
// invalid_argument derives from logic_error, so it is caught first.
void check_raises(testing & t, const std::string & name, const json & c,
                  const std::function<void()> & call) {
    ++t.assertions;
    const std::string want_type = c.at("error").at("type").get<std::string>();
    const std::string want_msg = c.at("error").at("message").get<std::string>();
    std::string got_desc = "no exception";
    bool ok = false;
    try {
        call();
    } catch (const std::invalid_argument & e) {
        got_desc = std::string("invalid_argument: ") + e.what();
        ok = want_type == "ValueError" && std::string(e.what()) == want_msg;
    } catch (const std::logic_error & e) {
        got_desc = std::string("logic_error: ") + e.what();
        ok = want_type == "TypeError" && std::string(e.what()) == want_msg;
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

// normalize_number / fuzz_normalize sections: {"value", "spec", "expected"|"error"}.
void test_normalize_section(testing & t, const json & goldens, const char * section) {
    const json & cases = goldens.at("sections").at(section);
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        const std::string name = case_name(c, k, section);
        if (c.contains("error")) {
            check_raises(t, name, c,
                         [&] { (void)ar_normalize_number(c.at("value"), c.at("spec")); });
            continue;
        }
        check_eq(t, name, ar_normalize_number(c.at("value"), c.at("spec")),
                 c.at("expected"));
    }
}

// names section: {"record", "expected": [str, ...]}.
void test_names_section(testing & t, const json & goldens, const char * section) {
    const json & cases = goldens.at("sections").at(section);
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        const std::string name = case_name(c, k, section);
        json got = json::array();
        for (const std::string & n : ar_names(c.at("record"))) {
            got.push_back(n);
        }
        check_eq(t, name, got, c.at("expected"));
    }
}

// complete_spec section: {"record", "name", "expected"|"error"}.
void test_complete_spec_section(testing & t, const json & goldens, const char * section) {
    const json & cases = goldens.at("sections").at(section);
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        const std::string name = case_name(c, k, section);
        const std::string fname = c.at("name").get<std::string>();
        if (c.contains("error")) {
            check_raises(t, name, c,
                         [&] { (void)ar_complete_spec(c.at("record"), fname); });
            continue;
        }
        check_eq(t, name, ar_complete_spec(c.at("record"), fname), c.at("expected"));
    }
}

// instruction section: {"record", "name", "compact_lists", "expected": str|"error"}.
void test_instruction_section(testing & t, const json & goldens, const char * section) {
    const json & cases = goldens.at("sections").at(section);
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        const std::string name = case_name(c, k, section);
        const std::string fname = c.at("name").get<std::string>();
        const bool compact = c.at("compact_lists").get<bool>();
        if (c.contains("error")) {
            check_raises(t, name, c,
                         [&] { (void)ar_instruction(c.at("record"), fname, compact); });
            continue;
        }
        ++t.assertions;
        const std::string got = ar_instruction(c.at("record"), fname, compact);
        const std::string want = c.at("expected").get<std::string>();
        if (got != want) {
            ++t.failures;
            t.out << t.indent() << "STRING MISMATCH : " << name << "\n";
            t.out << t.indent() << "  got :  " << clip(got, 400) << "\n";
            t.out << t.indent() << "  want:  " << clip(want, 400) << "\n";
        }
    }
}

// typed_record section: {"record", "expected": obj|null|"error"}; the
// reference's None is std::nullopt.
void test_typed_record_section(testing & t, const json & goldens, const char * section) {
    const json & cases = goldens.at("sections").at(section);
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        const std::string name = case_name(c, k, section);
        if (c.contains("error")) {
            check_raises(t, name, c, [&] { (void)ar_typed_record(c.at("record")); });
            continue;
        }
        ++t.assertions;
        const std::optional<json> got = ar_typed_record(c.at("record"));
        const json & want = c.at("expected");
        if (want.is_null()) {
            if (got.has_value()) {
                ++t.failures;
                t.out << t.indent() << "JSON MISMATCH : " << name << "\n";
                t.out << t.indent() << "  got :  " << clip(got->dump_safe(), 400) << "\n";
                t.out << t.indent() << "  want:  null\n";
            }
            continue;
        }
        if (!got.has_value() || !strict_eq(*got, want)) {
            ++t.failures;
            t.out << t.indent() << "JSON MISMATCH : " << name << "\n";
            t.out << t.indent() << "  got :  "
                  << clip(got.has_value() ? got->dump_safe() : std::string("null"), 400)
                  << "\n";
            t.out << t.indent() << "  want:  " << clip(want.dump_safe(), 400) << "\n";
        }
    }
}

// ---- GEN-2a sections (server-extraction-generative.{h,cpp}) ----

// Descriptor builder shared by the routing sections: ar_route_tasks -> the
// golden's field-by-field array (name/prompt_prefix/prompt_source/
// prompt_suffix/grammar/inventory/stop_tokens).
json route_descriptors(
    const json & record,
    const server_extraction_generative::ar_routing_context & ctx,
    const server_extraction_generative::ar_constraint_provider * provider) {
    const std::vector<server_extraction_generative::ar_task> tasks =
        server_extraction_generative::ar_route_tasks(record, ctx, provider);
    json got = json::array();
    for (const server_extraction_generative::ar_task & task : tasks) {
        json row = json::object();
        row["name"] = task.name;
        row["prompt_prefix"] = task.prompt_prefix;
        row["prompt_source"] = task.prompt_source;
        row["prompt_suffix"] = task.prompt_suffix;
        row["grammar"] = task.grammar;
        row["inventory"] = task.inventory;
        json stops = json::array();
        for (const std::string & stop : task.stop_tokens) {
            stops.push_back(stop);
        }
        row["stop_tokens"] = stops;
        got.push_back(row);
    }
    return got;
}

// task_routing section: {"record", "state", "header", "footer",
// "expected": [descriptor, ...]}. Descriptors compare field-by-field as a
// JSON array (name/prompt_prefix/prompt_source/prompt_suffix/grammar/
// inventory/stop_tokens); the reference's KeyError crash domains are
// skipped by the generator (never recorded), so the error branch below
// only fires on generator-recorded TypeErrors (e.g. instruction port
// throws).
void test_task_routing_section(testing & t, const json & goldens, const char * section) {
    const json & cases = goldens.at("sections").at(section);
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        const std::string name = case_name(c, k, section);
        server_extraction_generative::ar_routing_context ctx;
        ctx.state = c.at("state").get<std::string>();
        ctx.header_text = c.at("header").get<std::string>();
        ctx.footer_text = c.at("footer").get<std::string>();
        const auto route = [&] {
            return route_descriptors(c.at("record"), ctx, nullptr);
        };
        if (c.contains("error")) {
            check_raises(t, name, c, [&] { (void)route(); });
            continue;
        }
        check_eq(t, name, route(), c.at("expected"));
    }
}

// provider_seam section (GEN-2b constraint seam, backend.py:790-796):
// {"record", "state", "header", "footer", "provider", "expected":
// [descriptor, ...] | "error"}. provider "sentinel": gate-true fields
// receive {"json_schema": "provider-sentinel"}, gate-false fields the
// fallback - and the provider must never be consulted for a gate-false
// field (laziness; a consulted provider would leak the sentinel into an
// expected fallback). provider "throw": a gate-true field propagates
// std::invalid_argument("provider-sentinel-threw") (check_raises maps
// invalid_argument -> ValueError, message-exact). The ordering case pins
// the two-pass crash order: a pass-1 instruction error precedes any
// pass-2 provider throw.
void test_provider_seam_section(testing & t, const json & goldens,
                                const char * section) {
    const json & cases = goldens.at("sections").at(section);
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        const std::string name = case_name(c, k, section);
        const std::string mode = c.at("provider").get<std::string>();
        json sentinel_grammar = json::object();
        sentinel_grammar["json_schema"] = "provider-sentinel";
        const server_extraction_generative::ar_constraint_provider sentinel =
            [&sentinel_grammar](const json &) { return sentinel_grammar; };
        const server_extraction_generative::ar_constraint_provider thrower =
            [](const json &) -> json {
                throw std::invalid_argument("provider-sentinel-threw");
            };
        const server_extraction_generative::ar_constraint_provider * provider =
            mode == "sentinel" ? &sentinel : &thrower;
        server_extraction_generative::ar_routing_context ctx;
        ctx.state = c.at("state").get<std::string>();
        ctx.header_text = c.at("header").get<std::string>();
        ctx.footer_text = c.at("footer").get<std::string>();
        const auto route = [&] {
            return route_descriptors(c.at("record"), ctx, provider);
        };
        if (c.contains("error")) {
            check_raises(t, name, c, [&] { (void)route(); });
            continue;
        }
        check_eq(t, name, route(), c.at("expected"));
    }
}

// caps section: {"record", "name", "prompt_len", "max_length",
// "expected": int}.
void test_caps_section(testing & t, const json & goldens, const char * section) {
    const json & cases = goldens.at("sections").at(section);
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        const std::string name = case_name(c, k, section);
        const int64_t got = server_extraction_generative::ar_cap_for(
            c.at("record"), c.at("name").get<std::string>(),
            c.at("prompt_len").get<int64_t>(), c.at("max_length").get<int64_t>());
        check_eq(t, name, json(got), c.at("expected"));
    }
}

// score_ids section: {"record", "expected": [str, ...]} - token names; the
// generator replicates backend.py:962-967 (vocab resolution is the
// caller's).
void test_score_ids_section(testing & t, const json & goldens, const char * section) {
    const json & cases = goldens.at("sections").at(section);
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        const std::string name = case_name(c, k, section);
        json got = json::array();
        for (const std::string & s :
             server_extraction_generative::ar_score_tokens(c.at("record"))) {
            got.push_back(s);
        }
        check_eq(t, name, got, c.at("expected"));
    }
}

// applies_gate section: {"spec", "expected": bool} - grounding.applies(spec,
// None); the C++ has_media=false is the reference's media-is-None.
void test_applies_gate_section(testing & t, const json & goldens, const char * section) {
    const json & cases = goldens.at("sections").at(section);
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        const std::string name = case_name(c, k, section);
        const bool got = server_extraction_generative::ar_grounding_applies(
            c.at("spec"), false);
        check_eq(t, name, json(got), c.at("expected"));
    }
}

// grammar_fallback section: {"spec", "expected": {"json_schema": str}} -
// the backend.py:795/:1006 default-separator + ensure_ascii dumps contract.
void test_grammar_fallback_section(testing & t, const json & goldens, const char * section) {
    const json & cases = goldens.at("sections").at(section);
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        const std::string name = case_name(c, k, section);
        check_eq(t, name,
                 server_extraction_generative::ar_task_grammar_fallback(c.at("spec")),
                 c.at("expected"));
    }
}

// ---- GEN-3 section (server-extraction-generative.{h,cpp}) ----

// answer_assembly section: {"name", "text", "finish_type", "matched",
// "eos_id", "completion_tokens", "output_token_logprobs",
// "first_token_logprobs", "null_token_id", "spec", "source", "evidence",
// "provenance", "excluded_token_id", "expected" | "error"}. The
// generator replicates backend.py:229-382 scalar_result (the reference's
// backend import is 3.11+-only - LiteralString; the replicate runs the
// real ar/grounding/schema oracles + jsonschema). matched null ->
// LLAMA_TOKEN_NULL parity (-1). Guards record as ValueError ->
// invalid_argument (check_raises message-exact).
void test_answer_assembly_section(testing & t, const json & goldens,
                                  const char * section) {
    const json & cases = goldens.at("sections").at(section);
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        const std::string name = case_name(c, k, section);
        server_extraction_generative::ar_answer_meta meta;
        meta.text = c.at("text").get<std::string>();
        meta.finished_by_stop =
            c.at("finish_type").get<std::string>() == "stop";
        meta.matched_stop_token =
            c.at("matched").is_null() ? -1 : c.at("matched").get<int64_t>();
        meta.eos_token_id = c.at("eos_id").get<int64_t>();
        meta.completion_tokens = c.at("completion_tokens").get<int64_t>();
        for (const json & row : c.at("output_token_logprobs")) {
            meta.output_token_logprobs.emplace_back(
                row.at(size_t{0}).get<double>(), row.at(size_t{1}).get<int64_t>());
        }
        for (const json & row : c.at("first_token_logprobs")) {
            meta.first_token_logprobs.emplace_back(
                row.at(size_t{0}).get<double>(), row.at(size_t{1}).get<int64_t>());
        }
        meta.null_token_id = c.at("null_token_id").get<int64_t>();
        server_extraction_generative::ar_answer_context ctx;
        if (c.contains("source") && !c.at("source").is_null()) {
            ctx.source = c.at("source").get<std::string>();
        }
        if (c.contains("excluded_token_id") &&
            !c.at("excluded_token_id").is_null()) {
            ctx.excluded_token_id = c.at("excluded_token_id").get<int64_t>();
        }
        std::optional<server_grounding::Source> evidence;
        if (c.contains("evidence") && !c.at("evidence").is_null()) {
            evidence.emplace(
                c.at("evidence").at("text").get<std::string>(),
                c.at("evidence").at("normalize_whitespace").get<bool>());
        }
        std::optional<server_grounding::Source> provenance;
        if (c.contains("provenance") && !c.at("provenance").is_null()) {
            provenance.emplace(
                c.at("provenance").at("text").get<std::string>(),
                c.at("provenance").at("normalize_whitespace").get<bool>());
        }
        ctx.evidence = evidence ? &*evidence : nullptr;
        ctx.provenance = provenance ? &*provenance : nullptr;
        const json & spec = c.at("spec");
        const auto call = [&] {
            return server_extraction_generative::ar_scalar_result(meta, spec, ctx);
        };
        if (c.contains("error")) {
            check_raises(t, name, c, [&] { (void)call(); });
            continue;
        }
        check_eq(t, name, call(), c.at("expected"));
    }
}

// ---- GEN-4 section (stage runners over the decode seam) ----

// requery_answer -> the golden's answer row {tokens, retry_task_len,
// prediction} (server-executor.h:387-391).
json runner_answer_json(const server_executor::requery_answer & answer) {
    json row = json::object();
    row["tokens"] = answer.tokens;
    row["retry_task_len"] = answer.retry_task_len;
    row["prediction"] = answer.prediction;
    return row;
}

// runner_decode_request -> the golden's request row. The capture order
// is the decode-call order (= task order); strict_eq's array compare
// pins it (a duplicate-name run decodes twice, both captured).
json runner_request_json(const server_extraction_generative::runner_decode_request & request) {
    json row = json::object();
    row["name"] = request.name;
    json prompt = json::array();
    for (const int64_t id : request.prompt_tokens) {
        prompt.push_back(json(id));
    }
    row["prompt_tokens"] = prompt;
    row["grammar"] = request.grammar;
    row["max_new_tokens"] = request.max_new_tokens;
    json stops = json::array();
    for (const int64_t id : request.stop_token_ids) {
        stops.push_back(json(id));
    }
    row["stop_token_ids"] = stops;
    json scores = json::array();
    for (const int64_t id : request.score_ids) {
        scores.push_back(json(id));
    }
    row["score_ids"] = scores;
    row["media"] = request.media != nullptr ? *request.media : json();
    return row;
}

// The seam fixtures (golden "seams"): the synthetic encode vocab
// (instruction-subsequence ids 910+, filler below 900) + the stub token_id
// table + max_length. A miss is a loud fixture bug (the generator's
// KeyError philosophy).
server_extraction_generative::runner_seams runner_seams_from(const json & fixture) {
    server_extraction_generative::runner_seams seams;
    seams.encode = [&fixture](const std::string & text) {
        const json & vocab = fixture.at("encode_vocab");
        if (!vocab.contains(text)) {
            throw std::runtime_error("encode_vocab miss: " + text);
        }
        std::vector<int64_t> ids;
        for (const json & id : vocab.at(text)) {
            ids.push_back(id.get<int64_t>());
        }
        return ids;
    };
    seams.token_id = [&fixture](const std::string & token) {
        const json & table = fixture.at("token_ids");
        if (!table.contains(token)) {
            throw std::runtime_error("token_ids miss: " + token);
        }
        return table.at(token).get<int64_t>();
    };
    seams.max_length = fixture.at("max_length").get<int64_t>();
    return seams;
}

// The decode seam: the scripted facts per field name (the reference's
// decode is model-bound; the golden scripts it per fixture - the decode
// entry itself is battery-verified with the model smoke). Every request
// is captured BEFORE the script lookup (a miss still pins the wiring).
// eos_token_id/null_token_id stay at the meta defaults - the runner
// overwrites both from its own token_id seam (header GEN-4).
server_extraction_generative::runner_decode_fn make_decode_seam(
    const json & script, std::vector<json> * requests) {
    return [script, requests](const server_extraction_generative::runner_decode_request & request) {
        requests->push_back(runner_request_json(request));
        if (!script.contains(request.name)) {
            throw std::runtime_error("decode_script miss: " + request.name);
        }
        const json & facts = script.at(request.name);
        server_extraction_generative::ar_answer_meta meta;
        meta.text = facts.at("text").get<std::string>();
        meta.finished_by_stop = facts.at("finished_by_stop").get<bool>();
        meta.matched_stop_token = facts.at("matched_stop_token").is_null()
            ? -1 : facts.at("matched_stop_token").get<int64_t>();
        meta.completion_tokens = facts.at("completion_tokens").get<int64_t>();
        for (const json & row : facts.at("output_token_logprobs")) {
            meta.output_token_logprobs.emplace_back(
                row.at(size_t{0}).get<double>(), row.at(size_t{1}).get<int64_t>());
        }
        for (const json & row : facts.at("first_token_logprobs")) {
            meta.first_token_logprobs.emplace_back(
                row.at(size_t{0}).get<double>(), row.at(size_t{1}).get<int64_t>());
        }
        return meta;
    };
}

server_executor::stage_runner make_stage_runner(
    const std::string & stage, server_extraction_generative::runner_seams seams) {
    if (stage == "a") {
        return server_extraction_generative::make_null_recovery_runner(std::move(seams));
    }
    if (stage == "b") {
        return server_extraction_generative::make_row_omission_runner(std::move(seams));
    }
    if (stage == "c") {
        return server_extraction_generative::make_identifier_fallback_runner(std::move(seams));
    }
    throw std::runtime_error("unknown stage: " + stage);
}

// The runner-level guards (backend.py:1046-1065, pin 7): std::runtime_error
// with the exact reference messages. The golden's error record carries
// {guard, message}; the message is the discriminator (the two guards'
// messages differ), "guard" is informational. common_json_error derives
// from std::runtime_error (pin 10), so a wrong-domain throw fails on the
// message comparison.
void check_guard_raise(testing & t, const std::string & name, const json & c,
                       const std::function<void()> & call) {
    ++t.assertions;
    const std::string want_msg = c.at("error").at("message").get<std::string>();
    std::string got_desc = "no exception";
    bool ok = false;
    try {
        call();
    } catch (const std::runtime_error & e) {
        got_desc = e.what();
        ok = got_desc == want_msg;
    } catch (const std::exception & e) {
        got_desc = std::string("unexpected exception: ") + e.what();
    }
    if (ok) {
        return;
    }
    ++t.failures;
    t.out << t.indent() << "GUARD MISMATCH : " << name << "\n";
    t.out << t.indent() << "  want:  runtime_error: " << clip(want_msg, 200) << "\n";
    t.out << t.indent() << "  got :  " << clip(got_desc, 200) << "\n";
}

// stage_runners section: {"name", "stage", "record", "seams",
// "decode_script", "expected_requests" + "expected_answers" | "error" -
// guard cases carry expected_requests too (pin 7's request capture).
// The generator replicates backend.py:957-1065 + :1123-1158 over the real
// oracle imports (surgery, per-task cap/grammar/stop/score, assembly
// ctx gating, scalar_result, guards, requery envelope); the decode is
// scripted per fixture. budget_ms is passed 0 - the runners never inspect
// it (pin 9).
void test_stage_runners_section(testing & t, const json & goldens,
                                const char * section) {
    const json & cases = goldens.at("sections").at(section);
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        const std::string name = case_name(c, k, section);
        const std::string stage = c.at("stage").get<std::string>();
        std::vector<json> requests;
        server_extraction_generative::runner_seams seams =
            runner_seams_from(c.at("seams"));
        seams.decode = make_decode_seam(c.at("decode_script"), &requests);
        const server_executor::stage_runner runner =
            make_stage_runner(stage, std::move(seams));
        const json & repair = c.at("record");
        if (c.contains("error")) {
            check_guard_raise(t, name, c, [&] { (void)runner(repair, 0); });
            // pin 7's after-full-assembly half (review F2): the guards
            // fire only after EVERY task decoded+assembled, so the
            // captured requests must match the full task list - an
            // in-loop implementation throws before decoding later tasks.
            json got_requests = json::array();
            for (const json & row : requests) {
                got_requests.push_back(row);
            }
            check_eq(t, name + " requests", got_requests, c.at("expected_requests"));
            continue;
        }
        std::map<std::string, server_executor::requery_answer> answers;
        bool threw = false;
        try {
            answers = runner(repair, 0);
        } catch (const std::exception & e) {
            threw = true;
            ++t.assertions;
            ++t.failures;
            t.out << t.indent() << "UNEXPECTED EXCEPTION : " << name << "\n";
            t.out << t.indent() << "  got :  " << clip(e.what(), 400) << "\n";
        }
        if (threw) {
            continue;
        }
        json got_requests = json::array();
        for (const json & row : requests) {
            got_requests.push_back(row);
        }
        check_eq(t, name + " requests", got_requests, c.at("expected_requests"));
        json got_answers = json::object();
        for (const auto & [field, answer] : answers) {
            got_answers[field] = runner_answer_json(answer);
        }
        check_eq(t, name + " answers", got_answers, c.at("expected_answers"));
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
        std::cerr << "usage: test-server-extraction-generative <goldens.json> [filter-regex]\n"
                  << "goldens: tests/goldens/server-extraction-generative.json "
                     "(regenerate: tests/heuristics/gen_server_extraction_generative.py)\n";
        return 2;
    }
    if (argc > 2) {
        t.set_filter(argv[2]);
    }

    const json goldens = json::parse(read_file(argv[1]));

    t.test("normalize_number",
           [&](testing &) { test_normalize_section(t, goldens, "normalize_number"); });
    t.test("names",
           [&](testing &) { test_names_section(t, goldens, "names"); });
    t.test("complete_spec",
           [&](testing &) { test_complete_spec_section(t, goldens, "complete_spec"); });
    t.test("instruction",
           [&](testing &) { test_instruction_section(t, goldens, "instruction"); });
    t.test("typed_record",
           [&](testing &) { test_typed_record_section(t, goldens, "typed_record"); });
    t.test("task_routing",
           [&](testing &) { test_task_routing_section(t, goldens, "task_routing"); });
    t.test("provider_seam",
           [&](testing &) { test_provider_seam_section(t, goldens, "provider_seam"); });
    t.test("caps",
           [&](testing &) { test_caps_section(t, goldens, "caps"); });
    t.test("score_ids",
           [&](testing &) { test_score_ids_section(t, goldens, "score_ids"); });
    t.test("applies_gate",
           [&](testing &) { test_applies_gate_section(t, goldens, "applies_gate"); });
    t.test("grammar_fallback",
           [&](testing &) { test_grammar_fallback_section(t, goldens, "grammar_fallback"); });
    t.test("answer_assembly",
           [&](testing &) { test_answer_assembly_section(t, goldens, "answer_assembly"); });
    t.test("stage_runners",
           [&](testing &) { test_stage_runners_section(t, goldens, "stage_runners"); });
    t.test("fuzz_normalize",
           [&](testing &) { test_normalize_section(t, goldens, "fuzz_normalize"); });

    return t.summary();
}
