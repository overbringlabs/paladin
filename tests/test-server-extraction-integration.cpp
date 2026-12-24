// G3 phase-2 golden replay: the GEN-5 serving integration chain
// (tools/server/server-integration.{h,cpp}) — the text-only /v1/extraction
// full path over the pinned contract surface (server-integration.h:
// chain_plan / chain_seams / chain_result / plan_request / run_chain).
//
// Replays the battery recorded by the Python reference oracle:
//   python3 tests/heuristics/gen_server_extraction_integration.py --ref <clairic_runtime dir>
// writes tests/goldens/server-extraction-integration.json. Every full-chain
// case (the case carries a "plan") rebuilds the chain_plan from the golden's
// plan object, scripts the chain_seams from the golden's seams object
// (synthetic encode vocab, stub token ids, the ordered decode script, the
// scripted head rows/predictions), runs run_chain, and deep-compares the
// captured seam calls (decode_requests / head_calls / seam_kinds), the
// stage trace and the wire response against the recorded reference output.
// Unit-level cases exercise the parse_request split (e1/r1/x6), the
// record-side validator (e4), ar_cap_for (r2) and ar_score_tokens + the
// grammar fallback (r3) directly.
//
// Capture contract (the golden's seam_kinds): the ordered list of DATA-seam
// invocations — "decode" (pass-1 tasks AND stage re-queries share the one
// decode seam), "head_read", "format_answers", "selector_encode". The
// lookup seams (encode / token_id) are not recorded; their vocab is the
// fixture's and a miss is a loud fixture bug (the generator's KeyError
// philosophy, precedent: test-server-extraction-generative.cpp).
//
// Trace serialization: one entry per stage in the fixed DAG order
// (server-executor.h:421-427), the stage by stage_name(), and budget_ms
// recorded as null for a FIRED date_supplement / receipt_totals entry (the
// reference's wall-clock budget is not part of the wire contract; the
// generator's rule, gen_server_extraction_integration.py:293) — every other
// entry carries the event's budget_ms (0 unless set).
//
// Error cases carry the exact reference message as std::runtime_error —
// run_chain's throw domain (server-integration.h:276-278: a/b/c propagate
// as the ClairInferenceError equivalent; d/e swallow inside run_pass_chain
// and surface in the trace; the caller-contract and F3-gate throws are
// runtime_error with their pinned messages).
//
// JSON comparisons are type-strict (pattern: test-server-executor.cpp /
// test-server-extraction-generative.cpp): Python int vs float distinctions
// are part of the contract. Object key order IS meaningful here (the
// answers wire order + the body-order answer_fields domain); common_json
// keeps insertion order (common/json.h:24) and strict_eq compares objects
// order-free by convention — the wire-order contract rides the answers
// assembly, covered by the response deep-compare.
//
// usage: test-server-extraction-integration <goldens.json> [filter-regex]

#include "testing.h"

#include "server-integration.h"

#include "server-executor.h"  // server_executor::stage / stage_name (trace)

#include <cstdlib>
#include <functional>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using json = common_json;

namespace {

std::string read_file(const char * path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        std::cerr << "test-server-extraction-integration: cannot open goldens: " << path << "\n";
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
// from 14.0, and the scalar envelope's int/double split is part of the
// reference contract.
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

// Error-path assertion: run_chain must throw std::runtime_error with the
// exact recorded message (run_chain's throw domain, server-integration.h:
// 276-278 — the a/b/c propagate stage + the caller-contract + F3-gate
// throws). runtime_error only: an invalid_argument/logic_error domain here
// is a wrong-type throw and fails.
void check_raises(testing & t, const std::string & name, const json & c,
                  const std::function<void()> & call) {
    ++t.assertions;
    const std::string want_msg = c.at("expected").at("error").at("message")
            .get<std::string>();
    std::string got_desc = "no exception";
    bool ok = false;
    try {
        call();
    } catch (const std::runtime_error & e) {
        got_desc = e.what();
        ok = got_desc == want_msg;
    } catch (const std::exception & e) {
        got_desc = std::string("unexpected exception type: ") + e.what();
    }
    if (ok) {
        return;
    }
    ++t.failures;
    t.out << t.indent() << "ERROR MISMATCH : " << name << "\n";
    t.out << t.indent() << "  want:  runtime_error: " << clip(want_msg, 200) << "\n";
    t.out << t.indent() << "  got :  " << clip(got_desc, 200) << "\n";
}

// ---------------------------------------------------------------------------
// plan reconstruction (the golden's "plan" object -> chain_plan).
// The golden carries the nine keys run_chain consumes (server-integration.
// cpp:2088+): record / tasks / has_head / head_request / forecasts /
// answer_fields / head_tokens / head_span_types / admission_ms. The stage
// triggers (date_supplement / receipt_totals) are NOT plan inputs of
// run_chain — run_pass_chain gates them off the record markers; the
// header/footer text and the span map are the planning side's and the
// date runner's, neither read here.
// ---------------------------------------------------------------------------

server_integration::chain_plan plan_from_json(const json & p) {
    server_integration::chain_plan plan;
    plan.record = p.at("record");
    for (const json & row : p.at("tasks")) {
        // run_chain consumes name + grammar only (the prompts are the
        // record._ar_tasks id triples, index-aligned; inventory never
        // reaches ar_cap_for through the chain) — the routing-resolved
        // prompt fields stay default.
        server_extraction_generative::ar_task task;
        task.name = row.at("name").get<std::string>();
        task.grammar = row.at("grammar");
        task.inventory = row.at("inventory").get<bool>();
        plan.tasks.push_back(std::move(task));
    }
    plan.has_head = p.at("has_head").get<bool>();
    const json & hr = p.at("head_request");
    plan.head_request.state = hr.at("state").get<std::string>();
    plan.head_request.include_quantiles = hr.at("include_quantiles").get<bool>();
    plan.head_request.return_state_text = hr.at("return_state_text").get<bool>();
    plan.forecasts = p.at("forecasts");
    for (const json & row : p.at("answer_fields")) {
        plan.answer_fields.emplace_back(
                row.at(size_t{0}).get<std::string>(),
                row.at(size_t{1}).get<std::string>());
    }
    for (const json & id : p.at("head_tokens")) {
        plan.head_tokens.push_back(id.get<int32_t>());
    }
    for (const json & type : p.at("head_span_types")) {
        plan.head_span_types.push_back(type.get<int32_t>());
    }
    plan.admission_ms = p.at("admission_ms").get<int64_t>();
    return plan;
}

// ---------------------------------------------------------------------------
// seams reconstruction (the golden's "seams" object -> chain_seams) + the
// capture side. Every data seam records its invocation (the golden's
// seam_kinds); decode requests and head calls are captured BEFORE the
// script lookup, so a miss still pins the wiring (precedent).
// ---------------------------------------------------------------------------

struct seam_capture {
    std::vector<json> decode_requests;
    std::vector<json> head_calls;
    std::vector<std::string> seam_kinds;
};

server_integration::chain_seams seams_from_json(const json & s,
                                                seam_capture * cap) {
    server_integration::chain_seams seams;

    // the raw tokenizer surface: the fixture vocab, misses loud.
    seams.encode = [&s](const std::string & text) {
        const json & vocab = s.at("encode_vocab");
        if (!vocab.contains(text)) {
            throw std::runtime_error("encode_vocab miss: " + text);
        }
        std::vector<int32_t> ids;
        for (const json & id : vocab.at(text)) {
            ids.push_back(id.get<int32_t>());
        }
        return ids;
    };

    // the selector surface only when the fixture scripts one (the receipt
    // gate-noop case carries a vocab but the runner short-circuits before
    // any selector encode; a case whose runner DOES encode must have the
    // vocab — a miss is loud).
    if (s.contains("selector_vocab")) {
        seams.selector_encode = [&s, cap](const std::string & prompt) {
            cap->seam_kinds.push_back("selector_encode");
            const json & vocab = s.at("selector_vocab");
            if (!vocab.contains(prompt)) {
                throw std::runtime_error("selector_vocab miss: " + prompt);
            }
            std::vector<int32_t> ids;
            for (const json & id : vocab.at(prompt)) {
                ids.push_back(id.get<int32_t>());
            }
            return ids;
        };
    }

    // the stub token table ("ar_eos" / "null" / "false"); a miss is a
    // fixture bug, loud (the production vocab always resolves the three).
    seams.token_id = [&s](const std::string & token) -> std::optional<int32_t> {
        const json & table = s.at("token_ids");
        if (!table.contains(token)) {
            throw std::runtime_error("token_ids miss: " + token);
        }
        return table.at(token).get<int32_t>();
    };

    seams.max_length = s.at("max_length").get<int64_t>();

    // the decode seam: ONE ordered script shared by the pass-1 tasks and
    // the stage re-queries (the reference's decode is model-bound; the
    // golden scripts it per fixture — the decode entry itself is
    // battery-verified with the model smoke). A {"throw": ...} entry
    // propagates the exact message (x1/x2/x3).
    seams.decode = [&s, cap](const server_generative_decode::decode_request & request) {
        cap->seam_kinds.push_back("decode");
        json row = json::object();
        row["grammar"] = request.grammar;
        json prompt = json::array();
        for (const llama_token id : request.prompt_tokens) {
            prompt.push_back(json(static_cast<int64_t>(id)));
        }
        row["prompt_tokens"] = prompt;
        row["max_new_tokens"] = request.max_new_tokens;
        json stops = json::array();
        for (const llama_token id : request.stop_token_ids) {
            stops.push_back(json(static_cast<int64_t>(id)));
        }
        row["stop_token_ids"] = stops;
        json scores = json::array();
        for (const llama_token id : request.score_ids) {
            scores.push_back(json(static_cast<int64_t>(id)));
        }
        row["score_ids"] = scores;
        cap->decode_requests.push_back(std::move(row));

        const size_t idx = cap->decode_requests.size() - 1;
        const json & script = s.at("decode_script");
        if (idx >= script.size()) {
            throw std::runtime_error("decode_script exhausted at call "
                                     + std::to_string(idx));
        }
        const json & facts = script.at(idx);
        if (facts.contains("throw")) {
            throw std::runtime_error(facts.at("throw").get<std::string>());
        }
        server_generative_decode::decode_result result;
        result.text = facts.at("text").get<std::string>();
        result.completion_tokens = facts.at("completion_tokens").get<int>();
        result.finished_by_stop = facts.at("finished_by_stop").get<bool>();
        result.matched_stop_token = facts.at("matched_stop_token").is_null()
            ? LLAMA_TOKEN_NULL
            : static_cast<llama_token>(facts.at("matched_stop_token").get<int64_t>());
        for (const json & entry : facts.at("output_token_logprobs")) {
            result.output_token_logprobs.emplace_back(
                    entry.at(size_t{0}).get<double>(),
                    static_cast<llama_token>(entry.at(size_t{1}).get<int64_t>()));
        }
        for (const json & entry : facts.at("first_token_logprobs")) {
            result.first.emplace_back(
                    entry.at(size_t{0}).get<double>(),
                    static_cast<llama_token>(entry.at(size_t{1}).get<int64_t>()));
        }
        return result;
    };

    // the head seams: omit_head_seams leaves them null on purpose (x7's
    // caller-contract probe); otherwise the scripted rows + predictions.
    const bool omit_head = s.contains("omit_head_seams")
            && s.at("omit_head_seams").get<bool>();
    if (!omit_head && s.contains("head_rows") && s.contains("head_predictions")) {
        const bool truncated_flag = s.contains("head_truncated")
                && s.at("head_truncated").get<bool>();
        seams.head_read = [&s, cap](const std::vector<int32_t> & prompt_tokens,
                                    const std::vector<int32_t> & span_types) {
            cap->seam_kinds.push_back("head_read");
            json row = json::object();
            json prompt = json::array();
            for (const int32_t id : prompt_tokens) {
                prompt.push_back(json(static_cast<int64_t>(id)));
            }
            row["prompt_tokens"] = prompt;
            json spans = json::array();
            for (const int32_t type : span_types) {
                spans.push_back(json(static_cast<int64_t>(type)));
            }
            row["span_types"] = spans;
            cap->head_calls.push_back(std::move(row));
            std::vector<float> rows;
            for (const json & value : s.at("head_rows")) {
                rows.push_back(value.get<double>());
            }
            return rows;
        };
        seams.format_answers =
                [&s, cap, truncated_flag](const server_extraction_request &,
                                          const std::vector<float> &,
                                          bool & truncated) {
            cap->seam_kinds.push_back("format_answers");
            // the reference drops the head-readout's own truncation from
            // the full-chain response (server-integration.cpp:2293-2299);
            // p3 pins the drop with head_truncated true.
            truncated = truncated_flag;
            return s.at("head_predictions");
        };
    }

    // omit_decode leaves the decode seam null (x8's caller-contract probe).
    if (s.contains("omit_decode") && s.at("omit_decode").get<bool>()) {
        seams.decode = nullptr;
    }
    return seams;
}

// The trace serialization (the rule in the header comment).
json trace_json(const std::vector<server_executor::stage_event> & trace) {
    json rows = json::array();
    for (const server_executor::stage_event & event : trace) {
        const bool d_e = event.which == server_executor::stage::date_supplement
                || event.which == server_executor::stage::receipt_totals;
        json row = json::object();
        row["stage"] = std::string(server_executor::stage_name(event.which));
        row["fired"] = event.fired;
        row["swallowed"] = event.swallowed;
        row["error"] = event.error;
        row["budget_ms"] = (d_e && event.fired) ? json() : json(event.budget_ms);
        rows.push_back(std::move(row));
    }
    return rows;
}

// ---------------------------------------------------------------------------
// the full-chain case: plan + seams -> run_chain -> the captured compares.
// ---------------------------------------------------------------------------

void test_chain_case(testing & t, const json & goldens, const char * section,
                     size_t k) {
    const json & c = goldens.at("sections").at(section).at(k);
    const std::string name = case_name(c, k, section);
    const server_integration::chain_plan plan = plan_from_json(c.at("plan"));
    seam_capture cap;
    server_integration::chain_seams seams = seams_from_json(c.at("seams"), &cap);

    if (c.at("expected").contains("error")) {
        check_raises(t, name, c,
                     [&] { (void)server_integration::run_chain(plan, seams); });
        return;
    }

    server_integration::chain_result result;
    bool threw = false;
    try {
        result = server_integration::run_chain(plan, seams);
    } catch (const std::exception & e) {
        threw = true;
        ++t.assertions;
        ++t.failures;
        t.out << t.indent() << "UNEXPECTED EXCEPTION : " << name << "\n";
        t.out << t.indent() << "  got :  " << clip(e.what(), 400) << "\n";
    }
    if (threw) {
        return;
    }

    const json & expected = c.at("expected");
    json got_kinds = json::array();
    for (const std::string & kind : cap.seam_kinds) {
        got_kinds.push_back(kind);
    }
    check_eq(t, name + " seam_kinds", got_kinds, expected.at("seam_kinds"));

    if (expected.contains("decode_requests")) {
        json got_requests = json::array();
        for (const json & row : cap.decode_requests) {
            got_requests.push_back(row);
        }
        check_eq(t, name + " decode_requests", got_requests,
                 expected.at("decode_requests"));
    }
    if (expected.contains("head_calls")) {
        json got_head = json::array();
        for (const json & row : cap.head_calls) {
            got_head.push_back(row);
        }
        check_eq(t, name + " head_calls", got_head, expected.at("head_calls"));
    }

    check_eq(t, name + " trace", trace_json(result.trace), expected.at("trace"));
    check_eq(t, name + " response", result.response, expected.at("response"));
}

// ---------------------------------------------------------------------------
// the unit-level cases.
// ---------------------------------------------------------------------------

// e1/r1: {"body", "expected": {head_names, generated_names[, answer_fields]}}
// — the parse_request split (the head-readout fields vs the generated set)
// and the body-order answer domain. plan_request's fill_task is
// vocab-bound; the split it performs is parse_request's, and the answer
// domain is the body's own field order (evolution (h) captures exactly
// that).
void test_parse_split_case(testing & t, const json & goldens,
                           const char * section, size_t k) {
    const json & c = goldens.at("sections").at(section).at(k);
    const std::string name = case_name(c, k, section);
    const server_extraction_context ctx;
    const server_extraction_request res = ctx.parse_request(c.at("body"));
    json head_names = json::array();
    json generated_names = json::array();
    for (const server_extraction_field & field : res.fields) {
        head_names.push_back(field.name);
    }
    for (const server_extraction_field & field : res.generated) {
        generated_names.push_back(field.name);
    }
    check_eq(t, name + " head_names", head_names,
             c.at("expected").at("head_names"));
    check_eq(t, name + " generated_names", generated_names,
             c.at("expected").at("generated_names"));
    if (c.at("expected").contains("answer_fields")) {
        json answer_fields = json::array();
        for (const auto & fe : c.at("body").at("fields").items()) {
            json row = json::array();
            row.push_back(fe.k);
            row.push_back(fe.v.at("type").get<std::string>());
            answer_fields.push_back(std::move(row));
        }
        check_eq(t, name + " answer_fields", answer_fields,
                 c.at("expected").at("answer_fields"));
    }
}

// e4: {"record_fields", "expected": {"validated": true}} — the record-side
// validator (backend.py:91) accepts the machine-built shapes; a throw is
// the failure.
void test_record_validation_case(testing & t, const json & goldens,
                                 const char * section, size_t k) {
    const json & c = goldens.at("sections").at(section).at(k);
    const std::string name = case_name(c, k, section);
    bool validated = true;
    try {
        extraction_validate_fields(c.at("record_fields"));
    } catch (const std::exception & e) {
        validated = false;
        ++t.assertions;
        ++t.failures;
        t.out << t.indent() << "UNEXPECTED VALIDATOR THROW : " << name << "\n";
        t.out << t.indent() << "  got :  " << clip(e.what(), 400) << "\n";
    }
    check_eq(t, name + " validated", json(validated),
             c.at("expected").at("validated"));
}

// r2: {"caps": [{"record", "name", "expected"}, ...]} — ar_cap_for's
// dispatch: ordinary -> 256, the record's _ar_max_output_tokens when
// present. The entries carry no prompt_len/max_length (neither non-
// inventory record reads them); 0/0 keeps the call honest.
void test_caps_case(testing & t, const json & goldens, const char * section,
                    size_t k) {
    const json & c = goldens.at("sections").at(section).at(k);
    const std::string name = case_name(c, k, section);
    const json & caps = c.at("caps");
    for (size_t i = 0; i < caps.size(); ++i) {
        const json & entry = caps.at(i);
        const int64_t got = server_extraction_generative::ar_cap_for(
                entry.at("record"), entry.at("name").get<std::string>(),
                /*prompt_len=*/0, /*max_length=*/0);
        check_eq(t, name + " cap[" + std::to_string(i) + "]", json(got),
                 entry.at("expected"));
    }
}

// r3: {"scores": [{"record", "expected": [names]}, ...], "grammar":
// {"spec", "expected"}} — ar_score_tokens (gates non-empty -> null+false)
// and the fallback grammar dumps.
void test_scores_grammar_case(testing & t, const json & goldens,
                              const char * section, size_t k) {
    const json & c = goldens.at("sections").at(section).at(k);
    const std::string name = case_name(c, k, section);
    const json & scores = c.at("scores");
    for (size_t i = 0; i < scores.size(); ++i) {
        const json & entry = scores.at(i);
        json got = json::array();
        for (const std::string & token :
             server_extraction_generative::ar_score_tokens(entry.at("record"))) {
            got.push_back(token);
        }
        check_eq(t, name + " scores[" + std::to_string(i) + "]", got,
                 entry.at("expected"));
    }
    check_eq(t, name + " grammar",
             server_extraction_generative::ar_task_grammar_fallback(
                     c.at("grammar").at("spec")),
             c.at("grammar").at("expected"));
}

// x6: {"bodies": [{"body", "generated_names"}, ...]} — the two head-only
// rejects retire: parse_request accepts every generated type (and the
// non-date list) instead of 4xx-ing, and the generated set is the body's
// non-head-read types.
void test_retirement_case(testing & t, const json & goldens,
                          const char * section, size_t k) {
    const json & c = goldens.at("sections").at(section).at(k);
    const std::string name = case_name(c, k, section);
    const server_extraction_context ctx;
    const json & bodies = c.at("bodies");
    for (size_t i = 0; i < bodies.size(); ++i) {
        const json & entry = bodies.at(i);
        const std::string label = name + " body[" + std::to_string(i) + "]";
        ++t.assertions;
        server_extraction_request res;
        bool threw = false;
        try {
            res = ctx.parse_request(entry.at("body"));
        } catch (const std::exception & e) {
            threw = true;
            ++t.failures;
            t.out << t.indent() << "REJECT DID NOT RETIRE : " << label << "\n";
            t.out << t.indent() << "  got :  " << clip(e.what(), 400) << "\n";
        }
        if (threw) {
            continue;
        }
        json generated = json::array();
        for (const server_extraction_field & field : res.generated) {
            generated.push_back(field.name);
        }
        check_eq(t, label + " generated_names", generated,
                 entry.at("generated_names"));
    }
}

// The per-case dispatch: a "plan" case is a full-chain replay; the unit
// shapes dispatch on their own keys.
void test_case(testing & t, const json & goldens, const char * section,
               size_t k) {
    const json & c = goldens.at("sections").at(section).at(k);
    const std::string name = case_name(c, k, section);
    if (c.contains("plan")) {
        test_chain_case(t, goldens, section, k);
        return;
    }
    if (c.contains("body")) {
        test_parse_split_case(t, goldens, section, k);
        return;
    }
    if (c.contains("record_fields")) {
        test_record_validation_case(t, goldens, section, k);
        return;
    }
    if (c.contains("caps")) {
        test_caps_case(t, goldens, section, k);
        return;
    }
    if (c.contains("scores")) {
        test_scores_grammar_case(t, goldens, section, k);
        return;
    }
    if (c.contains("bodies")) {
        test_retirement_case(t, goldens, section, k);
        return;
    }
    ++t.assertions;
    ++t.failures;
    t.out << t.indent() << "UNKNOWN CASE SHAPE : " << name << "\n";
}

}  // namespace

int main(int argc, char ** argv) {
    testing t;

    const char * verbose = getenv("LLAMA_TEST_VERBOSE");
    if (verbose) {
        t.verbose = std::string(verbose) == "1";
    }

    if (argc < 2) {
        std::cerr << "usage: test-server-extraction-integration <goldens.json> [filter-regex]\n"
                  << "goldens: tests/goldens/server-extraction-integration.json "
                     "(regenerate: tests/heuristics/gen_server_extraction_integration.py)\n";
        return 2;
    }
    if (argc > 2) {
        t.set_filter(argv[2]);
    }

    const json goldens = json::parse(read_file(argv[1]));

    static const char * const sections[] = {
        "encode_fixtures", "routing_fixtures", "pass1_fixtures",
        "stage_fixtures", "assembly_fixtures", "response_fixtures",
        "error_fixtures",
    };
    for (const char * section : sections) {
        const json & cases = goldens.at("sections").at(section);
        t.test(section, [&](testing &) {
            for (size_t k = 0; k < cases.size(); ++k) {
                test_case(t, goldens, section, k);
            }
        });
    }

    return t.summary();
}