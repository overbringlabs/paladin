// S12c Wave 2 golden replay for the multi-pass orchestration executor
// (tools/server/server-executor) + the extraction rejection flip
// (server-extraction.cpp parse_request) + per-slot pass-chain admission.
//
// Replays the battery recorded by the Python reference oracle:
//   python3 tests/heuristics/gen_server_executor.py --ref <clairic_runtime dir>
// writes tests/goldens/server-executor.json (usage / caps / admission /
// gating_plan / gating_apply / dag / rejection); every case deep-compares
// executor output against the recorded reference output. JSON comparisons
// are type-strict (Python int vs float distinctions the == operator would
// otherwise fold). The dag section drives run_pass_chain() through the
// injected stage runners the golden scripts (answers / throw / progress),
// with the golden's clock_ms sequence as the deterministic now_fn.
//
// Two hand-written sections carry no goldens:
// - multi_slot_admission: the paladin-only per-slot chain admission (S8
//   ENCODE-guard precedent, S8 audit record): concurrent slot chains with
//   staggered admission times must each see their OWN chain-scoped 600 s
//   deadline (a global wall-clock deadline would clamp the late slots).
// - aggregate_byte_gate: the parse_request tail gate (api.py:143-152 +
//   embedded.py:123-126 decoded_base64_size) over VALID multi-MiB rasters
//   built in-process (stored-deflate PNGs — no zlib dependency here).
//
// usage: test-server-executor <goldens.json> [filter-regex]

#include "testing.h"

#include "server-executor.h"
#include "server-extraction.h"

#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <optional>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using json = common_json;
namespace se = server_executor;

namespace {

std::string read_file(const char * path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        std::cerr << "test-server-executor: cannot open goldens: " << path << "\n";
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

// Type-strict deep equality: common_json's == folds int/float (nlohmann
// numeric promotion); Python's json distinguishes 14 from 14.0 and the
// folded account values are part of the contract.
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

void check_bool(testing & t, const std::string & name, bool got,
                const json & want) {
    ++t.assertions;
    if (got == (want.is_boolean() && want.get<bool>())) {
        return;
    }
    ++t.failures;
    t.out << t.indent() << "BOOL MISMATCH : " << name << " got=" << got
          << " want=" << want.dump_safe() << "\n";
}

void check_str(testing & t, const std::string & name, const std::string & got,
               const std::string & want) {
    ++t.assertions;
    if (got == want) {
        return;
    }
    ++t.failures;
    t.out << t.indent() << "STR MISMATCH : " << name << "\n";
    t.out << t.indent() << "  got :  " << clip(got, 200) << "\n";
    t.out << t.indent() << "  want:  " << clip(want, 200) << "\n";
}

void check_throw(testing & t, const std::string & name,
                 const std::function<void()> & fn,
                 const std::string & want) {
    ++t.assertions;
    try {
        fn();
    } catch (const std::exception & e) {
        if (want.empty() || e.what() == want) {
            return;
        }
        ++t.failures;
        t.out << t.indent() << "THROW MISMATCH : " << name << "\n";
        t.out << t.indent() << "  got :  " << clip(e.what(), 200) << "\n";
        t.out << t.indent() << "  want:  " << clip(want, 200) << "\n";
        return;
    }
    ++t.failures;
    t.out << t.indent() << "EXPECTED THROW : " << name << " (nothing thrown; want "
          << clip(want.empty() ? std::string("<any>") : want, 200) << ")\n";
}

void check_no_throw(testing & t, const std::string & name,
                    const std::function<void()> & fn) {
    ++t.assertions;
    try {
        fn();
    } catch (const std::exception & e) {
        ++t.failures;
        t.out << t.indent() << "UNEXPECTED THROW : " << name << ": "
              << clip(e.what(), 200) << "\n";
        return;
    }
}

// ---------------------------------------------------------------- seed <-> json

se::usage_unit unit_from_json(const json & u) {
    se::usage_unit out;
    out.name               = u.value("name", std::string(""));
    out.input_length       = u.value("input_length", (int64_t) 0);
    out.tokens             = u.value("tokens", (int64_t) 0);
    out.retry_input_tokens = u.value("retry_input_tokens", (int64_t) 0);
    return out;
}

se::usage_inputs seed_from_json(const json & s) {
    se::usage_inputs in;
    in.state_tokens      = s.value("state_tokens", (int64_t) 0);
    in.has_typed_item    = s.value("has_typed_item", false);
    in.typed_item_length = s.value("typed_item_length", (int64_t) 0);
    in.unexecuted_count  = s.value("unexecuted_count", (int64_t) 0);
    in.unexecuted_input_sum = s.value("unexecuted_input_sum", (int64_t) 0);
    in.has_media         = s.value("has_media", false);
    in.image_tokens_first_task = s.value("image_tokens_first_task", (int64_t) 0);
    in.image_tokens_typed_item = s.value("image_tokens_typed_item", (int64_t) 0);
    for (const json & u : s.at("pass1")) {
        in.pass1.push_back(unit_from_json(u));
    }
    for (const json & u : s.at("date")) {
        in.date.push_back(unit_from_json(u));
    }
    for (const json & u : s.at("receipt")) {
        in.receipt.push_back(unit_from_json(u));
    }
    for (const json & f : s.at("fallback")) {
        se::fallback_account a;
        a.raw_tokens               = f.value("raw_tokens", (int64_t) 0);
        a.merged_tokens            = f.value("merged_tokens", (int64_t) 0);
        a.retry_input_tokens       = f.value("retry_input_tokens", (int64_t) 0);
        a.attempt_retry_input_tokens = f.value("attempt_retry_input_tokens", (int64_t) 0);
        in.fallback.push_back(a);
    }
    return in;
}

json usage_to_json(const se::usage_output & u) {
    json out = json::object();
    out["state_tokens"]  = u.state_tokens;
    out["image_tokens"]  = u.image_tokens;
    out["schema_tokens"] = u.schema_tokens;
    out["input_tokens"]  = u.input_tokens;
    out["output_tokens"] = u.output_tokens;
    out["passes"]        = u.passes;
    return out;
}

// ---------------------------------------------------------------- gating <-> json

std::vector<se::gating_task> tasks_from_json(const json & tasks) {
    std::vector<se::gating_task> out;
    for (const json & task : tasks) {
        se::gating_task g;
        g.name         = task.at(size_t(0)).get<std::string>();
        g.input_length = (int64_t) task.at(size_t(1)).size();
        out.push_back(std::move(g));
    }
    return out;
}

json index_array(const std::vector<size_t> & idx) {
    json out = json::array();
    for (const size_t i : idx) {
        out.push_back((int64_t) i);
    }
    return out;
}

json plan_to_json(const se::cohort_plan & p) {
    json out = json::object();
    out["gated"] = p.gated;
    json groups = json::array();
    for (const auto & g : p.groups) {
        json e = json::object();
        e["parent"]  = g.parent;
        e["indices"] = index_array(g.indices);
        groups.push_back(e);
    }
    out["groups"] = groups;
    json cohorts = json::array();
    for (const auto & c : p.cohorts) {
        json e = json::object();
        e["parent"]    = c.parent;
        e["inventory"] = (int64_t) c.inventory;
        e["proposals"] = index_array(c.proposals);
        json keys = json::array();
        for (const auto & k : c.text_keys) {
            keys.push_back(k);
        }
        e["text_keys"] = keys;
        cohorts.push_back(e);
    }
    out["cohorts"] = cohorts;
    out["tails"]       = index_array(p.tails);
    out["first_batch"] = index_array(p.first_batch);
    return out;
}

// The golden's gating_apply cases carry the recorded plan (py_plan shape) +
// the task triples; apply_cohort_gating reads task_list for the unexecuted
// accounting, so the battery rebuilds the plan from both.
se::cohort_plan plan_from_json(const json & p,
                               const std::vector<se::gating_task> & task_list) {
    se::cohort_plan out;
    out.gated = p.at("gated").get<bool>();
    for (const json & g : p.at("groups")) {
        se::gating_group gg;
        gg.parent = g.at("parent").get<std::string>();
        for (const json & i : g.at("indices")) {
            gg.indices.push_back((size_t) i.get<int64_t>());
        }
        out.groups.push_back(std::move(gg));
    }
    for (const json & c : p.at("cohorts")) {
        se::gating_cohort cc;
        cc.parent    = c.at("parent").get<std::string>();
        cc.inventory = (size_t) c.at("inventory").get<int64_t>();
        for (const json & i : c.at("proposals")) {
            cc.proposals.push_back((size_t) i.get<int64_t>());
        }
        for (const json & k : c.at("text_keys")) {
            cc.text_keys.push_back(k.get<std::string>());
        }
        out.cohorts.push_back(std::move(cc));
    }
    for (const json & i : p.at("tails")) {
        out.tails.push_back((size_t) i.get<int64_t>());
    }
    for (const json & i : p.at("first_batch")) {
        out.first_batch.push_back((size_t) i.get<int64_t>());
    }
    out.task_list = task_list;
    return out;
}

json outcome_to_json(const se::gating_outcome & o) {
    json out = json::object();
    out["omitted"]   = index_array(o.omitted);
    out["continued"] = index_array(o.continued);
    json unexecuted = json::object();
    for (const auto & [name, len] : o.unexecuted) {
        unexecuted[name] = len;
    }
    out["unexecuted"] = unexecuted;
    json proofs = json::array();
    for (const json & p : o.proofs) {
        proofs.push_back(p);
    }
    out["proofs"] = proofs;
    json omitted_results = json::array();
    for (const json & r : o.omitted_results) {
        omitted_results.push_back(r);
    }
    out["omitted_results"] = omitted_results;
    return out;
}

// ---------------------------------------------------------------- dag harness

// The scripted clock: the case carries clock_ms, the now_fn sequence
// (exhaustion -> last value); thread_local so the concurrent multi-slot
// simulation gives every slot its own scripted time.
thread_local std::vector<int64_t> g_clock_values;
thread_local size_t g_clock_index = 0;
// The repair contexts the runners received (the golden's repair_checks
// compare key subsets of these).
thread_local std::map<std::string, json> g_last_repair;

int64_t battery_now_ms() {
    if (g_clock_values.empty()) {
        return 0;
    }
    const size_t i = std::min(g_clock_index++, g_clock_values.size() - 1);
    return g_clock_values[i];
}

const json * jget_ptr(const json & obj, const std::string & key) {
    return obj.contains(key) ? &obj.at(key) : nullptr;
}

std::map<std::string, se::requery_answer>
answers_from_json(const json & answers_spec) {
    std::map<std::string, se::requery_answer> answers;
    for (const auto & [name, a] : answers_spec.items()) {
        se::requery_answer ra;
        ra.tokens         = a.at("tokens").get<int64_t>();
        ra.retry_task_len = a.at("retry_task_len").get<int64_t>();
        ra.prediction     = a.at("prediction");
        answers[name]     = std::move(ra);
    }
    return answers;
}

se::stage_runner make_stage_runner(const json * spec,
                                   const std::string & stage_key) {
    if (spec == nullptr) {
        return {}; // backend-unavailable: the stage's error semantics apply
    }
    const std::string throw_msg =
        spec->contains("throw") ? spec->at("throw").get<std::string>() : std::string();
    const json answers_spec = spec->contains("answers") ? spec->at("answers")
                                                        : json::object();
    return [throw_msg, answers_spec, stage_key](const json & repair,
                                                int64_t) {
        g_last_repair[stage_key] = repair;
        if (!throw_msg.empty()) {
            throw std::runtime_error(throw_msg);
        }
        return answers_from_json(answers_spec);
    };
}

se::receipt_runner make_receipt_runner(const json * spec) {
    if (spec == nullptr) {
        return {};
    }
    const json fields       = spec->at("fields"); // copied: the spec dies with the case
    const json progress_spec =
        spec->contains("progress") ? spec->at("progress") : json::object();
    const std::string throw_msg =
        spec->contains("throw") ? spec->at("throw").get<std::string>() : std::string();
    return [fields, progress_spec, throw_msg](const json & repair, int64_t,
                                              se::receipt_progress & progress) {
        g_last_repair["receipt_totals"] = repair;
        // the runner reports the completed batches first (backend.py:1257-1261:
        // a mid-flight failure counts the partial progress)
        for (const json & task : progress_spec.contains("tasks")
                                     ? progress_spec.at("tasks")
                                     : json::array()) {
            std::vector<json> triple; // [name, ids, media] — receipt_progress shape
            for (const json & part : task) {
                triple.push_back(part);
            }
            progress.tasks.push_back(std::move(triple));
        }
        for (const json & reading : progress_spec.contains("readings")
                                     ? progress_spec.at("readings")
                                     : json::array()) {
            progress.readings.push_back(reading);
        }
        std::map<std::string, std::map<std::string, se::receipt_selector_answer>>
            decisions;
        if (!throw_msg.empty()) {
            throw std::runtime_error(throw_msg);
        }
        for (const auto & [field, occs] : fields.items()) {
            for (const auto & [occ, a] : occs.items()) {
                se::receipt_selector_answer ra;
                ra.tokens     = a.at("tokens").get<int64_t>();
                ra.task_len   = a.at("task_len").get<int64_t>();
                ra.prediction = a.at("prediction");
                decisions[field][occ] = std::move(ra);
            }
        }
        return decisions;
    };
}

// ---------------------------------------------------------------- sections

void test_usage_section(testing & t, const json & goldens) {
    const json & cases = goldens["sections"]["usage"]["cases"];
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases[k];
        const std::string name = case_name(c, k, "usage");
        const se::usage_output got = se::compute_usage(seed_from_json(c.at("seed")));
        check_eq(t, name, usage_to_json(got), c.at("expected"));
    }
}

void test_caps_section(testing & t, const json & goldens) {
    const json & cases = goldens["sections"]["caps"]["cases"];
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases[k];
        const std::string name = case_name(c, k, "caps");
        const int max_new_tokens = c.at("max_new_tokens").get<int>();
        if (c.contains("throw") && c.at("throw").get<bool>()) {
            check_throw(t, name, [=] { (void) se::cap_for(max_new_tokens); }, "");
        } else {
            check_eq(t, name, json((int64_t) se::cap_for(max_new_tokens)),
                     c.at("expected"));
        }
    }
}

void test_admission_section(testing & t, const json & goldens) {
    const json & cases = goldens["sections"]["admission"]["cases"];
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases[k];
        const std::string name = case_name(c, k, "admission");
        if (c.contains("prompt_tokens")) {
            const bool got = se::admission_prompt_ok(
                c.at("prompt_tokens").get<int64_t>(),
                c.at("n_ubatch").get<int64_t>(),
                c.at("span_count").get<int64_t>(),
                c.at("max_pool_spans").get<int64_t>());
            check_bool(t, name, got, c.at("expected"));
        } else {
            se::chain_budget b;
            b.deadline_ms = c.at("deadline_ms").get<int64_t>();
            const int64_t got = b.supplement_budget_ms(
                c.at("stage_timeout_s").get<int64_t>(),
                c.at("now_ms").get<int64_t>());
            check_eq(t, name, json(got), c.at("expected"));
        }
    }
}

void test_gating_plan_section(testing & t, const json & goldens) {
    const json & cases = goldens["sections"]["gating_plan"]["cases"];
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases[k];
        const std::string name = case_name(c, k, "gating_plan");
        const se::cohort_plan got =
            se::plan_cohort_gating(c.at("record"), tasks_from_json(c.at("tasks")));
        check_eq(t, name, plan_to_json(got), c.at("expected"));
    }
}

void test_gating_apply_section(testing & t, const json & goldens) {
    const json & cases = goldens["sections"]["gating_apply"]["cases"];
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases[k];
        const std::string name = case_name(c, k, "gating_apply");
        const se::cohort_plan plan =
            plan_from_json(c.at("plan"), tasks_from_json(c.at("tasks")));
        std::vector<bool> head_null;
        for (const json & b : c.at("head_null")) {
            head_null.push_back(b.get<bool>());
        }
        std::vector<std::optional<json>> proofs;
        for (const json & p : c.at("cohort_proofs")) {
            proofs.push_back(p.is_null() ? std::nullopt
                                         : std::optional<json>(p));
        }
        if (c.contains("throw") && c.at("throw").get<bool>()) {
            // caller contract: outcome sizes differ from the plan -> throw
            check_throw(t, name,
                        [&] {
                            (void) se::apply_cohort_gating(plan, head_null, proofs);
                        },
                        "");
            continue;
        }
        const se::gating_outcome got =
            se::apply_cohort_gating(plan, head_null, proofs);
        check_eq(t, name, outcome_to_json(got), c.at("expected"));
    }
}

void test_dag_section(testing & t, const json & goldens) {
    const json & cases = goldens["sections"]["dag"]["cases"];
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases[k];
        const std::string name = case_name(c, k, "dag");
        g_clock_values.clear();
        g_clock_index = 0;
        g_last_repair.clear();
        for (const json & v : c.at("clock_ms")) {
            g_clock_values.push_back(v.get<int64_t>());
        }

        se::pass_chain_options opts;
        if (c.contains("pass1_seed")) {
            opts.pass1_seed = seed_from_json(c.at("pass1_seed"));
        }
        opts.start_ms = c.at("start_ms").get<int64_t>();
        opts.now_ms   = &battery_now_ms;
        const json * runners = jget_ptr(c, "runners");
        if (runners != nullptr) {
            opts.null_recovery      = make_stage_runner(jget_ptr(*runners, "null_recovery"),      "null_recovery");
            opts.row_omission       = make_stage_runner(jget_ptr(*runners, "row_omission"),       "row_omission");
            opts.identifier_fallback = make_stage_runner(jget_ptr(*runners, "identifier_fallback"), "identifier_fallback");
            opts.date_supplement    = make_stage_runner(jget_ptr(*runners, "date_supplement"),    "date_supplement");
            opts.receipt_totals     = make_receipt_runner(jget_ptr(*runners, "receipt_totals"));
        }

        const json & expected = c.at("expected");
        if (expected.contains("throw") && !expected.at("throw").is_null()) {
            // a/b/c PROPAGATE: the runner's exception escapes the chain
            const std::string want = expected.at("throw").get<std::string>();
            check_throw(t, name,
                        [&] {
                            (void) se::run_pass_chain(c.at("record"),
                                                      c.at("predictions"), opts);
                        },
                        want);
            continue;
        }

        se::pass_chain_result result;
        try {
            result = se::run_pass_chain(c.at("record"), c.at("predictions"), opts);
        } catch (const std::exception & e) {
            ++t.failures;
            t.out << t.indent() << "UNEXPECTED THROW : " << name << ": "
                  << clip(e.what(), 200) << "\n";
            continue;
        }

        // the trace: fixed DAG order, one event per stage, each at most once
        ++t.assertions;
        if (result.trace.size() != 5) {
            ++t.failures;
            t.out << t.indent() << "TRACE SIZE MISMATCH : " << name << " got="
                  << result.trace.size() << " want=5\n";
        } else {
            const json & want_trace = expected.at("trace");
            for (size_t i = 0; i < 5; ++i) {
                const std::string ev = name + " trace[" + std::to_string(i) + "]";
                check_str(t, ev + ".stage", se::stage_name(result.trace[i].which),
                          want_trace.at(i).at("stage").get<std::string>());
                check_bool(t, ev + ".fired", result.trace[i].fired,
                           want_trace.at(i).at("fired"));
                check_bool(t, ev + ".swallowed", result.trace[i].swallowed,
                           want_trace.at(i).at("swallowed"));
                const json & want_error = want_trace.at(i).at("error");
                check_str(t, ev + ".error", result.trace[i].error,
                          want_error.is_null() ? std::string("")
                                               : want_error.get<std::string>());
                const json & want_budget = want_trace.at(i).at("budget_ms");
                if (!want_budget.is_null()) {
                    // null = not recorded (stages a/b/c); d/e always record
                    check_eq(t, ev + ".budget_ms", json(result.trace[i].budget_ms),
                             want_budget);
                }
            }
        }

        check_eq(t, name + " predictions", result.predictions,
                 expected.at("predictions"));
        check_eq(t, name + " usage", usage_to_json(result.usage),
                 expected.at("usage"));

        if (expected.contains("repair_checks")) {
            for (const auto & [stage_key, checks] :
                 expected.at("repair_checks").items()) {
                const auto it = g_last_repair.find(stage_key);
                if (it == g_last_repair.end()) {
                    ++t.failures;
                    t.out << t.indent() << "MISSING REPAIR : " << name << " stage "
                          << stage_key << " (runner never called)\n";
                    continue;
                }
                for (const auto & [key, want] : checks.items()) {
                    check_eq(t, name + " repair " + stage_key + "." + key,
                             it->second.contains(key) ? it->second.at(key)
                                                      : json(nullptr),
                             want);
                }
            }
        }
    }
}

void test_rejection_section(testing & t, const json & goldens) {
    const server_extraction_context ctx;
    const json & cases = goldens["sections"]["rejection"]["cases"];
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases[k];
        const std::string name = case_name(c, k, "rejection");
        const bool want_reject = c.at("reject").get<bool>();
        bool rejected = false;
        std::string message;
        try {
            ctx.parse_request(c.at("body"));
        } catch (const std::exception & e) {
            rejected = true;
            message  = e.what();
        }
        if (want_reject) {
            if (!rejected) {
                ++t.assertions;
                ++t.failures;
                t.out << t.indent() << "EXPECTED REJECTION : " << name << " (accepted; want \""
                      << clip(c.at("message").get<std::string>(), 200) << "\")\n";
                continue;
            }
            ++t.assertions;
            if (message == c.at("message").get<std::string>()) {
                continue;
            }
            ++t.failures;
            t.out << t.indent() << "REJECTION MESSAGE MISMATCH : " << name << "\n";
            t.out << t.indent() << "  got :  " << clip(message, 300) << "\n";
            t.out << t.indent() << "  want:  " << clip(c.at("message").get<std::string>(), 300)
                  << "\n";
        } else {
            check_no_throw(t, name, [&] { ctx.parse_request(c.at("body")); });
        }
    }
}

// ------------------------------------------------- hand-written: multi-slot

// The paladin-only per-slot chain admission: chains are admitted to slots as
// units and the 600 s deadline is CHAIN-SCOPED (deadline = admission + 600 s,
// backend.py:1377). Three slots admitted 100 s apart, each 500 s into its own
// chain when stage d fires: every chain's budget is 100 s. A global
// wall-clock deadline would instead clamp the late slots toward 0 — the
// discrimination this section exists for. Slots parallelize admission and
// queuing, never GPU passes (the S8 ENCODE-guard precedent serializes the
// forward passes by design; the decode half is the integration's).
void test_multi_slot_admission(testing & t) {
    struct slot_result {
        int64_t     budget = -1;
        bool        fired  = false;
        std::string error;
        int64_t     date_input_tokens = -1;
    };
    std::vector<slot_result> results(3);
    std::vector<std::thread> threads;
    threads.reserve(3);
    for (int slot = 0; slot < 3; ++slot) {
        threads.emplace_back([&, slot] {
            const int64_t admission_ms = (int64_t) slot * 100 * 1000;
            g_clock_values.assign({admission_ms + 500 * 1000});
            g_clock_index = 0;
            const json record = json::parse(R"({
                "fields": {"invoice_date": {"type": "date"}},
                "_date_supplement": {
                    "source_text": "The invoice is dated March 14th, 2025 and shipped April 2nd, 2025.",
                    "names": ["invoice_date"],
                    "dated": {"_ar_tasks": [["invoice_date", [1, 2, 3, 4], null]]},
                    "date_eos": 248046
                }
            })");
            const json predictions = json::parse(R"({
                "invoice_date": {"value": "1999-01-01", "valid": true,
                                 "complete": true, "tokens": 3}
            })");
            se::pass_chain_options opts;
            opts.start_ms = admission_ms;
            opts.now_ms   = &battery_now_ms;
            se::usage_inputs seed;
            seed.pass1.push_back(se::usage_unit{"pass1", 10, 8, 0});
            opts.pass1_seed = std::move(seed);
            int64_t seen_budget = -1;
            opts.date_supplement = [&seen_budget](const json &, int64_t budget_ms) {
                seen_budget = budget_ms;
                return std::map<std::string, se::requery_answer>{};
            };
            const se::pass_chain_result result =
                se::run_pass_chain(record, predictions, opts);
            results[slot].budget = seen_budget;
            results[slot].fired  = result.trace[3].fired;
            results[slot].error  = result.trace[3].error;
            results[slot].date_input_tokens = result.usage.input_tokens;
        });
    }
    for (std::thread & th : threads) {
        th.join();
    }
    for (int slot = 0; slot < 3; ++slot) {
        const std::string name = "multi_slot slot " + std::to_string(slot);
        check_eq(t, name + " budget (chain-scoped)", json(results[slot].budget),
                 json((int64_t) 100000));
        check_bool(t, name + " fired", results[slot].fired, json(true));
        check_str(t, name + " error", results[slot].error, "");
        // the dated task length (4) counts into THIS chain's input only
        check_eq(t, name + " input_tokens", json(results[slot].date_input_tokens),
                 json((int64_t) (10 /* pass-1 unit */ + 4)));
    }
    // admission itself is per-slot: the ENCODE-guard shape answers a
    // per-request 400, never a cross-slot failure.
    check_bool(t, "admission slot-local",
               se::admission_prompt_ok(2048, 2048, 8, 8)
                       && !se::admission_prompt_ok(2049, 2048, 1, 8),
               json(true));
}

// ------------------------------------------------- hand-written: byte gate

// The aggregate gate needs VALID multi-MiB rasters (validate_image decodes
// the full raster, mtmd-vision.cpp:528-534), so the battery builds its own
// PNGs: stored (uncompressed) deflate blocks over noise scanlines — a valid
// raster at multi-MiB file size without a zlib dependency. The decoded size
// is embedded.py:123-126 decoded_base64_size = len*3//4 − padding over the
// canonical re-encode (validate_image re-encodes, mtmd-vision.cpp:537).

std::string battery_crc32(const std::string & data) {
    uint32_t crc = 0xFFFFFFFFu;
    for (const unsigned char c : data) {
        crc ^= c;
        for (int bit = 0; bit < 8; ++bit) {
            crc = (crc & 1u) ? ((crc >> 1) ^ 0xEDB88320u) : (crc >> 1);
        }
    }
    crc ^= 0xFFFFFFFFu;
    std::string out(4, '\0');
    for (int i = 0; i < 4; ++i) {
        out[i] = (char) ((crc >> (8 * i)) & 0xFF);
    }
    return out;
}

std::string battery_adler32(const std::string & data) {
    uint32_t a = 1, b = 0;
    for (const unsigned char c : data) {
        a = (a + c) % 65521;
        b = (b + a) % 65521;
    }
    const uint32_t sum = (b << 16) | a;
    std::string out(4, '\0');
    for (int i = 0; i < 4; ++i) {
        out[i] = (char) ((sum >> (8 * (3 - i))) & 0xFF);
    }
    return out;
}

std::string battery_be32(uint32_t v) {
    std::string out(4, '\0');
    for (int i = 0; i < 4; ++i) {
        out[i] = (char) ((v >> (8 * (3 - i))) & 0xFF);
    }
    return out;
}

std::string battery_chunk(const std::string & type, const std::string & data) {
    return battery_be32((uint32_t) data.size()) + type + data
         + battery_crc32(type + data);
}

std::string battery_b64(const std::string & bytes) {
    static const char alphabet[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve((bytes.size() + 2) / 3 * 4);
    size_t i = 0;
    for (; i + 3 <= bytes.size(); i += 3) {
        const uint32_t v = ((uint32_t) (unsigned char) bytes[i] << 16)
                         | ((uint32_t) (unsigned char) bytes[i + 1] << 8)
                         | (uint32_t) (unsigned char) bytes[i + 2];
        out += alphabet[(v >> 18) & 63];
        out += alphabet[(v >> 12) & 63];
        out += alphabet[(v >> 6) & 63];
        out += alphabet[v & 63];
    }
    const size_t rem = bytes.size() - i;
    if (rem == 1) {
        const uint32_t v = (uint32_t) (unsigned char) bytes[i] << 16;
        out += alphabet[(v >> 18) & 63];
        out += alphabet[(v >> 12) & 63];
        out += "==";
    } else if (rem == 2) {
        const uint32_t v = ((uint32_t) (unsigned char) bytes[i] << 16)
                         | ((uint32_t) (unsigned char) bytes[i + 1] << 8);
        out += alphabet[(v >> 18) & 63];
        out += alphabet[(v >> 12) & 63];
        out += alphabet[(v >> 6) & 63];
        out += '=';
    }
    return out;
}

// A valid RGB PNG at roughly width*height*3 file bytes: filter-0 noise
// scanlines through stored deflate blocks. Deterministic LCG noise.
// pad_to (0 = off): append a tEXt ancillary chunk so the FILE lands on
// exactly pad_to bytes (stb skips ancillary chunks; the gate measures the
// decoded file bytes via the canonical re-encode, mtmd-vision.cpp:537).
std::string battery_png(int width, int height, size_t pad_to = 0) {
    std::string raw;
    raw.reserve((size_t) height * (1 + 3 * (size_t) width));
    uint32_t state = 0x1234567u;
    const size_t row_bytes = 1 + 3 * (size_t) width;
    for (int y = 0; y < height; ++y) {
        raw.push_back((char) 0); // filter: none
        for (size_t x = 0; x < 3 * (size_t) width; ++x) {
            state = state * 1103515245u + 12345u;
            raw.push_back((char) ((state >> 16) & 0xFF));
        }
    }
    (void) row_bytes;
    // zlib stream: header + stored blocks + adler32
    std::string zlib_stream;
    zlib_stream.push_back((char) 0x78);
    zlib_stream.push_back((char) 0x01); // (0x7801 % 31 == 0)
    size_t offset = 0;
    while (offset < raw.size() || raw.empty()) {
        const size_t take = std::min((size_t) 65535, raw.size() - offset);
        const bool final_block = offset + take >= raw.size();
        zlib_stream.push_back((char) (final_block ? 0x01 : 0x00)); // BFINAL, BTYPE=00
        zlib_stream.push_back((char) (take & 0xFF));
        zlib_stream.push_back((char) ((take >> 8) & 0xFF));
        const uint16_t nlen = (uint16_t) ~take;
        zlib_stream.push_back((char) (nlen & 0xFF));
        zlib_stream.push_back((char) ((nlen >> 8) & 0xFF));
        zlib_stream.append(raw, offset, take);
        offset += take;
        if (raw.empty()) {
            break; // an empty payload still gets one empty final stored block
        }
    }
    zlib_stream.append(battery_adler32(raw));

    std::string ihdr = battery_be32((uint32_t) width) + battery_be32((uint32_t) height);
    ihdr.push_back((char) 8);   // bit depth
    ihdr.push_back((char) 2);   // color type: truecolor RGB
    ihdr.push_back((char) 0);   // compression: deflate
    ihdr.push_back((char) 0);   // filter: adaptive
    ihdr.push_back((char) 0);   // interlace: none
    std::string png = "\x89PNG\r\n\x1a\n";
    png += battery_chunk("IHDR", ihdr);
    png += battery_chunk("IDAT", zlib_stream);
    if (pad_to > 0) {
        // ancillary chunks belong BEFORE IEND; the chunk costs 12 bytes of
        // overhead (len + type + crc), the rest is keyword + zero text
        const size_t deficit = pad_to - png.size() - 12; // room left for IEND
        if (deficit < 12 + 4) {
            return {}; // base too close to the target to pad
        }
        std::string text = "pad";
        text.push_back('\0'); // tEXt keyword separator
        text.append(deficit - 12 - text.size(), '\0');
        png += battery_chunk("tEXt", text);
    }
    png += battery_chunk("IEND", "");
    return png;
}

json battery_image_object(const std::string & b64) {
    json image = json::object();
    image["content_type"] = std::string("image/png");
    image["base64"]       = b64;
    return image;
}

json battery_body_with_images(int count, int width, int height) {
    json images = json::array();
    const std::string png = battery_png(width, height);
    const std::string b64 = battery_b64(png);
    for (int i = 0; i < count; ++i) {
        images.push_back(battery_image_object(b64));
    }
    json body = json::object();
    body["state"]  = std::string("text");
    body["fields"] = json::parse(R"({"a": {"type": "date"}})");
    body["images"] = images;
    return body;
}

// The parse_request tail gate (api.py:143-152; the sizes are
// decoded_base64_size = len*3//4 − padding over the canonical re-encode,
// embedded.py:123-126): per-image 4 MiB (mtmd-vision.h:35), aggregate 8 MiB
// (:36, strict >), count 4 (:34). The formula fix this section pins: the
// pre-battery helper subtracted (len − padding) instead of padding, which
// drives every unpadded canonical string negative — the (size_t) cast made
// the aggregate sum huge and REJECTED every media request (all five golden
// accept cases would fail). The small-PNG accept below is the direct
// regression guard.
void test_aggregate_byte_gate(testing & t) {
    const server_extraction_context ctx;

    // regression guard: a small valid PNG passes the gate with the CORRECT
    // decoded size (the old formula rejects it with a negative size)
    check_no_throw(t, "aggregate small png accepted",
                   [&] { ctx.parse_request(battery_body_with_images(1, 8, 8)); });

    // boundary: two images at EXACTLY 4 MiB each = exactly 8 MiB aggregate
    // -> accepted (both gates are strict >: mtmd-vision.cpp:495 per-image,
    // validate_total_image_bytes sum > MAX_IMAGES_BYTES)
    check_no_throw(t, "aggregate boundary 2x4MiB accepted",
                   [&] {
                       const std::string png =
                           battery_png(900, 820, 4 * 1024 * 1024);
                       if (png.empty()) {
                           throw std::runtime_error("boundary png pad failed");
                       }
                       json images = json::array();
                       const std::string b64 = battery_b64(png);
                       images.push_back(battery_image_object(b64));
                       images.push_back(battery_image_object(b64));
                       json body = json::object();
                       body["state"]  = std::string("text");
                       body["fields"] = json::parse(R"({"a": {"type": "date"}})");
                       body["images"] = images;
                       ctx.parse_request(body);
                   });

    // per-image limit precedes the aggregate: > 4 MiB decoded
    check_throw(t, "per-image 4.4MiB rejected",
                [&] { ctx.parse_request(battery_body_with_images(1, 900, 1700)); },
                "image exceeds the decoded byte limit");

    // aggregate: 4 × ~2.11 MiB ≈ 8.45 MiB > 8 MiB (count still within 4)
    check_throw(t, "aggregate 4x2.1MiB rejected",
                [&] { ctx.parse_request(battery_body_with_images(4, 900, 820)); },
                "images exceed the aggregate decoded byte limit");

    // 3 × ~2.11 MiB ≈ 6.3 MiB within the aggregate limit
    check_no_throw(t, "aggregate 3x2.1MiB accepted",
                   [&] { ctx.parse_request(battery_body_with_images(3, 900, 820)); });

    // the count limit still precedes everything media-side
    check_throw(t, "count limit rejected",
                [&] { ctx.parse_request(battery_body_with_images(5, 8, 8)); },
                "request exceeds the image count limit");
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
            << "usage: test-server-executor <goldens.json> [filter-regex]\n"
            << "goldens: tests/goldens/server-executor.json "
               "(regenerate: tests/heuristics/gen_server_executor.py)\n";
        return 2;
    }
    if (argc > 2) {
        t.set_filter(argv[2]);
    }

    const json goldens = json::parse(read_file(argv[1]));

    t.test("usage",            [&](testing &) { test_usage_section(t, goldens); });
    t.test("caps",             [&](testing &) { test_caps_section(t, goldens); });
    t.test("admission",        [&](testing &) { test_admission_section(t, goldens); });
    t.test("gating_plan",      [&](testing &) { test_gating_plan_section(t, goldens); });
    t.test("gating_apply",     [&](testing &) { test_gating_apply_section(t, goldens); });
    t.test("dag",              [&](testing &) { test_dag_section(t, goldens); });
    t.test("rejection",        [&](testing &) { test_rejection_section(t, goldens); });
    t.test("multi_slot_admission", [&](testing &) { test_multi_slot_admission(t); });
    t.test("aggregate_byte_gate",  [&](testing &) { test_aggregate_byte_gate(t); });

    return t.summary();
}