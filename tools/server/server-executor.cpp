// S12 Wave 2 — multi-pass orchestration executor implementation.
// Contract and reference pins: server-executor.h (read it first).

#include "server-executor.h"

#include "server-receipt-totals.h"
#include "server-row-omission.h"
#include "server-source-dates.h"
#include "server-source-rows.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <set>
#include <stdexcept>

namespace server_executor {

// ---------------------------------------------------------------------------
// json helpers (the ports' crash-equivalents never fire here: records and
// predictions are machine-built; see the row_omission header's domain notes.
// Where the reference indexes directly (prediction["valid"], original["tokens"])
// the port defaults and documents; the divergence is unreachable in-domain).
// ---------------------------------------------------------------------------
namespace {

const json * jget(const json & obj, const std::string & key) {
    if (!obj.is_object() || !obj.contains(key)) {
        return nullptr;
    }
    return &obj.at(key);
}

const json * jget_path(const json & obj, std::initializer_list<const char *> keys) {
    const json * cur = &obj;
    for (const char * key : keys) {
        cur = jget(*cur, key);
        if (cur == nullptr) {
            return nullptr;
        }
    }
    return cur;
}

// Python truthiness over the json domain (dict/list/str len, number != 0,
// bool/null direct) — same convention as server-receipt-totals py_truthy().
bool jtruthy(const json & v) {
    if (v.is_boolean()) {
        return v.get<bool>();
    }
    if (v.is_number()) {
        return v.get<double>() != 0.0;
    }
    if (v.is_string()) {
        return !v.get<std::string>().empty();
    }
    if (v.is_array() || v.is_object()) return v.size() != 0;
    return !v.is_null();
}

bool jtruthy_key(const json & obj, const char * key) {
    const json * v = jget(obj, key);
    return v != nullptr && jtruthy(*v);
}

// Python `type(x) in (int, float)` — numbers only, bool excluded
// (type(True) is bool, not int: backend.py:1183's receipt gate).
bool py_int_float(const json & v) {
    return v.is_number() && !v.is_boolean();
}

// Python == over the json domain (deep; numeric cross-type equality, dict
// key-set equality, list order). Used by the receipt update rule's
// `checked["value"] == predictions[name]["value"]` (backend.py:1272).
bool json_deep_equal(const json & a, const json & b) {
    if (a.is_boolean() || b.is_boolean()) {
        return a.is_boolean() && b.is_boolean() && a.get<bool>() == b.get<bool>();
    }
    if (a.is_number() && b.is_number()) {
        return a.get<double>() == b.get<double>();
    }
    if (a.is_number() != b.is_number()) {
        return false;
    }
    if (a.is_string() || b.is_string()) {
        return a.is_string() && b.is_string()
            && a.get<std::string>() == b.get<std::string>();
    }
    if (a.is_null() || b.is_null()) {
        return a.is_null() && b.is_null();
    }
    if (a.is_array()) {
        if (!b.is_array() || a.size() != b.size()) {
            return false;
        }
        for (size_t i = 0; i < a.size(); ++i) {
            if (!json_deep_equal(a.at(i), b.at(i))) {
                return false;
            }
        }
        return true;
    }
    if (a.is_object()) {
        if (!b.is_object() || a.size() != b.size()) {
            return false;
        }
        for (const auto & entry : a.items()) {
            if (!b.contains(entry.k) || !json_deep_equal(entry.v, b.at(entry.k))) {
                return false;
            }
        }
        return true;
    }
    return false;
}

// record["input"] truthiness (backend.py:1090: `record["input"]`).
bool record_input(const json & record) {
    const json * input = jget(record, "input");
    return input != nullptr && jtruthy(*input);
}

// The annotations map: record._meta.extraction_contract.fields ({} default).
json annotations_of(const json & record) {
    const json * fields_ann =
        jget_path(record, {"_meta", "extraction_contract", "fields"});
    if (fields_ann != nullptr && fields_ann->is_object()) {
        return *fields_ann;
    }
    return json::object();
}

std::string spec_string(const json & spec, const char * key) {
    const json * v = jget(spec, key);
    if (v != nullptr && v->is_string()) {
        return v->get<std::string>();
    }
    return {};
}

// set(annotation) != {"query_fields"} — the annotation carries exactly one key.
bool annotation_is_query_fields(const json & ann) {
    return ann.is_object() && ann.size() == 1 && ann.contains("query_fields");
}

bool annotation_is_image_row_fields(const json & ann) {
    return ann.is_object() && ann.size() == 1 && ann.contains("image_row_fields");
}

// ownership == {"parent": parent, "index": ordinal} — dict equality: exactly
// these two keys with these values (batch_completion.py:96, :180).
bool annotation_is_parent_index(const json & ownership,
                                const std::string & parent,
                                int ordinal) {
    if (!ownership.is_object() || ownership.size() != 2) {
        return false;
    }
    const json * p = jget(ownership, "parent");
    const json * i = jget(ownership, "index");
    return p != nullptr && p->is_string() && p->get<std::string>() == parent
        && i != nullptr && i->is_number_integer() && i->get<int64_t>() == ordinal;
}

// child.get("nullable", True) is not True — absent defaults to True (ok);
// present must be exactly boolean true (batch_completion.py:97).
bool child_nullable_true(const json & child) {
    const json * v = jget(child, "nullable");
    if (v == nullptr) {
        return true;
    }
    return v->is_boolean() && v->get<bool>();
}

// `name in record.get("_source_row_gates", ())` — the gates are a LIST
// (backend.py:201-206), membership is string equality (batch_completion.py:99).
bool in_row_gates(const json & record, const std::string & name) {
    const json * gates = jget(record, "_source_row_gates");
    if (gates == nullptr || !gates->is_array()) {
        return false;
    }
    for (const json & gate : *gates) {
        if (gate.is_string() && gate.get<std::string>() == name) {
            return true;
        }
    }
    return false;
}

// `parent in plan` membership for the dict-shaped plans (_financial_line_plans,
// _list_source_bounds — machine-built dicts; batch_completion.py:88, :166).
bool in_plan_member(const json * plan_root, const std::string & parent) {
    return plan_root != nullptr && plan_root->is_object()
        && plan_root->contains(parent);
}

// Re-stamp the seed's pass-1 units from the folded predictions (stages a/b
// fold tokens/retry_input_tokens into predictions; the usage block's first
// sums read outputs[:len(tasks)] — backend.py:1590-1592, 1629-1631 — which
// carry the fold because _ar returns the shared _ar_all predictions).
void restamp_units(usage_inputs & usage, const json & predictions) {
    if (!predictions.is_object()) {
        return;
    }
    for (usage_unit & u : usage.pass1) {
        if (!predictions.contains(u.name)) {
            continue;
        }
        const json & p = predictions.at(u.name);
        const json * tokens = jget(p, "tokens");
        if (tokens != nullptr && tokens->is_number()) {
            u.tokens = tokens->get<int64_t>();
        }
        const json * retry = jget(p, "retry_input_tokens");
        u.retry_input_tokens =
            retry != nullptr && retry->is_number() ? retry->get<int64_t>() : 0;
    }
}

// A task triple's ids length: [name, ids, media] -> len(ids).
int64_t task_ids_len(const json & task) {
    if (!task.is_array() || task.size() < 2 || !task.at(1).is_array()) {
        return 0;
    }
    return (int64_t) task.at(1).size();
}

// A task triple's name (task[0]); empty when malformed.
std::string task_name(const json & task) {
    if (task.is_array() && !task.empty() && task.at(0).is_string()) {
        return task.at(0).get<std::string>();
    }
    return {};
}

}  // namespace

// ---------------------------------------------------------------------------
// Stages
// ---------------------------------------------------------------------------
const char * stage_name(stage s) {
    switch (s) {
    case stage::null_recovery:       return "null_recovery";
    case stage::row_omission:        return "row_omission";
    case stage::identifier_fallback: return "identifier_fallback";
    case stage::date_supplement:     return "date_supplement";
    case stage::receipt_totals:      return "receipt_totals";
    case stage::stage_count:         break;
    }
    return "?";
}

bool stage_swallows(stage s) {
    // audit report §1: failures in d/e are swallowed; a/b/c propagate.
    return s == stage::date_supplement || s == stage::receipt_totals;
}

int cap_for(int max_new_tokens) {
    if (max_new_tokens != ref::max_output_tokens
            && max_new_tokens != ref::inventory_output_tokens
            && max_new_tokens != ref::receipt_selector_tokens) {
        throw std::runtime_error(
            "extraction executor: max_new_tokens must be 256 (ordinary), "
            "2048 (inventory) or 8 (receipt-selector)");
    }
    return max_new_tokens;
}

// ---------------------------------------------------------------------------
// Folded-retry token accounting (backend.py:1584-1643) — mirrors the
// reference term for term (the header carries the line-by-line citation).
// ---------------------------------------------------------------------------
usage_output compute_usage(const usage_inputs & in) {
    usage_output out;
    out.state_tokens = in.state_tokens;

    // input_tokens (backend.py:1587-1604)
    int64_t input_tokens = 0;
    for (const usage_unit & u : in.pass1) {
        input_tokens += u.input_length;
    }
    if (in.has_typed_item) {
        input_tokens += in.typed_item_length;
    }
    for (const usage_unit & u : in.pass1) {
        input_tokens += u.retry_input_tokens; // folded recoveries
    }
    for (const fallback_account & f : in.fallback) {
        // the double-count correction (backend.py:1593-1599): the merged
        // retry_input_tokens minus the attempt's own
        input_tokens += f.retry_input_tokens - f.attempt_retry_input_tokens;
    }
    for (const usage_unit & u : in.date) {
        input_tokens += u.input_length;
    }
    for (const usage_unit & u : in.receipt) {
        input_tokens += u.input_length;
    }
    input_tokens -= in.unexecuted_input_sum; // cohort-gating omissions

    // input_work (backend.py:1605-1612)
    const int64_t input_work = (int64_t) in.pass1.size()
                             + (in.has_typed_item ? 1 : 0)
                             - in.unexecuted_count
                             + (int64_t) in.fallback.size()
                             + (int64_t) in.date.size()
                             + (int64_t) in.receipt.size();

    // image_tokens (backend.py:1613-1620): first media task, else the typed
    // item, when the request carries media; else 0.
    int64_t image_tokens = 0;
    if (in.has_media) {
        if (!in.pass1.empty()) {
            image_tokens = in.image_tokens_first_task;
        } else if (in.has_typed_item) {
            image_tokens = in.image_tokens_typed_item;
        }
    }
    out.image_tokens = image_tokens;

    // schema_tokens (backend.py:1622-1624)
    out.schema_tokens = std::max<int64_t>(
        0, input_tokens - (in.state_tokens + image_tokens) * input_work);
    out.input_tokens = input_tokens;

    // output_tokens (backend.py:1629-1633): pass-1 units + fallback RAW +
    // date + receipt.
    int64_t output_tokens = 0;
    for (const usage_unit & u : in.pass1) {
        output_tokens += u.tokens;
    }
    for (const fallback_account & f : in.fallback) {
        output_tokens += f.raw_tokens;
    }
    for (const usage_unit & u : in.date) {
        output_tokens += u.tokens;
    }
    for (const usage_unit & u : in.receipt) {
        output_tokens += u.tokens;
    }
    out.output_tokens = output_tokens;

    // passes (backend.py:1634-1643): max([1] + pass-1 tokens + MERGED fallback
    // + date + receipt). The metric definition, not a pass tally.
    int64_t passes = 1;
    for (const usage_unit & u : in.pass1) {
        passes = std::max(passes, u.tokens);
    }
    for (const fallback_account & f : in.fallback) {
        passes = std::max(passes, f.merged_tokens);
    }
    for (const usage_unit & u : in.date) {
        passes = std::max(passes, u.tokens);
    }
    for (const usage_unit & u : in.receipt) {
        passes = std::max(passes, u.tokens);
    }
    out.passes = passes;
    return out;
}

// ---------------------------------------------------------------------------
// Fold rules (pure)
// ---------------------------------------------------------------------------
null_recovery_fold fold_null_recovery(int64_t original_tokens,
                                      int64_t alternative_tokens,
                                      int64_t retry_task_len) {
    // backend.py:1099-1115: tokens fold unconditionally; retry_input_tokens is
    // the repair task's own length.
    return {original_tokens + alternative_tokens, retry_task_len, false};
}

fallback_fold fold_identifier_fallback(int64_t original_tokens,
                                       int64_t original_retry_input_tokens,
                                       int64_t alternative_tokens,
                                       int64_t fallback_task_len) {
    // identifier_spelling.py:271-281
    return {original_tokens + alternative_tokens,
            original_retry_input_tokens + fallback_task_len};
}

omission_fold fold_row_omission(bool    original_has_tokens,
                                int64_t original_tokens,
                                bool    alternative_has_tokens,
                                int64_t alternative_tokens,
                                int64_t original_retry_input_tokens,
                                int64_t retry_task_len) {
    // row_omission.py:139-190 merge stamp: original + alternative-or-0.
    return {(original_has_tokens ? original_tokens : 0)
                + (alternative_has_tokens ? alternative_tokens : 0),
            (original_retry_input_tokens) + retry_task_len};
}

// ---------------------------------------------------------------------------
// First-item/cohort gating (batch_completion.py:328-449)
// ---------------------------------------------------------------------------
cohort_plan plan_cohort_gating(const json & record,
                               const std::vector<gating_task> & tasks) {
    cohort_plan plan;
    plan.task_list = tasks;

    // generate() gate (batch_completion.py:345-350): the record flag and no
    // recovery nesting. The kwargs check (set(kwargs) - _BATCHED_KEYS -
    // _SHARED_KEYS) is integration-side: the integration only reaches this
    // path with the batchable kwargs of _ar_all (backend.py:966-999).
    plan.gated = jtruthy_key(record, "_first_item_list_gating")
              && !jtruthy_key(record, "_null_recovery");
    if (!plan.gated) {
        // Ungated: everything runs in one submission, no omissions possible.
        plan.first_batch.reserve(tasks.size());
        for (size_t i = 0; i < tasks.size(); ++i) {
            plan.first_batch.push_back(i);
        }
        return plan;
    }

    // _ordinary_lists (:66-127)
    const json fields = jget(record, "fields") != nullptr
                          ? record.at("fields")
                          : json::object();
    const json annotations = annotations_of(record);
    const json * bounds = jget(record, "_list_source_bounds");
    const json * plans_root = jget(record, "_financial_line_plans");

    std::map<std::string, size_t> index_of;
    for (size_t i = 0; i < tasks.size(); ++i) {
        index_of[tasks[i].name] = i;
    }
    if (index_of.size() != tasks.size()) {
        // batch_completion.py:78-79: ValueError("AR task names must be
        // distinct") — machine-built tasks are duplicate-free; the port's
        // crash-equivalent.
        throw std::invalid_argument("AR task names must be distinct");
    }

    std::set<std::string> claimed;
    const char * forbidden[] = {
        "_physical_row_scope", "_image_row_inventory", "_image_row_proposal"};

    for (const auto & entry : annotations.items()) {
        const std::string & parent = entry.k;
        const json & annotation = entry.v;
        const json * spec_p = jget(fields, parent);
        const json spec = spec_p != nullptr ? *spec_p : json::object();
        const json * queries_p = jget(annotation, "query_fields");
        const json * items_p = jget(spec, "items");
        // item type: dict -> its "type", else the value itself (:80-81)
        std::string kind;
        if (items_p != nullptr && items_p->is_object()) {
            kind = spec_string(*items_p, "type");
        } else if (items_p != nullptr && items_p->is_string()) {
            kind = items_p->get<std::string>();
        }
        const bool kind_ok =
            kind == "text" || kind == "number" || kind == "date";
        bool forbidden_hit = false;
        for (const char * key : forbidden) {
            if (jtruthy_key(spec, key)) {
                forbidden_hit = true;
                break;
            }
        }

        if (spec_string(spec, "type") != "list" || !kind_ok
                || jtruthy_key(spec, "knowledge")
                || !annotation_is_query_fields(annotation) || queries_p == nullptr
                || !queries_p->is_array() || queries_p->size() < 2
                || forbidden_hit || index_of.count(parent) != 0
                || in_plan_member(plans_root, parent)
                || in_plan_member(bounds, parent)) {
            continue;
        }

        std::vector<size_t> indices;
        bool valid = true;
        size_t ordinal = 0;
        for (const json & q : *queries_p) {
            ++ordinal;
            const std::string name =
                q.is_string() ? q.get<std::string>() : std::string();
            const json * child_p = jget(fields, name);
            const json child = child_p != nullptr ? *child_p : json::object();
            const json * ownership_p = jget(annotations, name);
            const json ownership =
                ownership_p != nullptr ? *ownership_p : json::object();
            bool child_forbidden = false;
            for (const char * key : forbidden) {
                if (jtruthy_key(child, key)) {
                    child_forbidden = true;
                    break;
                }
            }
            // "enum" in child and None not in child["enum"] (:104-105): a
            // non-null-containing enum disqualifies the child; a non-array
            // enum never contains None (the `in` on a non-container is
            // False for None) -> invalid, matching the reference.
            const json * enum_p = jget(child, "enum");
            bool enum_ok = true;
            if (enum_p != nullptr) {
                if (!enum_p->is_array()) {
                    enum_ok = false;
                } else {
                    enum_ok = std::any_of(enum_p->begin(), enum_p->end(),
                                          [](const json & v) { return v.is_null(); });
                }
            }
            // name == item_name(parent, ordinal) — the ported schema.py:32-36
            const std::string expected =
                source_rows_list_item_name(parent, (int) ordinal);
            if (name != expected || index_of.count(name) == 0
                    || claimed.count(name) != 0
                    || !annotation_is_parent_index(ownership, parent,
                                                   (int) ordinal)
                    || !(spec_string(child, "type") == "text"
                         || spec_string(child, "type") == "number"
                         || spec_string(child, "type") == "date")
                    || !child_nullable_true(child) || child_forbidden
                    || in_row_gates(record, name) || !enum_ok) {
                valid = false;
                break;
            }
            indices.push_back(index_of[name]);
        }
        if (valid) {
            // :110-112 — queries are duplicate-free by the claimed gate, so
            // indices are duplicate-free too; claimed updates after the loop.
            for (const json & q : *queries_p) {
                claimed.insert(q.is_string() ? q.get<std::string>()
                                             : std::string());
            }
            plan.groups.push_back({parent, std::move(indices)});
        }
    }

    // _row_cohorts (:150-198)
    for (const auto & entry : annotations.items()) {
        const std::string & parent = entry.k;
        const json & annotation = entry.v;
        const json * queries_p = jget(annotation, "image_row_fields");
        const json * spec_p = jget(fields, parent);
        const json spec = spec_p != nullptr ? *spec_p : json::object();
        if (!annotation_is_image_row_fields(annotation)
                || !jtruthy_key(spec, "_image_row_inventory")
                || index_of.count(parent) == 0 || queries_p == nullptr
                || !queries_p->is_array() || queries_p->size() <= 8
                || in_plan_member(bounds, parent)
                || in_plan_member(plans_root, parent)) {
            continue;
        }
        const json * items_p = jget(spec, "items");
        if (items_p == nullptr || !items_p->is_object()
                || spec_string(*items_p, "type") != "object") {
            continue;
        }
        const json * props_p = jget(*items_p, "properties");
        std::vector<std::string> text_keys;
        if (props_p != nullptr && props_p->is_object()) {
            for (const auto & prop : props_p->items()) {
                if (spec_string(prop.v, "type") == "text") {
                    text_keys.push_back(prop.k);
                }
            }
        }
        if (text_keys.empty()) {
            continue;
        }
        gating_cohort cohort;
        cohort.parent = parent;
        cohort.inventory = index_of[parent];
        bool valid = true;
        size_t ordinal = 0;
        for (const json & q : *queries_p) {
            ++ordinal;
            const std::string name =
                q.is_string() ? q.get<std::string>() : std::string();
            const json * child_p = jget(fields, name);
            const json child = child_p != nullptr ? *child_p : json::object();
            const json * ownership_p = jget(annotations, name);
            const json ownership =
                ownership_p != nullptr ? *ownership_p : json::object();
            if (name != source_rows_list_item_name(parent, (int) ordinal)
                    || index_of.count(name) == 0
                    || !annotation_is_parent_index(ownership, parent,
                                                   (int) ordinal)
                    || spec_string(child, "type") != "object"
                    || !jtruthy_key(child, "_image_row_proposal")) {
                valid = false;
                break;
            }
            cohort.proposals.push_back(index_of[name]);
        }
        if (valid) {
            cohort.text_keys = std::move(text_keys);
            plan.cohorts.push_back(std::move(cohort));
        }
    }

    // tails (:369-373): group[1:] ∪ proposals[8:].
    std::set<size_t> tail_set;
    for (const gating_group & g : plan.groups) {
        for (size_t i = 1; i < g.indices.size(); ++i) {
            tail_set.insert(g.indices[i]);
        }
    }
    for (const gating_cohort & c : plan.cohorts) {
        for (size_t i = 8; i < c.proposals.size(); ++i) {
            tail_set.insert(c.proposals[i]);
        }
    }
    plan.tails.assign(tail_set.begin(), tail_set.end());
    for (size_t i = 0; i < tasks.size(); ++i) {
        if (tail_set.count(i) == 0) {
            plan.first_batch.push_back(i);
        }
    }
    return plan;
}

json unused_row_proposal_result(const std::string & marker) {
    // batch_completion.py:390-398 omit(): the raw result shape (the
    // prediction-level unused_prediction :18-25 is the parse-side mirror the
    // integration applies; the executor carries the result shape).
    json result = json::object();
    result["_clair_unused_row_proposal"] = true;
    result[marker] = true;
    json meta = json::object();
    meta["completion_tokens"] = 0;
    result["meta_info"] = meta;
    return result;
}

gating_outcome apply_cohort_gating(const cohort_plan & plan,
                                   const std::vector<bool> & head_null,
                                   const std::vector<std::optional<json>> & cohort_proofs) {
    gating_outcome out;
    if (!plan.gated) {
        // one submission, nothing omitted (generate() took the plain path)
        return out;
    }
    if (head_null.size() != plan.groups.size()
            || cohort_proofs.size() != plan.cohorts.size()) {
        throw std::invalid_argument(
            "gating outcomes differ from the plan (caller contract)");
    }

    // The decision step runs after the first submission (batch_completion.py:
    // 399-427): a null head omits its group's tails; a proven cohort omits
    // its proposals past 8; everything else continues to the second
    // submission.
    std::vector<size_t> continued;
    for (size_t g = 0; g < plan.groups.size(); ++g) {
        const gating_group & group = plan.groups[g];
        if (head_null[g]) {
            // _completed_null(results[group[0]], eos, tokenizer) — the
            // integration computes the head test (decode needed).
            for (size_t i = 1; i < group.indices.size(); ++i) {
                const size_t idx = group.indices[i];
                out.omitted.push_back(idx);
                out.omitted_results.push_back(
                    unused_row_proposal_result("_first_item_unexecuted"));
                out.unexecuted[plan.task_list[idx].name] =
                    plan.task_list[idx].input_length;
            }
        } else {
            for (size_t i = 1; i < group.indices.size(); ++i) {
                continued.push_back(group.indices[i]);
            }
        }
    }
    for (size_t c = 0; c < plan.cohorts.size(); ++c) {
        const gating_cohort & cohort = plan.cohorts[c];
        const std::optional<json> & proof = cohort_proofs[c];
        json proof_entry = json::object();
        proof_entry["parent"] = cohort.parent;
        proof_entry["proof"] = proof.has_value() ? *proof : json(nullptr);
        proof_entry["fallback"] = !proof.has_value();
        out.proofs.push_back(std::move(proof_entry));
        if (!proof.has_value()) {
            // None => fallback: the proposals past 8 continue.
            for (size_t i = 8; i < cohort.proposals.size(); ++i) {
                continued.push_back(cohort.proposals[i]);
            }
        } else {
            for (size_t i = 8; i < cohort.proposals.size(); ++i) {
                const size_t idx = cohort.proposals[i];
                out.omitted.push_back(idx);
                out.omitted_results.push_back(
                    unused_row_proposal_result("_row_cohort_unexecuted"));
                out.unexecuted[plan.task_list[idx].name] =
                    plan.task_list[idx].input_length;
            }
        }
    }
    std::sort(continued.begin(), continued.end()); // submit(sorted(continued))
    out.continued = std::move(continued);
    return out;
}

// ---------------------------------------------------------------------------
// Per-slot pass-chain admission
// ---------------------------------------------------------------------------
int64_t chain_budget::supplement_budget_ms(int64_t stage_timeout_s,
                                           int64_t now_ms) const {
    // backend.py:1441-1447, 1468-1474: timeout=max(0, min(600, deadline−now)).
    const int64_t stage_ms = stage_timeout_s * 1000;
    const int64_t remaining = deadline_ms - now_ms;
    return std::max<int64_t>(0, std::min(stage_ms, remaining));
}

bool admission_prompt_ok(int64_t prompt_tokens, int64_t n_ubatch,
                         int64_t span_count, int64_t max_pool_spans) {
    // The ENCODE-guard shape (server-context.cpp:4315-4332, S8 audit record):
    // the extraction head reads the whole prompt in one memory-less pass;
    // a rejection there is answered per-request with a 400, never allowed
    // to fail every slot.
    return prompt_tokens <= n_ubatch && span_count <= max_pool_spans;
}

// ---------------------------------------------------------------------------
// The fixed DAG
// ---------------------------------------------------------------------------
namespace {

int64_t default_now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::steady_clock::now().time_since_epoch()).count();
}

// max(0, min(stage_timeout_s * 1000, deadline_ms − now)) — the reference's
// per-supplement wait_for timeout (backend.py:1441-1447, 1468-1474).
int64_t budget_ms_for(int64_t stage_timeout_s, int64_t deadline_ms,
                      int64_t (*now_fn)()) {
    return std::max<int64_t>(
        0, std::min(stage_timeout_s * 1000, deadline_ms - now_fn()));
}

// Final usage assembly: compute_usage over the seed + stage contributions.
pass_chain_result finish_chain(pass_chain_result result,
                               const usage_inputs & usage) {
    result.usage = compute_usage(usage);
    return result;
}

}  // namespace

pass_chain_result run_pass_chain(const json & record,
                                 const json & predictions,
                                 const pass_chain_options & opts) {
    pass_chain_result result;
    result.predictions = predictions;

    usage_inputs usage = opts.pass1_seed;
    const int64_t deadline_ms = opts.start_ms + ref::request_timeout_s * 1000;
    const auto now_fn = opts.now_ms != nullptr ? opts.now_ms : default_now_ms;
    const auto remaining_ms = [&]() {
        return std::max<int64_t>(0, deadline_ms - now_fn());
    };

    // -- stage a: null recovery (backend.py:1066-1116) ----------------------
    // Trigger: RECOVER_NULLS (class constant, backend.py:404) AND NOT
    // record._null_recovery. The field-selection predicate is pure (:1067-
    // 1098); the prompt surgery + decode go through the runner. PROPAGATES.
    {
        stage_event ev;
        ev.which = stage::null_recovery;
        const bool in_recovery = jtruthy_key(record, "_null_recovery");
        if (!in_recovery) {
            std::vector<std::string> fields;
            if (result.predictions.is_object()) {
                // hoisted lookups (the reference's nested .get chains)
                const json * fields_obj = jget(record, "fields");
                const json * meta_p = jget(record, "_meta");
                const json * temporal_p =
                    meta_p != nullptr ? jget(*meta_p, "printed_temporal") : nullptr;
                const json * numbers_p =
                    meta_p != nullptr ? jget(*meta_p, "printed_numbers") : nullptr;
                const json * contract_p = meta_p != nullptr
                    ? jget(*meta_p, "extraction_contract")
                    : nullptr;
                const json * contract_fields = contract_p != nullptr
                    ? jget(*contract_p, "fields")
                    : nullptr;
                for (const auto & entry : result.predictions.items()) {
                    const std::string & name = entry.k;
                    const json & prediction = entry.v;
                    // (prediction["valid"] and prediction["value"] is None)
                    // or prediction.get("failure_reason") == "not_in_source"
                    const bool valid_null = jtruthy_key(prediction, "valid")
                        && jget(prediction, "value") != nullptr
                        && jget(prediction, "value")->is_null();
                    const json * failure_p = jget(prediction, "failure_reason");
                    const bool not_in_source = failure_p != nullptr
                        && failure_p->is_string()
                        && failure_p->get<std::string>() == "not_in_source";
                    if (!(valid_null || not_in_source)) {
                        continue;
                    }
                    const json * spec_p = fields_obj != nullptr
                        ? jget(*fields_obj, name)
                        : nullptr;
                    if (spec_p == nullptr) {
                        continue; // machine-built: the spec always exists
                    }
                    if (jtruthy_key(*spec_p, "knowledge")) {
                        continue;
                    }
                    // name not in printed_temporal / printed_numbers (dict keys)
                    if ((temporal_p != nullptr && temporal_p->is_object()
                             && temporal_p->contains(name))
                            || (numbers_p != nullptr && numbers_p->is_object()
                                && numbers_p->contains(name))) {
                        continue;
                    }
                    const std::string type = spec_string(*spec_p, "type");
                    const bool type_ok = type == "number"
                        || (type == "text" && record_input(record));
                    if (!type_ok) {
                        continue;
                    }
                    // the annotation carries a truthy parent: excluded (:1092-1096)
                    const json * ann = contract_fields != nullptr
                        ? jget(*contract_fields, name)
                        : nullptr;
                    if (ann != nullptr && jtruthy_key(*ann, "parent")) {
                        continue;
                    }
                    fields.push_back(name);
                }
            }
            if (!fields.empty()) {
                ev.fired = true;
                if (!opts.null_recovery) {
                    throw std::runtime_error(
                        "extraction executor: null-recovery runner is not available");
                }
                // repair context: {**record, flags, field list with the
                // instruction rule} (backend.py:1123-1158: COMPUTATION_
                // INSTRUCTION when the field has a grounding source,
                // RECOVERY_INSTRUCTION otherwise; the surgery + decode are
                // the runner's).
                json repair = record;
                repair["_null_recovery"] = true;
                repair["_ar_prefix"] = nullptr;
                repair["_ar_group_prefixes"] = json::array();
                repair["_ar_media_groups"] = json::array();
                json field_list = json::array();
                for (const std::string & name : fields) {
                    json field_entry = json::object();
                    field_entry["name"] = name;
                    const json * sources = jget(record, "_ar_sources");
                    const json * source = sources != nullptr
                                            ? jget(*sources, name)
                                            : nullptr;
                    if (source == nullptr) {
                        source = jget(record, "_ar_source");
                    }
                    field_entry["instruction"] =
                        (source != nullptr && !source->is_null())
                            ? "computation"
                            : "recovery";
                    field_list.push_back(std::move(field_entry));
                }
                repair["_null_recovery_fields"] = std::move(field_list);
                const std::map<std::string, requery_answer> answers =
                    opts.null_recovery(repair, remaining_ms());
                // fold rule (backend.py:1099-1115): tokens fold
                // unconditionally; the prediction is replaced only when the
                // alternative qualifies.
                for (const auto & [name, answer] : answers) {
                    if (!result.predictions.contains(name)) {
                        continue; // the runner answered outside the record
                    }
                    json & prediction = result.predictions.at(name);
                    const json * tokens_p = jget(prediction, "tokens");
                    const int64_t original_tokens = tokens_p != nullptr
                            && tokens_p->is_number()
                        ? tokens_p->get<int64_t>()
                        : 0;
                    const null_recovery_fold fold = fold_null_recovery(
                        original_tokens, answer.tokens, answer.retry_task_len);
                    // qualification (:1101-1110): grounded literal/whitespace
                    // ∨ numeric type ∨ (span ∧ confidence > p_null).
                    const json & alt = answer.prediction;
                    const json * grounding = jget(alt, "grounding_method");
                    const bool grounding_ok = grounding != nullptr
                        && grounding->is_string()
                        && (grounding->get<std::string>() == "literal_source"
                            || grounding->get<std::string>()
                                == "whitespace_normalized_source");
                    const json * fields_obj_q = jget(record, "fields");
                    const json * spec_p = fields_obj_q != nullptr
                        ? jget(*fields_obj_q, name)
                        : nullptr;
                    const std::string type = spec_p != nullptr
                            ? spec_string(*spec_p, "type")
                            : std::string();
                    const json * span_p = jget(alt, "span");
                    const json * conf_p = jget(alt, "confidence");
                    const json * pnull_p = jget(alt, "p_null");
                    // defaults per the reference's .get(..., 0.0) /
                    // .get(..., 1.0)
                    const double conf = conf_p != nullptr && conf_p->is_number()
                            ? conf_p->get<double>()
                            : 0.0;
                    const double pnull = pnull_p != nullptr && pnull_p->is_number()
                            ? pnull_p->get<double>()
                            : 1.0;
                    const bool confident = span_p != nullptr && !span_p->is_null()
                        && conf > pnull;
                    const json * alt_value = jget(alt, "value");
                    const bool qualifies = jtruthy_key(alt, "valid")
                        && alt_value != nullptr && !alt_value->is_null()
                        && (grounding_ok || type == "number" || confident);
                    if (qualifies) {
                        json merged = alt;
                        merged["null_recovered"] = true;
                        merged["tokens"] = fold.tokens;
                        merged["retry_input_tokens"] = fold.retry_input_tokens;
                        prediction = merged;
                    } else {
                        prediction["tokens"] = fold.tokens;
                        prediction["retry_input_tokens"] = fold.retry_input_tokens;
                    }
                }
                // the usage block's first sums read the folded outputs
                // (outputs[:len(tasks)] carry the _ar_all fold).
                restamp_units(usage, result.predictions);
            }
        }
        result.trace.push_back(ev);
    }

    // -- stage b: row omission (backend.py:1116-1119) ------------------------
    // prepare/merge are the ported pure functions; the gate inside prepare
    // (row_omission.py:14: both recovery flags) keeps the depth <= 2.
    // PROPAGATES.
    {
        stage_event ev;
        ev.which = stage::row_omission;
        const std::optional<row_omission_plan> plan =
            row_omission_prepare(record, result.predictions);
        if (plan.has_value()) {
            ev.fired = true;
            if (!opts.row_omission) {
                throw std::runtime_error(
                    "extraction executor: row-omission runner is not available");
            }
            const std::map<std::string, requery_answer> answers =
                opts.row_omission(plan->repair, remaining_ms());
            json alternatives = json::object();
            for (const auto & [name, answer] : answers) {
                // backend.py:1119-1120: the alternatives are the _ar_all
                // results, which carry the task's completion tokens; the
                // merge account folds them (row_omission.py:146-149).
                json alternative = answer.prediction;
                alternative["tokens"] = answer.tokens;
                alternatives[name] = std::move(alternative);
            }
            const auto merged =
                row_omission_merge(record, result.predictions, alternatives, *plan);
            result.predictions = merged.first;
            restamp_units(usage, result.predictions);
        }
        result.trace.push_back(ev);
    }

    // -- stage c: identifier-spelling fallback (backend.py:1415-1423) --------
    // fallback_record + merge_fallback (identifier_spelling.py:238-281) —
    // no Wave-1 port exists, the executor owns the pure half. PROPAGATES.
    {
        stage_event ev;
        ev.which = stage::identifier_fallback;
        std::set<std::string> selected;
        if (result.predictions.is_object()) {
            for (const auto & entry : result.predictions.items()) {
                const json * failure_p = jget(entry.v, "failure_reason");
                if (failure_p != nullptr && failure_p->is_string()
                        && failure_p->get<std::string>()
                            == "invalid_identifier_spelling") {
                    selected.insert(entry.k);
                }
            }
        }
        const json * fallback = jget(record, "_identifier_spelling_fallback");
        if (!selected.empty() && fallback != nullptr && fallback->is_object()) {
            json tasks = json::array();
            std::map<std::string, int64_t> lengths;
            const json * fallback_tasks = jget(*fallback, "_ar_tasks");
            if (fallback_tasks != nullptr && fallback_tasks->is_array()) {
                for (const json & task : *fallback_tasks) {
                    const std::string name = task_name(task);
                    if (name.empty() || selected.count(name) == 0) {
                        continue;
                    }
                    tasks.push_back(task);
                    lengths[name] = task_ids_len(task);
                }
            }
            if (!tasks.empty()) {
                ev.fired = true;
                if (!opts.identifier_fallback) {
                    throw std::runtime_error(
                        "extraction executor: identifier-fallback runner is not available");
                }
                json repair = *fallback;
                repair["_ar_tasks"] = std::move(tasks);
                repair["_ar_prefix"] = json::array();
                repair["_ar_group_prefixes"] = json::array();
                repair["_ar_media_groups"] = json::array();
                repair["_null_recovery"] = true;
                const std::map<std::string, requery_answer> answers =
                    opts.identifier_fallback(repair, remaining_ms());
                // merge_fallback (identifier_spelling.py:265-281): the merged
                // prediction carries the attempt, the stamp and the folded
                // account pair.
                for (const auto & [name, answer] : answers) {
                    if (!result.predictions.contains(name)) {
                        continue;
                    }
                    const json original = result.predictions.at(name);
                    const json * tokens_p = jget(original, "tokens");
                    const int64_t original_tokens = tokens_p != nullptr
                            && tokens_p->is_number()
                        ? tokens_p->get<int64_t>()
                        : 0;
                    const json * retry_p = jget(original, "retry_input_tokens");
                    const int64_t original_retry = retry_p != nullptr
                            && retry_p->is_number()
                        ? retry_p->get<int64_t>()
                        : 0;
                    const int64_t len = lengths.count(name) != 0
                            ? lengths.at(name)
                            : 0;
                    const fallback_fold fold = fold_identifier_fallback(
                        original_tokens, original_retry, answer.tokens, len);
                    json merged = answer.prediction;
                    merged["identifier_spelling_fallback"] = true;
                    merged["identifier_spelling_attempt"] = original;
                    merged["score_representation"] =
                        "native_json_scalar_fallback";
                    merged["tokens"] = fold.tokens;
                    merged["retry_input_tokens"] = fold.retry_input_tokens;
                    result.predictions[name] = merged;
                    // accounting: the RAW alternative tokens feed output_tokens
                    // (backend.py:1631), the MERGED tokens feed passes
                    // (:1637-1640), the retry delta feeds input_tokens
                    // (:1593-1599).
                    fallback_account account;
                    account.raw_tokens = answer.tokens;
                    account.merged_tokens = fold.tokens;
                    account.retry_input_tokens = fold.retry_input_tokens;
                    account.attempt_retry_input_tokens = original_retry;
                    usage.fallback.push_back(account);
                }
            }
        }
        result.trace.push_back(ev);
    }

    // -- stage d: date supplement (backend.py:1424-1454) ---------------------
    // SWALLOWS: on any runner failure the reference resets
    // (date_results, date_tasks) = ({}, []) — no accounting, no merge.
    {
        stage_event ev;
        ev.which = stage::date_supplement;
        const json * supplement = jget(record, "_date_supplement");
        if (supplement != nullptr && supplement->is_object()) {
            const json * source_text_p = jget(*supplement, "source_text");
            const json * names_p = jget(*supplement, "names");
            const json * dated_p = jget(*supplement, "dated");
            if (source_text_p != nullptr && source_text_p->is_string()
                    && names_p != nullptr && names_p->is_array()
                    && dated_p != nullptr && dated_p->is_object()) {
                // The reference constructs the DateSource at encode time
                // (backend.py:1319); the executor re-derives it from the
                // same text (machine-built: the construction already
                // succeeded at encode, so this cannot throw in-domain).
                source_date_source source(source_text_p->get<std::string>());
                // names filter (backend.py:1428-1433): the CURRENT pass value
                // is a string and NOT in source.support (span().first is the
                // support-membership test).
                std::vector<std::string> names;
                for (const json & n : *names_p) {
                    if (!n.is_string()) {
                        continue;
                    }
                    const std::string name = n.get<std::string>();
                    if (!result.predictions.is_object()
                            || !result.predictions.contains(name)) {
                        continue;
                    }
                    const json * value_p =
                        jget(result.predictions.at(name), "value");
                    if (value_p == nullptr || !value_p->is_string()) {
                        continue;
                    }
                    if (!source.span(value_p->get<std::string>()).first) {
                        names.push_back(name);
                    }
                }
                if (!names.empty()) {
                    ev.fired = true;
                    ev.budget_ms = budget_ms_for(
                        ref::date_supplement_timeout_s, deadline_ms, now_fn);
                    if (!opts.date_supplement) {
                        // backend unavailable: the reference's own swallow
                        // absorbs a date-supplement exception
                        // (backend.py:1453-1454) — same semantics, and the
                        // DAG CONTINUES into stage e.
                        ev.swallowed = true;
                        ev.error = "date-supplement runner is not available";
                    }
                    if (opts.date_supplement) {
                        try {
                        // the runner decodes the `dated` re-encode (the
                        // supplement carries date_eos + the constraints the
                        // encode-time record set, backend.py:1334-1345).
                        const std::map<std::string, requery_answer> answers =
                            opts.date_supplement(*supplement, ev.budget_ms);
                        json date_results = json::object();
                        for (const auto & [name, answer] : answers) {
                            date_results[name] = answer.prediction;
                        }
                        // annotate + merge (backend.py:1449-1451; the ports
                        // are battery-verified against the reference).
                        date_results = source.annotate_predictions(date_results,
                                                                   names);
                        result.predictions = source.merge_predictions(
                            result.predictions, date_results, names);
                        // accounting: date-task lengths (backend.py:1600) +
                        // the annotated result tokens (:1632).
                        const json * dated_tasks = jget(*dated_p, "_ar_tasks");
                        if (dated_tasks != nullptr && dated_tasks->is_array()) {
                            for (const json & task : *dated_tasks) {
                                usage_unit u;
                                u.name = task_name(task);
                                u.input_length = task_ids_len(task);
                                if (date_results.is_object()
                                        && date_results.contains(u.name)) {
                                    const json * t =
                                        jget(date_results.at(u.name), "tokens");
                                    u.tokens = t != nullptr && t->is_number()
                                            ? t->get<int64_t>()
                                            : 0;
                                }
                                usage.date.push_back(u);
                            }
                        }
                    } catch (const std::exception & e) {
                        // backend.py:1453-1454: (date_results, date_tasks) =
                        // ({}, []) — no accounting, no merge.
                        ev.swallowed = true;
                        ev.error = e.what();
                    }
                    }
                }
            }
        }
        result.trace.push_back(ev);
    }

    // -- stage e: receipt totals (backend.py:1455-1482) ----------------------
    // SWALLOWS: on failure the partial receipt_progress counts
    // (backend.py:1478-1481 reads it outside the try).
    {
        stage_event ev;
        ev.which = stage::receipt_totals;
        const json * sum_fields = jget(record, "_receipt_sum_fields");
        const bool has_sum_fields = sum_fields != nullptr && sum_fields->is_array()
            && !sum_fields->empty();
        if (has_sum_fields) {
            ev.fired = true;
            ev.budget_ms = budget_ms_for(
                ref::receipt_supplement_timeout_s, deadline_ms, now_fn);
            receipt_progress progress;
            try {
                // repair preparation (backend.py:1170-1240
                // _encode_receipt_repairs): the value/p_null/decoder gates,
                // then the ported prepare_task. The reference runs this in
                // the encoder inside the stage's try — a throw here is
                // swallowed like any stage-e failure.
                json source_rec = record;
                const json * receipt_fields = jget(record, "_receipt_source_fields");
                if (receipt_fields != nullptr && receipt_fields->is_object()) {
                    // the reference's prepare_task source carries the
                    // REQUEST fields (backend.py:1181), not the record's
                    // post-printed_numbers ones; the integration may carry
                    // them explicitly.
                    source_rec["fields"] = *receipt_fields;
                }
                json prepared = json::array();
                for (const json & n : *sum_fields) {
                    if (!n.is_string()) {
                        continue;
                    }
                    const std::string name = n.get<std::string>();
                    if (!result.predictions.is_object()
                            || !result.predictions.contains(name)) {
                        continue;
                    }
                    const json & previous = result.predictions.at(name);
                    const json * value_p = jget(previous, "value");
                    const json * pnull_p = jget(previous, "p_null");
                    const json * decoder_p = jget(previous, "decoder");
                    // type(value) in (int, float) ∧ finite ∧ decoder ==
                    // ar.VERSION ∧ type(p_null) in (int, float) ∧ 0 <= p_null
                    // <= 1 (backend.py:1183-1191)
                    if (value_p == nullptr || !py_int_float(*value_p)
                            || !std::isfinite(value_p->get<double>())
                            || decoder_p == nullptr || !decoder_p->is_string()
                            || decoder_p->get<std::string>() != ref::ar_version
                            || pnull_p == nullptr || !py_int_float(*pnull_p)
                            || !(pnull_p->get<double>() >= 0.0
                                 && pnull_p->get<double>() <= 1.0)) {
                        continue;
                    }
                    const json packet =
                        server_receipt_totals::prepare_task(source_rec, name, false);
                    if (packet.is_null()) {
                        continue;
                    }
                    json entry = json::object();
                    entry["name"] = name;
                    entry["packet"] = packet;
                    prepared.push_back(std::move(entry));
                }
                // the runner decodes the selector packets (batches of 32,
                // cap 8) and reports the progress; the executor applies the
                // validate/update rule (backend.py:1267-1290).
                json repair = json::object();
                repair["record"] = record;
                repair["predictions"] = result.predictions;
                repair["prepared"] = prepared;
                if (!opts.receipt_totals) {
                    throw std::runtime_error(
                        "receipt-totals runner is not available");
                }
                const auto decisions_all =
                    opts.receipt_totals(repair, ev.budget_ms, progress);
                for (const json & entry : prepared) {
                    const std::string name = entry.at("name").get<std::string>();
                    const json & packet = entry.at("packet");
                    const auto dit = decisions_all.find(name);
                    json decisions = json::object();
                    if (dit != decisions_all.end()) {
                        // {key: {**answer, "raw_json": answer["raw"]}}
                        // (backend.py:1264-1266)
                        for (const auto & [key, answer] : dit->second) {
                            json d = answer.prediction;
                            if (d.is_object() && d.contains("raw")) {
                                d["raw_json"] = d.at("raw");
                            }
                            decisions[key] = d;
                        }
                    }
                    const json checked =
                        server_receipt_totals::validate_result(packet, decisions);
                    const json * valid_p = jget(checked, "valid");
                    const json * checked_value = jget(checked, "value");
                    const json * scores_p = jget(checked, "selection_scores");
                    const bool has_previous =
                        result.predictions.is_object()
                        && result.predictions.contains(name);
                    const json * previous_value = has_previous
                        ? jget(result.predictions.at(name), "value")
                        : nullptr;
                    if (valid_p == nullptr || !jtruthy(*valid_p)
                            || checked_value == nullptr || checked_value->is_null()
                            || scores_p == nullptr || !jtruthy(*scores_p)
                            || (previous_value != nullptr
                                && json_deep_equal(*previous_value, *checked_value))) {
                        continue;
                    }
                    json update = json::object();
                    update["value"] = *checked_value;
                    update["valid"] = true;
                    update["complete"] = true;
                    update["decoder"] = "source_receipt_block_sum_v1";
                    update["span"] = nullptr;
                    const json * decimal_sum = jget(checked, "decimal_sum");
                    update["raw"] = decimal_sum != nullptr
                        ? *decimal_sum
                        : json(nullptr);
                    if (scores_p->is_object()) {
                        for (const auto & score : scores_p->items()) {
                            update[score.k] = score.v;
                        }
                    }
                    const json * previous_pnull = has_previous
                        ? jget(result.predictions.at(name), "p_null")
                        : nullptr;
                    update["p_null"] = previous_pnull != nullptr
                        ? *previous_pnull
                        : json(nullptr);
                    update["p_null_method"] =
                        "primary_numeric_ar_first_token_null_probability";
                    json operands = json::array();
                    const json * op_p = jget(checked, "operands");
                    if (op_p != nullptr && op_p->is_array()) {
                        for (const json & op : *op_p) {
                            json o = json::object();
                            o["span"] = jget(op, "span") != nullptr
                                ? *jget(op, "span")
                                : json(nullptr);
                            o["printed"] = jget(op, "printed") != nullptr
                                ? *jget(op, "printed")
                                : json(nullptr);
                            operands.push_back(std::move(o));
                        }
                    }
                    update["source_receipt_operands"] = std::move(operands);
                    int64_t token_sum = 0;
                    if (dit != decisions_all.end()) {
                        for (const auto & [key, answer] : dit->second) {
                            token_sum += answer.tokens;
                        }
                    }
                    update["tokens"] = token_sum;
                    result.predictions[name] = update;
                }
            } catch (const std::exception & e) {
                // backend.py:1475-1477: pass — the partial progress counts.
                ev.swallowed = true;
                ev.error = e.what();
            }
            // accounting from the progress (backend.py:1601 receipt-task
            // lengths + :1633 reading tokens), partial on failure: tasks and
            // readings are parallel by construction (extended together per
            // completed batch, backend.py:1017-1027).
            for (size_t i = 0; i < progress.tasks.size(); ++i) {
                usage_unit u;
                u.input_length = task_ids_len(progress.tasks[i]);
                if (i < progress.readings.size()) {
                    const json * t = jget(progress.readings[i], "tokens");
                    u.tokens = t != nullptr && t->is_number()
                        ? t->get<int64_t>()
                        : 0;
                }
                usage.receipt.push_back(u);
            }
            for (size_t i = progress.tasks.size(); i < progress.readings.size();
                    ++i) {
                // defensive: a reading without its task pair (unreachable in
                // the reference's batch discipline) still feeds the sums.
                usage_unit u;
                const json * t = jget(progress.readings[i], "tokens");
                u.tokens = t != nullptr && t->is_number() ? t->get<int64_t>() : 0;
                usage.receipt.push_back(u);
            }
        }
        result.trace.push_back(ev);
    }

    return finish_chain(std::move(result), usage);
}

}  // namespace server_executor