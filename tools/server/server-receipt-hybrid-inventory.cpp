// D7 ph1 receipt_hybrid_inventory SUBSET leaf (ruling (a′), see
// server-receipt-hybrid-inventory.h). Reference:
// clairic_runtime/receipt_hybrid_inventory.py (377 lines; sha256 provenance
// in tests/heuristics/receipt-totals.json meta). The shared surface
// (pattern engine, json layer, python mirrors, canonical, _blocks,
// _paragraphs, _compatible_currencies, _selection_scores, non_amount,
// MAX_* constants) comes from server-receipt-totals.h, defined once in
// server-receipt-totals.cpp; this TU is the module's own six functions
// plus its two ad-hoc patterns and its find/rfind mirrors.
//
// Fidelity notes:
// - The decision tail (line 242) is byte-identical to the receipt_totals
//   tail (line 296): the reference duplicates the literal between the two
//   modules, so this port duplicates it too (verified equal against both
//   reference lines at generation time).
// - The line-264 uniqueness assert is unreachable (header limit 7): no
//   assert mirror; paragraph spans are disjoint and occurrence ids are
//   unique N\d labels of one task.
// - The line-375 except mirrors the five reference classes
//   (ArithmeticError/AttributeError/KeyError/TypeError/ValueError); the
//   port raises nothing outside that set on reachable inputs (totals
//   header limit 9), so the C++ catch-all is observationally equal.

#include "server-receipt-hybrid-inventory.h"

#include "server-regex-vm.h"
#include "server-source-sums.h"
#include "server-unicode-classes.h"

#include <algorithm>
#include <cmath>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace server_receipt_hybrid_inventory {

namespace {

using server_receipt_totals::canonical;
using server_receipt_totals::jidx;
using server_receipt_totals::jsub;
using server_receipt_totals::non_amount_item;
using server_receipt_totals::py_dumps_compact;
using server_receipt_totals::py_dumps_default;
using server_receipt_totals::py_error;
using server_receipt_totals::py_len_error;
using server_receipt_totals::py_loads_strict;
using server_receipt_totals::py_loads_type_error;
using server_receipt_totals::py_strip_default;
using server_receipt_totals::py_truthy;
using server_receipt_totals::py_typename;
using server_receipt_totals::rt_blocks;
using server_receipt_totals::rt_isclose;
using server_receipt_totals::rt_max_blocks;
using server_receipt_totals::rt_metadata_spans;
using server_receipt_totals::rt_paragraphs;
using server_receipt_totals::rt_re_amount_gap;
using server_receipt_totals::rt_re_bridge;
using server_receipt_totals::rt_re_clock;
using server_receipt_totals::rt_re_component;
using server_receipt_totals::rt_re_component_connector;
using server_receipt_totals::rt_re_currency_code;
using server_receipt_totals::rt_re_record;
using server_receipt_totals::rt_re_total;
using server_receipt_totals::rt_regex;
using server_receipt_totals::rt_selection_scores;
using server_receipt_totals::u32;
using server_receipt_totals::u32s;
using server_receipt_totals::u32sv;

// receipt_hybrid_inventory.py:236 (shared with receipt_totals.py:290).
const char *const k_prefix_head =
    "Classify each source block using the entire supplied document.\n"
    "Original document:\n";

// receipt_hybrid_inventory.py:242 - byte-identical to the receipt_totals
// decision tail (receipt_totals.py:296).
const char *const k_decision_tail =
    "\nDecide whether the candidate block is one receipt record in the "
    "requested sum. Use its category, entity, date and the original "
    "requested scope. Return true if and only if this record's explicit "
    "total is one requested operand. A total label alone does not "
    "establish inclusion. Hotel, airline and claim-summary blocks remain "
    "candidates; include them only when the requested receipt scope "
    "includes them. A claim summary is not an additional underlying "
    "receipt. Do not separately select food, subtotal, tax, tip or other "
    "components already included in a total. A zero or refund remains a "
    "present amount. Distinct source records remain distinct even with "
    "equal totals. Do not calculate the sum. Return false for an excluded "
    "record; return null if the evidence does not determine its "
    "inclusion. No expected values are supplied. Return exactly one JSON "
    "Boolean or null, then end immediately.\n";

// receipt_hybrid_inventory.py:244 (the hybrid occurrence sentence).
const char *const k_occurrence_sentence =
    "When the candidate marks one exact occurrence, evaluate only that "
    "marked occurrence as a whole receipt total; its paragraph may "
    "contain multiple records or totals. Every candidate still requires "
    "its own category, entity, date and requested-scope decision.\n";

const char *const k_candidate_suffix_head = "\nCandidate source block: ";
const char *const k_occurrence_suffix_head =
    "\nCandidate exact source occurrence: ";

// The two ad-hoc patterns (compiled inline by the reference).
const rt_regex & re_marker_suffix() {
    static const rt_regex p(
        "[ \\t]+(?:method|reference|confirmation|booking|card|date|time)\\b",
        true);
    return p;
}
const rt_regex & re_line() {
    static const rt_regex p("(?m)^[^\\n]*\\n");
    return p;
}

// str.find("\n", from, to) / str.rfind("\n", lower, limit), codepoint
// domain; -1 when absent.
int64_t find_newline(u32sv s, size_t from, size_t to) {
    for (size_t i = from; i < to && i < s.size(); ++i) {
        if (s[i] == U'\n') return static_cast<int64_t>(i);
    }
    return -1;
}
int64_t rfind_newline(u32sv s, size_t lower, size_t limit) {
    if (limit > s.size()) limit = s.size();
    for (size_t i = limit; i-- > lower;) {
        if (s[i] == U'\n') return static_cast<int64_t>(i);
    }
    return -1;
}

// The gap char maps (the reference's join expressions): Sc -> repl.
u32s map_sc(u32sv s, size_t from, size_t to, u32 repl) {
    u32s out;
    if (from > to) from = to;
    for (size_t i = from; i < to && i < s.size(); ++i) {
        out += unicode_classes::uc_scur(s[i]) ? repl : s[i];
    }
    return out;
}

bool any_sc_local(u32sv s) {
    for (u32 cp : s) {
        if (unicode_classes::uc_scur(cp)) return true;
    }
    return false;
}

// len(x) for the json domain (the packet["tasks"] pre-try read).
int64_t py_len_local(const json & v) {
    if (v.is_array() || v.is_object()) return static_cast<int64_t>(v.size());
    if (v.is_string()) {
        return static_cast<int64_t>(
            server_regex_vm::utf8_decode(v.get<std::string>()).size());
    }
    py_len_error(v);
}

// unresolved_record_coverage's component_label closure (lines 49-60):
// the bridging _COMPONENT label above the item's left edge, or None.
std::optional<rt_regex::span> component_label(const u32s & src,
                                              const json & item,
                                              int64_t lower) {
    const int64_t left = jidx(jsub(item, "span"), 0).get<int64_t>();
    const size_t win =
        static_cast<size_t>(std::max<int64_t>(lower, left - 48));
    for (const auto & label :
         rt_re_component().finditer(src, win, static_cast<size_t>(left))) {
        const u32s gap =
            map_sc(src, static_cast<size_t>(label[1]),
                   static_cast<size_t>(left), U'$');
        if (rt_re_bridge().fullmatch(gap)) return label;
    }
    return std::nullopt;
}

// The metadata_marker closure (lines 62-73).
bool metadata_marker(const u32s & src, const rt_regex::span & match,
                     int64_t end, const json & monetary) {
    int64_t line_end = find_newline(src, static_cast<size_t>(match[1]),
                                    static_cast<size_t>(end));
    if (line_end < 0) line_end = end;
    for (size_t i = 0; i < monetary.size(); ++i) {
        const int64_t left =
            jidx(jsub(monetary.at(i), "span"), 0).get<int64_t>();
        if (match[1] <= left && left < line_end) return false;
    }
    const u32sv slice(
        src.data() + static_cast<size_t>(match[1]),
        static_cast<size_t>(line_end - match[1]));
    return re_marker_suffix().match(slice).has_value();
}

}  // namespace

// --------------------------------------------- unresolved_record_coverage

json unresolved_record_coverage(const std::string & source, int64_t start,
                                int64_t end, const json & monetary) {
    const u32s src = server_regex_vm::utf8_decode(source);

    // markers: the record phrase hits that are not metadata markers.
    std::vector<rt_regex::span> markers;
    for (const auto & m :
         rt_re_record().finditer(src, static_cast<size_t>(start),
                                 static_cast<size_t>(end))) {
        if (!metadata_marker(src, m, end, monetary)) markers.push_back(m);
    }
    std::set<int64_t> boundaries;
    boundaries.insert(start);
    boundaries.insert(end);
    std::set<int64_t> marker_starts;
    for (const auto & m : markers) {
        boundaries.insert(m[0]);
        marker_starts.insert(m[0]);
    }
    const std::vector<std::array<int64_t, 2>> metadata =
        rt_metadata_spans(source);

    // Boundary refinement: for each bridged component pair, split at the
    // lines whose content is neither an amount gap nor a record phrase.
    for (size_t pi = 0; pi + 1 < monetary.size(); ++pi) {
        const json & following = monetary.at(pi + 1);
        if (!component_label(src, following, start)) continue;
        const int64_t left =
            jidx(jsub(monetary.at(pi), "span"), 1).get<int64_t>();
        const int64_t right =
            jidx(jsub(following, "span"), 0).get<int64_t>();
        for (const auto & line :
             re_line().finditer(src, static_cast<size_t>(left),
                                static_cast<size_t>(right))) {
            bool overlapped = false;
            for (const auto & meta : metadata) {
                if (meta[0] < line[1] && line[0] < meta[1]) {
                    overlapped = true;
                    break;
                }
            }
            if (overlapped) continue;
            u32s gap = map_sc(src, static_cast<size_t>(line[0]),
                              static_cast<size_t>(line[1]), U' ');
            for (const rt_regex * p : {&rt_re_total(), &rt_re_component(),
                                       &rt_re_component_connector(),
                                       &rt_re_currency_code()}) {
                gap = p->sub(gap, U" ");
            }
            const u32sv line_text(
                src.data() + static_cast<size_t>(line[0]),
                static_cast<size_t>(line[1] - line[0]));
            if (!rt_re_amount_gap().fullmatch(gap) &&
                !rt_re_record().search(line_text)) {
                boundaries.insert(line[0]);
            }
        }
    }

    json unresolved = json::array();
    for (auto bi = boundaries.begin(); bi != boundaries.end(); ++bi) {
        const int64_t lower = *bi;
        auto nxt = std::next(bi);
        if (nxt == boundaries.end()) break;
        const int64_t upper = *nxt;
        std::vector<size_t> amounts;
        for (size_t i = 0; i < monetary.size(); ++i) {
            const int64_t l =
                jidx(jsub(monetary.at(i), "span"), 0).get<int64_t>();
            if (lower <= l && l < upper) amounts.push_back(i);
        }
        if (amounts.empty()) {
            if (marker_starts.count(lower)) {
                json u = json::object();
                json sp = json::array();
                sp.push_back(lower);
                sp.push_back(upper);
                u["span"] = sp;
                u["text"] = server_receipt_totals::cp_slice_str(
                    src, static_cast<size_t>(lower),
                    static_cast<size_t>(upper));
                u["reason"] =
                    std::string("record_without_numeric_total_candidate");
                unresolved.push_back(u);
            }
            continue;
        }
        std::vector<std::optional<rt_regex::span>> labels;
        for (size_t i : amounts) {
            labels.push_back(component_label(src, monetary.at(i), lower));
        }
        bool all_labels = true;
        for (const auto & l : labels) {
            if (!l) all_labels = false;
        }
        bool structured = marker_starts.count(lower) > 0;
        if (!structured && all_labels) {
            // Every label sits at its line start: the line prefix up to
            // the label is whitespace-only.
            for (size_t li = 0; li < labels.size(); ++li) {
                const rt_regex::span & label = *labels[li];
                const int64_t nl = rfind_newline(
                    src, static_cast<size_t>(lower),
                    static_cast<size_t>(label[0]));
                const int64_t slice_lo = std::max<int64_t>(lower, nl + 1);
                const std::string seg =
                    server_receipt_totals::cp_slice_str(
                        src, static_cast<size_t>(slice_lo),
                        static_cast<size_t>(label[0]));
                if (!py_strip_default(seg).empty()) {
                    all_labels = false;
                    break;
                }
            }
            structured = all_labels;
        }
        if (structured && all_labels) {
            json u = json::object();
            json sp = json::array();
            sp.push_back(lower);
            sp.push_back(upper);
            u["span"] = sp;
            u["text"] = server_receipt_totals::cp_slice_str(
                src, static_cast<size_t>(lower),
                static_cast<size_t>(upper));
            u["reason"] =
                std::string("component_amounts_without_whole_total_candidate");
            json ids = json::array();
            for (size_t i : amounts) {
                ids.push_back(jsub(monetary.at(i), "id"));
            }
            u["occurrence_ids"] = ids;
            unresolved.push_back(u);
        }
    }
    return unresolved;
}

// ---------------------------------------------------------------- inventory

json inventory(const json & task) {
    const std::string source_u8 = jsub(task, "input_text").get<std::string>();
    const u32s src = server_regex_vm::utf8_decode(source_u8);
    const std::vector<std::array<int64_t, 2>> metadata =
        rt_metadata_spans(source_u8);
    const json & cands = jsub(task, "candidates");

    json paragraphs = json::array();
    json unresolved = json::array();
    json unresolved_coverage = json::array();

    for (const auto & pair : rt_paragraphs(source_u8)) {
        const int64_t start = pair[0];
        const int64_t end = pair[1];
        std::vector<size_t> numbers;
        for (size_t ci = 0; ci < cands.size(); ++ci) {
            const int64_t cl =
                jidx(jsub(cands.at(ci), "span"), 0).get<int64_t>();
            if (start <= cl && cl < end) numbers.push_back(ci);
        }
        std::vector<size_t> monetary;
        for (size_t ci : numbers) {
            if (!non_amount_item(cands.at(ci), src, metadata)) {
                monetary.push_back(ci);
            }
        }
        const std::vector<std::array<int64_t, 2>> one = {{start, end}};
        const json blocks = rt_blocks(task, &one);
        json candidates = json::array();
        if (!blocks.is_null()) {
            for (size_t i = 0; i < blocks.size(); ++i) {
                const json & block = blocks.at(i);
                json c = json::object();
                c["kind"] = std::string("whole_total");
                c["occurrence"] = jsub(block, "total_occurrence");
                c["source_block"] = block;
                candidates.push_back(c);
            }
        } else if (!monetary.empty()) {
            json monetary_arr = json::array();
            for (size_t ci : monetary) monetary_arr.push_back(cands.at(ci));
            const json cov =
                unresolved_record_coverage(source_u8, start, end,
                                           monetary_arr);
            for (size_t i = 0; i < cov.size(); ++i) {
                unresolved_coverage.push_back(cov.at(i));
            }
            for (size_t ci : monetary) {
                const json & item = cands.at(ci);
                json occ = json::object();
                occ["id"] = jsub(item, "id");
                occ["span"] = jsub(item, "span");
                occ["printed"] = jsub(item, "printed");
                json c = json::object();
                c["kind"] = std::string("unresolved_occurrence");
                c["occurrence"] = occ;
                candidates.push_back(c);
            }
        } else {
            const std::string text = server_receipt_totals::cp_slice_str(
                src, static_cast<size_t>(start),
                static_cast<size_t>(end));
            const u32s t = server_regex_vm::utf8_decode(text);
            if (rt_re_record().search(t) || rt_re_total().search(t) ||
                rt_re_currency_code().search(t) || any_sc_local(t)) {
                json u = json::object();
                json sp = json::array();
                sp.push_back(start);
                sp.push_back(end);
                u["span"] = sp;
                u["text"] = text;
                unresolved.push_back(u);
            }
            continue;
        }
        json p = json::object();
        json sp = json::array();
        sp.push_back(start);
        sp.push_back(end);
        p["span"] = sp;
        p["text"] = server_receipt_totals::cp_slice_str(
            src, static_cast<size_t>(start),
            static_cast<size_t>(end));
        p["candidates"] = candidates;
        json numeric_ids = json::array();
        for (size_t ci : numbers) {
            numeric_ids.push_back(jsub(cands.at(ci), "id"));
        }
        p["numeric_occurrence_ids"] = numeric_ids;
        json meta_ids = json::array();
        for (size_t ci : numbers) {
            if (non_amount_item(cands.at(ci), src, metadata)) {
                meta_ids.push_back(jsub(cands.at(ci), "id"));
            }
        }
        p["metadata_occurrence_ids"] = meta_ids;
        json money_ids = json::array();
        for (size_t ci : monetary) {
            money_ids.push_back(jsub(cands.at(ci), "id"));
        }
        p["monetary_occurrence_ids"] = money_ids;
        paragraphs.push_back(p);
    }
    json out = json::object();
    out["paragraphs"] = paragraphs;
    out["unresolved"] = unresolved;
    out["unresolved_coverage"] = unresolved_coverage;
    return out;
}

// ---------------------------------------------------------- _from_sum_task

json from_sum_task(const json & task) {
    const json inv = inventory(task);
    const json & paragraphs = inv.at("paragraphs");
    const json & unresolved = inv.at("unresolved");
    const json & unresolved_coverage = inv.at("unresolved_coverage");
    if (!unresolved_coverage.empty()) return json();

    // descriptors: {**candidate, paragraph_span, source_paragraph}.
    json descriptors = json::array();
    for (size_t pi = 0; pi < paragraphs.size(); ++pi) {
        const json & paragraph = paragraphs.at(pi);
        const json & p_cands = jsub(paragraph, "candidates");
        for (size_t ci = 0; ci < p_cands.size(); ++ci) {
            const json & candidate = p_cands.at(ci);
            json d;
            for (const auto & kv : candidate.items()) d[kv.key()] = kv.value();
            d["paragraph_span"] = jsub(paragraph, "span");
            d["source_paragraph"] = jsub(paragraph, "text");
            descriptors.push_back(d);
        }
    }
    if (descriptors.empty() ||
        static_cast<int64_t>(descriptors.size()) > rt_max_blocks) {
        return json();
    }

    const std::string prefix =
        std::string(k_prefix_head) +
        jsub(task, "input_text").get<std::string>() +
        "\n\nRequested numeric field: " +
        jsub(task, "field").get<std::string>() +
        "\nOriginal field schema and instructions: " +
        py_dumps_compact(jsub(task, "field_spec")) + k_decision_tail +
        k_occurrence_sentence;

    json tasks = json::array();
    for (size_t di = 0; di < descriptors.size(); ++di) {
        const json & d = descriptors.at(di);
        std::string suffix;
        if (jsub(d, "kind").get<std::string>() == "whole_total") {
            suffix = std::string(k_candidate_suffix_head) +
                     py_dumps_compact(jsub(d, "source_block"));
        } else {
            suffix = std::string(k_occurrence_suffix_head) +
                     py_dumps_compact(d);
        }
        json t = json::object();
        t["occurrence_id"] = jsub(jsub(d, "occurrence"), "id");
        t["prompt"] = prefix + suffix;
        t["suffix"] = suffix;
        json schema = json::object();
        json types = json::array();
        types.push_back(std::string("boolean"));
        types.push_back(std::string("null"));
        schema["type"] = types;
        t["json_schema"] = schema;
        json grammar = json::object();
        grammar["ebnf"] = std::string("root ::= \"true\" | \"false\" | \"null\"");
        t["grammar"] = grammar;
        tasks.push_back(t);
    }
    // The reference's line-264 uniqueness assert is unreachable
    // (header limit 7): no mirror.

    json compat_rows = json::array();
    for (size_t pi = 0; pi < paragraphs.size(); ++pi) {
        json row = json::object();
        row["source_block"] = jsub(paragraphs.at(pi), "text");
        compat_rows.push_back(row);
    }
    json out = json::object();
    out["version"] = static_cast<int64_t>(1);
    out["kind"] = std::string("receipt-hybrid-paragraph-runtime-v1");
    out["sum_task"] = task;
    out["paragraphs"] = paragraphs;
    out["descriptors"] = descriptors;
    out["tasks"] = tasks;
    out["currency_compatible"] =
        server_receipt_totals::rt_compatible_currencies(task, compat_rows);
    out["unresolved_fragments_without_numeric_candidates"] = unresolved;
    out["shared_prefix"] = prefix;
    out["shared_prefix_sha256"] = server_receipt_totals::sha256_hex(prefix);
    out["diagnostic_only"] = false;
    out["public_repair_path"] = true;
    out["serving_admission_requires_backend_guard"] = true;
    out["runtime_changes"] = true;
    out["all_candidates_require_complete_decisions"] = true;
    out["native_typed_boolean_head"] = false;
    out["semantic_completeness_proven_by_grounding"] = false;
    return out;
}

// ------------------------------------------------------------ prepare_task

json prepare_task(const json & record, const std::string & name,
                  bool has_media) {
    if (!server_receipt_totals::eligible(record, name, has_media)) {
        return json();
    }
    const json task = server_source_sums::prepare_task(record, name,
                                                       has_media);
    if (task.is_null()) return json();
    return from_sum_task(task);
}

// --------------------------------------------------------- validate_result

json validate_result(const json & packet, const json & decisions) {
    // The pre-try result construction: packet.get on a non-dict raises
    // the AttributeError outside the try, exactly like the reference.
    if (!packet.is_object()) {
        throw py_error(std::string("'") + py_typename(packet) +
                       "' object has no attribute 'get'");
    }
    json result = json::object();
    result["valid"] = false;
    result["value"] = json();
    result["error"] = json();
    result["decision_count"] = static_cast<int64_t>(0);
    result["required_decision_count"] =
        packet.contains("tasks") ? py_len_local(packet.at("tasks"))
                                 : static_cast<int64_t>(0);
    result["diagnostic_only"] = false;
    result["public_repair_path"] = true;
    result["serving_admission_requires_backend_guard"] = true;
    result["backend_constructs_public_answer"] = true;
    result["semantic_completeness_proven_by_grounding"] = false;
    try {
        const json & task = jsub(packet, "sum_task");
        const std::string field = jsub(task, "field").get<std::string>();
        json record = json::object();
        record["input"] = jsub(task, "input_text");
        json fields = json::object();
        fields[field] = jsub(task, "field_spec");
        record["fields"] = fields;
        const json rebuilt = server_receipt_totals::prepare_task(record,
                                                                 field);
        if (rebuilt.is_null() || canonical(rebuilt) != canonical(packet)) {
            throw py_error(
                "hybrid_packet_prompt_or_source_mapping_changed");
        }
        if (py_truthy(
                jsub(packet,
                     "unresolved_fragments_without_numeric_candidates"))) {
            throw py_error(
                "unresolved_fragment_without_numeric_candidate");
        }
        const json & tasks_v = jsub(packet, "tasks");
        std::vector<std::string> expected;
        for (size_t i = 0; i < tasks_v.size(); ++i) {
            expected.push_back(
                jsub(tasks_v.at(i), "occurrence_id").get<std::string>());
        }
        bool cov_ok = decisions.is_object();
        if (cov_ok) {
            std::set<std::string> dkeys;
            for (const auto & kv : decisions.items()) dkeys.insert(kv.key());
            const std::set<std::string> ekeys(expected.begin(),
                                              expected.end());
            cov_ok = dkeys == ekeys;
        }
        if (!cov_ok) {
            throw py_error("hybrid_decision_coverage_incomplete_or_extra");
        }
        std::vector<std::string> selected;
        for (const auto & identifier : expected) {
            const json & reading = decisions.at(identifier);
            const json & raw_v = jsub(reading, "raw_json");
            if (!raw_v.is_string()) py_loads_type_error(raw_v);
            const json value = py_loads_strict(raw_v.get<std::string>());
            const json complete_v =
                reading.contains("complete") ? reading.at("complete")
                                             : json();
            const bool complete_ok =
                complete_v.is_boolean() && complete_v.get<bool>();
            if (!value.is_boolean() || !complete_ok) {
                throw py_error("unresolved_or_incomplete_boolean:" +
                               identifier);
            }
            // The score/token contract (lines 339-362). Every score passed
            // here is finite and <= 0, so math.exp never overflows; a huge
            // int literal beyond int64 fails at common_json parse time
            // (totals header limits 1/4: the reference rejects it by
            // OverflowError, the port never reaches the contract).
            const json score_v = reading.contains("log_probability")
                                     ? reading.at("log_probability")
                                     : json();
            const json conf_v =
                reading.contains("confidence") ? reading.at("confidence")
                                               : json();
            const bool score_num =
                !score_v.is_boolean() &&
                (score_v.is_number_integer() || score_v.is_number_float());
            const bool conf_num =
                !conf_v.is_boolean() &&
                (conf_v.is_number_integer() || conf_v.is_number_float());
            bool fail = !score_num || !conf_num;
            if (!fail) {
                const double score_d = score_v.is_number_integer()
                                           ? static_cast<double>(
                                                 score_v.get<int64_t>())
                                           : score_v.get<double>();
                const double conf_d = conf_v.is_number_integer()
                                          ? static_cast<double>(
                                                conf_v.get<int64_t>())
                                          : conf_v.get<double>();
                fail = !std::isfinite(score_d) || score_d > 0 ||
                       !std::isfinite(conf_d) || !(0.0 <= conf_d && conf_d <= 1.0) ||
                       !rt_isclose(conf_d, std::exp(score_d), 2e-15, 0.0);
            }
            if (!fail) {
                const json tok_v = reading.contains("tokens")
                                       ? reading.at("tokens")
                                       : json();
                const bool tok_int =
                    tok_v.is_number_integer() && !tok_v.is_boolean();
                if (!tok_int) {
                    fail = true;
                } else {
                    const int64_t tokens = tok_v.get<int64_t>();
                    fail = !(1 <= tokens && tokens <= 8);
                }
            }
            if (fail) {
                throw py_error(
                    "native_boolean_score_or_token_contract_failed:" +
                    identifier);
            }
            result["decision_count"] =
                result["decision_count"].get<int64_t>() + 1;
            if (value.get<bool>()) selected.push_back(identifier);
        }
        const json scores = rt_selection_scores(decisions, expected);
        if (scores.is_null()) {
            throw py_error("native_joint_boolean_scores_required");
        }
        if (!py_truthy(jsub(packet, "currency_compatible"))) {
            throw py_error("explicit_currency_conflict_no_conversion");
        }
        json sel_arr = json::array();
        for (const auto & s : selected) sel_arr.push_back(s);
        const std::string raw_out =
            selected.empty() ? std::string("null")
                             : py_dumps_default(sel_arr);
        const json checked =
            server_source_sums::validate_result(task, raw_out, true);
        // result.update(checked, selected_ids=..., selection_scores=...).
        for (const auto & kv : checked.items()) result[kv.key()] = kv.value();
        result["selected_ids"] = sel_arr;
        result["selection_scores"] = scores;
    } catch (const std::exception & error) {
        std::string msg = error.what();
        if (msg.empty()) msg = "Exception";
        result["valid"] = false;
        result["value"] = json();
        result["error"] = msg;
    }
    return result;
}

}  // namespace server_receipt_hybrid_inventory