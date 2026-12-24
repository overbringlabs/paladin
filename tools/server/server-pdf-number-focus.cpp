// D7 ph3 S11 Cluster C port of clairic_runtime/pdf_number_focus.py - see
// server-pdf-number-focus.h for the surface, error contract and documented
// limits. Reference: clairic_runtime/pdf_number_focus.py @ sha256 in
// tests/goldens/pdf-number-focus.json.

#include "server-pdf-number-focus.h"

#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "hash/hash.h"
#include "server-grounding.h"
#include "server-image-focus.h"
#include "server-image-rows.h"
#include "server-printed-numbers.h"
#include "server-regex-vm.h"

using server_regex_vm::cp_span;
using server_regex_vm::u32s;
using server_regex_vm::u32sv;
using server_regex_vm::utf8_decode;
using server_regex_vm::vm_finditer;
using server_regex_vm::vm_node;
using server_regex_vm::vm_search;
using clair_vision::rgb_bitmap;

namespace {

// ---------------------------------------------------------------- regex progs
// _PAGE_SCOPE (12-15): \b(?:page\s+(?:[1-4]|one|two|three|four)|
// (?:first|second|third|fourth|1st|2nd|3rd|4th)\s+page)\b (ci).
// \s+ = SPACE1 then SPACESTAR (the grounding/identifier precedent).
const server_regex_vm::prog & page_scope_program() {
    static const server_regex_vm::prog program = [] {
        server_regex_vm::pb b;
        // branch 1: page\s+(?:[1-4]|one|two|three|four)
        u32s digits;
        digits += U'1';
        digits += U'2';
        digits += U'3';
        digits += U'4';
        std::vector<server_regex_vm::frag> nums;
        nums.push_back(b.simple(vm_node::CPCLASS, std::move(digits)));
        for (const char * w : {"one", "two", "three", "four"}) {
            nums.push_back(b.lit(w, true));
        }
        std::vector<server_regex_vm::frag> branch1;
        branch1.push_back(b.lit("page", true));
        branch1.push_back(b.simple(vm_node::SPACE1));
        branch1.push_back(b.simple(vm_node::SPACESTAR));
        branch1.push_back(b.anyof(std::move(nums)));
        // branch 2: (?:first|second|third|fourth|1st|2nd|3rd|4th)\s+page
        std::vector<server_regex_vm::frag> ordinals;
        for (const char * w : {"first", "second", "third", "fourth",
                               "1st", "2nd", "3rd", "4th"}) {
            ordinals.push_back(b.lit(w, true));
        }
        std::vector<server_regex_vm::frag> branch2;
        branch2.push_back(b.anyof(std::move(ordinals)));
        branch2.push_back(b.simple(vm_node::SPACE1));
        branch2.push_back(b.simple(vm_node::SPACESTAR));
        branch2.push_back(b.lit("page", true));
        std::vector<server_regex_vm::frag> body;
        body.push_back(b.simple(vm_node::BB));
        body.push_back(b.anyof({b.seq(std::move(branch1)),
                                b.seq(std::move(branch2))}));
        body.push_back(b.simple(vm_node::BA));
        b.finish(b.seq(std::move(body)));
        return b.code;
    }();
    return program;
}

// _EXCLUDED_SCOPE (16-19): \b(?:not|ignore|exclude|excluding|except|
// without|rather than)\b[^.;:\n]*$ (ci) - CPSTAR is the VM's negated-class
// star ([^...]*), ANCHOR_E the Python $ (end-or-final-newline). The shape
// is the identifier _EXCLUDED_ROLE precedent; the vocabulary differs
// (seven words incl. except/without/rather than).
const server_regex_vm::prog & excluded_scope_program() {
    static const server_regex_vm::prog program = [] {
        server_regex_vm::pb b;
        std::vector<server_regex_vm::frag> words;
        for (const char * w : {"not", "ignore", "exclude", "excluding",
                               "except", "without", "rather than"}) {
            words.push_back(b.lit(w, true));
        }
        u32s cls;
        cls += U'.';
        cls += U';';
        cls += U':';
        cls += U'\n';
        std::vector<server_regex_vm::frag> body;
        body.push_back(b.simple(vm_node::BB));
        body.push_back(b.anyof(std::move(words)));
        body.push_back(b.simple(vm_node::BA));
        body.push_back(b.simple(vm_node::CPSTAR, std::move(cls)));
        body.push_back(b.simple(vm_node::ANCHOR_E));
        b.finish(b.seq(std::move(body)));
        return b.code;
    }();
    return program;
}

// (22-28) _page_scoped: any _PAGE_SCOPE match whose prefix - the text
// BEFORE the match (codepoint slice) - carries no _EXCLUDED_SCOPE hit.
bool page_scoped(u32sv s) {
    for (const cp_span & m : vm_finditer(page_scope_program(), s)) {
        if (!vm_search(excluded_scope_program(), u32sv(s.data(), m.start))) {
            return true;
        }
    }
    return false;
}

// Value equality over (width, height, pixels) - the documented reduction of
// the reference's PIL object identity (`focus_document(page) is not page`,
// 59); see the header.
bool bitmap_eq(const rgb_bitmap & a, const rgb_bitmap & b) {
    return a.width == b.width && a.height == b.height && a.pixels == b.pixels;
}

}  // namespace

bool pnf_page_scoped(const json & instructions) {
    // (23) the isinstance guard: a non-str value is simply false - the
    // reference never reaches re on it (unlike the identifier module).
    if (!instructions.is_string()) {
        return false;
    }
    return page_scoped(utf8_decode(instructions.get<std::string>()));
}

itr_encoded pnf_prepare(const json & request_fields, itr_encoded encoded,
                        const itr_encode_fn & encode, bool enabled,
                        size_t image_count, bool has_documents,
                        const std::vector<rgb_bitmap> & originals) {
    // (38-39) passthrough: disabled / no documents.
    if (!enabled || !has_documents) {
        return encoded;
    }
    // (40-41) active task names.
    std::unordered_map<std::string, bool> active;
    for (const json & task : encoded.tasks) {
        active[task.at(0).get<std::string>()] = true;
    }
    // (42-51) selected: request order, the Python and-order preserved
    // (an inactive name short-circuits before any spec access - a
    // non-object spec only throws when the gates reach it).
    std::vector<std::string> selected;
    json child_fields = json::object();
    for (auto it = request_fields.begin(); it != request_fields.end(); ++it) {
        const std::string & name = it.key();
        if (active.find(name) == active.end()) {
            continue;
        }
        const json & spec = it.value();
        if (!spec.is_object()) {
            throw std::logic_error(
                "pdf number focus: field spec must be an object "
                "(reference: AttributeError)");
        }
        // (46) type == "number": a missing key or a non-str value is
        // simply false (the reference's == comparisons).
        if (!spec.contains("type") || !spec.at("type").is_string() ||
            spec.at("type").get<std::string>() != "number") {
            continue;
        }
        // (47) source_only IS True - bool identity: int 1 / str "true"
        // are NOT selected.
        if (!spec.contains("source_only") ||
            !spec.at("source_only").is_boolean() ||
            !spec.at("source_only").get<bool>()) {
            continue;
        }
        // (48) falsy knowledge gate.
        if (spec.contains("knowledge") &&
            json_value_truthy(spec.at("knowledge"))) {
            continue;
        }
        // (49) not state_only (type present by construction; the port
        // inherits grounding's throw-parity for non-str instructions).
        if (server_grounding::state_only(spec)) {
            continue;
        }
        // (50) the page-scope gate; instructions default "".
        const json instructions =
            spec.contains("instructions") ? spec.at("instructions")
                                          : json(std::string());
        if (!pnf_page_scoped(instructions)) {
            continue;
        }
        selected.push_back(name);
        child_fields[name] = spec;
    }
    // (52-53) pdf pages: originals beyond the image count (the slice
    // never runs off the end - Python slicing semantics).
    const size_t first_page =
        image_count < originals.size() ? image_count : originals.size();
    // (54-56) passthrough: nothing selected / no pdf pages.
    if (selected.empty() || originals.size() <= first_page) {
        return encoded;
    }
    // (57-61) any transformed page (the identity reduction above); the
    // reference evaluates any() only after the two short-circuits.
    bool any_transformed = false;
    for (size_t i = first_page; i < originals.size(); ++i) {
        const rgb_bitmap focused = server_image_focus::focus_document(originals[i]);
        if (!bitmap_eq(focused, originals[i])) {
            any_transformed = true;
            break;
        }
    }
    if (!any_transformed) {
        return encoded;
    }
    // (64-70) the child encode over the selected fields: the stub options
    // carry the four contract keys (physical_row_view at its default;
    // image_views = ALL originals, pre-computed as descriptors - the
    // lambda yields the PIL images, the stub records width/height/sha256).
    json view_log = json::array();
    for (const rgb_bitmap & o : originals) {
        json entry = json::object();
        entry["width"]  = o.width;
        entry["height"] = o.height;
        entry["sha256"] = hash_sha256_hex(o.pixels.data(), o.pixels.size());
        view_log.push_back(std::move(entry));
    }
    json options = json::object();
    options["physical_row_view"] = false;
    options["identifier_view"]   = true;
    options["image_view_key"]    = std::string(pnf_view_id);
    options["views"]             = std::move(view_log);
    const json child_encoded = encode(child_fields, options, &originals);
    const json & child_record = child_encoded.at("record");
    const json & replacements = child_encoded.at("tasks");
    // (71-72) the scalar AR contract: the child view must not introduce
    // typed output and must retain the seed eos.
    if (!child_encoded.at("typed").is_null() ||
        child_encoded.at("eos") != encoded.eos) {
        throw pn_error("ValueError",
                       "A literal PDF number view must retain the scalar AR "
                       "contract");
    }
    // (73) by_name: a dict comprehension - the LAST replacement wins on
    // duplicate names.
    std::unordered_map<std::string, size_t> by_name;
    for (size_t i = 0; i < replacements.size(); ++i) {
        by_name[replacements[i].at(0).get<std::string>()] = i;
    }
    // (74-77) set(by_name) != set(selected) - selected names are unique
    // (field keys), so membership + sizes decide set equality.
    for (const std::string & name : selected) {
        if (by_name.find(name) == by_name.end()) {
            throw pn_error(
                "ValueError",
                "PDF number detail tasks differ from the selected public "
                "fields");
        }
    }
    if (by_name.size() != selected.size()) {
        throw pn_error(
            "ValueError",
            "PDF number detail tasks differ from the selected public "
            "fields");
    }
    // (78) the seed-task swap: seed order; known names take the child
    // task, unknown names keep their own.
    json out_tasks = json::array();
    for (const json & task : encoded.tasks) {
        const auto found = by_name.find(task.at(0).get<std::string>());
        out_tasks.push_back(found != by_name.end() ? replacements[found->second]
                                                   : task);
    }
    // (79-82) salts copy (record.get default {}) + the per-selected
    // constraint/salt writes.
    json & record = encoded.record;
    json salts = record.contains("_ar_task_salts")
                     ? record.at("_ar_task_salts")
                     : json::object();
    json & constraints             = record.at("_ar_constraints");        // KeyError (81)
    const json & child_constraints = child_record.at("_ar_constraints");  // KeyError (81)
    const json & salt              = child_record.at("_cache_salt");      // KeyError (82)
    for (const std::string & name : selected) {
        constraints[name] = child_constraints.at(name);                   // KeyError (81)
        salts[name]       = salt;
    }
    // (83-85) record.update(_ar_tasks, _ar_task_salts, _ar_prefix=[],
    // _ar_group_prefixes=[]).
    record["_ar_tasks"]          = out_tasks;
    record["_ar_task_salts"]     = salts;
    record["_ar_prefix"]         = json::array();
    record["_ar_group_prefixes"] = json::array();
    // (86) return (record, forecasts, updated, typed, eos).
    encoded.tasks = out_tasks;
    return encoded;
}