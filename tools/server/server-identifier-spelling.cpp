// server-identifier-spelling.cpp - INT-1 S3a2.
//
// The field-transform chain legs + the post-gather normalize stamp, ported
// from the reference (line refs at the recorded shas):
//   entity_scope.py         sha256
//     715236b921792f9b3e86e882a732b5ce2d4c08d2cd4f133e978a17c8cb521e53
//   identifier_scope.py     sha256
//     3995f88f632c3512c4d25a2b1214c585de5d6174e978b62ec03de90cfdd4c0be
//   identifier_spelling.py  sha256
//     d6d13af999021740e164eaa6fe751fffbd6993b03936590b0158361cd689378e
//
// The header (server-identifier-spelling.h) carries the contract, the
// reference map, the domain limits and the error-contract mapping; this
// file implements it. Regex engine: std::regex ECMAScript per the header -
// the house alternatives are the pre-translated server-regex-vm (no group
// star and no capture surface for _QUOTED_LITERAL_TARGET) and the direct
// std::regex keyword gates in server-extraction.cpp:2763-2794.

#include "server-identifier-spelling.h"

#include <algorithm>
#include <cstdint>
#include <regex>
#include <stdexcept>
#include <string>
#include <vector>

#include "server-ar-schema.h"   // ar_schema, ar_version (the AR schema surface)
#include "server-grounding.h"   // server_grounding::js_schema_is_valid
#include "server-image-rows.h"  // json_value_truthy
#include "hash/hash.h"  // hash_sha256_hex (the server-image-table-rows.cpp:432 precedent)

namespace server_identifier_spelling {

// --- the reference constants, byte-exact (entity_scope.py:5,
// identifier_scope.py:5, identifier_spelling.py:12 + :16) ------------------

const std::string entity_copy_name_instruction =
    " Include attached digits and trailing numeric segments that are part of the printed name.";

const std::string identifier_role_note =
    " Select the value by its printed label and requested role. Do not infer the role from the spelling or prefix of an identifier. A similar-looking value under another label is not the requested value. Return null if that role is absent.";

const std::string identifier_spelling_version = "identifier-codepoint-spelling-v1";

const std::string identifier_spelling_instruction =
    "Spell the printed purchase order reference with one space between each individual character. Preserve the actual characters; do not normalize letters and digits.";

namespace {

// --- the patterns (identifier_scope.py:6-31, entity_scope.py:6-12 + :29) --
// ECMAScript byte semantics; the header :40-57 pins the divergence family
// and the two emulations ($ -> clause_end_search, the curly-quote content
// classes -> sequence lookahead). The curly quotes ride as raw UTF-8 bytes
// through C++ \x escapes; each escape stops at the first non-hex character
// ('t', '(' - never a hex digit), so no literal swallows its successor.

const std::regex k_purchase_order_re(
    "\\bpurchase[\\s-]+order\\s+reference\\b", std::regex::icase);

const std::regex k_literal_re(
    "\\b(?:exact|printed|verbatim|copy|extract|read)\\b", std::regex::icase);

// Clause-end anchored; the Python $ (end OR just before a trailing newline)
// needs the clause_end_search emulation below.
const std::regex k_excluded_re(
    "\\b(?:not|exclude|excluding|ignore|rather than)\\b[^.;:\n]*$",
    std::regex::icase);

const std::regex k_other_role_re(
    "\\b(?:invoice|receipt|payment|tracking|sales[\\s-]+order|account)\\s+(?:reference|number|identifier|id|code)\\b",
    std::regex::icase);

const std::regex k_transform_re(
    "\\b(?:compare|combine|join|concatenate|compute|calculate|sum|count|hash|mask|normalize|convert|format|summarize|(?:first|last)\\s+\\d+)\\b",
    std::regex::icase);

const std::regex k_state_text_re(
    "\\b(?:state|accompanying)\\s+(?:state\\s+)?text\\b", std::regex::icase);

// The five quote alternatives carry the quoted content in groups 1-5.
// Groups 3/4 exclude single codepoints (the closing curly quote, a newline)
// in the reference; a byte regex class would exclude the constituent bytes
// (every CJK/EUR character carries 0x80-0xBF continuation bytes), so the
// content is a per-byte sequence lookahead instead (header :49-54). The
// ASCII quote / backtick classes are unambiguous in UTF-8 and stay.
const std::regex k_quoted_literal_re(
    "\\b(?:copy|extract|read|return)\\s+(?:the\\s+)?(?:(?:exact|printed|literal|verbatim)\\s+)*(?:phrase|words?|sentence|string)\\s*:?\\s*(?:\"([^\n\"]+)\"|'([^'\n]+)'|\xE2\x80\x9C((?:(?!(?:\xE2\x80\x9D|\n))[\\s\\S])+)\xE2\x80\x9D|\xE2\x80\x98((?:(?!(?:\xE2\x80\x99|\n))[\\s\\S])+)\xE2\x80\x99|`([^`\n]+)`)",
    std::regex::icase);

// don't (ASCII apostrophe) or don't (U+2019) - the reference class
// {'\u2019} split into two literals, a byte class would match the
// constituent bytes of the curly quote individually.
const std::regex k_literal_negation_re(
    "\\b(?:never|don't|don\xE2\x80\x99t)\\b[^.;:\n]*$", std::regex::icase);

const std::regex k_role_re(
    "\\b(?:seller|merchant|vendor|customer|bill[- ]?to|recipient|payee|payer|guest|organization|business|company|legal)\\b",
    std::regex::icase);

const std::regex k_other_value_re(
    "\\b(?:address|number|identifier|code|date|row|label|amount)\\b",
    std::regex::icase);

// entity_scope.py:29 - the literal word "name", not the loop variable.
const std::regex k_name_re("\\bname\\b", std::regex::icase);

// --- helpers ---------------------------------------------------------------

// Decode one UTF-8 sequence at pos; advances pos past it. Invalid bytes pass
// through as single-byte codepoints (the house lenient decode,
// server-printed-numbers.cpp:58-82 lineage; the file-local copies are the
// established pattern, server-integration.cpp:123). CESU-8-encoded
// surrogates surface in 0xD800-0xDFFF and reject in decode_wire.
uint32_t si_utf8_next(const std::string & s, size_t & pos) {
    const unsigned char c = static_cast<unsigned char>(s[pos]);
    if (c < 0x80) {
        pos += 1;
        return c;
    }
    size_t extra = 0;
    uint32_t cp = 0;
    if ((c & 0xe0) == 0xc0) { extra = 1; cp = c & 0x1fu; }
    else if ((c & 0xf0) == 0xe0) { extra = 2; cp = c & 0x0fu; }
    else if ((c & 0xf8) == 0xf0) { extra = 3; cp = c & 0x07u; }
    else { pos += 1; return c; }  // lone continuation byte
    if (pos + extra < s.size()) {
        for (size_t k = 1; k <= extra; ++k) {
            cp = (cp << 6) | (static_cast<unsigned char>(s[pos + k]) & 0x3fu);
        }
        pos += extra + 1;
        return cp;
    }
    pos += 1;
    return c;
}

// Canonical re-encode of one decoded codepoint. The gather only ever sees
// codepoints the lenient decode produced from JSON-string content (valid
// UTF-8, or CESU-8 surrogates - which reject first), so the canonical
// encoding is byte-faithful (header :58-61).
void append_utf8(std::string & out, uint32_t cp) {
    if (cp < 0x80) {
        out += static_cast<char>(cp);
    } else if (cp < 0x800) {
        out += static_cast<char>(0xC0 | (cp >> 6));
        out += static_cast<char>(0x80 | (cp & 0x3F));
    } else if (cp < 0x10000) {
        out += static_cast<char>(0xE0 | (cp >> 12));
        out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
        out += static_cast<char>(0x80 | (cp & 0x3F));
    } else {
        out += static_cast<char>(0xF0 | (cp >> 18));
        out += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
        out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
        out += static_cast<char>(0x80 | (cp & 0x3F));
    }
}

// Python `$` (no MULTILINE) matches at end-of-string OR just before a
// trailing newline; std::regex `$` is end-only. A match can end at len(s)
// (the first attempt) or at len(s)-1 with s ending in "\n" (the second
// attempt runs on the string minus that newline, whose end IS that
// position). Matches not involving the trailing newline are found
// identically by the first attempt, so the union is exactly the Python
// match-end domain (header :45-48).
bool clause_end_search(const std::regex & re, const std::string & s) {
    if (std::regex_search(s.begin(), s.end(), re)) {
        return true;
    }
    if (!s.empty() && s.back() == '\n') {
        return std::regex_search(s.begin(), s.end() - 1, re);
    }
    return false;
}

// entity_scope.py:27 - re.split("[.\n]", s, maxsplit=1)[0]: the text
// before the first "." or newline, or the whole string.
std::string first_sentence(const std::string & s) {
    const size_t pos = s.find_first_of(".\n");
    return pos == std::string::npos ? s : s.substr(0, pos);
}

bool ends_with(const std::string & s, const std::string & suffix) {
    return s.size() >= suffix.size() &&
           s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

// identifier_scope.py:6 + :67 - name.casefold() in {"reference", "value"};
// per-byte ASCII lowercase is equivalent (header :55-57: no non-ASCII
// string casefolds into the set).
bool is_generic_name(const std::string & name) {
    std::string lower = name;
    for (char & c : lower) {
        if (c >= 'A' && c <= 'Z') {
            c = static_cast<char>(c - 'A' + 'a');
        }
    }
    return lower == "reference" || lower == "value";
}

// identifier_scope.py:34-40 - any match whose prefix carries no _EXCLUDED
// clause-end hit (the reference hardcodes _EXCLUDED at :37).
bool positive_match(const std::regex & pattern, const std::string & instructions) {
    for (auto it = std::sregex_iterator(instructions.begin(), instructions.end(), pattern);
         it != std::sregex_iterator(); ++it) {
        const std::smatch & m = *it;
        const std::string prefix = instructions.substr(0, m.position(0));
        if (!clause_end_search(k_excluded_re, prefix)) {
            return true;
        }
    }
    return false;
}

// identifier_scope.py:43-55 - a quoted-literal command whose prefix carries
// neither an _EXCLUDED nor a _LITERAL_COMMAND_NEGATION clause-end hit, and
// whose quoted content (groups 1-5; a non-participating group is Python's
// None, :51) mentions the purchase order.
bool literal_target(const std::string & instructions) {
    for (auto it = std::sregex_iterator(instructions.begin(), instructions.end(),
                                        k_quoted_literal_re);
         it != std::sregex_iterator(); ++it) {
        const std::smatch & m = *it;
        const std::string prefix = instructions.substr(0, m.position(0));
        if (clause_end_search(k_excluded_re, prefix) ||
            clause_end_search(k_literal_negation_re, prefix)) {
            continue;
        }
        for (size_t g = 1; g <= 5; ++g) {
            if (m[g].matched &&
                std::regex_search(m[g].first, m[g].second, k_purchase_order_re)) {
                return true;
            }
        }
    }
    return false;
}

}  // namespace

// --- entity_scope.py:15-37 --------------------------------------------------

json entity_scope_prepare(const json & fields, bool has_media) {
    if (!has_media) {
        return fields;  // :18-19 - the input object itself
    }
    json result = fields;
    for (auto it = fields.begin(); it != fields.end(); ++it) {
        const std::string name = it.key();
        const json & spec = *it;
        // :22 - entity_scope has no isinstance guard (identifier_scope.py:68
        // has one): a non-object spec raises AttributeError, which the house
        // maps to the logic_error crash guard (header :76-82).
        if (!spec.is_object()) {
            throw std::logic_error(
                "entity_scope: field spec must be an object (reference: "
                "AttributeError)");
        }
        // :22 - spec.get("type") != "text": a missing or non-str type is
        // != "text" -> skip (no isinstance on the type value).
        if (!spec.contains("type") || !spec.at("type").is_string() ||
            spec.at("type").get<std::string>() != "text") {
            continue;
        }
        // :22 - truthy knowledge -> skip (json_value_truthy).
        if (spec.contains("knowledge") && json_value_truthy(spec.at("knowledge"))) {
            continue;
        }
        // :24-26 - instructions missing -> ""; non-str -> skip.
        std::string instructions;
        if (spec.contains("instructions")) {
            if (!spec.at("instructions").is_string()) {
                continue;
            }
            instructions = spec.at("instructions").get<std::string>();
        }
        // :27-31 - the FIRST sentence carries \bname\b (icase) AND a _ROLE
        // word AND NO _OTHER_VALUE word.
        const std::string requested = first_sentence(instructions);
        if (std::regex_search(requested.begin(), requested.end(), k_name_re) &&
            std::regex_search(requested.begin(), requested.end(), k_role_re) &&
            !std::regex_search(requested.begin(), requested.end(), k_other_value_re)) {
            // :33-36 - {**spec, "instructions": instructions + COPY_NAME_INSTRUCTION}
            json changed_spec = spec;
            changed_spec["instructions"] =
                instructions + entity_copy_name_instruction;
            result[name] = changed_spec;  // replaces in place, order kept
        }
    }
    return result;
}

// --- identifier_scope.py:58-89 ------------------------------------------------

std::pair<json, json> identifier_scope_prepare_fields(const json & fields,
                                                      bool has_media) {
    if (!has_media) {
        return {fields, json::object()};  // :61-62
    }
    json changed = json::object();
    json labels = json::object();
    for (auto it = fields.begin(); it != fields.end(); ++it) {
        const std::string name = it.key();
        const json & spec = *it;
        // :65-73 - the gates, in reference order. The isinstance guard at
        // :68 makes a non-object spec a SKIP, not an error (header :80-82).
        if (!is_generic_name(name)) {
            continue;
        }
        if (!spec.is_object()) {
            continue;
        }
        if (!spec.contains("type") || !spec.at("type").is_string() ||
            spec.at("type").get<std::string>() != "text") {
            continue;
        }
        if (spec.contains("knowledge") && json_value_truthy(spec.at("knowledge"))) {
            continue;
        }
        // :71 - nullable is literally False: only JSON false skips (0 and
        // null are not False in the reference's `is False`).
        if (spec.contains("nullable") && spec.at("nullable").is_boolean() &&
            !spec.at("nullable").get<bool>()) {
            continue;
        }
        if (spec.contains("enum")) {
            continue;
        }
        // :75-77 - instructions missing -> ""; non-str -> skip.
        std::string instructions;
        if (spec.contains("instructions")) {
            if (!spec.at("instructions").is_string()) {
                continue;
            }
            instructions = spec.at("instructions").get<std::string>();
        }
        // :78-84 - the instruction-text gates.
        if (!std::regex_search(instructions.begin(), instructions.end(), k_literal_re)) {
            continue;
        }
        if (std::regex_search(instructions.begin(), instructions.end(), k_transform_re)) {
            continue;
        }
        if (std::regex_search(instructions.begin(), instructions.end(), k_state_text_re)) {
            continue;
        }
        if (literal_target(instructions)) {
            continue;
        }
        if (!positive_match(k_purchase_order_re, instructions)) {
            continue;
        }
        if (positive_match(k_other_role_re, instructions)) {
            continue;
        }
        // :86-88 - the ROLE_NOTE suffix when absent; the label is set
        // regardless of the change.
        if (!ends_with(instructions, identifier_role_note)) {
            json changed_spec = spec;
            changed_spec["instructions"] = instructions + identifier_role_note;
            changed[name] = changed_spec;
        }
        labels[name] = "purchase_order_reference";
    }
    // :89 - ({**fields, **changed} if changed else fields, labels): the
    // changed entries replace their fields in place (order kept); with
    // nothing changed the input object passes through.
    if (changed.empty()) {
        return {fields, labels};
    }
    json result = fields;
    for (auto cit = changed.begin(); cit != changed.end(); ++cit) {
        result[cit.key()] = *cit;
    }
    return {result, labels};
}

// --- identifier_spelling.py:19-28 (decode_wire) --------------------------------

std::string decode_wire(const json & value) {
    if (!value.is_string()) {
        throw std::invalid_argument("Identifier spelling wire must be a string");
    }
    const std::string wire = value.get<std::string>();
    std::vector<uint32_t> codepoints;
    for (size_t pos = 0; pos < wire.size();) {
        codepoints.push_back(si_utf8_next(wire, pos));
    }
    // :22-23 - every codepoint outside the surrogate range; CESU-8-encoded
    // surrogates surface in 0xD800-0xDFFF through the lenient decode.
    for (uint32_t cp : codepoints) {
        if (cp >= 55296 && cp <= 57343) {
            throw std::invalid_argument(
                "Identifier spelling wire contains an unpaired surrogate");
        }
    }
    // :24-27 - an empty wire passes (falsy); otherwise the length is odd
    // and every odd index is a space.
    if (!codepoints.empty()) {
        if (codepoints.size() % 2 == 0) {
            throw std::invalid_argument("Invalid identifier spelling separators");
        }
        for (size_t i = 1; i < codepoints.size(); i += 2) {
            if (codepoints[i] != 0x20) {
                throw std::invalid_argument("Invalid identifier spelling separators");
            }
        }
    }
    // :28 - value[::2]: the even-index gather, re-encoded.
    std::string out;
    out.reserve(codepoints.size() / 2 + 1);
    for (size_t i = 0; i < codepoints.size(); i += 2) {
        append_utf8(out, codepoints[i]);
    }
    return out;
}

// --- identifier_spelling.py:31-61 (prepare) ------------------------------------

json prepare(json record, const json & public_fields, const json & query_labels,
             bool has_media) {
    if (!has_media || query_labels.empty()) {
        return record;  // :38-39
    }
    // :40 - (_, eligible) = prepare_fields(public_fields, has_media=True)
    const json eligible = identifier_scope_prepare_fields(public_fields, true).second;
    json contracts = json::object();
    for (auto it = query_labels.begin(); it != query_labels.end(); ++it) {
        const std::string name = it.key();
        const json & label = *it;
        // :43 - label != "purchase_order_reference" or eligible.get(name)
        // != label -> skip.
        if (!label.is_string() ||
            label.get<std::string>() != "purchase_order_reference") {
            continue;
        }
        if (!eligible.contains(name) || !eligible.at(name).is_string() ||
            eligible.at(name).get<std::string>() != "purchase_order_reference") {
            continue;
        }
        // :45 - public = public_fields[name]; the KeyError propagates
        // (header :69-71: the reference has no guard here either).
        const json & public_spec = public_fields.at(name);
        // :46 - spec = record["fields"][name]; KeyError propagates.
        json & record_fields = record.at("fields");
        const json & spec = record_fields.at(name);
        // :47-51 - wire: the spec minus minLength/maxLength/pattern, in
        // spec order (the dict comprehension keeps insertion order).
        json wire = json::object();
        for (auto wit = spec.begin(); wit != spec.end(); ++wit) {
            const std::string wk = wit.key();
            if (wk == "minLength" || wk == "maxLength" || wk == "pattern") {
                continue;
            }
            wire[wk] = *wit;
        }
        // :52 - INSTRUCTION + "\n" + spec.get("instructions", ""). A
        // non-str instructions: the reference's str-concat TypeError
        // propagates (prepare has no except); the house maps it to the
        // crash guard (header :74-79). validate_fields at the boundary
        // keeps this unreachable.
        std::string tail;
        if (spec.contains("instructions")) {
            if (!spec.at("instructions").is_string()) {
                throw std::logic_error(
                    "identifier_spelling: instructions must be a string "
                    "(reference: TypeError)");
            }
            tail = spec.at("instructions").get<std::string>();
        }
        wire["instructions"] = identifier_spelling_instruction + "\n" + tail;
        // :53 - record["fields"][name] = wire (replaces in place).
        record_fields[name] = wire;
        // :54-58 - contracts[name]; deepcopy(public) is the by-value json
        // copy.
        json contract = json::object();
        contract["scalar"] = public_spec;
        contract["wire"] = identifier_spelling_version;
        contract["query_name"] = name;
        contracts[name] = contract;
    }
    // :59-60 - only when any contract exists; _meta is expand's
    // (backend.py:186-209), the subscript mirrors the reference.
    if (!contracts.empty()) {
        record["_meta"]["identifier_spelling"] = contracts;
    }
    return record;
}

// --- identifier_spelling.py:64-102 (normalize_predictions) ----------------------

json normalize_predictions(const json & record, const json & predictions) {
    json result = predictions;  // :67 - dict(predictions)
    // :68-70 - record.get("_meta", {}).get("identifier_spelling", {}).items();
    // a non-object read on either leg is the AttributeError domain -> crash
    // guards (header :76-78). An absent or empty contracts map is the
    // identity.
    const json * spellings = nullptr;
    if (record.contains("_meta")) {
        const json & meta = record.at("_meta");
        if (!meta.is_object()) {
            throw std::logic_error(
                "identifier_spelling: record._meta must be an object "
                "(reference: AttributeError)");
        }
        if (meta.contains("identifier_spelling")) {
            const json & spells = meta.at("identifier_spelling");
            if (!spells.is_object()) {
                throw std::logic_error(
                    "identifier_spelling: _meta.identifier_spelling must be "
                    "an object (reference: AttributeError)");
            }
            if (!spells.empty()) {
                spellings = &spells;
            }
        }
    }
    if (spellings == nullptr) {
        return result;
    }
    for (auto it = spellings->begin(); it != spellings->end(); ++it) {
        const std::string name = it.key();
        const json & contract = *it;
        // :71-78 - original = result.get(name); None / not valid / not
        // complete / already stamped -> skip.
        if (!result.contains(name)) {
            continue;
        }
        const json & original = result.at(name);
        if (!original.is_object()) {
            throw std::logic_error(
                "identifier_spelling: prediction must be an object (reference: "
                "AttributeError)");
        }
        if (!original.contains("valid") || !json_value_truthy(original.at("valid"))) {
            continue;
        }
        if (!original.contains("complete") || !json_value_truthy(original.at("complete"))) {
            continue;
        }
        if (original.contains("wire_decoder") && original.at("wire_decoder").is_string() &&
            original.at("wire_decoder").get<std::string>() ==
                identifier_spelling_version) {
            continue;
        }
        json answer = original;  // :79 - dict(original)
        // :80 - wire = original["value"]; the KeyError propagates - it is
        // outside the :93-100 try (header :69-71).
        const json wire = original.at("value");
        // :81-87 - the stamp keys; assignment keeps an existing key's
        // position, as dict.update does.
        answer["wire_value"] = wire;
        answer["wire_decoder"] = identifier_spelling_version;
        const json * decoder =
            original.contains("decoder") ? &original.at("decoder") : nullptr;
        answer["native_decoder"] = decoder != nullptr ? *decoder : json();
        answer["decoder"] = std::string(ar_version) + "+" + identifier_spelling_version;
        answer["score_representation"] =
            "native_json_codepoint_spelling_wire";
        // :88-89 - the span kept aside when present and non-null.
        if (answer.contains("span") && !answer.at("span").is_null()) {
            answer["native_wire_span"] = answer.at("span");
        }
        // :90-91 - span_method moved to native_wire_span_method.
        if (answer.contains("span_method")) {
            answer["native_wire_span_method"] = answer.at("span_method");
            answer.erase("span_method");
        }
        // :92 - the span nulled unconditionally.
        answer["span"] = json();
        try {
            // :94 - None when the wire is None, else the codepoint gather.
            json decoded = wire.is_null() ? json() : json(decode_wire(wire));
            // :95 - Draft2020 validation against the scalar contract. The
            // contract["scalar"] KeyError propagates (not in the except);
            // the validation failure is the ValidationError parity.
            const json schema = ar_schema(contract.at("scalar"));
            if (!server_grounding::js_schema_is_valid(decoded, schema)) {
                throw std::invalid_argument(
                    "json schema validation failed (reference: "
                    "ValidationError)");
            }
            answer["value"] = decoded;  // :96
        } catch (const std::invalid_argument &) {
            // :97-100 - the decode ValueError (exact reference messages)
            // and the ValidationError parity land here.
            answer["value"] = json();
            answer["valid"] = false;
            answer["failure_reason"] = "invalid_identifier_spelling";
        }
        result[name] = answer;  // :101
    }
    return result;
}

// ---- the S3c view-chain builders (identifier_spelling.py:105-235) ----

const std::string pdf_view_id = "pdf-po-codepoint-spelling-focus-v1";  // :13
const std::string many_image_view_id =                                 // :14
    "po-three-four-images-detail3-800000px-v2";

namespace {

// :115 / :165 / :194 - active = {name for (name, _, _) in tasks}.
std::vector<std::string> task_active_names(const json & tasks) {
    std::vector<std::string> names;
    for (const json & task : tasks) {
        names.push_back(task.at(0).get<std::string>());
    }
    return names;
}

bool contains_name(const std::vector<std::string> & names, const std::string & name) {
    return std::find(names.begin(), names.end(), name) != names.end();
}

// :116-122 / :195-201 - selected: the contracts' names that are active
// (the two view builders also require wire == VERSION); :166 - the
// fallback selector carries no wire filter. The iteration keeps the
// contracts' insertion order (common_json), so list(selected) matches the
// reference's dict order.
json selected_spelling_fields(const json & request_fields, const json & contracts,
                              const std::vector<std::string> & active,
                              bool require_wire) {
    json selected = json::object();
    for (const auto & entry : contracts.items()) {
        const std::string & name = entry.key();
        const json & contract = entry.value();
        if (!contains_name(active, name)) {
            continue;
        }
        if (require_wire && !(contract.contains("wire")
                              && contract.at("wire").is_string()
                              && contract.at("wire").get<std::string>() ==
                                     identifier_spelling_version)) {
            continue;
        }
        selected[name] = request_fields.at(name);  // :117 - the KeyError domain
    }
    return selected;
}

// The stub-visible view log (the itr :424-431 / iir :363-370 precedent):
// per source raster {width, height, sha256}. The production adapter
// resolves the rasters via closure and never reads this log.
json spelling_view_log(const std::vector<clair_vision::rgb_bitmap> & rasters) {
    json log = json::array();
    for (const auto & raster : rasters) {
        json entry = json::object();
        entry["width"] = raster.width;
        entry["height"] = raster.height;
        entry["sha256"] = hash_sha256_hex(raster.pixels.data(), raster.pixels.size());
        log.push_back(json(entry));
    }
    return log;
}

// The scalar-contract checks (:135-136 / :214-215 / :173-181). The child
// json's "_typed" / "_eos" are the production adapter's report keys; a
// stub omitting both exercises the reference's pass branches (typed None,
// eos equal). The adapter reports "_typed" null by construction: the
// builders select wire-contract fields (the generated AR domain), the
// head-read split never intersects the selection - the reference's
// child_typed is None by the same construction.
void check_spelling_scalar_contract(const json & child, const json & eos,
                                    const char * message) {
    const bool typed_present = child.contains("_typed") && !child.at("_typed").is_null();
    const bool eos_differs = child.contains("_eos") && !(child.at("_eos") == eos);
    if (typed_present || eos_differs) {
        throw std::invalid_argument(message);
    }
}

// :137 / :216 / :176 - by_name (the dict comprehension: the LAST
// replacement wins on duplicate names, first position kept - the
// common_json assignment semantics).
json spelling_by_name(const json & replacements) {
    json by_name = json::object();
    for (const json & task : replacements) {
        by_name[task.at(0).get<std::string>()] = task;
    }
    return by_name;
}

// The set-equality gate (:138 / :176 / :217): unique key sets, size +
// subset.
bool same_name_set(const json & left, const json & right) {
    if (left.size() != right.size()) {
        return false;
    }
    for (const auto & entry : left.items()) {
        if (!right.contains(entry.key())) {
            return false;
        }
    }
    return true;
}

// :118-121 / :164 / :195-201 - record._meta.identifier_spelling (missing
// or non-object -> empty).
json spelling_contracts(const json & record) {
    if (record.contains("_meta") && record.at("_meta").is_object()
        && record.at("_meta").contains("identifier_spelling")
        && record.at("_meta").at("identifier_spelling").is_object()) {
        return record.at("_meta").at("identifier_spelling");
    }
    return json::object();
}

}  // namespace

itr_encoded prepare_pdf_tasks(const json & request_fields, itr_encoded encoded,
                              const itr_encode_fn & encode, bool enabled,
                              bool has_documents, size_t image_count,
                              const std::vector<clair_vision::rgb_bitmap> & originals) {
    // :112-113
    if (!enabled || !has_documents) {
        return encoded;
    }
    json & record = encoded.record;
    const std::vector<std::string> active = task_active_names(encoded.tasks);  // :115
    // :116-122
    const json contracts = spelling_contracts(record);
    const json selected =
        selected_spelling_fields(request_fields, contracts, active, true);
    // :123-126 - pdf_pages = originals[len(request.images):]; the empty
    // selection or page set gates out.
    const size_t pdf_page_count =
        originals.size() > image_count ? originals.size() - image_count : 0;
    if (selected.empty() || pdf_page_count == 0) {
        return encoded;
    }
    // :127-134 - the child encode (identifier_view + pdf_spelling_view
    // over the selected public fields, image_views=originals).
    json options = json::object();
    options["physical_row_view"] = false;
    options["identifier_view"] = true;
    options["pdf_spelling_view"] = true;
    options["image_view_key"] = pdf_view_id;
    options["views"] = spelling_view_log(originals);
    const json child = encode(selected, options, &originals);
    // :135-136
    check_spelling_scalar_contract(
        child, encoded.eos,
        "A PDF PO spelling view must retain the scalar AR contract");
    // :137-139
    const json by_name = spelling_by_name(child.at("tasks"));
    if (!same_name_set(by_name, selected)) {
        throw std::invalid_argument(
            "PDF PO spelling tasks differ from the selected public fields");
    }
    // :140 - updated = [by_name.get(task[0], task) for task in tasks].
    json updated = json::array();
    for (const json & task : encoded.tasks) {
        const std::string name = task.at(0).get<std::string>();
        updated.push_back(json(by_name.contains(name) ? by_name.at(name) : task));
    }
    // :141-145 - the merge. The salts ride the reference's record.update
    // when the view fires (the deviation attaches no TOP-LEVEL
    // _ar_task_salts - server-integration.cpp:15-17; the child
    // _cache_salt is the production adapter's synthesis, inert under the
    // ruling - no consumer reads it, server-extraction-generative.cpp:614).
    json salts = record.contains("_ar_task_salts")
                     && record.at("_ar_task_salts").is_object()
                 ? record.at("_ar_task_salts")
                 : json::object();  // :141 - dict(record.get(..., {}))
    const json & child_record = child.at("record");
    for (const auto & entry : selected.items()) {
        const std::string & name = entry.key();
        record.at("fields")[name] = child_record.at("fields").at(name);  // :143
        record.at("_ar_constraints")[name] =                             // :144
            child_record.at("_ar_constraints").at(name);
        salts[name] = child_record.at("_cache_salt");                    // :145
    }
    // :146-151 - the stamp (list(selected) in the contracts' order).
    json fields_list = json::array();
    for (const auto & entry : selected.items()) {
        fields_list.push_back(json(entry.key()));
    }
    json stamp = json::object();
    stamp["version"] = pdf_view_id;
    stamp["fields"] = std::move(fields_list);
    stamp["image_count"] = (int64_t) originals.size();    // :149
    stamp["pdf_page_count"] = (int64_t) pdf_page_count;   // :150
    record.at("_meta")["identifier_spelling_pdf_view"] = std::move(stamp);
    // :152-154 - the record.update (the assignment copies - updated stays
    // alive for the tuple, mirroring the reference's shared list object).
    record["_ar_tasks"] = updated;
    record["_ar_task_salts"] = std::move(salts);
    record["_ar_prefix"] = json::array();
    record["_ar_group_prefixes"] = json::array();
    // :155
    return itr_encoded{std::move(record), std::move(encoded.forecasts),
                       std::move(updated), std::move(encoded.typed),
                       std::move(encoded.eos)};
}

itr_encoded prepare_fallback(const json & request_fields, itr_encoded encoded,
                             const itr_encode_fn & encode) {
    json & record = encoded.record;
    // :164-166 - every active contract name; no wire filter.
    const json contracts = spelling_contracts(record);
    const std::vector<std::string> active = task_active_names(encoded.tasks);
    const json selected =
        selected_spelling_fields(request_fields, contracts, active, false);
    // :167-168
    if (selected.empty()) {
        return encoded;
    }
    // :169-172 - the child encode (identifier_spelling_disabled; no
    // image_views -> the null views per the callback contract).
    json options = json::object();
    options["physical_row_view"] = false;
    options["identifier_view"] = false;
    options["identifier_spelling_disabled"] = true;
    options["image_view_key"] = json();
    options["views"] = json();
    const json child = encode(selected, options, nullptr);
    // :173-181 - the scalar-contract gate set.
    check_spelling_scalar_contract(
        child, encoded.eos,
        "Identifier spelling fallback must retain the original scalar contract");
    json child_names = json::object();
    for (const json & task : child.at("tasks")) {
        child_names[task.at(0).get<std::string>()] = task;
    }
    if (!same_name_set(child_names, selected)) {
        throw std::invalid_argument(
            "Identifier spelling fallback must retain the original scalar contract");
    }
    // :177-178 - the child must carry NO truthy spelling contracts.
    const json & child_record = child.at("record");
    if (child_record.contains("_meta") && child_record.at("_meta").is_object()
        && child_record.at("_meta").contains("identifier_spelling")
        && json_value_truthy(child_record.at("_meta").at("identifier_spelling"))) {
        throw std::invalid_argument(
            "Identifier spelling fallback must retain the original scalar contract");
    }
    // :182 - the child record for the executor's fallback_record leg.
    record["_identifier_spelling_fallback"] = child_record;
    // :183
    return encoded;
}

itr_encoded prepare_many_image_tasks(const json & request_fields, itr_encoded encoded,
                                     const itr_encode_fn & encode, size_t image_count,
                                     bool has_documents,
                                     const std::vector<clair_vision::rgb_bitmap> & originals) {
    // :191-192
    if (has_documents || (image_count != 3 && image_count != 4)) {
        return encoded;
    }
    json & record = encoded.record;
    const std::vector<std::string> active = task_active_names(encoded.tasks);  // :194
    // :195-201
    const json contracts = spelling_contracts(record);
    const json selected =
        selected_spelling_fields(request_fields, contracts, active, true);
    // :202-203
    if (selected.empty()) {
        return encoded;
    }
    // :204-206
    if (originals.size() != image_count) {
        throw std::invalid_argument(
            "PO detail view must retain every original image in order");
    }
    // :207-213
    json options = json::object();
    options["physical_row_view"] = false;
    options["identifier_view"] = true;
    options["po_detail_view"] = true;
    options["image_view_key"] = many_image_view_id;
    options["views"] = spelling_view_log(originals);
    const json child = encode(selected, options, &originals);
    // :214-215
    check_spelling_scalar_contract(
        child, encoded.eos,
        "A PO image detail view must retain the scalar AR contract");
    // :216-218
    const json by_name = spelling_by_name(child.at("tasks"));
    if (!same_name_set(by_name, selected)) {
        throw std::invalid_argument(
            "PO image detail tasks differ from the selected public fields");
    }
    // :219-224 - the merge (the pdf builder's shape).
    json updated = json::array();
    for (const json & task : encoded.tasks) {
        const std::string name = task.at(0).get<std::string>();
        updated.push_back(json(by_name.contains(name) ? by_name.at(name) : task));
    }
    json salts = record.contains("_ar_task_salts")
                     && record.at("_ar_task_salts").is_object()
                 ? record.at("_ar_task_salts")
                 : json::object();
    const json & child_record = child.at("record");
    for (const auto & entry : selected.items()) {
        const std::string & name = entry.key();
        record.at("fields")[name] = child_record.at("fields").at(name);
        record.at("_ar_constraints")[name] =
            child_record.at("_ar_constraints").at(name);
        salts[name] = child_record.at("_cache_salt");
    }
    // :225-231 - the stamp.
    json fields_list = json::array();
    for (const auto & entry : selected.items()) {
        fields_list.push_back(json(entry.key()));
    }
    json stamp = json::object();
    stamp["version"] = many_image_view_id;
    stamp["fields"] = std::move(fields_list);
    stamp["image_count"] = (int64_t) originals.size();          // :228
    stamp["max_scale"] = 3.0;                                   // :229
    stamp["max_pixels"] = (int64_t) many_image_max_pixels;      // :230
    record.at("_meta")["identifier_spelling_image_view"] = std::move(stamp);
    // :232-234
    record["_ar_tasks"] = updated;
    record["_ar_task_salts"] = std::move(salts);
    record["_ar_prefix"] = json::array();
    record["_ar_group_prefixes"] = json::array();
    // :235
    return itr_encoded{std::move(record), std::move(encoded.forecasts),
                       std::move(updated), std::move(encoded.typed),
                       std::move(encoded.eos)};
}

}  // namespace server_identifier_spelling