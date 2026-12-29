// D7 ph1 port of clairic_runtime/row_omission.py - see server-row-omission.h
// for the semantics map, the identity reductions and the domain limits.
#include "server-row-omission.h"

#include "server-ar-schema.h"
#include "server-image-rows.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <map>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

// ---------------------------------------------------------------- whitespace
// ASCII subset of Python str.isspace() (also what regex \s matches here):
// \t \n \v \f \r, space, and the \x1c-\x1f control separators.
bool py_isspace_ascii(char c) {
    unsigned char u = static_cast<unsigned char>(c);
    return u == ' ' || (u >= 0x09 && u <= 0x0d) || (u >= 0x1c && u <= 0x1f);
}

// Length of the whitespace character (Python str.isspace(), enumerated by
// probe: 29 codepoints - 0x09-0x0d, 0x1c-0x20, 0x85, 0xa0, 0x1680,
// 0x2000-0x200a, 0x2028-0x2029, 0x202f, 0x205f, 0x3000) starting at pos:
// 1 for ASCII, 2 for NEL U+0085 / NBSP U+00A0, 3 for the five Zs ranges
// U+1680, U+2000-U+200a, U+2028-2029, U+202f, U+205f and U+3000. Full
// set - no whitespace domain limit; battery pins U+1680/U+2000/U+3000.
size_t py_space_len(std::string_view s, size_t pos) {
    if (pos >= s.size()) {
        return 0;
    }
    unsigned char c = static_cast<unsigned char>(s[pos]);
    if (py_isspace_ascii(static_cast<char>(c))) {
        return 1;
    }
    if (c == 0xc2 && pos + 1 < s.size()) {
        unsigned char c1 = static_cast<unsigned char>(s[pos + 1]);
        if (c1 == 0x85 || c1 == 0xa0) {
            return 2;
        }
    }
    if (c == 0xe1 && pos + 2 < s.size()) {
        unsigned char c1 = static_cast<unsigned char>(s[pos + 1]);
        if (c1 == 0x9a && static_cast<unsigned char>(s[pos + 2]) == 0x80) {
            return 3;  // U+1680 OGHAM SPACE MARK
        }
    }
    if (c == 0xe2 && pos + 2 < s.size()) {
        unsigned char c1 = static_cast<unsigned char>(s[pos + 1]);
        unsigned char c2 = static_cast<unsigned char>(s[pos + 2]);
        if (c1 == 0x80 && ((c2 >= 0x80 && c2 <= 0x8a) || c2 == 0xaf)) {
            return 3;  // U+2000-U+200a Zs / U+202f NARROW NBSP
        }
        if (c1 == 0x80 && (c2 == 0xa8 || c2 == 0xa9)) {
            return 3;  // U+2028 LS / U+2029 PS
        }
        if (c1 == 0x81 && c2 == 0x9f) {
            return 3;  // U+205f MEDIUM MATHEMATICAL SPACE
        }
    }
    if (c == 0xe3 && pos + 2 < s.size()) {
        unsigned char c1 = static_cast<unsigned char>(s[pos + 1]);
        if (c1 == 0x80 && static_cast<unsigned char>(s[pos + 2]) == 0x80) {
            return 3;  // U+3000 IDEOGRAPHIC SPACE
        }
    }
    return 0;
}

// str.strip() empties the string iff every character is whitespace. The
// reference only ever tests emptiness (row_omission.py:44), so the trim
// itself is never needed.
bool py_strip_empty(std::string_view s) {
    size_t i = 0;
    while (i < s.size()) {
        const size_t l = py_space_len(s, i);
        if (l == 0) {
            return false;
        }
        i += l;
    }
    return true;
}

// ---------------------------------------------------------------- json helpers

// obj.get(key): a missing key or a non-object reads as absent (the
// reference calls .get on dicts by domain; non-object input raises
// AttributeError there - unreachable on machine-built
// records/predictions, cited in the header crash-equivalents block).
const json * jget(const json & obj, const std::string & key) {
    if (!obj.is_object() || !obj.contains(key)) {
        return nullptr;
    }
    return &obj.at(key);
}

bool jtruthy(const json & obj, const std::string & key) {
    const json * v = jget(obj, key);
    return v != nullptr && json_value_truthy(*v);
}

bool jstr_eq(const json & obj, const std::string & key, const std::string & expected) {
    const json * v = jget(obj, key);
    return v != nullptr && v->is_string() && v->get<std::string>() == expected;
}

// set(obj) == {keys...}: an object with exactly those keys (order-free).
bool obj_has_exact_keys(const json & v, std::initializer_list<const char *> keys) {
    if (!v.is_object() || v.size() != keys.size()) {
        return false;
    }
    for (const char * k : keys) {
        if (!v.contains(k)) {
            return false;
        }
    }
    return true;
}

// Python equality over decoded JSON values: objects compare key-set-wise
// (order-free), arrays positionally, numbers cross-type (True == 1,
// 1 == 1.0; exact for schema-scale magnitudes, |v| < 2^53), strings
// byte-wise, null only against null.
double json_to_double(const json & v) {
    if (v.is_boolean()) {
        return v.get<bool>() ? 1.0 : 0.0;
    }
    if (v.is_number_integer()) {
        return static_cast<double>(v.get<int64_t>());
    }
    if (v.is_number_float()) {
        return v.get<double>();
    }
    return 0.0;
}

bool json_deep_equal(const json & a, const json & b) {
    if (a.is_object() && b.is_object()) {
        if (a.size() != b.size()) {
            return false;
        }
        for (const auto & [key, val] : a.items()) {
            const json * other = jget(b, key);
            if (other == nullptr || !json_deep_equal(val, *other)) {
                return false;
            }
        }
        return true;
    }
    if (a.is_array() && b.is_array()) {
        if (a.size() != b.size()) {
            return false;
        }
        for (size_t i = 0; i < a.size(); ++i) {
            if (!json_deep_equal(a.at(i), b.at(i))) {
                return false;
            }
        }
        return true;
    }
    if (a.is_boolean() || a.is_number()) {
        if (!(b.is_boolean() || b.is_number())) {
            return false;
        }
        return json_to_double(a) == json_to_double(b);
    }
    if (a.is_string()) {
        return b.is_string() && a.get<std::string>() == b.get<std::string>();
    }
    if (a.is_null()) {
        return b.is_null();
    }
    return false;
}

// ---------------------------------------------------------------- py_dump
// json.dumps-compatible serialization for the constraint strings:
// separators ", " / ": ", ensure_ascii escaping, ints decimal, floats in
// Python repr form. (Domain: schema-scale values; see header.)

// Minimal UTF-8 decoder; invalid input substitutes U+FFFD (out of domain -
// reference strings always decode from JSON).
std::vector<uint32_t> utf8_decode_local(const std::string & s) {
    std::vector<uint32_t> out;
    size_t i = 0;
    const size_t n = s.size();
    while (i < n) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        uint32_t cp;
        size_t len;
        if (c < 0x80) {
            cp = c;
            len = 1;
        } else if ((c & 0xE0) == 0xC0) {
            cp = c & 0x1Fu;
            len = 2;
        } else if ((c & 0xF0) == 0xE0) {
            cp = c & 0x0Fu;
            len = 3;
        } else if ((c & 0xF8) == 0xF0) {
            cp = c & 0x07u;
            len = 4;
        } else {
            out.push_back(0xFFFD);
            ++i;
            continue;
        }
        if (i + len > n) {
            out.push_back(0xFFFD);
            break;
        }
        bool ok = true;
        for (size_t k = 1; k < len; ++k) {
            const unsigned char cc = static_cast<unsigned char>(s[i + k]);
            if ((cc & 0xC0) != 0x80) {
                ok = false;
                break;
            }
            cp = (cp << 6) | (cc & 0x3F);
        }
        if (!ok
            || (len == 2 && cp < 0x80)
            || (len == 3 && cp < 0x800)
            || (len == 4 && cp < 0x10000)
            || cp > 0x10FFFF
            || (cp >= 0xD800 && cp <= 0xDFFF)) {
            out.push_back(0xFFFD);  // overlong / surrogate / out of range
        } else {
            out.push_back(cp);
        }
        i += len;
    }
    return out;
}

// json.dumps string escaping (ensure_ascii): short escapes for the common
// controls, \u00xx lowercase for every cp < 0x20 or >= 0x7f, astral
// characters as surrogate pairs.
std::string py_escape_string(const std::string & s) {
    const std::vector<uint32_t> cps = utf8_decode_local(s);
    std::string out;
    out.reserve(s.size() + 8);
    out += '"';
    for (uint32_t cp : cps) {
        char buf[16];
        switch (cp) {
            case '"':  out += "\\\""; continue;
            case '\\': out += "\\\\"; continue;
            case '\b': out += "\\b";  continue;
            case '\f': out += "\\f";  continue;
            case '\n': out += "\\n";  continue;
            case '\r': out += "\\r";  continue;
            case '\t': out += "\\t";  continue;
            default: break;
        }
        if (cp < 0x80) {
            if (cp < 0x20 || cp >= 0x7f) {
                std::snprintf(buf, sizeof buf, "\\u%04x", cp);
                out += buf;
            } else {
                out += static_cast<char>(cp);
            }
        } else if (cp <= 0xFFFF) {
            std::snprintf(buf, sizeof buf, "\\u%04x", cp);
            out += buf;
        } else {
            const uint32_t c = cp - 0x10000;
            std::snprintf(buf, sizeof buf, "\\u%04x\\u%04x",
                          0xD800 + (c >> 10), 0xDC00 + (c & 0x3FF));
            out += buf;
        }
    }
    out += '"';
    return out;
}

// Python repr() for a double: shortest round-trip digits, positional when
// -4 <= exp < 16 else scientific with a two-digit minimum exponent.
std::string py_repr_double(double d) {
    if (std::isnan(d)) {
        return "nan";
    }
    if (std::isinf(d)) {
        return d < 0 ? "-inf" : "inf";
    }
    if (d == 0.0) {
        return std::signbit(d) ? "-0.0" : "0.0";
    }
    char buf[64];
    for (int prec = 0; prec <= 17; ++prec) {
        std::snprintf(buf, sizeof buf, "%.*e", prec, d);
        if (std::strtod(buf, nullptr) == d) {
            break;
        }
    }
    const std::string s(buf);
    bool neg = false;
    size_t pos = 0;
    if (s[0] == '-' || s[0] == '+') {
        neg = s[0] == '-';
        pos = 1;
    }
    const size_t epos = s.find('e', pos);
    std::string digits = s.substr(pos, epos - pos);
    digits.erase(std::remove(digits.begin(), digits.end(), '.'), digits.end());
    while (digits.size() > 1 && digits.back() == '0') {
        digits.pop_back();
    }
    const int exp10 = static_cast<int>(std::strtol(s.c_str() + epos + 1, nullptr, 10));
    std::string out;
    if (neg) {
        out += '-';
    }
    const int n = static_cast<int>(digits.size());
    if (exp10 >= -4 && exp10 < 16) {
        if (exp10 >= 0) {
            if (n <= exp10 + 1) {
                out += digits;
                out.append(static_cast<size_t>(exp10 + 1 - n), '0');
                out += ".0";
            } else {
                out += digits.substr(0, static_cast<size_t>(exp10 + 1));
                out += '.';
                out += digits.substr(static_cast<size_t>(exp10 + 1));
            }
        } else {
            out += "0.";
            out.append(static_cast<size_t>(-exp10 - 1), '0');
            out += digits;
        }
    } else {
        out += digits[0];
        if (n > 1) {
            out += '.';
            out += digits.substr(1);
        }
        char ebuf[16];
        std::snprintf(ebuf, sizeof ebuf, "e%+03d", exp10);
        out += ebuf;
    }
    return out;
}

std::string py_dump(const json & v) {
    if (v.is_null()) {
        return "null";
    }
    if (v.is_boolean()) {
        return v.get<bool>() ? "true" : "false";
    }
    if (v.is_number_integer()) {
        return std::to_string(v.get<int64_t>());
    }
    if (v.is_number_float()) {
        return py_repr_double(v.get<double>());
    }
    if (v.is_string()) {
        return py_escape_string(v.get<std::string>());
    }
    if (v.is_array()) {
        std::string out = "[";
        bool first = true;
        for (const auto & e : v) {
            if (!first) {
                out += ", ";
            }
            first = false;
            out += py_dump(e);
        }
        return out + "]";
    }
    if (v.is_object()) {
        std::string out = "{";
        bool first = true;
        for (const auto & [key, val] : v.items()) {
            if (!first) {
                out += ", ";
            }
            first = false;
            out += py_escape_string(key);
            out += ": ";
            out += py_dump(val);
        }
        return out + "}";
    }
    return "null";  // discarded values have no JSON form; unreachable in domain
}

// prepare()'s task triple: (name, ids, media) from a record["_ar_tasks"]
// entry. The pointers address the record tree and stay valid for the call.
struct task_entry {
    std::string name;
    const json * ids;
    const json * media;
};

}  // namespace

std::optional<row_omission_plan> row_omission_prepare(const json & record,
                                                      const json & predictions) {
    // Line 14: a record already in recovery mode never plans again.
    if (jtruthy(record, "_null_recovery") || jtruthy(record, "_row_omission_recovery")) {
        return std::nullopt;
    }
    // Lines 16-18: the annotation chain, defaulting to {} at each level.
    json annotations = json::object();
    {
        const json * meta = jget(record, "_meta");
        const json * contract = meta != nullptr ? jget(*meta, "extraction_contract") : nullptr;
        const json * fields_ann = contract != nullptr ? jget(*contract, "fields") : nullptr;
        if (fields_ann != nullptr && fields_ann->is_object()) {
            annotations = *fields_ann;
        }
    }
    // Line 19: tasks = {name: (name, ids, media)}; lines 20-21: duplicate
    // task names make the dict shorter than the list -> None.
    if (!record.contains("_ar_tasks") || !record.at("_ar_tasks").is_array()) {
        return std::nullopt;  // KeyError / unpack TypeError: crash-equivalent, out of domain
    }
    const json & tasks_in = record.at("_ar_tasks");
    std::vector<task_entry> task_entries;
    task_entries.reserve(tasks_in.size());
    std::map<std::string, size_t> task_index;
    for (const json & entry : tasks_in) {
        if (!entry.is_array() || entry.size() != 3 || !entry.at(0).is_string()) {
            return std::nullopt;  // unpack ValueError / unhashable name: out of domain
        }
        task_entry te;
        te.name = entry.at(0).get<std::string>();
        te.ids = &entry.at(1);
        te.media = &entry.at(2);
        if (task_index.count(te.name) != 0) {
            return std::nullopt;
        }
        task_index[te.name] = task_entries.size();
        task_entries.push_back(te);
    }
    // Line 26 reads record["fields"] on every parent - validate once.
    if (!record.contains("fields") || !record.at("fields").is_object()) {
        return std::nullopt;  // KeyError: crash-equivalent, out of domain
    }
    const json & fields = record.at("fields");
    // Line 22-23: contexts, retry_tasks, and the working constraints copy.
    json contexts = json::array();
    std::vector<std::vector<int>> contexts_chosen;
    json retry_tasks = json::array();
    const json * constraints_p = jget(record, "_ar_constraints");
    json constraints = constraints_p != nullptr && constraints_p->is_object()
                           ? *constraints_p
                           : json::object();
    // Line 24: one pass over the annotations, insertion order.
    for (const auto & [parent, annotation] : annotations.items()) {
        // Line 25-26: queries, spec, inventory.
        const json spec = fields.value(parent, json::object());
        const json inventory = predictions.is_object()
                                   ? predictions.value(parent, json::object())
                                   : json::object();
        // Line 27: value = inventory.get("value")
        const json * value_p = jget(inventory, "value");
        // Lines 28-49: the qualification guard - any failure skips the parent.
        if (!obj_has_exact_keys(annotation, {"image_row_fields"})) {
            continue;
        }
        const json & queries = annotation.at("image_row_fields");
        if (!queries.is_array()) {
            continue;
        }
        std::vector<std::string> query_names;
        std::set<std::string> seen_queries;
        bool queries_ok = true;
        for (const json & q : queries) {
            if (!q.is_string() || !seen_queries.insert(q.get<std::string>()).second) {
                queries_ok = false;  // unhashable -> TypeError out of domain; duplicate -> line 31
                break;
            }
            query_names.push_back(q.get<std::string>());
        }
        if (!queries_ok || query_names.empty()) {
            continue;
        }
        if (!spec.is_object() || !image_rows_is_inventory(spec)) {
            continue;
        }
        if (jtruthy(spec, "knowledge")) {
            continue;
        }
        if (!jtruthy(inventory, "valid") || !jtruthy(inventory, "complete")) {
            continue;
        }
        if (value_p == nullptr || !value_p->is_array() || value_p->empty()) {
            continue;
        }
        const json & value = *value_p;
        // Line 39: len(value) <= min(max_items default 32, len(queries));
        // a non-int max_items is a TypeError crash-equivalent (the contract
        // layer enforces int upstream, lists.py:18-22).
        int64_t max_items = image_rows_max_list_items;
        const json * max_items_p = jget(spec, "max_items");
        if (max_items_p != nullptr) {
            if (!max_items_p->is_number_integer()) {
                continue;
            }
            max_items = max_items_p->get<int64_t>();
        }
        if (static_cast<int64_t>(value.size())
                > std::min(max_items, static_cast<int64_t>(query_names.size()))) {
            continue;
        }
        // Lines 40-46: rows are dicts with exactly {"label"}, the label a
        // string that is non-empty after strip; line 58 keeps it raw.
        std::vector<std::string> labels;
        for (const json & row : value) {
            if (!row.is_object() || !obj_has_exact_keys(row, {"label"})) {
                queries_ok = false;
                break;
            }
            const json & label = row.at("label");
            if (!label.is_string()) {
                queries_ok = false;
                break;
            }
            const std::string label_s = label.get<std::string>();
            if (py_strip_empty(label_s)) {
                queries_ok = false;
                break;
            }
            labels.push_back(label_s);
        }
        if (!queries_ok) {
            continue;
        }
        // Line 47: every query must be a known prediction.
        for (const std::string & q : query_names) {
            if (!predictions.is_object() || !predictions.contains(q)) {
                queries_ok = false;
                break;
            }
        }
        if (!queries_ok) {
            continue;
        }
        // Line 50: properties = spec.get("items", {}).get("properties", {})
        // Lines 51-55: text keys - type == "text" (equality) and no knowledge.
        std::vector<std::string> text_keys;
        const json * items_p = jget(spec, "items");
        const json * properties_p = items_p != nullptr ? jget(*items_p, "properties") : nullptr;
        if (properties_p != nullptr && properties_p->is_object()) {
            for (const auto & [key, child] : properties_p->items()) {
                if (jstr_eq(child, "type", "text") && !jtruthy(child, "knowledge")) {
                    text_keys.push_back(key);
                }
            }
        }
        if (text_keys.empty()) {
            continue;
        }
        // Lines 58-60: labels (collected above), proposals in query order,
        // then the shared selection core.
        std::vector<json> proposals;
        proposals.reserve(query_names.size());
        for (const std::string & q : query_names) {
            proposals.push_back(predictions.at(q));
        }
        const image_rows_selection sel = image_rows_select(labels, proposals, text_keys);
        // Lines 61-65: conflicts are required, and every selected
        // (non-conflict) proposal must be valid+complete.
        if (sel.conflicts.empty()) {
            continue;
        }
        bool selected_ok = true;
        for (const json & s : sel.selected) {
            if (!s.is_null() && (!jtruthy(s, "valid") || !jtruthy(s, "complete"))) {
                selected_ok = false;
                break;
            }
        }
        if (!selected_ok) {
            continue;
        }
        // Lines 66-103: the conflict loop - any child guard failure drops
        // the whole parent (Python for/else).
        std::vector<std::string> children;
        std::vector<std::pair<std::string, json>> local_constraints;
        std::vector<char> is_conflict(labels.size(), 0);
        for (int conflict_index : sel.conflicts) {
            is_conflict[static_cast<size_t>(conflict_index)] = 1;
        }
        bool broke = false;
        for (const int index : sel.conflicts) {
            const std::string child = query_names.at(static_cast<size_t>(index));
            // Line 69: row = predictions[child]; child_spec = fields.get(child, {})
            const json & row = predictions.at(child);
            const json child_spec = fields.value(child, json::object());
            // Lines 70-72: row_value, task, native.
            const json * row_value_p = jget(row, "value");
            auto task_it = task_index.find(child);
            const task_entry * task = task_it != task_index.end()
                                          ? &task_entries[task_it->second]
                                          : nullptr;
            const json * native_p = jget(constraints, child);
            const json native = native_p != nullptr ? *native_p : json::object();
            // Line 74: the child's annotation must be exactly
            // {"parent": parent, "index": row + 1}.
            const json * child_annotation = jget(annotations, child);
            json expected_annotation = json::object();
            expected_annotation["parent"] = parent;
            expected_annotation["index"] = static_cast<int64_t>(index) + 1;
            if (child_annotation == nullptr
                || !json_deep_equal(*child_annotation, expected_annotation)) {
                broke = true;
                break;
            }
            // Line 75: the child spec must be an object.
            if (!jstr_eq(child_spec, "type", "object")) {
                broke = true;
                break;
            }
            // Lines 76-77: _image_row_proposal truthy, knowledge absent/falsy.
            if (!jtruthy(child_spec, "_image_row_proposal")
                || jtruthy(child_spec, "knowledge")) {
                broke = true;
                break;
            }
            // Lines 78-79: the child's prediction must be valid+complete.
            if (!jtruthy(row, "valid") || !jtruthy(row, "complete")) {
                broke = true;
                break;
            }
            // Lines 80-82: the row value must be a non-empty dict whose
            // every cell is null (unresolved).
            bool value_ok = row_value_p != nullptr && row_value_p->is_object()
                            && !row_value_p->empty();
            if (value_ok) {
                for (const auto & [cell_key, cell] : row_value_p->items()) {
                    if (!cell.is_null()) {
                        value_ok = false;
                        break;
                    }
                }
            }
            if (!value_ok) {
                broke = true;
                break;
            }
            // Line 83: the identity guard, reduced to chosen equality
            // (header; unreachable in domain, kept for verbatim semantics).
            for (size_t i = 0; i < sel.chosen.size(); ++i) {
                if (!is_conflict[i] && sel.chosen[i] == index) {
                    broke = true;
                    break;
                }
            }
            if (broke) {
                break;
            }
            // Lines 84-85: the task must exist and carry media.
            if (task == nullptr || task->media->is_null()) {
                broke = true;
                break;
            }
            // Line 86: native must be exactly {"json_schema"}.
            if (!obj_has_exact_keys(native, {"json_schema"})) {
                broke = true;
                break;
            }
            // Lines 89-93: the parsed native schema must deep-equal
            // ar.schema(child_spec) and cover every text key.
            json schema;
            try {
                schema = json::parse(native.at("json_schema").get<std::string>());
            } catch (const common_json_error &) {
                broke = true;  // JSONDecodeError/TypeError: out of domain
                break;
            }
            if (!json_deep_equal(schema, ar_schema(child_spec))) {
                broke = true;
                break;
            }
            const json * schema_properties = jget(schema, "properties");
            bool subset = schema_properties != nullptr && schema_properties->is_object();
            if (subset) {
                for (const std::string & key : text_keys) {
                    if (!schema_properties->contains(key)) {
                        subset = false;
                        break;
                    }
                }
            }
            if (!subset) {
                broke = true;
                break;
            }
            // Lines 97-102: one deepcopy branch per text key with that
            // key's type forced to "string"; the constraint string is the
            // json.dumps of {"anyOf": branches}, byte-exact (header).
            json branches = json::array();
            for (const std::string & key : text_keys) {
                json branch = schema;  // deepcopy
                branch.at("properties").at(key).at("type") = "string";
                branches.push_back(branch);
            }
            json any_of = json::object();
            any_of["anyOf"] = branches;
            json constraint = json::object();
            constraint["json_schema"] = py_dump(any_of);
            local_constraints.emplace_back(child, std::move(constraint));
            children.push_back(child);
        }
        // Lines 104-117: for/else - a surviving parent contributes its
        // constraints (update semantics: existing keys keep position), its
        // retry tasks, and its recorded context.
        if (!broke) {
            for (const auto & [child_name, constraint_json] : local_constraints) {
                constraints[child_name] = constraint_json;
            }
            for (const std::string & child : children) {
                const task_entry * te = &task_entries[task_index.at(child)];
                json task_array = json::array();
                task_array.push_back(te->name);
                task_array.push_back(*te->ids);
                task_array.push_back(*te->media);
                retry_tasks.push_back(task_array);
            }
            json labels_json = json::array();
            for (const std::string & l : labels) {
                labels_json.push_back(l);
            }
            json text_keys_json = json::array();
            for (const std::string & k : text_keys) {
                text_keys_json.push_back(k);
            }
            json selected_json = json::array();
            for (const json & s : sel.selected) {
                selected_json.push_back(s);
            }
            json conflicts_json = json::array();
            for (int c : sel.conflicts) {
                conflicts_json.push_back(c);
            }
            json children_json = json::array();
            for (const std::string & c : children) {
                children_json.push_back(c);
            }
            json context = json::object();
            context["parent"] = parent;
            context["queries"] = queries;
            context["labels"] = labels_json;
            context["text_keys"] = text_keys_json;
            context["selected"] = selected_json;
            context["conflicts"] = conflicts_json;
            context["children"] = children_json;
            contexts.push_back(context);
            contexts_chosen.push_back(sel.chosen);
        }
    }
    // Lines 118-119: no retry work -> None.
    if (retry_tasks.empty()) {
        return std::nullopt;
    }
    // Lines 120-129: repair - the record's keys keep their positions; the
    // override keys replace in place or append, in literal order.
    json repair = record;
    repair["_ar_tasks"] = retry_tasks;
    repair["_ar_constraints"] = constraints;
    repair["_ar_prefix"] = json(nullptr);
    repair["_ar_group_prefixes"] = json::array();
    repair["_ar_media_groups"] = json::array();
    repair["_null_recovery"] = true;
    repair["_row_omission_recovery"] = true;
    row_omission_plan plan;
    plan.repair = std::move(repair);
    plan.contexts = std::move(contexts);
    plan.contexts_chosen = std::move(contexts_chosen);
    return plan;
}

std::pair<json, json> row_omission_merge(const json & record,
                                         const json & predictions,
                                         const json & alternatives,
                                         const row_omission_plan & plan) {
    (void) record;  // the reference merge reads only the plan's repair
                    // (row_omission.py:139-190); the signature is kept.
    // Line 140: lengths from the repair's retry tasks.
    std::map<std::string, int64_t> lengths;
    const json & retry_tasks = plan.repair.at("_ar_tasks");
    for (const json & task : retry_tasks) {
        lengths[task.at(0).get<std::string>()] = static_cast<int64_t>(task.at(1).size());
    }
    // Line 141: result = dict(predictions) - the port copies; the identity
    // checks are reduced to names, so copying is observationally exact.
    json result = predictions;
    json evidence = json::array();
    for (size_t ci = 0; ci < plan.contexts.size(); ++ci) {
        const json & context = plan.contexts.at(ci);
        const std::vector<int> & chosen_orig = plan.contexts_chosen.at(ci);
        const json & children = context.at("children");
        const json & queries = context.at("queries");
        const json & text_keys = context.at("text_keys");
        const json & labels = context.at("labels");
        const json & original_selected = context.at("selected");
        // Lines 144-164: per-child account stamping and the candidate gate.
        json candidates = json::object();
        for (const json & child_json : children) {
            const std::string child = child_json.get<std::string>();
            const json & original = predictions.at(child);
            const json alternative = alternatives.is_object() && alternatives.contains(child)
                                         ? alternatives.at(child)
                                         : json::object();
            // Lines 147-151: the account pair. original["tokens"] is
            // contract-mandatory (KeyError out of domain); a missing
            // alternative tokens reads 0; token counts are ints by domain.
            const int64_t base_tokens = original.at("tokens").get<int64_t>();
            int64_t alt_tokens = 0;
            const json * alt_tokens_p = jget(alternative, "tokens");
            if (alt_tokens_p != nullptr && alt_tokens_p->is_number_integer()) {
                alt_tokens = alt_tokens_p->get<int64_t>();
            }
            int64_t retry_base = 0;
            const json * orig_retry_p = jget(original, "retry_input_tokens");
            if (orig_retry_p != nullptr && orig_retry_p->is_number_integer()) {
                retry_base = orig_retry_p->get<int64_t>();
            }
            const int64_t tokens = base_tokens + alt_tokens;
            const int64_t retry_input_tokens = retry_base + lengths.at(child);
            // Line 152: the account stamping is unconditional - a rejected
            // context still leaves the stamped entries behind.
            json stamped = original;
            stamped["tokens"] = tokens;
            stamped["retry_input_tokens"] = retry_input_tokens;
            result[child] = stamped;
            // Lines 153-164: a candidate needs a valid+complete alternative
            // whose value is a dict holding at least one non-null cell.
            const json * value_p = jget(alternative, "value");
            bool candidate = jtruthy(alternative, "valid")
                             && jtruthy(alternative, "complete")
                             && value_p != nullptr && value_p->is_object();
            if (candidate) {
                bool any_non_null = false;
                for (const auto & [cell_key, cell] : value_p->items()) {
                    if (!cell.is_null()) {
                        any_non_null = true;
                        break;
                    }
                }
                candidate = any_non_null;
            }
            if (candidate) {
                json cand = alternative;
                cand["tokens"] = tokens;
                cand["retry_input_tokens"] = retry_input_tokens;
                cand["image_row_omission_recovered"] = true;
                candidates[child] = cand;
            }
        }
        // Line 165: trial = {**result, **candidates} - existing keys keep
        // their position, candidate values win.
        json trial = result;
        for (const auto & [child_name, cand] : candidates.items()) {
            trial[child_name] = cand;
        }
        // Lines 166-170: re-select on the trial proposals.
        std::vector<std::string> query_names;
        std::vector<std::string> label_strings;
        std::vector<std::string> text_key_strings;
        for (const json & q : queries) {
            query_names.push_back(q.get<std::string>());
        }
        for (const json & l : labels) {
            label_strings.push_back(l.get<std::string>());
        }
        for (const json & k : text_keys) {
            text_key_strings.push_back(k.get<std::string>());
        }
        std::vector<json> trial_proposals;
        trial_proposals.reserve(query_names.size());
        for (const std::string & q : query_names) {
            trial_proposals.push_back(trial.at(q));
        }
        const image_rows_selection sel =
            image_rows_select(label_strings, trial_proposals, text_key_strings);
        // Lines 171-174: unchanged - the identity reduced to name/column
        // equality (header). A null previous short-circuits; a new conflict
        // nulls the slot; otherwise the chosen column must be identical and
        // its query must not be a retry child (result holds a fresh dict
        // there after stamping).
        std::vector<char> is_new_conflict(labels.size(), 0);
        for (int c : sel.conflicts) {
            is_new_conflict[static_cast<size_t>(c)] = 1;
        }
        bool unchanged = true;
        for (size_t i = 0; i < original_selected.size(); ++i) {
            if (original_selected.at(i).is_null()) {
                continue;
            }
            if (is_new_conflict[i]) {
                unchanged = false;
                break;
            }
            const int co = chosen_orig.at(i);
            if (sel.chosen.at(i) != co) {
                unchanged = false;
                break;
            }
            const std::string qname = query_names.at(static_cast<size_t>(co));
            bool in_children = false;
            for (const json & c : children) {
                if (c.get<std::string>() == qname) {
                    in_children = true;
                    break;
                }
            }
            if (in_children) {
                unchanged = false;
                break;
            }
        }
        // Lines 175-179: acceptance - no conflicts, unchanged, and every
        // child produced a candidate.
        const bool accepted = sel.conflicts.empty() && unchanged
                              && candidates.size() == children.size();
        if (accepted) {
            for (const auto & [child_name, cand] : candidates.items()) {
                result[child_name] = cand;
            }
        }
        // Lines 180-189: the evidence entry, key order verbatim.
        json conflicts_after = json::array();
        for (int c : sel.conflicts) {
            conflicts_after.push_back(c);
        }
        json entry = json::object();
        entry["parent"] = context.at("parent");
        entry["original_conflicts"] = context.at("conflicts");
        entry["retry_children"] = children;
        entry["conflicts_after_retry"] = conflicts_after;
        entry["previously_matched_proposals_preserved_exactly"] = unchanged;
        entry["accepted"] = accepted;
        evidence.push_back(entry);
    }
    return {result, evidence};
}
