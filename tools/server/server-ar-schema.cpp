// D7 ph1 dependency-closure port of clairic_runtime/ar.py schema().
// See server-ar-schema.h for the line map and the domain limits.

#include "server-ar-schema.h"

#include "server-grounding.h"
#include "server-image-rows.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

// spec.get("nullable", True): absent -> True; present -> Python
// truthiness of the JSON value.
bool nullable_of(const json & spec) {
    return spec.contains("nullable") ? json_value_truthy(spec.at("nullable")) : true;
}

// spec.get("integer"): absent -> None (falsy); present -> truthiness.
bool integer_flag(const json & spec) {
    return spec.contains("integer") && json_value_truthy(spec.at("integer"));
}

// `None not in values` over a JSON list: None equals only None.
bool values_contain_null(const json & values) {
    for (const json & v : values) {
        if (v.is_null()) {
            return true;
        }
    }
    return false;
}

}  // namespace

// The spec is caller-supplied (an /v1/extraction field is a nested object/list
// schema) and this function recurses once per level, so the depth is bounded
// here rather than trusting the caller. Real contracts nest a handful of
// levels; the limit (AR_SCHEMA_MAX_DEPTH) only has to sit far above that and
// far below the stack.

static json ar_schema_depth(const json & spec, size_t depth);

json ar_schema(const json & spec) {
    return ar_schema_depth(spec, 0);
}

static json ar_schema_depth(const json & spec, size_t depth) {
    if (depth > AR_SCHEMA_MAX_DEPTH) {
        throw std::invalid_argument("the field schema is nested more deeply than "
                + std::to_string(AR_SCHEMA_MAX_DEPTH) + " levels");
    }
    // Reference lines 58-59: inventory short-circuits before anything
    // else, even when the spec also carries "type".
    if (image_rows_is_inventory(spec)) {
        return image_rows_inventory_schema(spec);
    }
    // Reference lines 60-100. spec["type"]: KeyError crash-equivalent
    // when missing (out of domain); every branch below keeps the
    // reference's dict-literal key order (common_json preserves
    // insertion order).
    const std::string type = spec.at("type").get<std::string>();
    if (type == "object") {
        // Lines 60-68: properties recursed in insertion order; required
        // lists the same keys in the same order.
        const json & properties_in = spec.at("properties");
        json properties = json::object();
        json required = json::array();
        for (const auto & entry : properties_in.items()) {
            properties[entry.key()] = ar_schema_depth(entry.value(), depth + 1);
            required.push_back(entry.key());
        }
        json result = json::object();
        json t = json::array();
        t.push_back("object");
        t.push_back("null");
        result["type"] = nullable_of(spec) ? t : json("object");
        result["properties"] = properties;
        result["required"] = required;
        result["additionalProperties"] = false;
        return result;
    }
    if (type == "boolean") {
        // Lines 69-72.
        json result = json::object();
        json t = json::array();
        t.push_back("boolean");
        t.push_back("null");
        result["type"] = nullable_of(spec) ? t : json("boolean");
        return result;
    }
    if (type == "enum") {
        // Lines 73-77: values copied in order; null appended when
        // nullable is truthy and null is absent.
        json values = json::array();
        for (const json & v : spec.at("enum")) {
            values.push_back(v);
        }
        if (nullable_of(spec) && !values_contain_null(values)) {
            values.push_back(json(nullptr));
        }
        json result = json::object();
        result["enum"] = values;
        return result;
    }
    // Lines 78-100: the scalar fall-through. "date"/"list"/estimate/
    // unknown types are not matched above and land on number (pinned).
    const std::string kind = type == "text"     ? "string"
                             : integer_flag(spec) ? "integer"
                                                  : "number";
    json result = json::object();
    json t = json::array();
    t.push_back(kind);
    t.push_back("null");
    result["type"] = nullable_of(spec) ? t : json(kind);
    static const char * const string_keys[] = {"minLength", "maxLength", "pattern", "enum"};
    static const char * const numeric_keys[] = {"minimum", "maximum", "exclusiveMinimum",
                                                "exclusiveMaximum", "enum"};
    const bool is_string = kind == "string";
    const char * const * keys = is_string ? string_keys : numeric_keys;
    const size_t n_keys = is_string ? 4 : 5;
    for (size_t k = 0; k < n_keys; ++k) {
        const std::string key = keys[k];
        if (spec.contains(key)) {  // membership, not truthiness (line 88/98)
            result[key] = spec.at(key);
        }
    }
    return result;
}

// ---------------------------------------------------------------------------
// G3 phase-1 (GEN-1): the ar.py scalar/record surface. See the header for
// the error/domain contracts. The py-parity helpers below replicate the
// image-rows conventions (server-image-rows.cpp ifr_* - module-local by
// convention; the golden battery pins byte-equality).
// ---------------------------------------------------------------------------

namespace {

// Python str() over the JSON scalar domain (unit / index payloads):
// string verbatim, int -> decimal, float -> CPython repr rules
// (server_grounding::py_float_repr), bool -> True/False, null -> None.
// Containers are out of domain (the reference str() of a list uses repr
// quoting - unreachable for unit/index payloads).
std::string ars_py_str(const json & v) {
    if (v.is_string()) {
        return v.get<std::string>();
    }
    if (v.is_boolean()) {
        return v.get<bool>() ? "True" : "False";
    }
    if (v.is_null()) {
        return "None";
    }
    if (v.is_number()) {
        return v.is_number_float()
                   ? server_grounding::py_float_repr(v.get<double>())
                   : std::to_string(v.get<int64_t>());
    }
    return v.dump();
}

// Python's ensure_ascii=False string escaping (image-rows byte contract):
// \" \\ \b \f \n \r \t plus \u00XX for the remaining <0x20 controls; every
// other byte (incl. raw UTF-8) passes through.
void ars_py_escape(std::string & out, const std::string & s) {
    out.push_back('"');
    for (const char raw : s) {
        const unsigned char ch = static_cast<unsigned char>(raw);
        switch (ch) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (ch < 0x20) {
                    static const char hex[] = "0123456789abcdef";
                    out += "\\u00";
                    out.push_back(hex[(ch >> 4) & 0xF]);
                    out.push_back(hex[ch & 0xF]);
                } else {
                    out.push_back(raw);
                }
        }
    }
    out.push_back('"');
}

// json.dumps(v, ensure_ascii=False) with the DEFAULT separators (", ",
// ": ") - the reference's property-instructions dump. Scalar rendering:
// int -> decimal, bool -> true/false, null -> null; float is out of domain
// for schema payloads (the nlohmann scalar is the shortest round-trip,
// the same contract as Python's repr).
void ars_py_dumps_into(std::string & out, const json & v) {
    if (v.is_null()) {
        out += "null";
        return;
    }
    if (v.is_boolean()) {
        out += v.get<bool>() ? "true" : "false";
        return;
    }
    if (v.is_number()) {
        out += v.is_number_float() ? v.dump() : std::to_string(v.get<int64_t>());
        return;
    }
    if (v.is_string()) {
        ars_py_escape(out, v.get<std::string>());
        return;
    }
    if (v.is_array()) {
        out.push_back('[');
        bool first = true;
        for (const json & element : v) {
            if (!first) {
                out += ", ";
            }
            first = false;
            ars_py_dumps_into(out, element);
        }
        out.push_back(']');
        return;
    }
    // object: insertion order, ", " / ": " separators.
    out.push_back('{');
    bool first = true;
    for (auto it = v.begin(); it != v.end(); ++it) {
        if (!first) {
            out += ", ";
        }
        first = false;
        ars_py_escape(out, it.key());
        out += ": ";
        ars_py_dumps_into(out, it.value());
    }
    out.push_back('}');
}

std::string ars_py_dumps(const json & v) {
    std::string out;
    ars_py_dumps_into(out, v);
    return out;
}

// Compact dump: nlohmann dump() = json.dumps(..., separators=(",",":"))
// with ensure_ascii=False semantics (image-rows byte contract).
std::string ars_compact_dump(const json & v) {
    return v.dump();
}

// spec.get("instructions", "") over the str domain (non-str -> the
// reference's str-concat TypeError -> logic_error, image-rows convention).
std::string ars_instructions_str(const json & spec) {
    if (!spec.contains("instructions")) {
        return std::string();
    }
    const json & v = spec.at("instructions");
    if (!v.is_string()) {
        throw std::logic_error("ar: non-str instructions (reference TypeError)");
    }
    return v.get<std::string>();
}

// record.get("_meta",{}).get("extraction_contract",{}).get("fields",{})
// .get(name,{}): non-object intermediates read as missing (image-rows
// convention; the reference's AttributeError there is out of domain).
const json & ars_annotation_of(const json & record, const std::string & name) {
    static const json empty_obj = json::object();
    if (!record.contains("_meta") || !record.at("_meta").is_object()) {
        return empty_obj;
    }
    const json & meta = record.at("_meta");
    if (!meta.contains("extraction_contract") || !meta.at("extraction_contract").is_object()) {
        return empty_obj;
    }
    const json & ec = meta.at("extraction_contract");
    if (!ec.contains("fields") || !ec.at("fields").is_object()) {
        return empty_obj;
    }
    const json & fields = ec.at("fields");
    if (!fields.contains(name)) {
        return empty_obj;
    }
    const json & annotation = fields.at(name);
    return annotation.is_object() ? annotation : empty_obj;
}

// source_bound chain (ar.py:156-164): the PARENT field's annotation
// source_fields contains name (missing/non-array -> no membership; the
// reference's iteration of non-lists is out of domain).
bool ars_chain_source_fields_has(const json & record, const std::string & parent,
                                 const std::string & name) {
    const json & annotation = ars_annotation_of(record, parent);
    if (!annotation.contains("source_fields")) {
        return false;
    }
    const json & sf = annotation.at("source_fields");
    if (!sf.is_array()) {
        return false;
    }
    for (const json & q : sf) {
        if (q.is_string() && q.get<std::string>() == name) {
            return true;
        }
    }
    return false;
}

// `name not in record.get("_source_row_gates", ())` (ar.py:144): array
// membership; a non-array gate list is out of domain.
bool ars_in_row_gates(const json & record, const std::string & name) {
    if (!record.contains("_source_row_gates")) {
        return false;
    }
    const json & gates = record.at("_source_row_gates");
    if (!gates.is_array()) {
        return false;
    }
    for (const json & g : gates) {
        if (g.is_string() && g.get<std::string>() == name) {
            return true;
        }
    }
    return false;
}

// ROUND_HALF_UP quantize of a grounding dec to exponent E: M =
// round_half_up(digits * 10^(exp - E)) as a decimal string (ties away from
// zero - the first remainder digit >= '5' decides, exactly; HALF_UP needs
// no remainder scan). A zero result keeps the written sign (Python:
// -0.004 quantizes to -0.00). nullopt = the reference's DecimalException
// domain (result coefficient wider than prec).
std::optional<server_grounding::dec> ars_dec_quantize_half_up(
        const server_grounding::dec & v, int64_t E, int64_t prec) {
    std::string M;
    if (v.is_zero()) {
        M = "0";
    } else {
        const std::string & D = v.digits;
        const int64_t n = static_cast<int64_t>(D.size());
        const int64_t k = v.exp - E;
        if (k >= 0) {
            if (n + k > prec) {
                return std::nullopt;
            }
            M = D;
            M.append(static_cast<size_t>(k), '0');
        } else {
            const int64_t split = n + k; // digits before the cut
            std::string int_part;
            bool up = false;
            if (split <= 0) {
                int_part = "0";
                up = split == 0 && D[0] >= '5';
                // split < 0: value < 0.1 -> down unconditionally
            } else {
                int_part = D.substr(0, static_cast<size_t>(split));
                up = D[static_cast<size_t>(split)] >= '5';
            }
            if (up) {
                int64_t i = static_cast<int64_t>(int_part.size()) - 1;
                while (i >= 0 && int_part[static_cast<size_t>(i)] == '9') {
                    int_part[static_cast<size_t>(i)] = '0';
                    --i;
                }
                if (i < 0) {
                    int_part = "1" + int_part;
                } else {
                    ++int_part[static_cast<size_t>(i)];
                }
            }
            if (static_cast<int64_t>(int_part.size()) > prec) {
                return std::nullopt;
            }
            M = int_part;
        }
    }
    return server_grounding::dec{M, E, v.neg};
}
}  // namespace

json ar_normalize_number(const json & value, const json & spec) {
    // (1) decimals = 0 if spec.get("integer") else spec.get("decimals")
    //     (both non-strict reads; absent/null "decimals" -> the None branch).
    bool has_decimals = false;
    int64_t decimals = 0;
    if (spec.contains("integer") && json_value_truthy(spec.at("integer"))) {
        has_decimals = true; // decimals = 0
    } else if (spec.contains("decimals") && !spec.at("decimals").is_null()) {
        decimals = spec.at("decimals").get<int64_t>();
        has_decimals = true;
    }
    // (2) passthrough: `value is None or spec["type"] != "number"` - the
    //     None check short-circuits BEFORE the strict type read.
    if (value.is_null()) {
        return value;
    }
    const std::string type = spec.at("type").get<std::string>(); // KeyError domain
    if (type != "number") {
        return value;
    }
    // (3) bool -> TypeError.
    if (value.is_boolean()) {
        throw std::logic_error("A boolean is not a numeric answer");
    }
    // (4) decimals None -> passthrough (+ the reference's nonfinite guard).
    if (!has_decimals) {
        if (value.is_number_float() && !std::isfinite(value.get<double>())) {
            throw std::invalid_argument("Nonfinite number");
        }
        return value;
    }
    if (std::llabs(decimals) > 1000) {
        throw std::logic_error(
                "ar_normalize_number: |decimals| > 1000 (domain limit;"
                " the reference is arbitrary-precision)");
    }
    // (5) number = Decimal(str(value)): floats go through the CPython repr
    //     first (2.675 -> "2.675", not the binary expansion); strings parse
    //     as decimals, inf/nan spellings -> the reference's ValueError.
    server_grounding::dec number;
    if (value.is_number()) {
        if (value.is_number_float()) {
            const double d = value.get<double>();
            if (!std::isfinite(d)) {
                throw std::invalid_argument("Nonfinite number");
            }
            const auto parsed =
                    server_grounding::dec_parse_ascii(server_grounding::py_float_repr(d));
            if (!parsed.has_value()) {
                throw std::logic_error(
                        "ar_normalize_number: float repr did not parse"
                        " (reference InvalidOperation)");
            }
            number = *parsed;
        } else {
            std::string digits = std::to_string(value.get<int64_t>());
            bool neg = false;
            if (!digits.empty() && digits[0] == '-') {
                neg = true;
                digits.erase(0, 1);
            }
            number = server_grounding::dec{digits, 0, neg};
        }
    } else if (value.is_string()) {
        const std::string s = value.get<std::string>();
        std::string lowered;
        for (size_t i = 0; i < s.size(); ++i) {
            lowered += static_cast<char>(std::tolower(static_cast<unsigned char>(s[i])));
        }
        // Python's Decimal grammar allows an optional sign on the Inf/NaN
        // spellings: Decimal("-Infinity") parses, then is_finite() fails
        // (ar.py:33-34) - the sign is stripped before the comparison.
        std::string body = lowered;
        if (!body.empty() && (body.front() == '-' || body.front() == '+')) {
            body.erase(0, 1);
        }
        if (body == "inf" || body == "infinity" || body == "nan"
            || body == "snan") {
            throw std::invalid_argument("Nonfinite number");
        }
        const auto parsed = server_grounding::dec_parse_ascii(s);
        if (!parsed.has_value()) {
            throw std::logic_error(
                    "ar_normalize_number: non-decimal string value (reference"
                    " InvalidOperation, uncaught crash-equivalent)");
        }
        number = *parsed;
    } else {
        throw std::logic_error(
                "ar_normalize_number: non-scalar value (reference str() then"
                " InvalidOperation)");
    }
    // (6) quantize to 10^-decimals, ROUND_HALF_UP, under the reference's
    //     raised context precision (max(28, adjusted+decimals+2)).
    const int64_t digit_count = number.is_zero()
                                        ? 1
                                        : static_cast<int64_t>(number.digits.size());
    const int64_t adjusted = number.exp + digit_count - 1;
    const int64_t prec = std::max<int64_t>(28, adjusted + decimals + 2);
    const auto quantized = ars_dec_quantize_half_up(number, -decimals, prec);
    if (!quantized.has_value()) {
        throw std::invalid_argument(
                "Cannot represent numeric answer at the requested precision");
    }
    // (7) int(number) when decimals == 0 else float(number).
    if (decimals == 0) {
        if (quantized->is_zero()) {
            return json(static_cast<int64_t>(0));
        }
        try {
            return json(std::stoll(quantized->neg ? "-" + quantized->digits
                                                  : quantized->digits));
        } catch (const std::out_of_range &) {
            throw std::out_of_range(
                    "ar_normalize_number: int64 domain (reference"
                    " arbitrary-precision int)");
        }
    }
    // float: build the C decimal string; strtod is correctly rounded, the
    // same contract as Python's Decimal.__float__.
    const std::string sign = quantized->neg ? "-" : "";
    std::string s;
    if (quantized->exp >= 0) {
        s = sign + quantized->digits
            + std::string(static_cast<size_t>(quantized->exp), '0');
    } else {
        const int64_t point =
                static_cast<int64_t>(quantized->digits.size()) + quantized->exp;
        if (point <= 0) {
            s = sign + "0." + std::string(static_cast<size_t>(-point), '0')
              + quantized->digits;
        } else {
            s = sign + quantized->digits.substr(0, static_cast<size_t>(point))
              + "." + quantized->digits.substr(static_cast<size_t>(point));
        }
    }
    return json(std::strtod(s.c_str(), nullptr));
}

std::vector<std::string> ar_names(const json & record) {
    std::vector<std::string> out;
    const json & fields = record.at("fields"); // KeyError domain
    for (auto it = fields.begin(); it != fields.end(); ++it) {
        const json & s = it.value();
        const std::string type = s.at("type").get<std::string>(); // KeyError domain
        if (type == "text" || type == "number" || type == "boolean"
            || type == "enum" || type == "object" || image_rows_is_inventory(s)) {
            out.push_back(it.key());
        }
    }
    return out;
}

json ar_complete_spec(const json & record, const std::string & name) {
    json spec = record.at("fields").at(name); // copy; KeyError domain
    const json & annotation = ars_annotation_of(record, name);
    const bool has_parent =
            annotation.contains("parent") && json_value_truthy(annotation.at("parent"));
    if (has_parent) {
        const std::string parent = annotation.at("parent").get<std::string>();
        const json & fields = record.at("fields");
        // `not parent_spec`: Python truthiness (missing -> None; {}, [], "",
        // 0, false all raise). A truthy non-dict crashes on ["type"] - out
        // of domain (the contract layer owns typing).
        if (!fields.contains(parent) || !json_value_truthy(fields.at(parent))) {
            throw std::invalid_argument("Missing parent list definition: " + name);
        }
        const json & ps = fields.at(parent);
        if (ps.at("type").get<std::string>() != "list") {
            throw std::invalid_argument("Missing parent list definition: " + name);
        }
        spec["instructions"] =
                "Parent list " + parent + ": " + ars_instructions_str(ps)
                + "\nRequested element: " + ars_instructions_str(spec);
    }
    return spec;
}

std::string ar_instruction(const json & record, const std::string & name,
                           bool compact_lists) {
    // (1) image_rows passthrough (ar.py:130-132).
    const std::optional<std::string> image_instruction =
            image_rows_instruction(record, name, ar_schema);
    if (image_instruction.has_value()) {
        return *image_instruction;
    }
    // (2) the complete_spec copy + the field annotation (ar.py:133-139).
    json spec = ar_complete_spec(record, name);
    const json & annotation = ars_annotation_of(record, name);
    const std::string type = spec.at("type").get<std::string>(); // KeyError domain
    const bool has_parent =
            annotation.contains("parent") && json_value_truthy(annotation.at("parent"));
    const std::string parent =
            has_parent ? annotation.at("parent").get<std::string>() : std::string();
    const bool scope_truthy = spec.contains("_physical_row_scope")
                              && json_value_truthy(spec.at("_physical_row_scope"));
    // (3) boolean append (ar.py:140-146).
    if (type == "boolean" && !has_parent && !scope_truthy
        && !ars_in_row_gates(record, name)) {
        spec["instructions"] = ars_instructions_str(spec) + ar_boolean_instruction;
    }
    // (4) numeric unit suffix (ar.py:147-150).
    std::string numeric_instructions;
    if (type == "number" && spec.contains("unit") && json_value_truthy(spec.at("unit"))) {
        numeric_instructions = " Return the value in " + ars_py_str(spec.at("unit")) + ".";
    }
    // (5) intro (ar.py:151-154).
    const bool knowledge =
            spec.contains("knowledge") && json_value_truthy(spec.at("knowledge"));
    const std::string intro =
            std::string(knowledge ? ar_knowledge_instruction : ar_extraction_instruction)
            + " Return exactly one JSON scalar matching the field schema: quote and"
              " escape strings, write numbers without digit-group separators, and use"
              " null only when the value is unavailable and null is allowed. Zero is a"
              " present number. Preserve repeated source words and list entries. End"
              " immediately after the value.";
    // (6) source_bound (ar.py:155-164).
    bool source_bound = scope_truthy;
    if (!source_bound && has_parent) {
        source_bound = ars_chain_source_fields_has(record, parent, name);
    }
    // (7) compact list-item branch (ar.py:165-176); parent validated by
    //     complete_spec (exists, truthy, list type).
    if (has_parent && compact_lists && type != "object" && !source_bound) {
        const json & parent_spec = record.at("fields").at(parent);
        return intro
                + "\nSchema: " + ars_compact_dump(ar_schema(spec))
                + "\nInstructions: " + ars_instructions_str(parent_spec)
                + numeric_instructions
                + "\nList: " + parent + "\nRequested element: Item "
                + ars_py_str(annotation.at("index")) + " of " + parent
                + ", following requested order and duplicate policy. Return null if"
                  " this item does not exist.\nField: " + name;
    }
    // (8) object row branch (ar.py:177-194).
    if (type == "object") {
        const char * const row_instruction = source_bound
                ? "Check whether this exact physical source row satisfies the requested"
                  " row scope and exclusions. Return null if this physical row does not"
                  " match the requested scope, even though it exists. If it qualifies,"
                  " return one JSON object matching the schema, using only this row's cells. "
                : "Extract one complete requested row from the supplied document. Return"
                  " one JSON object matching the schema, or null only if that row does not"
                  " exist. Keep all properties on the same physical row. ";
        return std::string(row_instruction)
                + "Use null for a missing cell in an existing row. Preserve distinct rows"
                  " with identical values. Follow the requested row scope and exclusions."
                  " End immediately after the object or null."
                + "\nField: " + name
                + "\nSchema: " + ars_compact_dump(ar_schema(spec))
                + "\nInstructions: " + ars_instructions_str(spec)
                + "\nProperty instructions: " + ars_py_dumps(spec.at("properties"));
    }
    // (9) default scalar branch (ar.py:195-204) + _source_row_names override.
    std::string display = name;
    if (record.contains("_source_row_names")
        && record.at("_source_row_names").is_object()
        && record.at("_source_row_names").contains(name)) {
        display = ars_py_str(record.at("_source_row_names").at(name));
    }
    return intro
            + "\nField: " + display
            + "\nSchema: " + ars_compact_dump(ar_schema(spec))
            + "\nInstructions: " + ars_instructions_str(spec)
            + numeric_instructions;
}

namespace {
// record.get("_meta",{}).get("extraction_contract",{}).get("fields",{})
// (ar.py:209-211) - the whole annotation dict; non-object intermediates
// read as missing (image-rows convention).
const json & ars_annotation_fields(const json & record) {
    static const json empty_obj = json::object();
    if (!record.contains("_meta") || !record.at("_meta").is_object()) {
        return empty_obj;
    }
    const json & meta = record.at("_meta");
    if (!meta.contains("extraction_contract")
        || !meta.at("extraction_contract").is_object()) {
        return empty_obj;
    }
    const json & ec = meta.at("extraction_contract");
    if (!ec.contains("fields") || !ec.at("fields").is_object()) {
        return empty_obj;
    }
    return ec.at("fields");
}
}  // namespace

std::optional<json> ar_typed_record(const json & record) {
    // (1) active set; omitted STARTS as the full active set (ar.py:208-212):
    //     the scalar AR fields are stripped (GEN-2 routes them as AR tasks),
    //     qualifying lists join the set, and the survivors are the
    //     scaffolding fields.
    const std::vector<std::string> active_list = ar_names(record); // KeyError domain
    const std::set<std::string> active(active_list.begin(), active_list.end());
    const json & annotations = ars_annotation_fields(record);
    std::set<std::string> omitted = active;
    const json & fields = record.at("fields"); // KeyError domain
    static const json empty_obj = json::object();
    for (auto fit = fields.begin(); fit != fields.end(); ++fit) {
        const std::string & fname = fit.key();
        const json & fspec = fit.value();
        const std::string type = fspec.at("type").get<std::string>(); // KeyError, all fields
        if (type != "list") {
            continue;
        }
        const json & annotation = annotations.contains(fname)
                                           && annotations.at(fname).is_object()
                                   ? annotations.at(fname)
                                   : empty_obj;
        // queries = annotation.get("query_fields", annotation.get("source_fields", []))
        const json * queries = nullptr;
        if (annotation.contains("query_fields")) {
            queries = &annotation.at("query_fields");
        } else if (annotation.contains("source_fields")) {
            queries = &annotation.at("source_fields");
        }
        // truthy queries + every query active -> omit. Non-array queries are
        // out of domain (the reference iterates them; crash-equivalent).
        if (queries && queries->is_array() && !queries->empty()) {
            bool all_active = true;
            for (const json & q : *queries) {
                if (!q.is_string() || !active.count(q.get<std::string>())) {
                    all_active = false;
                    break;
                }
            }
            if (all_active) {
                omitted.insert(fname);
            }
        }
    }
    // (2) survivors in fields insertion order; compute -> number replacement
    //     keeps the "type" key position (ar.py:218-222).
    json out_fields = json::object();
    for (auto fit = fields.begin(); fit != fields.end(); ++fit) {
        if (omitted.count(fit.key())) {
            continue;
        }
        json survivor = fit.value();
        if (survivor.at("type").get<std::string>() == "compute") {
            survivor["type"] = "number";
        }
        out_fields[fit.key()] = survivor;
    }
    if (out_fields.empty()) {
        return std::nullopt; // `if not fields: return None`
    }
    // (3) result = {**record, "fields": fields} - key order preserved (the
    //     "fields" key already exists; assignment keeps its position).
    json result = record;
    result["fields"] = out_fields;
    if (record.contains("answers")) {
        const json & answers = record.at("answers");
        json out_answers = json::object();
        for (auto fit = result.at("fields").begin(); fit != result.at("fields").end(); ++fit) {
            out_answers[fit.key()] = answers.at(fit.key()); // KeyError domain
        }
        result["answers"] = out_answers;
    }
    return result;
}
