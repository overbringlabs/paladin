#include "server-extraction.h"

#include "../../src/llama-ext.h" // staging API: llama_pool_span_type, llama_extract_row
#include "mtmd-vision.h" // S12a boundary contract: the /v1/extraction media gates (Wave 2 flip)
#include "server-ar-schema.h" // GEN-5 S2: ar_schema for the Draft check of the generated fields
#include "server-image-rows.h" // GEN-5 S2: json_value_truthy, the shared Python truthiness
#include "server-receipt-totals.h" // S6 QA F4: py_strip_default - the Python str.strip() Unicode whitespace set

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <optional>
#include <regex>
#include <set>
#include <stdexcept>

// prompt and decoding follow clairic_runtime/model.py and clairic_runtime/schema.py of the model repo

static const std::string EXTRACT_SYSTEM_PREFIX =
    "<|im_start|>system\n"
    "Fill each field with a value of its type, following its instructions and the question's scope. "
    "For document-specific extraction, use the supplied input and return not stated when the requested information is missing. "
    "Preserve exact text, names and numbers unless normalization or a derived answer is requested. "
    "General factual questions may use reliable prior knowledge unless the instructions restrict answers to the supplied evidence; "
    "return not stated when the answer cannot be determined reliably. "
    "A list holds every matching item in the requested order, including repeated items. "
    "Estimates and forecasts predict distributions over the declared range and supported below-range or above-range outcomes. "
    "Follow the requested units, time intervals and horizons."
    "\nFields:\n";
static const std::string EXTRACT_USER_PREFIX      = "<|im_end|>\n<|im_start|>user\n";
static const std::string EXTRACT_ASSISTANT_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n";
static const std::string EXTRACT_ANSWER_CUE       = "\nAnswer:";
static const std::string EXTRACT_DATE_ROLE        = "Follow field instructions. Match the requested date role; null if unavailable.";

static const int EXTRACT_N_EXPONENT     = 29;
static const int EXTRACT_MIN_EXPONENT   = -12;
static const int EXTRACT_MAX_EXPONENT   = 15;
static const int EXTRACT_N_DIGIT        = 12; // digits of a number
static const int EXTRACT_N_EDGE_DIGIT   = 4;  // digits of a number that an estimate reads
static const int EXTRACT_N_BIN          = 256;
static const int EXTRACT_N_GROUP        = 10;
static const int EXTRACT_N_GROUP_CLASS  = 1000;
static const int EXTRACT_GROUP_LOW      = -4; // the first group has the digits of 10^-12 to 10^-10
static const int EXTRACT_SLOT_YEAR      = 12;
static const int EXTRACT_SLOT_DAY       = 16;
static const int EXTRACT_SLOT_HOUR      = 18;
static const int EXTRACT_SLOT_MINUTE    = 20;
static const int EXTRACT_SLOT_SECOND    = 22;
static const int EXTRACT_YEAR_LOW       = 1800;
static const int EXTRACT_N_YEAR         = 400;
static const int EXTRACT_N_LIST_ITEM    = 32;
static const int EXTRACT_MAX_DECIMALS   = 6;
static const int EXTRACT_MAX_HORIZON    = 64;
static const double EXTRACT_MASKED      = -1e9;
static const double EXTRACT_NULL_THRESHOLD = 0.5;

static const std::vector<std::string> EXTRACT_DURATION_UNITS = { "seconds", "minutes", "hours", "days", "weeks", "months", "years" };
static const std::vector<std::string> EXTRACT_INTERVALS      = { "step", "minute", "hour", "day", "week", "month", "quarter", "year" };

// answered by generation in the reference runtime
static const std::set<std::string> EXTRACT_GENERATED_TYPES = { "text", "number", "boolean", "enum", "object" };

// a field is read as a number-kind query unless it is a date, time, datetime, estimate or
// list query; the verbatim copy pointer applies to the number-kind fields, the reference
// kind "number" (compute and duration reach the head, the number type is answered by generation)
static bool extraction_is_number_kind(const std::string & type) {
    return type != "date" && type != "time" && type != "datetime" && type != "estimate" && type != "list";
}

static std::invalid_argument extraction_error(const std::string & name, const std::string & message) {
    return std::invalid_argument("field " + name + ": " + message);
}

//
// Python literal repr for validation messages (D1: the reference messages are verbatim)
//

// repr() of a Python string: single quotes unless the string carries a single quote and no double
static std::string extraction_py_repr_str(const std::string & text) {
    const bool sq = text.find('\'') != std::string::npos;
    const bool dq = text.find('"') != std::string::npos;
    const char quote = (sq && !dq) ? '"' : '\'';
    std::string res;
    res += quote;
    for (const char c : text) {
        if (c == '\\' || c == quote) {
            res += '\\';
        }
        res += c;
    }
    res += quote;
    return res;
}

// repr() of a sorted Python list of strings: ['a', 'b']
static std::string extraction_py_str_list(std::vector<std::string> items) {
    std::sort(items.begin(), items.end());
    std::string res = "[";
    for (size_t i = 0; i < items.size(); i++) {
        if (i > 0) {
            res += ", ";
        }
        res += "'" + items[i] + "'";
    }
    res += "]";
    return res;
}

// repr() of a Python tuple of strings: ('a', 'b')
static std::string extraction_py_tuple_repr(const std::vector<std::string> & items) {
    std::string res = "(";
    for (size_t i = 0; i < items.size(); i++) {
        if (i > 0) {
            res += ", ";
        }
        res += "'" + items[i] + "'";
    }
    res += ")";
    return res;
}

// repr() of a Python float: the shortest digits that read back the same, exponent form outside
// 1e-4 <= |v| < 1e16, trailing .0 on integers. Port of the harvested decision_py_float formatter
static std::string extraction_py_float_repr(double value) {
    if (value != value) {
        return "nan";
    }
    if (std::isinf(value)) {
        return value > 0 ? "inf" : "-inf";
    }
    std::string sci;
    for (int prec = 0; prec <= 16; prec++) {
        const std::string cand = string_format("%.*e", prec, value);
        if (std::strtod(cand.c_str(), nullptr) == value) {
            sci = cand;
            break;
        }
    }
    const size_t pos_e = sci.find('e');
    const int exp = std::stoi(sci.substr(pos_e + 1));
    std::string sign;
    std::string digits;
    for (const char ch : sci.substr(0, pos_e)) {
        if (ch == '-') {
            sign = "-";
        } else if (ch != '.') {
            digits += ch;
        }
    }
    const int n = (int) digits.size();
    if (exp < -4 || exp >= 16) {
        std::string res = sign + digits.substr(0, 1);
        if (n > 1) {
            res += "." + digits.substr(1);
        }
        const int aexp = exp < 0 ? -exp : exp;
        return res + "e" + (exp < 0 ? "-" : "+") + string_format("%02d", aexp);
    }
    if (exp >= n - 1) {
        return sign + digits + std::string(exp - (n - 1), '0') + ".0";
    }
    if (exp >= 0) {
        return sign + digits.substr(0, exp + 1) + "." + digits.substr(exp + 1);
    }
    return sign + "0." + std::string(-exp - 1, '0') + digits;
}

//
// dates
//

static bool extraction_is_leap(int64_t year) {
    return (year % 4 == 0 && year % 100 != 0) || year % 400 == 0;
}

static int extraction_days_in_month(int64_t year, int month) {
    static const int days[12] = { 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31 };
    return month == 2 && extraction_is_leap(year) ? 29 : days[month - 1];
}

// day 1 is 0001-01-01
static int64_t extraction_date_ordinal(int64_t year, int month, int day) {
    const int64_t y   = year - 1;
    int64_t       res = y * 365 + y / 4 - y / 100 + y / 400;
    for (int m = 1; m < month; m++) {
        res += extraction_days_in_month(year, m);
    }
    return res + day;
}

static std::string extraction_format_date(int64_t year, int month, int day) {
    return string_format("%04d-%02d-%02d", (int) year, month, day);
}

static std::string extraction_ordinal_date(int64_t ordinal) {
    int64_t year = 1 + (ordinal - 1) / 366;
    while (extraction_date_ordinal(year + 1, 1, 1) <= ordinal) {
        year++;
    }
    int month = 1;
    int64_t day = ordinal - extraction_date_ordinal(year, 1, 1) + 1;
    while (day > extraction_days_in_month(year, month)) {
        day -= extraction_days_in_month(year, month);
        month++;
    }
    return extraction_format_date(year, month, (int) day);
}

// YYYY-MM-DD
static bool extraction_parse_date(const std::string & text, int64_t & year, int & month, int & day) {
    if (text.size() != 10 || text[4] != '-' || text[7] != '-') {
        return false;
    }
    int values[3] = { 0, 0, 0 };
    for (size_t i = 0; i < text.size(); i++) {
        if (i == 4 || i == 7) {
            continue;
        }
        if (text[i] < '0' || text[i] > '9') {
            return false;
        }
        int & value = values[i < 4 ? 0 : i < 7 ? 1 : 2];
        value = value * 10 + (text[i] - '0');
    }
    year  = values[0];
    month = values[1];
    day   = values[2];
    return year >= 1 && month >= 1 && month <= 12 && day >= 1 && day <= extraction_days_in_month(year, month);
}

//
// range of an estimate
//

static bool extraction_is_date_estimate(const json & spec) {
    return spec.contains("min") && spec.at("min").is_string();
}

// day, month or year
static std::string extraction_date_granularity(const json & spec) {
    if (spec.contains("step") && spec.at("step").is_string()) {
        const std::string step = spec.at("step");
        if (step == "month" || step == "year") {
            return step;
        }
    }
    return "day";
}

static double extraction_date_index(const std::string & text, const std::string & granularity) {
    int64_t year = 0;
    int month = 0;
    int day = 0;
    if (!extraction_parse_date(text, year, month, day)) {
        throw std::invalid_argument("invalid date: " + text);
    }
    if (granularity == "month") {
        return double(year * 12 + month - 1);
    }
    if (granularity == "year") {
        return double(year);
    }
    return double(extraction_date_ordinal(year, month, day));
}

static std::string extraction_index_date(double index, const std::string & granularity) {
    const int64_t whole = (int64_t) std::nearbyint(index);
    if (granularity == "month") {
        return extraction_format_date(whole / 12, (int) (whole % 12) + 1, 1);
    }
    if (granularity == "year") {
        return extraction_format_date(whole, 1, 1);
    }
    return extraction_ordinal_date(whole);
}

struct extraction_range {
    double low   = 0.0;
    double high  = 0.0;
    bool   log   = false;
    double step  = 0.0;   // 0 if none
    bool   dates = false; // the values are dates
    std::string granularity = "day";
};

static extraction_range extraction_get_range(const json & spec) {
    extraction_range res;
    if (extraction_is_date_estimate(spec)) {
        res.dates       = true;
        res.granularity = extraction_date_granularity(spec);
        res.low         = extraction_date_index(spec.at("min"), res.granularity);
        res.high        = extraction_date_index(spec.at("max"), res.granularity);
        res.step        = 1.0;
        if (res.granularity == "day" && spec.contains("step") && spec.at("step").is_number()) {
            res.step = spec.at("step").get<double>();
        }
        return res;
    }
    res.low  = spec.at("min").get<double>();
    res.high = spec.at("max").get<double>();
    res.log  = spec.value("scale", "linear") == "log";
    if (spec.contains("step") && spec.at("step").is_number()) {
        res.step = spec.at("step").get<double>();
    }
    return res;
}

static double extraction_from_unit(double position, const extraction_range & range) {
    position = std::min(1.0, std::max(0.0, position));
    double value;
    if (range.log) {
        value = std::exp(std::log(range.low) + position * (std::log(range.high) - std::log(range.low)));
    } else {
        value = range.low + position * (range.high - range.low);
    }
    return std::min(range.high, std::max(range.low, value));
}

// same as float(f"{value:.12g}")
static double extraction_round_12(double value) {
    return std::strtod(string_format("%.12g", value).c_str(), nullptr);
}

static double extraction_snap(double value, const extraction_range & range, bool quantile) {
    const double step  = range.step;
    const double first = extraction_round_12(std::ceil(range.low / step - 1e-9) * step);
    const double last  = extraction_round_12(std::floor(range.high / step + 1e-9) * step);
    const double snapped = quantile
        ? std::ceil((value - step / 2) / step - 1e-9) * step
        : std::nearbyint(value / step) * step;
    return extraction_round_12(std::min(last, std::max(first, snapped)));
}

//
// request
//

// an integer option in [low, high]
static bool extraction_is_int(const json & value, int low, int high) {
    return value.is_number_integer() && value.get<double>() >= low && value.get<double>() <= high;
}

static std::string extraction_number_options(const json & spec) {
    if (spec.value("integer", false)) {
        return ", integer";
    }
    if (spec.contains("decimals")) {
        return string_format(", %d decimals", spec.at("decimals").get<int>());
    }
    return "";
}

static std::string extraction_format_bound(double value) {
    if (std::floor(value) == value && std::fabs(value) < 1e15) {
        return string_format("%lld", (long long) value);
    }
    return string_format("%.6g", value);
}

// the line of a field in the prompt
static std::string extraction_field_line(const std::string & name, const json & spec) {
    const std::string type = spec.at("type");
    const std::string unit = string_strip(spec.value("unit", ""));

    std::string head;
    if (type == "estimate" && extraction_is_date_estimate(spec)) {
        head = "estimate date, " + spec.at("min").get<std::string>() + " to " + spec.at("max").get<std::string>();
        const std::string granularity = extraction_date_granularity(spec);
        if (granularity != "day") {
            head += ", by " + granularity;
        } else if (spec.contains("step") && spec.at("step").get<double>() != 1.0) {
            head += ", step " + extraction_format_bound(spec.at("step").get<double>()) + " days";
        }
    } else if (type == "estimate") {
        head = "estimate" + (unit.empty() ? "" : " " + unit)
            + ", " + extraction_format_bound(spec.at("min").get<double>())
            + " to " + extraction_format_bound(spec.at("max").get<double>())
            + ", " + spec.value("scale", "linear") + " scale";
        if (spec.contains("step")) {
            head += ", step " + extraction_format_bound(spec.at("step").get<double>());
        }
    } else if (type == "list") {
        head = "list of " + spec.at("items").get<std::string>() + (unit.empty() ? "" : " (" + unit + ")");
    } else if (type == "duration") {
        head = "duration in " + (unit.empty() ? "seconds" : unit) + extraction_number_options(spec);
    } else {
        head = type + (type == "number" ? extraction_number_options(spec) : "") + (unit.empty() ? "" : " (" + unit + ")");
    }

    const std::string instructions = spec.value("instructions", "");
    return name + ": " + head + "." + (instructions.empty() ? "" : " " + instructions);
}

// contracts.py _validate_public_fields: the unknown options are the spec keys outside the
// common keys (type, instructions, nullable) and the options the kind allows; the message
// lists them sorted, the way Python reprs a list
static void extraction_check_keys(const std::string & name, const json & spec, const std::set<std::string> & allowed) {
    std::vector<std::string> unknown;
    for (const auto & [key, value] : spec.items()) {
        (void) value;
        if (key != "type" && key != "instructions" && key != "nullable" && allowed.count(key) == 0) {
            unknown.push_back(key);
        }
    }
    if (!unknown.empty()) {
        throw extraction_error(name, "unknown options " + extraction_py_str_list(unknown));
    }
}

static void extraction_check_numeric(const std::string & name, const json & spec) {
    if (spec.contains("integer") && !spec.at("integer").is_boolean()) {
        throw extraction_error(name, "integer must be true or false");
    }
    if (spec.contains("decimals")) {
        const json & decimals = spec.at("decimals");
        if (!extraction_is_int(decimals, 0, EXTRACT_MAX_DECIMALS)) {
            throw extraction_error(name, string_format("decimals must be an integer from 0 to %d", EXTRACT_MAX_DECIMALS));
        }
        if (spec.value("integer", false) && decimals.get<int>() != 0) {
            throw extraction_error(name, "an integer field has 0 decimals");
        }
    }
}

// schema.py validate_number_range and validate_date_range, verbatim messages
static void extraction_check_estimate(const std::string & name, const json & spec) {
    if (extraction_is_date_estimate(spec)) {
        // the bounds must parse as ISO dates, else the range check never runs
        int64_t y1 = 0, y2 = 0;
        int m1 = 0, d1 = 0, m2 = 0, d2 = 0;
        const bool bounds = spec.contains("min") && spec.at("min").is_string()
                && extraction_parse_date(spec.at("min").get<std::string>(), y1, m1, d1)
                && spec.contains("max") && spec.at("max").is_string()
                && extraction_parse_date(spec.at("max").get<std::string>(), y2, m2, d2);
        if (!bounds) {
            throw std::invalid_argument("date estimate " + name
                    + " needs ISO bounds and a step in days, 'month', or 'year'");
        }
        const std::string granularity = extraction_date_granularity(spec);
        const double low  = extraction_date_index(spec.at("min").get<std::string>(), granularity);
        const double high = extraction_date_index(spec.at("max").get<std::string>(), granularity);
        if (!(low < high) || spec.value("scale", "linear") != "linear") {
            throw std::invalid_argument("date estimate " + name + " has an invalid range");
        }
        if (granularity == "day" && spec.contains("step") && !spec.at("step").is_null()) {
            if (!spec.at("step").is_number()) {
                throw std::invalid_argument("date estimate " + name
                        + " needs ISO bounds and a step in days, 'month', or 'year'");
            }
            const double step = spec.at("step").get<double>();
            if (step != std::floor(step) || step < 1.0 || (high - low) / step < 1.0) {
                throw std::invalid_argument("date estimate " + name + " has an invalid step "
                        + extraction_py_float_repr(step));
            }
        }
        return;
    }
    if (!spec.contains("min") || !spec.contains("max")
            || !spec.at("min").is_number() || !spec.at("max").is_number()) {
        throw std::invalid_argument("estimate " + name + " needs numeric min, max, and step");
    }
    const double low  = spec.at("min").get<double>();
    const double high = spec.at("max").get<double>();
    const std::string scale = spec.value("scale", "linear");
    if (!std::isfinite(low) || !std::isfinite(high) || !(low < high)
            || (scale != "linear" && scale != "log")) {
        throw std::invalid_argument("field " + name + " has an invalid range");
    }
    if (scale == "log" && low <= 0.0) {
        throw std::invalid_argument("log field " + name + " needs a positive minimum");
    }
    if (spec.contains("step") && !spec.at("step").is_null()) {
        if (!spec.at("step").is_number()) {
            throw std::invalid_argument("estimate " + name + " needs numeric min, max, and step");
        }
        const double step = spec.at("step").get<double>();
        const double n_step = (high - low) / step;
        if (!std::isfinite(step) || step <= 0.0 || n_step < 1.0 || n_step > 1e6) {
            throw std::invalid_argument("estimate " + name + " has an invalid step "
                    + extraction_py_float_repr(step));
        }
    }
}

// the debug aid switch of the parity harness is process-wide: the default constructor
// reads it so that bare contexts (the unit tests) see it too; init() reads it again
// for the server, both give the same answer
server_extraction_context::server_extraction_context() {
    const char * env = std::getenv("PALADIN_EXTRACT_CPU_READOUT");
    cpu_readout = env != nullptr && std::atoi(env) != 0;
}

void server_extraction_context::init(const llama_model * model) {
    *this = server_extraction_context(); // the model can be reloaded

    // paladin has pruned the decision metadata ({arch}.decision.type is absent from GGUFs);
    // the architecture string is the source of truth for the extraction head
    char arch[64];
    if (llama_model_meta_val_str(model, "general.architecture", arch, sizeof(arch)) < 0
            || std::string(arch) != "clairic") {
        return;
    }

    vocab     = llama_model_get_vocab(model);
    supported = true;

    // GEN-5 S2: the AR task assembly renders the model's chat template around the
    // PARALLEL_AR_CONTENT marker (backend.py:729-735); the marker split is the caller's
    tmpls = common_chat_templates_init(model, "");

    // the 27B model was trained without this sentence
    date_role_guidance = llama_model_n_embd(model) == 4096;

    // the debug aid of the parity harness: the graph keeps the raw rows, the server decodes them
    const char * env = std::getenv("PALADIN_EXTRACT_CPU_READOUT");
    cpu_readout = env != nullptr && std::atoi(env) != 0;
}

// S12c Wave 2 rejection flip — the JSON layer of the S12a boundary contract: one
// request media item -> media_input. The reference value space (api.py parse_image /
// documents.py parse_document): a str item is the data-URI branch; anything else is
// the object branch, where a non-object maps to keys_exact=false so the S12a port
// raises the reference's field error. images pop "rotation" before the key-set check
// (api.py:52-70; bool fails `type(rotation) is not int`, float/str fail the domain).
// Non-string content_type/base64 values cannot be represented in media_input, so
// this layer raises the reference message itself: images -> embedded.py:60-61
// "image fields must be strings"; documents -> documents.py:41-44 folds both cases
// into "document content type must be application/pdf". An invalid rotation wins
// over the string check (api.py pops and type-checks it first).
static clair_vision::media_input media_item_input(const json & item, bool is_image) {
    clair_vision::media_input in;
    if (item.is_string()) {
        in.is_string = true;
        in.text = item.get<std::string>();
        return in;
    }
    if (!item.is_object()) {
        in.keys_exact = false;
        return in;
    }
    if (is_image && item.contains("rotation")) {
        in.has_rotation = true;
        const json & rotation = item.at("rotation");
        in.rotation_ok = rotation.is_number_integer()
                && (rotation == 0 || rotation == 90 || rotation == 180 || rotation == 270);
        if (in.rotation_ok) {
            in.rotation = rotation.get<int>();
        }
    }
    // the key set AFTER the rotation pop must be exactly {content_type, base64}
    std::set<std::string> keys;
    for (const auto & [key, value] : item.items()) {
        (void) value;
        if (key != "rotation") {
            keys.insert(key);
        }
    }
    in.keys_exact = keys.size() == 2 && keys.count("content_type") == 1 && keys.count("base64") == 1;
    if (in.keys_exact) {
        const json & content_type = item.at("content_type");
        const json & base64 = item.at("base64");
        if (!content_type.is_string() || !base64.is_string()) {
            if (is_image) {
                if (!in.has_rotation || in.rotation_ok) {
                    throw std::invalid_argument(clair_vision::error::IMAGE_STRINGS);
                }
            } else {
                throw std::invalid_argument(clair_vision::error::DOCUMENT_CTYPE);
            }
        } else {
            in.content_type = content_type.get<std::string>();
            in.base64 = base64.get<std::string>();
        }
    }
    return in;
}

// embedded.py decoded_base64_size:123-126 — the size of a canonical base64 string
// without decoding: len*3//4 minus the padding count.
static int64_t decoded_base64_size(const std::string & encoded) {
    size_t padding = 0;
    while (padding < encoded.size() && encoded[encoded.size() - 1 - padding] == '=') {
        padding++;
    }
    return (int64_t) encoded.size() * 3 / 4 - (int64_t) padding;
}

//
// GEN-5 S2: validation and repr helpers for the routed (generated) fields and the record side
//
// The reference validates a request in two layers: contracts.py validate_public_fields runs at
// the boundary (backend.py:82) over the raw request fields, schema.py validate_fields runs
// inside expand_request (backend.py:90) over the expanded fields (and over the row properties
// of an object field, contracts.py:85). parse_request carries the frozen head-type integration
// of the boundary layer (parity-probed); this block carries the self-contained boundary
// validation of the generated types - the reference order, the verbatim messages - and the
// record-side port that server-integration.cpp shares.

// FIELD_NAME (schema.py:101), promoted from the parse_request lambda: a letter or "_", then
// letters, digits, "_", "." or "-", 64 characters at most
static bool extraction_is_name(const std::string & name) {
    if (name.empty() || name.size() > 64 || (!std::isalpha((unsigned char) name[0]) && name[0] != '_')) {
        return false;
    }
    for (const unsigned char c : name) {
        if (!std::isalnum(c) && c != '_' && c != '.' && c != '-') {
            return false;
        }
    }
    return true;
}

// repr() of a JSON value as Python prints it: ints verbatim, floats through the house repr,
// bools True/False, strings quoted, null None, arrays "[a, b]", objects "{'k': v}" in
// insertion order. The !r domains of the validation messages. A JSON int beyond int64 arrives
// as a double through the json layer and prints through the float repr - documented json
// domain, the reference would print the exact integer.
static std::string extraction_py_repr_json(const json & value) {
    if (value.is_null()) {
        return "None";
    }
    if (value.is_boolean()) {
        return value.get<bool>() ? "True" : "False";
    }
    if (value.is_number_integer()) {
        return std::to_string(value.get<int64_t>());
    }
    if (value.is_number_float()) {
        return extraction_py_float_repr(value.get<double>());
    }
    if (value.is_string()) {
        return extraction_py_repr_str(value.get<std::string>());
    }
    std::string res = value.is_array() ? "[" : "{";
    bool first = true;
    if (value.is_array()) {
        for (const auto & element : value) {
            if (!first) {
                res += ", ";
            }
            first = false;
            res += extraction_py_repr_json(element);
        }
    } else {
        for (const auto & [key, element] : value.items()) {
            if (!first) {
                res += ", ";
            }
            first = false;
            res += extraction_py_repr_str(key) + ": " + extraction_py_repr_json(element);
        }
    }
    return res + "}";
}

// Python float(): numbers and bools convert directly; a string follows the Python grammar
// (surrounding whitespace stripped, underscores between digits only, inf/infinity/nan
// case-insensitive, hex floats rejected - std::strtod would take "0x1p3"); anything else is
// the reference's TypeError/ValueError -> nullopt, whose message the caller owns. Python
// strips Unicode whitespace; the strip here is ASCII - a Unicode-whitespace min/max string
// is outside the probed domain, documented.
static std::optional<double> extraction_py_float(const json & value) {
    if (value.is_number_integer()) {
        return static_cast<double>(value.get<int64_t>());
    }
    if (value.is_number_float()) {
        return value.get<double>();
    }
    if (value.is_boolean()) {
        return value.get<bool>() ? 1.0 : 0.0;
    }
    if (!value.is_string()) {
        return std::nullopt;
    }
    std::string text = value.get<std::string>();
    const size_t begin = text.find_first_not_of(" \t\n\r\v\f");
    if (begin == std::string::npos) {
        return std::nullopt; // "" or whitespace only: ValueError
    }
    const size_t end = text.find_last_not_of(" \t\n\r\v\f");
    text = text.substr(begin, end - begin + 1);
    size_t i = 0;
    if (text[i] == '+' || text[i] == '-') {
        i++;
    }
    const std::string rest = text.substr(i);
    std::string lower = rest;
    for (char & c : lower) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    if (lower == "inf" || lower == "infinity" || lower == "nan") {
        return std::strtod(text.c_str(), nullptr);
    }
    if (rest.size() >= 2 && rest[0] == '0' && (rest[1] == 'x' || rest[1] == 'X')) {
        return std::nullopt; // Python float() rejects the hex forms strtod takes
    }
    // the grammar: digits, at most one ".", at most one exponent, underscores between digits
    bool digit_seen = false, dot_seen = false, exp_seen = false, prev_digit = false;
    for (size_t j = 0; j < rest.size(); j++) {
        const char c = rest[j];
        if (c == '_') {
            if (!prev_digit || j + 1 >= rest.size() || !std::isdigit(static_cast<unsigned char>(rest[j + 1]))) {
                return std::nullopt;
            }
            continue;
        }
        if (std::isdigit(static_cast<unsigned char>(c))) {
            digit_seen = true;
            prev_digit = true;
            continue;
        }
        if (c == '.') {
            if (dot_seen || exp_seen) {
                return std::nullopt;
            }
            dot_seen = true;
            prev_digit = false;
            continue;
        }
        if (c == 'e' || c == 'E') {
            if (exp_seen || !digit_seen) {
                return std::nullopt;
            }
            exp_seen = true;
            prev_digit = false;
            continue;
        }
        if ((c == '+' || c == '-') && j > 0 && (rest[j - 1] == 'e' || rest[j - 1] == 'E')) {
            continue;
        }
        return std::nullopt;
    }
    if (!digit_seen) {
        return std::nullopt;
    }
    // strtod on the underscore-free spelling: the grammar passed, the parse must consume all
    std::string cleaned;
    for (const char c : text) {
        if (c != '_') {
            cleaned += c;
        }
    }
    char * stop = nullptr;
    const double parsed = std::strtod(cleaned.c_str(), &stop);
    if (stop != cleaned.c_str() + cleaned.size()) {
        return std::nullopt;
    }
    return parsed;
}

// jsonschema Draft202012Validator.check_schema over the exact output domain of ar_schema():
// "type" is always a string or an array of strings (valid by construction), "enum" always an
// array (the boundary gates it nonempty before the Draft block; the meta-schema accepts any
// array), properties/required/additionalProperties machine-built and valid. The keywords a
// user spec can corrupt: minLength/maxLength (integer >= 0), pattern (string),
// minimum/maximum/exclusiveMinimum/exclusiveMaximum (number). Empirical message shapes
// (probed against jsonschema on 2026-12-18): "-1 is less than the minimum of 0",
// "5 is not of type 'string'", "'x' is not of type 'number'", "True is not of type 'number'",
// "1.5 is not of type 'integer'". With several corrupt keywords the first in schema insertion
// order wins - jsonschema's meta-validation order can differ, documented; single-corruption
// cases are order-independent. The throw carries the bare message; the Draft block wraps it.
static void extraction_check_schema_ar(const json & schema) {
    for (const auto & [key, value] : schema.items()) {
        const std::string repr = extraction_py_repr_json(value);
        if (key == "minLength" || key == "maxLength") {
            if (!value.is_number_integer()) {
                throw std::invalid_argument(repr + " is not of type 'integer'");
            }
            if (value.get<int64_t>() < 0) {
                throw std::invalid_argument(repr + " is less than the minimum of 0");
            }
        } else if (key == "pattern") {
            if (!value.is_string()) {
                throw std::invalid_argument(repr + " is not of type 'string'");
            }
        } else if (key == "minimum" || key == "maximum" || key == "exclusiveMinimum"
                || key == "exclusiveMaximum") {
            if (!value.is_number()) { // nlohmann: a boolean is not a number, as in the meta-schema
                throw std::invalid_argument(repr + " is not of type 'number'");
            }
        }
    }
}

// date_index (schema.py:265-272): an ISO date to its ordinal / month / year index; a non-str
// value or an unparseable date is nullopt - the reference's TypeError/ValueError, caught by
// the caller into the ISO-bounds message
static std::optional<double> extraction_date_index(const json & value, const std::string & granularity) {
    if (!value.is_string()) {
        return std::nullopt;
    }
    int64_t year = 0;
    int month = 0;
    int day = 0;
    if (!extraction_parse_date(value.get<std::string>(), year, month, day)) {
        return std::nullopt;
    }
    if (granularity == "month") {
        return static_cast<double>(year * 12 + month - 1);
    }
    if (granularity == "year") {
        return static_cast<double>(year);
    }
    return static_cast<double>(extraction_date_ordinal(year, month, day));
}

// schema.py validate_date_range (:514-533): the date-estimate range rules; the step repr is
// the raw spec value (Python !r), never the parsed float. The month/year step (1.0) and the
// missing-day-step (1.0) make the step message unreachable without a step key - documented.
static void extraction_validate_date_range(const std::string & name, const json & spec) {
    const json step_json = spec.contains("step") ? spec.at("step") : json();
    std::string granularity = "day"; // date_granularity (:259-261): a str step in month/year, else day
    if (step_json.is_string() && (step_json.get<std::string>() == "month" || step_json.get<std::string>() == "year")) {
        granularity = step_json.get<std::string>();
    }
    const std::optional<double> low = extraction_date_index(spec.contains("min") ? spec.at("min") : json(), granularity);
    const std::optional<double> high = extraction_date_index(spec.contains("max") ? spec.at("max") : json(), granularity);
    if (!low || !high) {
        throw std::invalid_argument("date estimate " + name + " needs ISO bounds and a step in days, 'month', or 'year'");
    }
    double step = 1.0;
    if (granularity == "day" && spec.contains("step") && !step_json.is_null()) {
        const std::optional<double> parsed = extraction_py_float(step_json);
        if (!parsed) {
            throw std::invalid_argument("date estimate " + name + " needs ISO bounds and a step in days, 'month', or 'year'");
        }
        step = *parsed;
    }
    bool scale_ok = true; // spec.get("scale", "linear") must be "linear"
    if (spec.contains("scale")) {
        scale_ok = spec.at("scale").is_string() && spec.at("scale").get<std::string>() == "linear";
    }
    if (!(spec.contains("max") && spec.at("max").is_string()) || !scale_ok || !(*low < *high)) {
        throw std::invalid_argument("date estimate " + name + " has an invalid range");
    }
    // not step.is_integer() or step < 1 or (high - low) / step < 1 (:527-528)
    if (!std::isfinite(step) || step != std::floor(step) || step < 1.0 || (*high - *low) / step < 1.0) {
        throw std::invalid_argument("date estimate " + name + " has an invalid step " + extraction_py_repr_json(step_json));
    }
}

// schema.py validate_number_range (:482-501): the estimate range rules; the step repr is the
// raw spec value. The parse failures (missing key, TypeError, ValueError) all land in the
// first message, as in the reference's except clause.
static void extraction_validate_number_range(const std::string & name, const json & spec) {
    const std::optional<double> low = spec.contains("min") ? extraction_py_float(spec.at("min")) : std::nullopt;
    const std::optional<double> high = spec.contains("max") ? extraction_py_float(spec.at("max")) : std::nullopt;
    const bool step_defined = spec.contains("step") && !spec.at("step").is_null();
    const std::optional<double> step = step_defined ? extraction_py_float(spec.at("step")) : std::nullopt;
    if (!low || !high || (step_defined && !step)) {
        throw std::invalid_argument("estimate " + name + " needs numeric min, max, and step");
    }
    // spec.get("scale", "linear") not in ("linear", "log")
    bool scale_ok = true;
    std::string scale = "linear";
    if (spec.contains("scale")) {
        scale_ok = spec.at("scale").is_string();
        if (scale_ok) {
            scale = spec.at("scale").get<std::string>();
            scale_ok = (scale == "linear" || scale == "log");
        }
    }
    if (!std::isfinite(*low) || !std::isfinite(*high) || !(*low < *high) || !scale_ok) {
        throw std::invalid_argument("field " + name + " has an invalid range");
    }
    if (scale == "log" && !(*low > 0.0)) {
        throw std::invalid_argument("log field " + name + " needs a positive minimum");
    }
    if (step && (!std::isfinite(*step) || *step <= 0.0 || (*high - *low) / *step < 1.0
            || (*high - *low) / *step > 1000000.0)) {
        throw std::invalid_argument("estimate " + name + " has an invalid step " + extraction_py_repr_json(spec.at("step")));
    }
}

// str(spec.get("unit") or "seconds") (schema.py:148-149): the Python falsy values collapse to
// "seconds"; a non-str truthy unit prints through Python str(), which for the JSON scalars and
// containers equals the repr above
static std::string extraction_duration_unit(const json & spec) {
    if (!spec.contains("unit") || !json_value_truthy(spec.at("unit"))) {
        return "seconds";
    }
    const json & unit = spec.at("unit");
    if (unit.is_string()) {
        return unit.get<std::string>();
    }
    return extraction_py_repr_json(unit);
}

// schema.py validate_fields (:394-475): the record-side validator, exact messages and order.
// The fields are dicts by construction (the boundary enforces spec.is_object and the name
// rule); the reference's non-dict domains (kind None from a non-dict spec, "in" over a
// non-container) are unreachable here and not ported.
void extraction_validate_fields(const json & fields) {
    if (!fields.is_object() || fields.empty()) {
        throw std::invalid_argument("record must declare at least one field");
    }
    for (const auto & [name, spec] : fields.items()) {
        if (!extraction_is_name(name)) {
            throw std::invalid_argument("invalid field name " + extraction_py_repr_str(name));
        }
        const json kind_json = spec.contains("type") ? spec.at("type") : json();
        const bool kind_str = kind_json.is_string();
        const std::string kind = kind_str ? kind_json.get<std::string>() : std::string();
        // the knowledge gate (:401-408): text/number, or a list whose items are text/number
        if (spec.contains("knowledge")) {
            if (!spec.at("knowledge").is_boolean()) {
                throw std::invalid_argument("field " + name + ": knowledge must be true or false");
            }
            const bool text_or_number = kind_str && (kind == "text" || kind == "number");
            const bool list_text_number = kind_str && kind == "list" && spec.contains("items")
                    && spec.at("items").is_string()
                    && (spec.at("items").get<std::string>() == "text"
                     || spec.at("items").get<std::string>() == "number");
            if (!text_or_number && !list_text_number) {
                throw std::invalid_argument("field " + name + ": knowledge applies to text and number fields only");
            }
        }
        // the compute branch (:409-421): nullable must be the boolean true and no grammar
        // constraint key; the kind folds to number for the checks below
        std::string effective_kind = kind;
        if (kind_str && kind == "compute") {
            const bool nullable_true = !spec.contains("nullable")
                    || (spec.at("nullable").is_boolean() && spec.at("nullable").get<bool>());
            const bool forbidden = spec.contains("minimum") || spec.contains("maximum")
                    || spec.contains("exclusiveMinimum") || spec.contains("exclusiveMaximum")
                    || spec.contains("enum");
            if (!nullable_true || forbidden) {
                throw std::invalid_argument("compute " + name + " does not support AR grammar constraints");
            }
            effective_kind = "number";
        }
        // the membership (:422-424): FIELD_TYPES + boolean/enum/object; forecast is not a member
        static const std::set<std::string> member_types = {
            "text", "number", "date", "time", "datetime", "duration", "list", "estimate",
            "boolean", "enum", "object",
        };
        if (!kind_str || !member_types.count(effective_kind)) {
            throw std::invalid_argument("field " + name + " has unknown type " + extraction_py_repr_json(kind_json));
        }
        // null_threshold (:425-437)
        if (spec.contains("null_threshold")) {
            const json & threshold = spec.at("null_threshold");
            if (effective_kind == "estimate" || effective_kind == "list") {
                throw std::invalid_argument(effective_kind + " " + name + " does not take null_threshold");
            }
            if (threshold.is_boolean() || !threshold.is_number()
                    || !(threshold.get<double>() > 0.0) || !(threshold.get<double>() <= 1.0)) {
                throw std::invalid_argument("field " + name + " needs null_threshold in (0, 1]");
            }
        }
        // the list items (:438-449): a dict-object rows, else the item type must be text/number/date
        const bool row_items = spec.contains("items") && spec.at("items").is_object()
                && spec.at("items").contains("type") && spec.at("items").at("type").is_string()
                && spec.at("items").at("type").get<std::string>() == "object";
        if (effective_kind == "list" && !row_items) {
            const bool item_ok = spec.contains("items") && spec.at("items").is_string()
                    && (spec.at("items").get<std::string>() == "text"
                     || spec.at("items").get<std::string>() == "number"
                     || spec.at("items").get<std::string>() == "date");
            if (!item_ok) {
                throw std::invalid_argument("list " + name + " needs items in "
                        + extraction_py_tuple_repr({ "text", "number", "date" }));
            }
        }
        // the duration unit (:450-451)
        if (effective_kind == "duration"
                && std::find(EXTRACT_DURATION_UNITS.begin(), EXTRACT_DURATION_UNITS.end(), extraction_duration_unit(spec))
                == EXTRACT_DURATION_UNITS.end()) {
            throw std::invalid_argument("duration " + name + " needs a unit in "
                    + extraction_py_tuple_repr(EXTRACT_DURATION_UNITS));
        }
        // the numeric applicability (:452-458)
        const bool numeric = effective_kind == "number" || effective_kind == "duration"
                || (effective_kind == "list" && spec.contains("items") && spec.at("items").is_string()
                    && spec.at("items").get<std::string>() == "number");
        if (!numeric && (spec.contains("integer") || spec.contains("decimals"))) {
            throw std::invalid_argument("field " + name + ": integer and decimals apply to numbers and durations only");
        }
        // integer (:459-460) and decimals (:461-471)
        if (spec.contains("integer") && !spec.at("integer").is_boolean()) {
            throw std::invalid_argument("field " + name + ": integer must be true or false");
        }
        if (spec.contains("decimals")) {
            const json & decimals = spec.at("decimals");
            if (decimals.is_boolean() || !decimals.is_number_integer()
                    || decimals.get<int64_t>() < 0 || decimals.get<int64_t>() > EXTRACT_MAX_DECIMALS) {
                throw std::invalid_argument("field " + name + ": decimals must be an integer from 0 to "
                        + std::to_string(EXTRACT_MAX_DECIMALS));
            }
            if (spec.contains("integer") && json_value_truthy(spec.at("integer")) && json_value_truthy(decimals)) {
                throw std::invalid_argument("field " + name + ": an integer field has 0 decimals");
            }
        }
        // the estimate range (:472-475)
        if (effective_kind == "estimate") {
            const bool date_estimate = spec.contains("min") && spec.at("min").is_string();
            if (date_estimate) {
                extraction_validate_date_range(name, spec);
            } else {
                extraction_validate_number_range(name, spec);
            }
        }
    }
}

// contracts.py _validate_public_fields (:37-127), self-contained for the routed fields: the
// boundary validation the reference runs inside expand_request (backend.py:82), in the exact
// reference order - options, instructions, nullable, the source_only block, enum, object,
// list, the Draft block. The caller guarantees a dict spec with a string type from the
// generated set (or a list with non-date items); the head types keep the frozen integrated
// flow in parse_request. "generated" collects the routed field at the top level only (the
// recursions validate, they do not collect - the reference collects nothing, the routing list
// is the port's). checked_scalar_schemas is the Draft dedup set of one validate_public_fields
// call (contracts.py:34), shared through the object and list recursions.
static void extraction_validate_generated_field(const std::string & name, const json & spec,
        std::vector<server_extraction_field> * generated,
        std::set<std::vector<std::string>> & checked_scalar_schemas,
        size_t depth = 0) {
    // object and list specs recurse into their children; the spec is
    // caller-supplied, so the nesting is bounded here (see ar_schema_depth)
    if (depth > AR_SCHEMA_MAX_DEPTH) {
        throw std::invalid_argument("field " + name + ": schema is nested more deeply than "
                + std::to_string(AR_SCHEMA_MAX_DEPTH) + " levels");
    }
    const std::string kind = spec.at("type").get<std::string>();
    // the OPTIONS of the routed kinds (contracts.py:9-24); COMMON = type/instructions/nullable
    static const std::map<std::string, std::set<std::string>> options = {
        { "text", { "knowledge", "minLength", "maxLength", "pattern", "enum" } },
        { "number", { "integer", "decimals", "unit", "minimum", "maximum", "exclusiveMinimum",
                      "exclusiveMaximum", "enum", "knowledge", "source_only" } },
        { "boolean", {} },
        { "enum", { "enum" } },
        { "object", { "properties" } },
        { "list", { "items", "max_items", "knowledge", "source_only",
                    "integer", "decimals", "unit", "enum" } },
    };
    static const std::set<std::string> common = { "type", "instructions", "nullable" };
    static const std::set<std::string> numeric = { "integer", "decimals", "unit" };
    std::vector<std::string> unknown;
    for (const auto & [key, value] : spec.items()) {
        (void) value;
        if (!common.count(key) && !options.at(kind).count(key)) {
            unknown.push_back(key);
        }
    }
    if (!unknown.empty()) {
        throw extraction_error(name, "unknown options " + extraction_py_str_list(unknown));
    }
    if (spec.contains("instructions") && !spec.at("instructions").is_string()) {
        throw extraction_error(name, "instructions must be a string");
    }
    if (spec.contains("instructions")
            && spec.at("instructions").get<std::string>().size() > EXTRACT_MAX_INSTRUCTIONS_BYTES) {
        throw extraction_error(name, "instructions are longer than "
                + std::to_string(EXTRACT_MAX_INSTRUCTIONS_BYTES) + " bytes");
    }
    if (spec.contains("nullable") && !spec.at("nullable").is_boolean()) {
        throw extraction_error(name, "nullable must be true or false");
    }
    // the source_only block (:47-60): the bool, the list items, the null_threshold conflict,
    // the knowledge conflict - in the reference order
    if (spec.contains("source_only")) {
        if (!spec.at("source_only").is_boolean()) {
            throw extraction_error(name, "source_only must be true or false");
        }
        if (kind == "list") {
            const bool items_ok = spec.contains("items") && spec.at("items").is_string()
                    && (spec.at("items").get<std::string>() == "date"
                     || spec.at("items").get<std::string>() == "number");
            if (!items_ok) {
                throw extraction_error(name, "source_only lists require date or number items");
            }
        }
        if (spec.at("source_only").get<bool>() && spec.contains("null_threshold")) {
            throw extraction_error(name, "source_only does not support typed null_threshold");
        }
        if (spec.at("source_only").get<bool>() && spec.contains("knowledge")
                && json_value_truthy(spec.at("knowledge"))) {
            throw extraction_error(name, "source_only cannot permit knowledge answers");
        }
    }
    // the enum rules (:61-64)
    if (spec.contains("enum") && (!spec.at("enum").is_array() || spec.at("enum").empty())) {
        throw extraction_error(name, "enum must be a nonempty array");
    }
    if (kind == "enum" && !spec.contains("enum")) {
        throw extraction_error(name, "enum values are required");
    }
    // the object branch (:65-85): the properties, the row child types, the source_only scan,
    // the VPF recursion over the children, then the record-side validate_fields
    if (kind == "object") {
        if (!spec.contains("properties") || !spec.at("properties").is_object() || spec.at("properties").empty()) {
            throw extraction_error(name, "object properties are required");
        }
        const json & properties = spec.at("properties");
        for (const auto & [child_name, child] : properties.items()) {
            (void) child_name;
            if (!child.is_object() || !child.contains("type") || !child.at("type").is_string()
                    || (child.at("type").get<std::string>() != "text"
                     && child.at("type").get<std::string>() != "number"
                     && child.at("type").get<std::string>() != "boolean"
                     && child.at("type").get<std::string>() != "enum")) {
                throw extraction_error(name, "row properties must be text, number, boolean or enum");
            }
        }
        for (const auto & [child_name, child] : properties.items()) {
            (void) child_name;
            if (child.is_object() && child.contains("source_only") && json_value_truthy(child.at("source_only"))) {
                throw extraction_error(name, "source_only is supported on scalar numbers and number lists, not row properties");
            }
        }
        for (const auto & [child_name, child] : properties.items()) {
            extraction_validate_generated_field(child_name, child, nullptr, checked_scalar_schemas, depth + 1);
        }
        extraction_validate_fields(properties);
    }
    // the list branch (:86-107)
    if (kind == "list") {
        if (!spec.contains("items")) {
            throw std::invalid_argument("list " + name + ": items are required");
        }
        // item_spec (:27-29): a dict items is copied, anything else becomes {"type": <value>}
        json child;
        if (spec.at("items").is_object()) {
            child = spec.at("items");
        } else {
            child = json::object();
            child["type"] = spec.at("items");
        }
        if (spec.at("items").is_object()
                && !(child.contains("type") && child.at("type").is_string()
                     && child.at("type").get<std::string>() == "object")) {
            throw std::invalid_argument("list " + name + ": structured items must be objects");
        }
        if (child.contains("type") && child.at("type").is_string()
                && child.at("type").get<std::string>() == "object") {
            // the recursion carries the name + "[]" label (contracts.py:94); the string form
            // items "object" lands here too and fails on the missing properties
            extraction_validate_generated_field(name + "[]", child, nullptr, checked_scalar_schemas, depth + 1);
            for (const auto & [key, value] : spec.items()) {
                (void) value;
                if (numeric.count(key) || key == "knowledge" || key == "enum") {
                    throw std::invalid_argument("list " + name + ": put numeric or knowledge options on row properties");
                }
            }
        }
        if (spec.contains("max_items")) {
            const json & maximum = spec.at("max_items");
            if (maximum.is_boolean() || !maximum.is_number_integer() || maximum.get<int64_t>() < 0) {
                throw std::invalid_argument("list " + name + ": max_items must be a nonnegative integer");
            }
            if (maximum.get<int64_t>() > EXTRACT_MAX_LIST_ITEMS) {
                throw std::invalid_argument("list " + name + ": max_items is larger than "
                        + std::to_string(EXTRACT_MAX_LIST_ITEMS));
            }
        }
    }
    // the Draft block (:108-127): ar_schema over the validated spec, the meta-schema check,
    // the bare-type dedup of one call
    if (kind == "text" || kind == "number" || kind == "boolean" || kind == "enum" || kind == "object") {
        const json schema = ar_schema(spec);
        std::vector<std::string> scalar_key;
        bool has_scalar_key = false;
        if (schema.size() == 1 && schema.contains("type")) {
            const json & schema_type = schema.at("type");
            has_scalar_key = true;
            if (schema_type.is_string()) {
                scalar_key = { schema_type.get<std::string>() };
            } else if (schema_type.is_array()) {
                for (const auto & element : schema_type) {
                    if (!element.is_string()) {
                        has_scalar_key = false; // ar_schema emits strings only - documented json domain
                        break;
                    }
                    scalar_key.push_back(element.get<std::string>());
                }
            } else {
                has_scalar_key = false;
            }
        }
        if (!has_scalar_key || checked_scalar_schemas.find(scalar_key) == checked_scalar_schemas.end()) {
            try {
                extraction_check_schema_ar(schema);
            } catch (const std::invalid_argument & error) {
                throw std::invalid_argument(std::string("field ") + name + ": invalid schema constraint: " + error.what());
            }
            if (has_scalar_key) {
                checked_scalar_schemas.insert(scalar_key);
            }
        }
    }
    if (generated) {
        generated->push_back({ name, spec, {} });
    }
}

server_extraction_request server_extraction_context::parse_request(const json & body) const {
    // a letter or "_", then letters, digits, "_", "." or "-", 64 characters at most
    auto is_name = [](const std::string & name) { return extraction_is_name(name); };

    if (!body.is_object()) {
        throw std::invalid_argument("the request must be an object");
    }
    for (const auto & [key, value] : body.items()) {
        (void) value;
        if (key != "model" && key != "state" && key != "fields" && key != "reference_date" && key != "options" && key != "images" && key != "documents") {
            throw std::invalid_argument("Extra inputs are not permitted");
        }
    }
    // S12c Wave 2 rejection flip: images/documents cross the S12a boundary contract
    // (api.py PredictRequest) instead of an outright reject. Reference gate order:
    // the images before-validator (api.py:126-130 -> embedded.py validate_image_count)
    // shape- and count-checks BEFORE item coercion; documents coerce per item and
    // only then hit the pydantic max_length gate (api.py:121, probed pydantic 2.14.1);
    // the aggregate decoded-byte gate runs last (check_content, after state — placed
    // before the return below). Validated media never reaches the head-only task:
    // post_extraction answers a structured NOT_SUPPORTED until the generative routing
    // lands (S13).
    // INT-1 S3a: the kind-split validated vectors - the chain plan prepares
    // from the split (prepare_input, server-extraction-media.h:64-66); the
    // byte gate below merges them (images then documents - the intake's
    // original merge order).
    std::vector<clair_vision::media> images_validated;
    std::vector<clair_vision::media> documents_validated;
    if (body.contains("images")) {
        const json & images = body.at("images");
        if (!images.is_array()) {
            // embedded.py:128-131 EmbeddedImageError("invalid_image", ...) — the
            // list/tuple type check lives in the JSON layer (mtmd-vision.h:125-126)
            throw std::invalid_argument("images must be an array");
        }
        std::string count_error;
        std::string count_code;
        if (!clair_vision::validate_image_count(images.size(), count_error, count_code)) {
            throw std::invalid_argument(count_error);
        }
        for (const auto & item : images) {
            clair_vision::media validated;
            std::string error;
            std::string error_code;
            if (!clair_vision::validate_image(media_item_input(item, true), validated, error, error_code)) {
                throw std::invalid_argument(error);
            }
            images_validated.push_back(std::move(validated));
        }
    }
    if (body.contains("documents")) {
        const json & documents = body.at("documents");
        if (!documents.is_array()) {
            // pydantic tuple_type, verbatim (probed 2.14.1)
            throw std::invalid_argument("Input should be a valid tuple");
        }
        for (const auto & item : documents) {
            clair_vision::media validated;
            std::string error;
            std::string error_code;
            if (!clair_vision::validate_document(media_item_input(item, false), validated, error, error_code)) {
                throw std::invalid_argument(error);
            }
            documents_validated.push_back(std::move(validated));
        }
        if (documents.size() > (size_t) clair_vision::MAX_IMAGES) {
            // pydantic max_length on the tuple, verbatim (probed 2.14.1)
            throw std::invalid_argument("Tuple should have at most "
                    + std::to_string(clair_vision::MAX_IMAGES) + " items after validation, not "
                    + std::to_string(documents.size()));
        }
    }

    server_extraction_request res;

    if (!body.contains("state") || !body.at("state").is_string()) {
        throw std::invalid_argument("\"state\" must be a string");
    }
    res.state = body.at("state").get<std::string>();
    if (res.state.size() > EXTRACT_MAX_STATE_BYTES) {
        throw std::invalid_argument("state is longer than "
                + std::to_string(EXTRACT_MAX_STATE_BYTES) + " bytes");
    }
    // api.py:140-142: the state is required exactly when no media is sent
    if (string_strip(res.state).empty()
            && images_validated.empty() && documents_validated.empty()) {
        throw std::invalid_argument("state must be non-empty when no images are sent");
    }

    if (body.contains("reference_date") && !body.at("reference_date").is_null()) {
        const json & reference = body.at("reference_date");
        if (!reference.is_string()) {
            throw std::invalid_argument("\"reference_date\" must be a string");
        }
        int64_t year = 0;
        int month = 0;
        int day = 0;
        const std::string text = reference.get<std::string>();
        if (!extraction_parse_date(text, year, month, day)) {
            throw std::invalid_argument("reference_date must be an ISO date, got " + extraction_py_repr_str(text));
        }
        res.reference_date = text;
    }

    if (body.contains("options")) {
        const json & options = body.at("options");
        if (!options.is_object()) {
            throw std::invalid_argument("\"options\" must be an object");
        }
        for (const auto & [key, value] : options.items()) {
            if ((key != "include_quantiles" && key != "return_state_text") || !value.is_boolean()) {
                throw std::invalid_argument("invalid option " + key);
            }
        }
        res.include_quantiles = options.value("include_quantiles", false);
        res.return_state_text = options.value("return_state_text", false);
    }

    if (!body.contains("fields") || !body.at("fields").is_object() || body.at("fields").empty()) {
        throw std::invalid_argument("fields must declare at least one field");
    }
    if (body.at("fields").size() > EXTRACT_MAX_FIELDS) {
        throw std::invalid_argument("fields declares more than "
                + std::to_string(EXTRACT_MAX_FIELDS) + " fields");
    }

    std::set<std::string> names;
    // GEN-5 S2: the Draft dedup set of one validate_public_fields call (contracts.py:34),
    // shared by the generated-field validation and its object/list recursions
    std::set<std::vector<std::string>> extracted_scalar_schemas;
    auto add_query = [&](server_extraction_field & field, const std::string & name, const json & spec) {
        if (!names.insert(name).second) {
            throw extraction_error(name, "the name is used twice");
        }
        field.queries.push_back(res.queries.size());
        res.queries.push_back({ name, spec, -1 });
    };

    for (const auto & [name, spec] : body.at("fields").items()) {
        if (!is_name(name)) {
            throw std::invalid_argument("invalid field name " + extraction_py_repr_str(name));
        }
        if (!spec.is_object() || !spec.contains("type") || !spec.at("type").is_string()) {
            throw extraction_error(name, "unknown field type");
        }
        const std::string type = spec.at("type");
        // GEN-5 S2: the generated types and every list that is not a list of dates route to
        // the AR tasks of the chain plan (reference: contracts.validate_public_fields
        // validates them in its exact order, backend.py routes them); the head-only reject
        // retires. The routing decision precedes the common block so a generated field sees
        // the reference order (options before instructions).
        const bool head_list = type == "list" && spec.contains("items") && spec.at("items").is_string()
                && spec.at("items").get<std::string>() == "date";
        if (EXTRACT_GENERATED_TYPES.count(type) > 0 || (type == "list" && !head_list)) {
            extraction_validate_generated_field(name, spec, &res.generated, extracted_scalar_schemas);
            continue;
        }
        if (spec.contains("instructions") && !spec.at("instructions").is_string()) {
            throw extraction_error(name, "instructions must be a string");
        }
        if (spec.contains("instructions")
                && spec.at("instructions").get<std::string>().size() > EXTRACT_MAX_INSTRUCTIONS_BYTES) {
            throw extraction_error(name, "instructions are longer than "
                    + std::to_string(EXTRACT_MAX_INSTRUCTIONS_BYTES) + " bytes");
        }
        if (spec.contains("nullable") && !spec.at("nullable").is_boolean()) {
            throw extraction_error(name, "nullable must be true or false");
        }
        // source_only, the reference behavior: the value must come from the source, not from knowledge.
        // paladin reads every field through the head, the verbatim copy of the source is a later stage;
        // the option is accepted where the reference accepts it: date, time, datetime and lists of dates.
        // (the reference also accepts it on number scalars, there the number type is answered by generation)
        if (spec.contains("source_only")) {
            if (!spec.at("source_only").is_boolean()) {
                throw extraction_error(name, "source_only must be true or false");
            }
            if (spec.at("source_only").get<bool>() && spec.contains("null_threshold")) {
                throw extraction_error(name, "source_only does not support typed null_threshold");
            }
        }
        if (spec.contains("null_threshold")) {
            const json & threshold = spec.at("null_threshold");
            if (!threshold.is_number() || !(threshold.get<double>() > 0.0) || threshold.get<double>() > 1.0) {
                throw std::invalid_argument("field " + name + " needs null_threshold in (0, 1]");
            }
        }

        server_extraction_field field;
        field.name = name;
        field.spec = spec;

        if (type == "date" || type == "time" || type == "datetime") {
            extraction_check_keys(name, spec, { "null_threshold", "source_only" });
            json query = spec;
            if (type == "date" && date_role_guidance) {
                const std::string instructions = spec.value("instructions", "");
                query["instructions"] = (instructions.empty() ? "" : instructions + "\n") + EXTRACT_DATE_ROLE;
            }
            add_query(field, name, query);
        } else if (type == "compute" || type == "duration") {
            extraction_check_keys(name, spec, { "integer", "decimals", "unit", "null_threshold" });
            extraction_check_numeric(name, spec);
            json query = spec;
            if (type == "compute") {
                if (!spec.value("nullable", true)) {
                    throw extraction_error(name, "a compute field is nullable");
                }
                query["type"] = "number";
            } else {
                const std::string unit = spec.value("unit", "seconds");
                if (std::find(EXTRACT_DURATION_UNITS.begin(), EXTRACT_DURATION_UNITS.end(), unit) == EXTRACT_DURATION_UNITS.end()) {
                    throw std::invalid_argument("duration " + name + " needs a unit in "
                            + extraction_py_tuple_repr(EXTRACT_DURATION_UNITS));
                }
            }
            add_query(field, name, query);
        } else if (type == "estimate") {
            extraction_check_keys(name, spec, { "min", "max", "scale", "step", "unit" });
            extraction_check_estimate(name, spec);
            add_query(field, name, spec);
        } else if (type == "forecast") {
            extraction_check_keys(name, spec, { "min", "max", "scale", "step", "unit", "horizon", "interval" });
            if (!spec.contains("horizon") || !extraction_is_int(spec.at("horizon"), 1, EXTRACT_MAX_HORIZON)) {
                throw std::invalid_argument("forecast " + name
                        + " needs an integer horizon from 1 to " + std::to_string(EXTRACT_MAX_HORIZON));
            }
            const std::string interval = spec.value("interval", "step");
            if (std::find(EXTRACT_INTERVALS.begin(), EXTRACT_INTERVALS.end(), interval) == EXTRACT_INTERVALS.end()) {
                throw std::invalid_argument("forecast " + name + " has an unknown interval "
                        + extraction_py_repr_str(interval));
            }

            // one estimate per step
            json base = json::object();
            base["type"] = "estimate";
            for (const auto & [key, value] : spec.items()) {
                if (key != "type" && key != "horizon" && key != "interval" && key != "instructions") {
                    base[key] = value;
                }
            }
            extraction_check_estimate(name, base);

            // the instructions on one line, without the final period
            std::string what;
            bool is_space = true;
            for (const char c : spec.value("instructions", "")) {
                if (std::isspace((unsigned char) c)) {
                    is_space = true;
                    continue;
                }
                if (is_space && !what.empty()) {
                    what += ' ';
                }
                what += c;
                is_space = false;
            }
            while (!what.empty() && what.back() == '.') {
                what.pop_back();
            }
            if (what.empty()) {
                what = "the series";
            }

            for (int step = 1; step <= spec.at("horizon").get<int>(); step++) {
                const std::string step_name = name + "." + std::to_string(step);
                if (names.count(step_name) > 0) {
                    throw std::invalid_argument("forecast " + name + " step " + step_name
                            + " collides with another field");
                }
                json query = base;
                query["instructions"] = string_format("Forecast %s %d %s%s after the last observation.", what.c_str(), step, interval.c_str(), step > 1 ? "s" : "");
                add_query(field, step_name, query);
            }
        } else if (type == "list") {
            extraction_check_keys(name, spec, { "items", "max_items", "unit", "source_only" });
            if (!spec.contains("items") || !spec.at("items").is_string() || spec.at("items").get<std::string>() != "date") {
                throw extraction_error(name, "only lists of dates are supported, the other lists are answered by generation");
            }
            // contracts.py: max_items is a nonnegative integer, an extraction cap and not a request reject
            if (spec.contains("max_items") && (!spec.at("max_items").is_number_integer() || spec.at("max_items").get<int64_t>() < 0)) {
                throw std::invalid_argument("list " + name + ": max_items must be a nonnegative integer");
            }
            if (spec.contains("max_items") && spec.at("max_items").get<int64_t>() > EXTRACT_MAX_LIST_ITEMS) {
                throw std::invalid_argument("list " + name + ": max_items is larger than "
                        + std::to_string(EXTRACT_MAX_LIST_ITEMS));
            }
            // the list is in the prompt, its value is read from one query per item, they are added after all the fields
        } else {
            throw extraction_error(name, "unknown field type");
        }

        res.fields.push_back(field);
    }

    // the prompt has the fields of the request in order, the steps of a forecast in its place, then the items of the lists
    std::vector<server_extraction_query> queries;
    {
        size_t i_query = 0;
        for (auto & field : res.fields) {
            if (field.spec.at("type") == "list") {
                if (!names.insert(field.name).second) {
                    throw extraction_error(field.name, "the name is used twice");
                }
                queries.push_back({ field.name, field.spec, -1 });
                continue;
            }
            for (size_t & index : field.queries) {
                queries.push_back(res.queries[i_query++]);
                index = queries.size() - 1;
            }
        }
    }
    for (auto & field : res.fields) {
        if (field.spec.at("type") != "list") {
            continue;
        }
        const std::string instructions = field.spec.value("instructions", "");
        // one more query than items, the list ends at the first item without a value
        const int n_items = field.spec.value("max_items", EXTRACT_N_LIST_ITEM);
        for (int index = 1; index <= n_items + 1; index++) {
            const std::string name = field.name + ".item" + std::to_string(index);
            if (name.size() > 64) {
                throw extraction_error(field.name, "the name of a list is too long");
            }
            if (!names.insert(name).second) {
                throw std::invalid_argument("Generated list field conflicts with " + name);
            }
            json query = json::object();
            query["type"] = "date";
            if (field.spec.contains("unit")) {
                query["unit"] = field.spec.at("unit");
            }
            query["instructions"] = string_strip(string_format("Item %d of %s, following requested order and duplicate policy. ", index, field.name.c_str())
                    + instructions + " Return null if this item does not exist.");
            field.queries.push_back(queries.size());
            queries.push_back({ name, query, -1 });
        }
    }
    res.queries = queries;

    // the rows of the result are the queries with a value, in order
    int32_t n_rows = 0;
    for (auto & query : res.queries) {
        if (query.spec.at("type") != "list") {
            query.row = n_rows++;
        }
    }

    // api.py:143-152: the aggregate decoded-byte gate runs last (check_content,
    // after the fields and the state check); the sizes are decoded_base64_size
    // over the canonical strings (embedded.py:123-126)
    {
        std::vector<size_t> sizes;
        sizes.reserve(images_validated.size() + documents_validated.size());
        for (const auto & media : images_validated) {
            sizes.push_back((size_t) decoded_base64_size(media.base64));
        }
        for (const auto & media : documents_validated) {
            sizes.push_back((size_t) decoded_base64_size(media.base64));
        }
        std::string bytes_error;
        std::string bytes_code;
        if (!clair_vision::validate_total_image_bytes(sizes, bytes_error, bytes_code)) {
            throw std::invalid_argument(bytes_error);
        }
    }

    // INT-1 S3a: the validated media ride to the chain plan, split by kind
    // in request order (the reference's request.images / request.documents,
    // backend.py:524-527 - prepare_input consumes the split, not the merge).
    res.images = std::move(images_validated);
    res.documents = std::move(documents_validated);

    return res;
}

size_t server_extraction_context::n_state_tokens(const server_extraction_request & request) const {
    return common_tokenize(vocab, request.state, false, false).size();
}

std::string server_extraction_context::render_chat_template(const std::string & user_text) const {
    if (!tmpls) {
        throw std::invalid_argument("the model has no chat template");
    }
    common_chat_templates_inputs inputs;
    inputs.messages.push_back(common_chat_msg{ "user", user_text });
    inputs.add_generation_prompt = true;
    inputs.enable_thinking = false;
    // use_jinja stays true: the model's template is Jinja and the reference renders through it
    const common_chat_params params = common_chat_templates_apply(tmpls.get(), inputs);
    return params.prompt.str();
}

void server_extraction_context::encode(const std::string & text, bool add_special, bool split_special,
                                       std::vector<int32_t> & out) const {
    // the AR task assembly tokenizes each prompt part raw (backend.py:736-760): the source
    // text with split_special_tokens=True, the template parts and the header/instruction
    // joiner with add_special_tokens=False and no special parse
    const std::vector<llama_token> tokens = common_tokenize(vocab, text, add_special, split_special);
    out.assign(tokens.begin(), tokens.end());
}

std::optional<int32_t> server_extraction_context::token_id(const std::string & name) const {
    // "<|im_end|>" resolves through the special-token parse; the plain names ("null", "false")
    // tokenize as text. A name that is not exactly one vocab entry is nullopt - the reference's
    // convert_tokens_to_ids None domain (backend.py:964-966).
    // "ar_eos" is paladin's internal alias for the AR stop: the reference takes it from the
    // encode tuple's eos (backend.py:1331) = the model's vocab eos (server-extraction.h:79-80).
    if (name == "ar_eos") {
        const llama_token eos = llama_vocab_eos(vocab);
        return eos == LLAMA_TOKEN_NULL ? std::nullopt : std::optional<int32_t>(eos);
    }
    const std::vector<llama_token> tokens = common_tokenize(vocab, name, false, true);
    if (tokens.size() == 1) {
        return tokens[0];
    }
    // The artifact's vocab attrs can omit CONTROL on a special string (observed: the
    // clairic-flash GGUF's "<|im_end|>" BPE-splits into 3 fragments, so the special
    // pre-tokenizer never matches it), while the reference's convert_tokens_to_ids
    // resolves it from the tokenizer vocab. Exact-match fallback over the vocab id
    // space, cached per name.
    {
        std::lock_guard<std::mutex> lock(token_id_cache->mutex);
        const auto cached = token_id_cache->map.find(name);
        if (cached != token_id_cache->map.end()) {
            return cached->second;
        }
    }
    std::optional<int32_t> found;
    char buf[128];
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    for (int32_t id = 0; id < n_vocab && !found.has_value(); ++id) {
        const int32_t len = llama_token_to_piece(
                vocab, static_cast<llama_token>(id), buf, static_cast<int32_t>(sizeof(buf)),
                /*lstrip=*/0, /*special=*/true);
        if (len > 0 && len < static_cast<int32_t>(sizeof(buf))
                && std::string_view(buf, static_cast<size_t>(len)) == name) {
            found = id;
        }
    }
    {
        std::lock_guard<std::mutex> lock(token_id_cache->mutex);
        token_id_cache->map.emplace(name, found);
    }
    return found;
}

void server_extraction_context::fill_task(const server_extraction_request & request, server_task & task,
                                          const server_extraction_media_head & media,
                                          std::vector<size_t> * pad_offsets_out) const {
    task.tokens = server_tokens(llama_tokens(), false);
    task.decision.extract = true;

    // the model was trained with the pieces tokenized one by one
    // the text of the request is not parsed for special tokens
    auto add = [&](const std::string & text, bool parse_special) {
        for (const llama_token token : common_tokenize(vocab, text, false, parse_special)) {
            task.tokens.push_back(token);
        }
        task.decision.span.resize(task.tokens.size(), 0);
    };
    auto add_span = [&](llama_pool_span_type type) {
        task.decision.span_types.push_back(type);
        return (int32_t) task.decision.span_types.size();
    };

    add(EXTRACT_SYSTEM_PREFIX, true);
    for (const auto & query : request.queries) {
        add("- " + extraction_field_line(query.name, query.spec) + "\n", false);
    }
    if (!request.reference_date.empty()) {
        add("Reference date: " + request.reference_date + "\n", false);
    }
    add(EXTRACT_USER_PREFIX, true);
    // INT S3b: the head-side media splice (model.py:669-671). The
    // reference's media.ids is the processor-expanded stream
    // (model.py:347-373): per image, vision_start + image_pad x grid
    // tokens + vision_end, then a newline separating the blocks from the
    // input. The markers ride the add() path atomic (the AR side's
    // polarity, backend.py:648); the pad runs are raw vocab ids (the call
    // site resolved them - a miss is loud there). The raw pushes leave
    // the span vector short until the next add() resize: the media tokens
    // land on span 0 (not read targets), and the state fill below starts
    // after them.
    if (media.has_media) {
        for (size_t i = 0; i < media.pad_run_tokens.size(); ++i) {
            add("<|vision_start|>", true);
            if (pad_offsets_out != nullptr) {
                pad_offsets_out->push_back(task.tokens.size());
            }
            for (size_t t = 0; t < media.pad_run_tokens[i]; ++t) {
                task.tokens.push_back(media.pad_id);
            }
            add("<|vision_end|>", true);
        }
        add("\n", false);
    }
    // the input span marks the state text: its start is the first token of the pointer keys
    const size_t state_begin = task.tokens.size();
    // the blank-input fallback (model.py:699-701): a media request whose
    // input is blank reads a lone newline where the state would go. The
    // oracle's predicate is `not text.strip()` - the full Python Unicode
    // whitespace set (NBSP, NEL, U+2028/2029, ...), not the ASCII set (the
    // S6 QA F4: an NBSP-only state took the tokenize branch and diverged
    // the head prompt + the extraction window).
    if (media.has_media
        && server_receipt_totals::py_strip_default(request.state).empty()) {
        add("\n", false);
    } else {
        add(request.state, false);
    }

    // the head reads the prompt up to the end of the state
    {
        const int32_t span = add_span(LLAMA_POOL_SPAN_TYPE_EXTRACT_INPUT);
        std::fill(task.decision.span.begin() + (ptrdiff_t) state_begin, task.decision.span.end(), span);
    }

    add(EXTRACT_ASSISTANT_SUFFIX, true);

    for (const auto & query : request.queries) {
        const std::string type = query.spec.at("type");

        llama_pool_span_type span_type;
        if (extraction_is_number_kind(type)) {
            span_type = LLAMA_POOL_SPAN_TYPE_EXTRACT_NUMBER;
        } else if (type == "date") {
            span_type = LLAMA_POOL_SPAN_TYPE_EXTRACT_DATE;
        } else if (type == "time" || type == "datetime") {
            span_type = LLAMA_POOL_SPAN_TYPE_EXTRACT_TIME;
        } else if (type == "estimate") {
            span_type = LLAMA_POOL_SPAN_TYPE_EXTRACT_ESTIMATE;
        } else { // "list"
            span_type = LLAMA_POOL_SPAN_TYPE_EXTRACT_DATE_LIST;
        }

        // the field is read at the last token of its query
        add("\n" + extraction_field_line(query.name, query.spec), false);
        add(EXTRACT_ANSWER_CUE, false);
        task.decision.span.back() = add_span(span_type);

        if (type == "list") {
            for (int i = 1; i <= EXTRACT_N_LIST_ITEM; i++) {
                add(string_format("\n%d.", i), false);
                task.decision.span.back() = add_span(LLAMA_POOL_SPAN_TYPE_EXTRACT_DATE_ITEM);
            }
        }
    }
}

//
// answers
//

static std::vector<double> extraction_log_softmax(std::vector<double> logits) {
    const double max = *std::max_element(logits.begin(), logits.end());
    double sum = 0.0;
    for (const double logit : logits) {
        sum += std::exp(logit - max);
    }
    const double log_sum = max + std::log(sum);
    for (double & logit : logits) {
        logit -= log_sum;
    }
    return logits;
}

static std::vector<double> extraction_log_softmax(const float * logits, size_t n) {
    return extraction_log_softmax(std::vector<double>(logits, logits + n));
}

static double extraction_logsumexp(const std::vector<double> & values) {
    const double max = *std::max_element(values.begin(), values.end());
    double sum = 0.0;
    for (const double value : values) {
        sum += std::exp(value - max);
    }
    return max + std::log(sum);
}

static int extraction_argmax(const std::vector<double> & values) {
    return std::max_element(values.begin(), values.end()) - values.begin();
}

// the first maximum wins, over a slice of a processed row
static int extraction_argmax(const float * values, int n) {
    int best = 0;
    for (int i = 1; i < n; i++) {
        if (values[i] > values[best]) {
            best = i;
        }
    }
    return best;
}

static double extraction_sigmoid(double x) {
    return 1.0 / (1.0 + std::exp(-x));
}

static double extraction_log_sigmoid(double x) {
    return x >= 0.0 ? -std::log1p(std::exp(-x)) : x - std::log1p(std::exp(x));
}

// logits of the values first..first + n - 1, written with the 2 digit slots that start at slot
static std::vector<double> extraction_two_digits(const float * row, int slot, int first, int n) {
    const float * tens = row + LLAMA_EXTRACT_ROW_DIGITS + 10 * slot;
    const float * ones = tens + 10;
    std::vector<double> res(n);
    for (int i = 0; i < n; i++) {
        res[i] = double(tens[(first + i) / 10]) + double(ones[(first + i) % 10]);
    }
    return res;
}

// -1 if the number has no fixed number of decimals
static int extraction_decimals(const json & spec) {
    if (spec.value("integer", false)) {
        return 0;
    }
    return spec.contains("decimals") ? spec.at("decimals").get<int>() : -1;
}


// the value is mantissa * 10^exponent: the shared assembly of the raw and the processed decodes
static json extraction_number_assemble(const std::vector<int> & digits, int power, int sign, int decimals) {
    uint64_t mantissa = 0;
    for (const int digit : digits) {
        mantissa = mantissa * 10 + digit;
    }
    int exponent = power - EXTRACT_N_DIGIT + 1;

    // round half up to the decimals of the field
    if (decimals >= 0 && exponent + decimals < 0) {
        const int n_drop = -(exponent + decimals);
        if (n_drop > EXTRACT_N_DIGIT) {
            mantissa = 0;
        } else {
            uint64_t div = 1;
            for (int i = 0; i < n_drop; i++) {
                div *= 10;
            }
            mantissa = (mantissa + div / 2) / div;
        }
        exponent = -decimals;
    }
    if (mantissa == 0) {
        return 0;
    }

    // an integer if the value has no fraction
    while (exponent < 0 && mantissa % 10 == 0) {
        mantissa /= 10;
        exponent++;
    }
    if (exponent >= 0) {
        for (int i = 0; i < exponent; i++) {
            mantissa *= 10;
        }
        const int64_t value = sign ? -(int64_t) mantissa : (int64_t) mantissa;
        if (decimals == 0 || mantissa < (uint64_t(1) << 53)) {
            return value;
        }
        return double(value);
    }
    const double value = std::strtod(string_format("%llue%d", (unsigned long long) mantissa, exponent).c_str(), nullptr);
    return sign ? -value : value;
}
static json extraction_decode_number(const float * row, const json & spec, double & confidence) {
    const int decimals = extraction_decimals(spec);

    const auto exponent_log   = extraction_log_softmax(row + LLAMA_EXTRACT_ROW_EXPONENT, EXTRACT_N_EXPONENT);
    const int  exponent_class = extraction_argmax(exponent_log);
    double log_p = exponent_log[exponent_class];

    confidence = std::exp(log_p);
    if (exponent_class == 0) {
        return 0;
    }
    const int power = exponent_class - 1 + EXTRACT_MIN_EXPONENT;
    int kept = decimals < 0 ? EXTRACT_N_DIGIT : power + decimals + 1;
    if (kept < 0) {
        return 0;
    }
    kept = std::min(kept, EXTRACT_N_DIGIT);

    // the first digit is not 0
    std::vector<std::vector<double>> digit_log(EXTRACT_N_DIGIT);
    std::vector<int> digits(EXTRACT_N_DIGIT);
    for (int slot = 0; slot < EXTRACT_N_DIGIT; slot++) {
        digit_log[slot] = extraction_log_softmax(row + LLAMA_EXTRACT_ROW_DIGITS + 10 * slot, 10);
        if (slot == 0) {
            digit_log[slot][0] = EXTRACT_MASKED;
        }
        digits[slot] = extraction_argmax(digit_log[slot]);
    }

    const auto sign_log = extraction_log_softmax(row + LLAMA_EXTRACT_ROW_SIGNS, 2);
    const int  sign     = extraction_argmax(sign_log);
    log_p += sign_log[sign];

    // the digits are read in groups of 3, aligned on the powers of 1000
    // a place outside of the 12 digits is a 0
    int  slots[EXTRACT_N_GROUP][3];
    bool present[EXTRACT_N_GROUP];
    bool counted[EXTRACT_N_GROUP];
    std::vector<std::vector<double>> group_log(EXTRACT_N_GROUP);
    static const int place_div[3] = { 100, 10, 1 };
    for (int group = 0; group < EXTRACT_N_GROUP; group++) {
        present[group] = false;
        counted[group] = false;
        for (int place = 0; place < 3; place++) {
            const int  slot   = power - ((EXTRACT_GROUP_LOW + group) * 3 + 2 - place);
            const bool inside = slot >= 0 && slot < EXTRACT_N_DIGIT;
            slots[group][place] = inside ? slot : EXTRACT_N_DIGIT;
            present[group] |= inside;
        }
        if (!present[group]) {
            continue;
        }

        std::vector<double> scores(EXTRACT_N_GROUP_CLASS);
        const float * learned = row + LLAMA_EXTRACT_ROW_GROUPS + group * EXTRACT_N_GROUP_CLASS;
        for (int cls = 0; cls < EXTRACT_N_GROUP_CLASS; cls++) {
            double score = learned[cls];
            for (int place = 0; place < 3; place++) {
                const int digit = cls / place_div[place] % 10;
                const int slot  = slots[group][place];
                score += slot < EXTRACT_N_DIGIT ? digit_log[slot][digit] : (digit == 0 ? 0.0 : EXTRACT_MASKED);
            }
            scores[cls] = score;
        }
        group_log[group] = extraction_log_softmax(scores);

        const int best = extraction_argmax(group_log[group]);
        for (int place = 0; place < 3; place++) {
            if (slots[group][place] < EXTRACT_N_DIGIT) {
                digits[slots[group][place]] = best / place_div[place] % 10;
            }
            counted[group] |= slots[group][place] < kept;
        }
        if (counted[group]) {
            log_p += group_log[group][best];
        }
    }

    // probability of the direction of the rounding
    if (kept < EXTRACT_N_DIGIT) {
        const bool up = digits[kept] >= 5;
        bool found = false;
        for (int group = 0; group < EXTRACT_N_GROUP && !found; group++) {
            for (int place = 0; place < 3 && !found; place++) {
                if (slots[group][place] != kept) {
                    continue;
                }
                found = true;
                if (!counted[group]) {
                    std::vector<double> same;
                    for (int cls = 0; cls < EXTRACT_N_GROUP_CLASS; cls++) {
                        if ((cls / place_div[place] % 10 >= 5) == up) {
                            same.push_back(group_log[group][cls]);
                        }
                    }
                    log_p += extraction_logsumexp(same);
                }
            }
        }
        if (!found) {
            log_p += extraction_logsumexp(std::vector<double>(digit_log[kept].begin() + (up ? 5 : 0), digit_log[kept].begin() + (up ? 10 : 5)));
        }
    }
    confidence = std::exp(log_p);

    return extraction_number_assemble(digits, power, sign, decimals);
}

// the same decode on a processed row: the backend has computed every log_softmax, the group
// blends and the rounding directions, what remains is the selection and the assembly
static json extraction_decode_number_proc(const float * proc, const json & spec, double & confidence) {
    const int decimals = extraction_decimals(spec);

    const int exponent_class = extraction_argmax(proc + LLAMA_EXTRACT_ROW_PROC_EXPONENT, EXTRACT_N_EXPONENT);
    double log_p = proc[LLAMA_EXTRACT_ROW_PROC_EXPONENT + exponent_class];

    confidence = std::exp(log_p);
    if (exponent_class == 0) {
        return 0;
    }
    const int power = exponent_class - 1 + EXTRACT_MIN_EXPONENT;
    int kept = decimals < 0 ? EXTRACT_N_DIGIT : power + decimals + 1;
    if (kept < 0) {
        return 0;
    }
    kept = std::min(kept, EXTRACT_N_DIGIT);

    // the digits of every slot, the first one never 0 (masked by the backend)
    std::vector<int> digits(EXTRACT_N_DIGIT);
    for (int slot = 0; slot < EXTRACT_N_DIGIT; slot++) {
        digits[slot] = extraction_argmax(proc + LLAMA_EXTRACT_ROW_PROC_DIGITS + 10 * slot, 10);
    }

    const int sign = extraction_argmax(proc + LLAMA_EXTRACT_ROW_PROC_SIGNS, 2);
    log_p += proc[LLAMA_EXTRACT_ROW_PROC_SIGNS + sign];

    // the digits are read in groups of 3, aligned on the powers of 1000
    // a place outside of the 12 digits is a 0
    int  slots[EXTRACT_N_GROUP][3];
    bool counted[EXTRACT_N_GROUP];
    static const int place_div[3] = { 100, 10, 1 };
    for (int group = 0; group < EXTRACT_N_GROUP; group++) {
        counted[group] = false;
        for (int place = 0; place < 3; place++) {
            const int  slot   = power - ((EXTRACT_GROUP_LOW + group) * 3 + 2 - place);
            const bool inside = slot >= 0 && slot < EXTRACT_N_DIGIT;
            slots[group][place] = inside ? slot : EXTRACT_N_DIGIT;
        }
        const int best = int(proc[LLAMA_EXTRACT_ROW_PROC_GROUP_BEST + group]);
        for (int place = 0; place < 3; place++) {
            if (slots[group][place] < EXTRACT_N_DIGIT) {
                digits[slots[group][place]] = best / place_div[place] % 10;
            }
            counted[group] |= slots[group][place] < kept;
        }
        if (counted[group]) {
            log_p += proc[LLAMA_EXTRACT_ROW_PROC_GROUP_LOGP + group];
        }
    }

    // the direction of the rounding, the backend stored the two logsumexps of every group
    if (kept < EXTRACT_N_DIGIT) {
        const bool up = digits[kept] >= 5;
        bool found = false;
        for (int group = 0; group < EXTRACT_N_GROUP && !found; group++) {
            for (int place = 0; place < 3 && !found; place++) {
                if (slots[group][place] != kept) {
                    continue;
                }
                found = true;
                if (!counted[group]) {
                    log_p += proc[(up ? LLAMA_EXTRACT_ROW_PROC_GROUP_UP : LLAMA_EXTRACT_ROW_PROC_GROUP_DOWN)
                                + group * 3 + place];
                }
            }
        }
        if (!found) {
            const float * digit_log = proc + LLAMA_EXTRACT_ROW_PROC_DIGITS + 10 * kept;
            log_p += extraction_logsumexp(std::vector<double>(digit_log + (up ? 5 : 0), digit_log + (up ? 10 : 5)));
        }
    }
    confidence = std::exp(log_p);

    return extraction_number_assemble(digits, power, sign, decimals);
}

static std::string extraction_decode_date(const float * row, double & confidence) {
    const float * year_slots = row + LLAMA_EXTRACT_ROW_DIGITS + 10 * EXTRACT_SLOT_YEAR;

    // the years from 1800 to 2199, then all the other years
    std::vector<double> year_logits(EXTRACT_N_YEAR + 1);
    for (int i = 0; i < EXTRACT_N_YEAR; i++) {
        const int year = EXTRACT_YEAR_LOW + i;
        static const int div[4] = { 1000, 100, 10, 1 };
        double logit = 0.0;
        for (int pos = 0; pos < 4; pos++) {
            logit += year_slots[10 * pos + year / div[pos] % 10];
        }
        year_logits[i] = logit;
    }
    {
        double total = 0.0;
        for (int pos = 0; pos < 4; pos++) {
            total += extraction_logsumexp(std::vector<double>(year_slots + 10 * pos, year_slots + 10 * pos + 10));
        }
        const std::vector<double> inside(year_logits.begin(), year_logits.begin() + EXTRACT_N_YEAR);
        const double gap = std::min(extraction_logsumexp(inside) - total, -1e-6);
        year_logits[EXTRACT_N_YEAR] = total + std::log(-std::expm1(gap));
    }

    const auto class_log  = extraction_log_softmax(year_logits);
    const int  year_class = extraction_argmax(class_log);
    double log_p = class_log[year_class];

    int year = EXTRACT_YEAR_LOW + year_class;
    if (year_class == EXTRACT_N_YEAR) {
        year = 0;
        int digits[4];
        std::vector<double> digit_log[4];
        for (int pos = 0; pos < 4; pos++) {
            digit_log[pos] = extraction_log_softmax(year_slots + 10 * pos, 10);
            digits[pos]    = extraction_argmax(digit_log[pos]);
        }
        // there is no year 0
        if (digits[0] == 0 && digits[1] == 0 && digits[2] == 0 && digits[3] == 0) {
            std::vector<double> masked = digit_log[3];
            masked[0] = EXTRACT_MASKED;
            digits[3] = extraction_argmax(masked);
        }
        for (int pos = 0; pos < 4; pos++) {
            year = year * 10 + digits[pos];
            log_p += digit_log[pos][digits[pos]];
        }
    }

    // the best day that exists
    const auto month_log = extraction_log_softmax(row + LLAMA_EXTRACT_ROW_MONTHS, 12);
    const auto day_log   = extraction_log_softmax(extraction_two_digits(row, EXTRACT_SLOT_DAY, 1, 31));
    int    best_month = 0;
    int    best_day   = 0;
    double best       = -INFINITY;
    for (int month = 0; month < 12; month++) {
        for (int day = 0; day < extraction_days_in_month(year, month + 1); day++) {
            if (month_log[month] + day_log[day] > best) {
                best       = month_log[month] + day_log[day];
                best_month = month;
                best_day   = day;
            }
        }
    }
    confidence = std::exp(log_p + best);
    return extraction_format_date(year, best_month + 1, best_day + 1);
}

static std::string extraction_decode_time(const float * row, double & confidence) {
    const auto hour_log   = extraction_log_softmax(extraction_two_digits(row, EXTRACT_SLOT_HOUR,   0, 24));
    const auto minute_log = extraction_log_softmax(extraction_two_digits(row, EXTRACT_SLOT_MINUTE, 0, 60));
    const auto second_log = extraction_log_softmax(extraction_two_digits(row, EXTRACT_SLOT_SECOND, 0, 60));
    const int hour   = extraction_argmax(hour_log);
    const int minute = extraction_argmax(minute_log);
    const int second = extraction_argmax(second_log);
    confidence = std::exp(hour_log[hour] + minute_log[minute] + second_log[second]);
    return string_format("%02d:%02d:%02d", hour, minute, second);
}

// the same decodes on a processed row: the backend has computed every log_softmax, the
// composed years and days, only the selection and the assembly remain
static std::string extraction_decode_date_proc(const float * proc, double & confidence) {
    const int year_class = extraction_argmax(proc + LLAMA_EXTRACT_ROW_PROC_YEAR, EXTRACT_N_YEAR + 1);
    double log_p = proc[LLAMA_EXTRACT_ROW_PROC_YEAR + year_class];

    int year = EXTRACT_YEAR_LOW + year_class;
    if (year_class == EXTRACT_N_YEAR) {
        year = 0;
        const float * year_slots = proc + LLAMA_EXTRACT_ROW_PROC_DIGITS + 10 * EXTRACT_SLOT_YEAR;
        int digits[4];
        for (int pos = 0; pos < 4; pos++) {
            digits[pos] = extraction_argmax(year_slots + 10 * pos, 10);
        }
        // there is no year 0
        if (digits[0] == 0 && digits[1] == 0 && digits[2] == 0 && digits[3] == 0) {
            std::vector<double> masked(year_slots + 30, year_slots + 40);
            masked[0] = EXTRACT_MASKED;
            digits[3] = extraction_argmax(masked);
        }
        for (int pos = 0; pos < 4; pos++) {
            year = year * 10 + digits[pos];
            log_p += year_slots[10 * pos + digits[pos]];
        }
    }

    // the best day that exists
    const float * month_log = proc + LLAMA_EXTRACT_ROW_PROC_MONTHS;
    const float * day_log   = proc + LLAMA_EXTRACT_ROW_PROC_DAY;
    int    best_month = 0;
    int    best_day   = 0;
    double best       = -INFINITY;
    for (int month = 0; month < 12; month++) {
        for (int day = 0; day < extraction_days_in_month(year, month + 1); day++) {
            if (month_log[month] + day_log[day] > best) {
                best       = month_log[month] + day_log[day];
                best_month = month;
                best_day   = day;
            }
        }
    }
    confidence = std::exp(log_p + best);
    return extraction_format_date(year, best_month + 1, best_day + 1);
}

static std::string extraction_decode_time_proc(const float * proc, double & confidence) {
    const int hour   = extraction_argmax(proc + LLAMA_EXTRACT_ROW_PROC_HOUR, 24);
    const int minute = extraction_argmax(proc + LLAMA_EXTRACT_ROW_PROC_MINUTE, 60);
    const int second = extraction_argmax(proc + LLAMA_EXTRACT_ROW_PROC_SECOND, 60);
    confidence = std::exp(proc[LLAMA_EXTRACT_ROW_PROC_HOUR + hour]
                        + proc[LLAMA_EXTRACT_ROW_PROC_MINUTE + minute]
                        + proc[LLAMA_EXTRACT_ROW_PROC_SECOND + second]);
    return string_format("%02d:%02d:%02d", hour, minute, second);
}

// log probability of each bin of the range, from the digits of the number
static std::vector<double> extraction_lexical_bins(const float * row, const extraction_range & range) {
    // log temperature of the exponent and of each digit
    const float * spread = row + LLAMA_EXTRACT_ROW_ESTIMATE_SPREAD;
    auto temperature = [&](int i) {
        return std::exp(2.0 * std::tanh(double(spread[i]) / 2.0));
    };

    std::vector<double> sign_probs = extraction_log_softmax(row + LLAMA_EXTRACT_ROW_SIGNS, 2);
    for (double & p : sign_probs) {
        p = std::exp(p);
    }

    std::vector<double> exponent(EXTRACT_N_EXPONENT);
    for (int i = 0; i < EXTRACT_N_EXPONENT; i++) {
        exponent[i] = double(row[LLAMA_EXTRACT_ROW_EXPONENT + i]) / temperature(0);
    }
    exponent = extraction_log_softmax(exponent);
    const double zero = std::exp(exponent[0]);

    // probability of each power of ten, and of the powers below it
    const int n_class = EXTRACT_N_EXPONENT - 1;
    std::vector<double> nonzero(n_class);
    std::vector<double> below_class(n_class);
    {
        double sum = 0.0;
        for (int i = 0; i < n_class; i++) {
            nonzero[i]     = std::exp(exponent[i + 1]) / std::max(1.0 - zero, 1e-300);
            below_class[i] = sum;
            sum += nonzero[i];
        }
    }

    // probability of each digit, and of the digits below it
    double digit_probs[EXTRACT_N_EDGE_DIGIT][10];
    double below_digit[EXTRACT_N_EDGE_DIGIT][10];
    for (int slot = 0; slot < EXTRACT_N_EDGE_DIGIT; slot++) {
        std::vector<double> logits(10);
        for (int digit = 0; digit < 10; digit++) {
            logits[digit] = double(row[LLAMA_EXTRACT_ROW_DIGITS + 10 * slot + digit]) / temperature(1 + slot);
        }
        if (slot == 0) {
            logits[0] = -INFINITY;
        }
        logits = extraction_log_softmax(logits);
        double sum = 0.0;
        for (int digit = 0; digit < 10; digit++) {
            digit_probs[slot][digit] = std::exp(logits[digit]);
            below_digit[slot][digit] = sum;
            sum += digit_probs[slot][digit];
        }
    }

    const double negative = sign_probs[1] * (1.0 - zero);
    const double positive = sign_probs[0] * (1.0 - zero);

    // cumulative probability at each edge of the bins
    std::vector<double> cdf(EXTRACT_N_BIN + 1);
    for (int i = 0; i <= EXTRACT_N_BIN; i++) {
        const double value = extraction_from_unit(double(i) / EXTRACT_N_BIN, range);
        if (value == 0.0 || !std::isfinite(value)) {
            cdf[i] = negative;
            continue;
        }

        // the edge as an exponent, 4 digits and the fraction of the next digit
        const std::string text = string_format("%.12e", std::fabs(value));
        const int power = std::atoi(text.c_str() + text.find('e') + 1);
        int    edge_class = power - EXTRACT_MIN_EXPONENT + 1;
        int    edge_digits[EXTRACT_N_EDGE_DIGIT] = { 0, 0, 0, 0 };
        double within = 0.0;
        if (power < EXTRACT_MIN_EXPONENT) {
            edge_class = 1;
        } else if (power > EXTRACT_MAX_EXPONENT) {
            edge_class = EXTRACT_N_EXPONENT - 1;
            std::fill(edge_digits, edge_digits + EXTRACT_N_EDGE_DIGIT, 9);
            within = 1.0;
        } else {
            // "d.dddddddddddde+xx"
            const std::string mantissa = text.substr(0, 1) + text.substr(2, text.find('e') - 2);
            for (int slot = 0; slot < EXTRACT_N_EDGE_DIGIT; slot++) {
                edge_digits[slot] = mantissa[slot] - '0';
            }
            within = std::strtod(("0." + mantissa.substr(EXTRACT_N_EDGE_DIGIT)).c_str(), nullptr);
        }

        for (int slot = EXTRACT_N_EDGE_DIGIT - 1; slot >= 0; slot--) {
            within = below_digit[slot][edge_digits[slot]] + digit_probs[slot][edge_digits[slot]] * within;
        }
        const int    cls       = std::min(std::max(edge_class - 1, 0), n_class - 1);
        const double magnitude = below_class[cls] + nonzero[cls] * within;

        cdf[i] = value < 0.0 ? negative * (1.0 - magnitude) : negative + zero + positive * magnitude;
    }

    std::vector<double> res(EXTRACT_N_BIN);
    double sum = 0.0;
    for (int i = 0; i < EXTRACT_N_BIN; i++) {
        res[i] = std::max(cdf[i + 1] - cdf[i], 0.0) + 1e-30;
        sum += res[i];
    }
    for (double & mass : res) {
        mass = std::log(mass) - std::log(sum);
    }
    return res;
}

// the lexical bins from a processed row: the backend stored the tempered exponent and digit
// probabilities, what remains is the cumulative probability at each edge of the range
static std::vector<double> extraction_lexical_bins_proc(const float * proc, const extraction_range & range) {
    const float * nonzero     = proc + LLAMA_EXTRACT_ROW_PROC_EST_NONZERO;
    const float * below_class = proc + LLAMA_EXTRACT_ROW_PROC_EST_BELOW;
    const float * digit_probs = proc + LLAMA_EXTRACT_ROW_PROC_EST_DPROB;
    const float * below_digit = proc + LLAMA_EXTRACT_ROW_PROC_EST_BDIGIT;
    const double zero       = double(proc[LLAMA_EXTRACT_ROW_PROC_EST_ZERO]);
    const double negative   = double(proc[LLAMA_EXTRACT_ROW_PROC_EST_SIGN + 1]) * (1.0 - zero);
    const double positive   = double(proc[LLAMA_EXTRACT_ROW_PROC_EST_SIGN + 0]) * (1.0 - zero);
    const int    n_class     = EXTRACT_N_EXPONENT - 1;

    // cumulative probability at each edge of the bins
    std::vector<double> cdf(EXTRACT_N_BIN + 1);
    for (int i = 0; i <= EXTRACT_N_BIN; i++) {
        const double value = extraction_from_unit(double(i) / EXTRACT_N_BIN, range);
        if (value == 0.0 || !std::isfinite(value)) {
            cdf[i] = negative;
            continue;
        }

        // the edge as an exponent, 4 digits and the fraction of the next digit
        const std::string text = string_format("%.12e", std::fabs(value));
        const int power = std::atoi(text.c_str() + text.find('e') + 1);
        int    edge_class = power - EXTRACT_MIN_EXPONENT + 1;
        int    edge_digits[EXTRACT_N_EDGE_DIGIT] = { 0, 0, 0, 0 };
        double within = 0.0;
        if (power < EXTRACT_MIN_EXPONENT) {
            edge_class = 1;
        } else if (power > EXTRACT_MAX_EXPONENT) {
            edge_class = EXTRACT_N_EXPONENT - 1;
            std::fill(edge_digits, edge_digits + EXTRACT_N_EDGE_DIGIT, 9);
            within = 1.0;
        } else {
            // "d.dddddddddddde+xx"
            const std::string mantissa = text.substr(0, 1) + text.substr(2, text.find('e') - 2);
            for (int slot = 0; slot < EXTRACT_N_EDGE_DIGIT; slot++) {
                edge_digits[slot] = mantissa[slot] - '0';
            }
            within = std::strtod(("0." + mantissa.substr(EXTRACT_N_EDGE_DIGIT)).c_str(), nullptr);
        }

        for (int slot = EXTRACT_N_EDGE_DIGIT - 1; slot >= 0; slot--) {
            within = double(below_digit[10 * slot + edge_digits[slot]])
                   + double(digit_probs[10 * slot + edge_digits[slot]]) * within;
        }
        const int    cls       = std::min(std::max(edge_class - 1, 0), n_class - 1);
        const double magnitude = double(below_class[cls]) + double(nonzero[cls]) * within;

        cdf[i] = value < 0.0 ? negative * (1.0 - magnitude) : negative + zero + positive * magnitude;
    }

    std::vector<double> res(EXTRACT_N_BIN);
    double sum = 0.0;
    for (int i = 0; i < EXTRACT_N_BIN; i++) {
        res[i] = std::max(cdf[i + 1] - cdf[i], 0.0) + 1e-30;
        sum += res[i];
    }
    for (double & mass : res) {
        mass = std::log(mass) - std::log(sum);
    }
    return res;
}

// the tail both estimate decodes share: the softmax of the mixed bins, the mean, the
// quantiles, the snapping and the json of the answer
static json extraction_estimate_finish(std::vector<double> log_probs, const float * bin_offset, const float * overflow, const extraction_range & range) {
    log_probs = extraction_log_softmax(log_probs);

    std::vector<double> probs(EXTRACT_N_BIN);
    std::vector<double> cdf(EXTRACT_N_BIN);
    double mean        = 0.0;
    double mean_center = 0.0;
    {
        double sum = 0.0;
        for (int i = 0; i < EXTRACT_N_BIN; i++) {
            probs[i] = std::exp(log_probs[i]);
            sum += probs[i];
            cdf[i] = sum;

            const double center = (i + extraction_sigmoid(bin_offset[i])) / EXTRACT_N_BIN;
            mean        += probs[i] * extraction_from_unit(center, range);
            mean_center += probs[i] * center;
        }
    }

    std::vector<double> quantiles(99);
    for (int i = 0; i < 99; i++) {
        const double fraction = (i + 1) / 100.0;
        const int    index    = std::min<int>(std::lower_bound(cdf.begin(), cdf.end(), fraction) - cdf.begin(), EXTRACT_N_BIN - 1);
        const double previous = index > 0 ? cdf[index - 1] : 0.0;
        const double inside   = probs[index] > 0.0 ? (fraction - previous) / probs[index] : 0.5;
        quantiles[i] = extraction_from_unit((index + std::min(1.0, std::max(0.0, inside))) / EXTRACT_N_BIN, range);
    }

    double value = range.log ? extraction_from_unit(mean_center, range) : mean;
    if (range.step > 0.0) {
        for (double & quantile : quantiles) {
            quantile = extraction_snap(quantile, range, true);
        }
        value = extraction_snap(mean, range, false);
    }

    auto to_json = [&](double number) -> json {
        if (range.dates) {
            return extraction_index_date(std::min(std::max(number, range.low), range.high), range.granularity);
        }
        return number;
    };

    json res = json::object();
    res["value"]  = to_json(value);
    res["mean"]   = to_json(mean);
    res["median"] = to_json(quantiles[49]);
    res["p10"]    = to_json(quantiles[9]);
    res["p90"]    = to_json(quantiles[89]);
    json all = json::array();
    for (const double quantile : quantiles) {
        all.push_back(to_json(quantile));
    }
    res["quantiles"] = all;
    if (!range.dates) {
        const auto sides = extraction_log_softmax({ 0.0, double(overflow[0]), double(overflow[1]) });
        res["p_below"] = std::exp(sides[1]);
        res["p_above"] = std::exp(sides[2]);
    }
    return res;
}

static json extraction_decode_estimate(const float * row, const json & spec) {
    const extraction_range range = extraction_get_range(spec);

    // the bins of the range, mixed with the digits of the number if the values are numbers or years
    std::vector<double> log_probs = extraction_log_softmax(row + LLAMA_EXTRACT_ROW_BINS, EXTRACT_N_BIN);
    if (!range.dates || range.granularity == "year") {
        const std::vector<double> lexical = extraction_lexical_bins(row, range);
        const double gate = row[LLAMA_EXTRACT_ROW_ESTIMATE_GATE];
        for (int i = 0; i < EXTRACT_N_BIN; i++) {
            const double a = extraction_log_sigmoid(gate)  + lexical[i];
            const double b = extraction_log_sigmoid(-gate) + log_probs[i];
            log_probs[i] = std::max(a, b) + std::log1p(std::exp(-std::fabs(a - b)));
        }
    }

    return extraction_estimate_finish(std::move(log_probs), row + LLAMA_EXTRACT_ROW_BIN_OFFSET, row + LLAMA_EXTRACT_ROW_OVERFLOW, range);
}

static json extraction_decode_estimate_proc(const float * proc, const json & spec) {
    const extraction_range range = extraction_get_range(spec);

    std::vector<double> log_probs(proc + LLAMA_EXTRACT_ROW_PROC_BINS, proc + LLAMA_EXTRACT_ROW_PROC_BINS + EXTRACT_N_BIN);
    if (!range.dates || range.granularity == "year") {
        const std::vector<double> lexical = extraction_lexical_bins_proc(proc, range);
        const double gate = proc[LLAMA_EXTRACT_ROW_PROC_EST_GATE];
        for (int i = 0; i < EXTRACT_N_BIN; i++) {
            const double a = extraction_log_sigmoid(gate)  + lexical[i];
            const double b = extraction_log_sigmoid(-gate) + log_probs[i];
            log_probs[i] = std::max(a, b) + std::log1p(std::exp(-std::fabs(a - b)));
        }
    }

    return extraction_estimate_finish(std::move(log_probs), proc + LLAMA_EXTRACT_ROW_PROC_BIN_OFFSET, proc + LLAMA_EXTRACT_ROW_PROC_OVERFLOW, range);
}

// the answer of one query: the raw row of the debug aid, or the processed row of the device
static json extraction_decode_query(const float * row, const json & spec, bool proc) {
    const std::string type = spec.at("type");
    if (type == "estimate") {
        return proc ? extraction_decode_estimate_proc(row, spec) : extraction_decode_estimate(row, spec);
    }

    json res = json::object();
    const double p_null = extraction_sigmoid(row[LLAMA_EXTRACT_ROW_NULL]); // the same offset in both layouts
    res["p_null"] = p_null;

    json   value;
    double confidence = 0.0;
    if (type == "number" || type == "duration") {
        value = proc ? extraction_decode_number_proc(row, spec, confidence) : extraction_decode_number(row, spec, confidence);
        if (type == "duration") {
            res["unit"] = spec.value("unit", "seconds");
        }
    } else if (type == "date") {
        value = proc ? extraction_decode_date_proc(row, confidence) : extraction_decode_date(row, confidence);
    } else if (type == "time") {
        value = proc ? extraction_decode_time_proc(row, confidence) : extraction_decode_time(row, confidence);
    } else {
        double confidence_time = 0.0;
        const std::string day   = proc ? extraction_decode_date_proc(row, confidence)      : extraction_decode_date(row, confidence);
        const std::string clock = proc ? extraction_decode_time_proc(row, confidence_time) : extraction_decode_time(row, confidence_time);
        value = day + "T" + clock;
        confidence *= confidence_time;
    }

    res["guess"]      = value;
    res["confidence"] = confidence;
    res["value"]      = p_null >= spec.value("null_threshold", EXTRACT_NULL_THRESHOLD) ? json(nullptr) : value;
    return res;
}

//
// the verbatim number copy (number_pointer): a port of copied_number() of the reference
// runtime. The head read a printed number out of the state with the copy gate; when the gate
// opened and the model readout is not already printed verbatim, the prediction is the
// printed number the pointer landed on.
//

static const double CLAIRIC_COPY_CONFIDENT      = 0.9; // reference COPY_CONFIDENT
static const double CLAIRIC_COPY_MIN_CONFIDENCE = 0.5; // reference COPY_MIN_CONFIDENCE
static const int    CLAIRIC_NUMERAL_SPAN        = 48;  // reference NUMERAL_SPAN

// NUMERAL_SEPARATORS of the reference: , . ' NBSP NNBS THSP FIGSP space ٫ ٬
static const std::vector<std::string> EXTRACTION_NUMERAL_SEPARATORS = {
    ",", ".", "'", "\xc2\xa0", "\xe2\x80\xaf", "\xe2\x80\x89", "\xe2\x80\x87", " ", "\xd9\x8b", "\xd9\x8c",
};

// the byte length of the UTF-8 code point at an index
static size_t extraction_utf8_step(const std::string & text, size_t i) {
    const unsigned char c = static_cast<unsigned char>(text[i]);
    if (c < 0x80) return i + 1;
    if (c < 0xE0) return i + 2;
    if (c < 0xF0) return i + 3;
    return i + 4;
}

// the reference isalnum(): the ASCII letters and digits, every other code point counts as a
// letter (a deviation on the non-ASCII symbols)
static bool extraction_is_alnum(const std::string & text, size_t i) {
    const unsigned char c = static_cast<unsigned char>(text[i]);
    return c < 0x80 ? std::isalnum(c) != 0 : true;
}

// NUMERAL_RUN at a position: the run that starts there, its end or no match
static bool extraction_numeral_run_at(const std::string & text, size_t pos, size_t & end_out) {
    size_t i = pos;
    // the optional leading mark: a "." that no digit or "." precedes and a digit follows
    if (i < text.size() && text[i] == '.'
            && (i == 0 || (text[i - 1] != '.' && (text[i - 1] < '0' || text[i - 1] > '9')))
            && i + 1 < text.size() && text[i + 1] >= '0' && text[i + 1] <= '9') {
        i++;
    }
    const size_t first = i;
    while (i < text.size() && text[i] >= '0' && text[i] <= '9') {
        i++;
    }
    if (i == first) {
        return false;
    }
    // (separator, digits)*
    while (i < text.size()) {
        bool took = false;
        for (const std::string & sep : EXTRACTION_NUMERAL_SEPARATORS) {
            if (text.compare(i, sep.size(), sep) == 0
                    && i + sep.size() < text.size()
                    && text[i + sep.size()] >= '0' && text[i + sep.size()] <= '9') {
                i += sep.size();
                while (i < text.size() && text[i] >= '0' && text[i] <= '9') {
                    i++;
                }
                took = true;
                break;
            }
        }
        if (!took) {
            break;
        }
    }
    end_out = i;
    return true;
}

// the numeral runs of the reference NUMERAL_RUN.finditer, as byte offsets
static void extraction_numeral_runs(const std::string & text, std::vector<std::pair<size_t, size_t>> & runs) {
    size_t i = 0;
    while (i < text.size()) {
        size_t end;
        if (extraction_numeral_run_at(text, i, end)) {
            runs.emplace_back(i, end);
            i = end;
        } else {
            i = extraction_utf8_step(text, i);
        }
    }
}

// one alternative of a NUMERAL_READINGS entry, the alternatives share the separators and the mark
struct extraction_form {
    std::vector<std::string> separators;      // the middle group separators
    std::vector<std::string> tail_separators; // the tail group separator, empty: no tail group
    std::string mark;                          // the decimal mark
    int head_max;      // at most this many digits in the head, -1: any
    int group_digits;  // the digits of every middle group, 0: no middle group
    int tail_digits;   // the tail group digits, 0: none, -1: any, else exactly this many
    bool requires_groups; // the head must be followed by at least one middle group
    bool tail_required;   // the tail group is not optional
    bool lead_mark;       // the form is only a leading mark and digits, ".5"
};

struct extraction_reading {
    std::vector<extraction_form> forms;
    std::vector<std::string>     separators; // removed for the value
    std::string                  mark;       // becomes the point for the value
};

// NUMERAL_READINGS of the reference, in order: us, eu, space, us short, arabic, arabic short
static const std::vector<extraction_reading> & extraction_readings() {
    static const std::vector<std::string> sep_comma = { "," };
    static const std::vector<std::string> sep_eu    = { ".", "\xc2\xa0", "\xe2\x80\xaf", "\xe2\x80\x89", "\xe2\x80\x87", "'", " " };
    static const std::vector<std::string> sep_space = { "\xc2\xa0", "\xe2\x80\xaf", "\xe2\x80\x89", "\xe2\x80\x87", "'", " " };
    static const std::vector<std::string> sep_ar    = { "\xd9\x8c" };

    static const std::vector<extraction_reading> readings = {
        { {
            { sep_comma, {}, ".", 3, 3, 0, true,  false, false },
            { {},        {}, ".", -1, 0, 0, false, false, false },
            { {},        {}, ".", -1, 0, 0, false, false, true  },
        }, sep_comma, "." },
        { {
            { sep_eu, sep_comma, ",", 3, 3, -1, true,  false, false },
            { {},    sep_comma, ",", -1, 0, -1, false, false, false },
        }, sep_eu, "," },
        { {
            { sep_space, {}, ".", 3, 3, 0, true, false, false },
        }, sep_space, "." },
        { {
            { sep_comma, sep_comma, ",", 2, 2, 3, true, true, false },
        }, sep_comma, "." },
        { {
            { sep_ar, {}, "\xd9\x8b", 3, 3, 0, true,  false, false },
            { {},    {}, "\xd9\x8b", -1, 0, 0, false, false, false },
        }, sep_ar, "\xd9\x8b" },
        { {
            { sep_ar, sep_ar, "\xd9\x8b", 2, 2, 3, true, true, false },
        }, sep_ar, "\xd9\x8b" },
    };
    return readings;
}

// NUMERAL_SCALES of the reference, filtered and sorted by length like NUMERAL_SCALE does
static const std::vector<std::pair<std::string, int>> & extraction_scale_words() {
    static const std::vector<std::pair<std::string, int>> sorted = [] {
        std::vector<std::pair<std::string, int>> words = {
            { "thousand",  3 }, { "thousands", 3 },
            { "million",   6 }, { "millions",  6 }, { "mn", 6 }, { "mln", 6 }, { "MM", 6 },
            { "billion",   9 }, { "billions",  9 }, { "bn", 9 },
            { "trillion", 12 }, { "tn",       12 },
            { "lakh",      5 }, { "lakhs",    5 }, { "lac", 5 }, { "lacs", 5 },
            { "crore",     7 }, { "crores",   7 }, { "cr",  7 }, { "Cr",  7 },
            { "Mn", 6 }, { "Bn", 9 }, { "Lakh", 5 }, { "Lakhs", 5 },
            { "Crore", 7 }, { "Crores", 7 },
            { "Million", 6 }, { "Billion", 9 }, { "Thousand", 3 }, { "Trillion", 12 },
            { "MILLION", 6 }, { "BILLION", 9 },
            { "\xd8\xa3\xd9\x84\xd9\x81", 3 },                          // ألف
            { "\xd9\x85\xd9\x84\xd9\x8a\xd9\x88\xd9\x86", 6 },          // مليون
            { "\xd9\x85\xd9\x84\xd9\x8a\xd8\xa7\xd8\xb1", 9 },          // مليار
            { "\xe0\xa4\xb9\xe0\xa4\xbc\xe0\xa4\x9c\xe0\xa4\xb0\xe0\xa4\xbe", 3 }, // हज़ार
            { "\xe0\xa4\xb2\xe0\xa4\xbe\xe0\xa4\xab", 5 },              // लाख
            { "\xe0\xa4\x95\xe0\xa4\xb0\xe0\xa5\x8b\xe0\xa4\xa1", 7 },  // करोड़
        };
        std::stable_sort(words.begin(), words.end(), [](const auto & a, const auto & b) {
            return a.first.size() > b.first.size();
        });
        return words;
    }();
    return sorted;
}

// the number of digits at an index, at most max (-1: any), the index advances
static int extraction_count_digits(const std::string & s, size_t & i, int max) {
    int n = 0;
    while (i < s.size() && s[i] >= '0' && s[i] <= '9' && (max < 0 || n < max)) {
        i++;
        n++;
    }
    return n;
}

// fullmatch of one reading alternative
static bool extraction_form_match(const std::string & printed, const extraction_form & form) {
    size_t i = 0;
    if (form.lead_mark) {
        // only a leading mark and digits, ".5"
        if (printed.compare(0, form.mark.size(), form.mark) != 0) {
            return false;
        }
        i = form.mark.size();
        return i < printed.size() && extraction_count_digits(printed, i, -1) > 0 && i == printed.size();
    }
    if (extraction_count_digits(printed, i, form.head_max) == 0) {
        return false;
    }
    int groups = 0;
    while (i < printed.size() && !form.separators.empty()) {
        const size_t save = i;
        bool took = false;
        for (const std::string & sep : form.separators) {
            if (printed.compare(i, sep.size(), sep) == 0) {
                i += sep.size();
                const int n = extraction_count_digits(printed, i, form.group_digits);
                // the group holds exactly its digits: a longer run starts the tail
                if (n == form.group_digits && (i >= printed.size() || printed[i] < '0' || printed[i] > '9')) {
                    took  = true;
                    groups++;
                    break;
                }
                i = save;
            }
        }
        if (!took) {
            break;
        }
    }
    if (form.requires_groups && groups == 0) {
        return false;
    }
    // the tail group
    if (!form.tail_separators.empty() && i < printed.size()) {
        const size_t save = i;
        bool took = false;
        for (const std::string & sep : form.tail_separators) {
            if (printed.compare(i, sep.size(), sep) == 0) {
                i += sep.size();
                const int n = extraction_count_digits(printed, i, form.tail_digits > 0 ? form.tail_digits : -1);
                const bool ok = form.tail_digits > 0
                        ? (n == form.tail_digits && (i >= printed.size() || printed[i] < '0' || printed[i] > '9'))
                        : (n > 0);
                if (ok) {
                    took = true;
                    break;
                }
                i = save;
            }
        }
        if (!took) {
            if (form.tail_required) {
                return false;
            }
            i = save;
        }
    }
    // the optional decimal part
    if (i < printed.size() && printed.compare(i, form.mark.size(), form.mark) == 0) {
        i += form.mark.size();
        if (extraction_count_digits(printed, i, -1) == 0) {
            return false;
        }
    }
    return i == printed.size();
}

// any alternative of a reading fullmatches the printed number
static bool extraction_reading_match(const std::string & printed, const extraction_reading & reading) {
    for (const extraction_form & form : reading.forms) {
        if (extraction_form_match(printed, form)) {
            return true;
        }
    }
    return false;
}

// the values of a printed number under the readings, the reference numeral_values()
static std::vector<double> extraction_numeral_values(const std::string & printed, const std::optional<std::string> & convention) {
    std::vector<double> values;
    const auto & readings = extraction_readings();
    const bool both = convention && extraction_reading_match(printed, readings[0]) && extraction_reading_match(printed, readings[1]);
    for (size_t index = 0; index < readings.size(); index++) {
        // one of the two ambiguous readings is skipped when the convention is known
        if (both && index == (size_t)(*convention == "us" ? 0 : 1)) {
            continue;
        }
        if (!extraction_reading_match(printed, readings[index])) {
            continue;
        }
        // the separators removed, the mark becomes the point
        std::string plain;
        for (size_t i = 0; i < printed.size();) {
            bool removed = false;
            for (const std::string & sep : readings[index].separators) {
                if (printed.compare(i, sep.size(), sep) == 0) {
                    i += sep.size();
                    removed = true;
                    break;
                }
            }
            if (removed) {
                continue;
            }
            if (printed.compare(i, readings[index].mark.size(), readings[index].mark) == 0) {
                plain += '.';
                i += readings[index].mark.size();
                continue;
            }
            plain += printed[i++];
        }
        char * end = nullptr;
        const double value = std::strtod(plain.c_str(), &end);
        if (end == plain.c_str() || *end != '\0') {
            continue; // the reference raises ArithmeticError on a malformed number
        }
        if (std::find(values.begin(), values.end(), value) == values.end()) {
            values.push_back(value);
        }
    }
    return values;
}

// the reference numeral_convention(): stated, then shown, then the language
static std::optional<std::string> extraction_numeral_convention(const std::string & text) {
    static const std::regex stated_eu("european (?:number )?(?:notation|format)|(?:dot|period|point)s? (?:separates?|for|marks?) (?:the )?thousands|comma (?:separates?|for|marks?|as) (?:the )?decimal|comma decimals?|decimal comma|dot thousands|1\\.234,56|1 234,56", std::regex::icase);
    static const std::regex stated_us("comma (?:separates?|for|marks?) (?:the )?thousands|(?:dot|period|point) (?:separates?|for|marks?|as) (?:the )?decimal|comma thousands|dot decimals?|1,234\\.56", std::regex::icase);
    std::vector<std::string> stated;
    if (std::regex_search(text, stated_eu)) {
        stated.push_back("eu");
    }
    if (std::regex_search(text, stated_us)) {
        stated.push_back("us");
    }
    if (stated.size() == 1) {
        return stated[0];
    }
    std::vector<std::string> shown;
    std::vector<std::pair<size_t, size_t>> runs;
    extraction_numeral_runs(text, runs);
    for (const auto & run : runs) {
        const std::string printed = text.substr(run.first, run.second - run.first);
        if (printed.find(',') == std::string::npos && printed.find('.') == std::string::npos) {
            continue;
        }
        const bool us = extraction_reading_match(printed, extraction_readings()[0]);
        const bool eu = extraction_reading_match(printed, extraction_readings()[1]);
        if (us != eu) {
            shown.push_back(us ? "us" : "eu");
        }
    }
    if (shown.size() >= 2 && std::all_of(shown.begin() + 1, shown.end(), [&](const std::string & s) { return s == shown[0]; })) {
        return shown[0];
    }
    static const std::regex language("\\b(?:Rechnung|Gesamtbetrag|Betrag|Lieferschein|Factuur|Bedrag|Totaal|Pakbon|Fattura|Importo|Totale|Fatura|Nota fiscal|Factura|Importe|Albarán|Facture|Montant)\\b");
    static const std::regex language_us("\\b(?:México|Mexico|MXN|CFDI|RFC)\\b");
    if (shown.empty() && std::regex_search(text, language) && !std::regex_search(text, language_us)) {
        return "eu";
    }
    return std::nullopt;
}

// the scale word after a numeral run, the reference NUMERAL_SCALE
static std::optional<int> extraction_scale_at(const std::string & text, size_t i, size_t & scale_end) {
    // an optional separating space
    static const std::vector<std::string> spaces = { " ", "\xc2\xa0", "\xe2\x80\xaf", "\xe2\x80\x89", "\xe2\x80\x87" };
    for (const std::string & sp : spaces) {
        if (text.compare(i, sp.size(), sp) == 0) {
            i += sp.size();
            break;
        }
    }
    std::optional<int> exponent;
    for (const auto & word : extraction_scale_words()) {
        if (text.compare(i, word.first.size(), word.first) == 0) {
            exponent = word.second;
            i += word.first.size();
            break;
        }
    }
    if (!exponent) {
        // the single letters k, K, M, B
        static const std::pair<const char *, int> letters[] = { { "k", 3 }, { "K", 3 }, { "M", 6 }, { "B", 9 } };
        for (const auto & letter : letters) {
            if (text.compare(i, 1, letter.first) == 0) {
                exponent = letter.second;
                i += 1;
                break;
            }
        }
    }
    if (!exponent) {
        return std::nullopt;
    }
    // (?![^\W\d_]): no letter may follow (the reference reads Unicode letters, every non-ASCII
    // code point counts as one here, a deviation on the non-ASCII symbols)
    if (i < text.size()) {
        const unsigned char c = static_cast<unsigned char>(text[i]);
        if ((c < 0x80 && std::isalpha(c) != 0) || c >= 0x80) {
            return std::nullopt;
        }
    }
    scale_end = i;
    return exponent;
}

struct extraction_numeral {
    std::vector<double> values;
    size_t start; // byte offsets
    size_t end;
    bool   whole; // the longest candidate of its start
};

// the reference _numeral_candidates(): every candidate reading of every numeral run
static std::vector<extraction_numeral> extraction_numeral_candidates(const std::string & text) {
    std::vector<extraction_numeral> found;
    if (text.empty()) {
        return found;
    }
    const std::optional<std::string> convention = extraction_numeral_convention(text);

    std::vector<std::pair<size_t, size_t>> runs;
    extraction_numeral_runs(text, runs);
    for (const auto & run : runs) {
        const size_t begin  = run.first;
        const size_t finish = run.second;

        // the cuts: the separators strictly inside the run
        std::vector<size_t> cuts;
        std::vector<size_t> starts = { begin };
        for (size_t i = begin + 1; i < finish;) {
            const size_t step = extraction_utf8_step(text, i);
            bool cut = false;
            for (const std::string & sep : EXTRACTION_NUMERAL_SEPARATORS) {
                if (text.compare(i, sep.size(), sep) == 0) {
                    cuts.push_back(i);
                    starts.push_back(i + sep.size());
                    i += sep.size();
                    cut = true;
                    break;
                }
            }
            if (!cut) {
                i = step;
            }
        }
        std::vector<size_t> ends = cuts;
        ends.push_back(finish);

        // the scale word right after the run
        size_t        scale_end = 0;
        const std::optional<int> exponent = extraction_scale_at(text, finish, scale_end);

        struct item {
            std::vector<double> values;
            size_t start;
            size_t end;
        };
        std::vector<item> run_found;
        for (size_t start : starts) {
            for (size_t ei = std::lower_bound(ends.begin(), ends.end(), start + 1) - ends.begin(); ei < ends.size(); ei++) {
                const size_t end = ends[ei];
                if (end - start > CLAIRIC_NUMERAL_SPAN) {
                    break;
                }
                std::vector<double> values = extraction_numeral_values(text.substr(start, end - start), convention);
                if (values.empty()) {
                    continue;
                }
                if (end == finish && exponent) {
                    // the scaled values first, then the ones the scaling did not produce
                    std::vector<double> scaled;
                    for (const double value : values) {
                        scaled.push_back(value * std::pow(10.0, double(*exponent)));
                    }
                    std::vector<double> merged = scaled;
                    for (const double value : values) {
                        if (std::find(scaled.begin(), scaled.end(), value) == scaled.end()) {
                            merged.push_back(value);
                        }
                    }
                    run_found.push_back({ std::move(merged), start, scale_end });
                } else {
                    run_found.push_back({ std::move(values), start, end });
                }
            }
        }

        // the longest end per start
        std::vector<std::pair<size_t, size_t>> by_start;
        for (const auto & it : run_found) {
            bool known = false;
            for (auto & entry : by_start) {
                if (entry.first == it.start) {
                    if (it.end > entry.second) {
                        entry.second = it.end;
                    }
                    known = true;
                    break;
                }
            }
            if (!known) {
                by_start.emplace_back(it.start, it.end);
            }
        }

        // the chain of the longest candidates, from the start of the run
        std::vector<std::pair<size_t, size_t>> whole;
        size_t position = begin;
        while (true) {
            size_t        longest_end = 0;
            bool          has         = false;
            for (const auto & entry : by_start) {
                if (entry.first == position) {
                    longest_end = entry.second;
                    has         = true;
                    break;
                }
            }
            const size_t following = std::lower_bound(starts.begin(), starts.end(), has ? longest_end : position + 1) - starts.begin();
            if (has) {
                whole.emplace_back(position, longest_end);
            }
            if (following >= starts.size()) {
                break;
            }
            position = starts[following];
        }

        for (const auto & it : run_found) {
            const bool is_whole = std::find(whole.begin(), whole.end(), std::make_pair(it.start, it.end)) != whole.end();
            found.push_back({ it.values, it.start, it.end, is_whole });
        }
    }
    std::sort(found.begin(), found.end(), [](const extraction_numeral & a, const extraction_numeral & b) {
        return a.start != b.start ? a.start < b.start : a.end > b.end;
    });
    return found;
}

// half up quantization of a positive magnitude, the reference quantize(ROUND_HALF_UP)
static double extraction_quantize_half_up(double magnitude, int decimals) {
    const long double scale = std::pow(10.0L, static_cast<long double>(decimals));
    const long double q     = static_cast<long double>(magnitude) * scale;
    return double(std::floorl(q + 0.5L) / scale);
}

// one printed numeral as a value, None when the exponent class of the model disagrees with it
static std::optional<json> extraction_number_from_numeral(double magnitude, const float * row, bool proc, const json & spec, bool check_exponent) {
    if (check_exponent) {
        int cls = 0;
        if (magnitude != 0.0) {
            if (!std::isfinite(magnitude)) {
                return std::nullopt;
            }
            const std::string text = string_format("%.11e", std::fabs(magnitude));
            const int power = std::atoi(text.c_str() + text.find('e') + 1);
            if (power < EXTRACT_MIN_EXPONENT || power > EXTRACT_MAX_EXPONENT) {
                return std::nullopt;
            }
            cls = power - EXTRACT_MIN_EXPONENT + 1;
        }
        const float * exponent = proc ? row + LLAMA_EXTRACT_ROW_PROC_EXPONENT : row + LLAMA_EXTRACT_ROW_EXPONENT;
        if (extraction_argmax(exponent, EXTRACT_N_EXPONENT) != cls) {
            return std::nullopt;
        }
    }

    const int decimals = extraction_decimals(spec);
    if (decimals >= 0) {
        magnitude = extraction_quantize_half_up(magnitude, decimals);
    }
    if (magnitude == 0.0) {
        return json(0);
    }
    const float * signs = proc ? row + LLAMA_EXTRACT_ROW_PROC_SIGNS : row + LLAMA_EXTRACT_ROW_SIGNS;
    if (extraction_argmax(signs, 2) != 0) {
        magnitude = -magnitude;
    }
    const bool integral = magnitude == std::trunc(magnitude) && std::fabs(magnitude) < 9007199254740992.0;
    if (decimals == 0 || integral) {
        return json((long long) magnitude);
    }
    return magnitude;
}

// the reference number_from_numerals(): the values of the printed candidates that the model
// agrees with, the one closest to the readout
static std::optional<json> extraction_number_from_numerals(
        const std::vector<double> & values, const float * row, bool proc, const json & spec,
        double readout, bool confident) {
    std::vector<json> agreeing;
    for (const double magnitude : values) {
        if (auto value = extraction_number_from_numeral(magnitude, row, proc, spec, true)) {
            agreeing.push_back(*value);
        }
    }
    if (agreeing.empty() && confident && !values.empty()) {
        // the numeral closest in magnitude to the readout, without the exponent check
        std::optional<double> best_dist;
        size_t best_i = 0;
        for (size_t i = 0; i < values.size(); i++) {
            double dist = 0.0;
            if (readout != 0.0 && values[i] != 0.0) {
                dist = std::fabs(std::log10(std::fabs(values[i])) - std::log10(std::fabs(readout)));
            }
            if (!best_dist || dist < *best_dist) {
                best_dist = dist;
                best_i   = i;
            }
        }
        if (auto value = extraction_number_from_numeral(values[best_i], row, proc, spec, false)) {
            agreeing.push_back(*value);
        }
    }
    if (agreeing.empty()) {
        return std::nullopt;
    }
    // the value closest to the readout, the first one wins a tie
    size_t index = 0;
    double best  = -1.0;
    for (size_t i = 0; i < agreeing.size(); i++) {
        const double dist = std::fabs(agreeing[i].get<double>() - readout);
        if (best < 0.0 || dist < best) {
            best  = dist;
            index = i;
        }
    }
    return agreeing[index];
}

// the reference rescaled(): the same significant digits at another magnitude
static bool extraction_rescaled(double readout, double copied) {
    auto normalized = [](double x, std::string & digits, int & exponent) -> bool {
        if (!std::isfinite(x) || x == 0.0) {
            return false;
        }
        char buf[64];
        const auto res = std::to_chars(buf, buf + sizeof(buf), std::fabs(x));
        std::string text(buf, res.ptr);
        const size_t e = text.find('e');
        std::string mantissa = e == std::string::npos ? text : text.substr(0, e);
        exponent = e == std::string::npos ? 0 : std::atoi(text.c_str() + e + 1);
        const size_t point = mantissa.find('.');
        if (point != std::string::npos) {
            exponent -= int(mantissa.size() - point - 1);
            mantissa.erase(point, 1);
        }
        for (const char c : mantissa) {
            if (c >= '0' && c <= '9') {
                digits += c;
            }
        }
        const size_t lead = digits.find_first_not_of('0');
        if (lead == std::string::npos) {
            return false;
        }
        digits = digits.substr(lead);
        while (digits.size() > 1 && digits.back() == '0') {
            digits.pop_back();
            exponent++;
        }
        return true;
    };
    std::string first_digits, second_digits;
    int first_exp = 0, second_exp = 0;
    if (!normalized(readout, first_digits, first_exp) || !normalized(copied, second_digits, second_exp)) {
        return false;
    }
    if (first_digits == second_digits && first_exp == second_exp) {
        return false; // the same value
    }
    return first_digits == second_digits;
}

struct extraction_copied {
    json    value;
    double  confidence;
    int64_t start; // the byte offsets of the printed number in the state
    int64_t end;
};

// the reference copied_number(): the printed number the copy pointer landed on
static std::optional<extraction_copied> extraction_copied_number(
        const std::string & text,
        const std::vector<std::pair<size_t, size_t>> & offsets, // the character offsets of the state tokens
        const float * row, bool proc,
        const json & spec,
        double readout) {
    if (text.empty() || offsets.empty()) {
        return std::nullopt;
    }
    // the reference kill switch: SZ_DISABLE_NUMBER_COPY=1 skips the copy entirely
    static const bool disable_copy = [] {
        const char * env = std::getenv("SZ_DISABLE_NUMBER_COPY");
        return env != nullptr && std::string(env) == "1";
    }();
    if (disable_copy) {
        return std::nullopt;
    }
    const double gate = extraction_sigmoid(double(row[proc ? int(LLAMA_EXTRACT_ROW_PROC_COPY_GATE) : int(LLAMA_EXTRACT_ROW_COPY_GATE)]));
    if (gate < 0.5) {
        return std::nullopt;
    }
    const int64_t best        = int64_t(row[proc ? int(LLAMA_EXTRACT_ROW_PROC_COPY_BEST) : int(LLAMA_EXTRACT_ROW_COPY_BEST)]);
    const double  probability = double(row[proc ? int(LLAMA_EXTRACT_ROW_PROC_COPY_PROB) : int(LLAMA_EXTRACT_ROW_COPY_PROB)]);

    const int64_t start_token = best / LLAMA_EXTRACT_SPAN_WIDTH;
    const int64_t length      = best % LLAMA_EXTRACT_SPAN_WIDTH;
    if (start_token >= (int64_t) offsets.size()) {
        return std::nullopt;
    }
    const int64_t last = std::min(start_token + length, (int64_t) offsets.size() - 1);

    size_t char_start = offsets[start_token].first;
    size_t char_end   = offsets[last].second;
    while (char_start < char_end && !extraction_is_alnum(text, char_start)) {
        char_start = extraction_utf8_step(text, char_start);
    }

    const std::vector<extraction_numeral> found = extraction_numeral_candidates(text);

    // the candidates that overlap the span
    std::vector<const extraction_numeral *> around;
    for (const auto & numeral : found) {
        if (numeral.start < char_end && numeral.end > char_start) {
            around.push_back(&numeral);
        }
    }
    if (around.empty()) {
        return std::nullopt;
    }

    // the nearest one to the span, the longest wins a tie
    const extraction_numeral * nearest = around[0];
    for (const auto * numeral : around) {
        const size_t dist = std::abs((long) numeral->start - (long) char_start) + std::abs((long) numeral->end - (long) char_end);
        const size_t best_d = std::abs((long) nearest->start - (long) char_start) + std::abs((long) nearest->end - (long) char_end);
        if (dist < best_d || (dist == best_d && numeral->end - numeral->start > nearest->end - nearest->start)) {
            nearest = numeral;
        }
    }

    // the whole candidates that enclose the span and are longer than the nearest
    std::vector<const extraction_numeral *> whole;
    for (const auto & numeral : found) {
        if (numeral.whole && numeral.start <= char_start && numeral.end >= char_end
                && numeral.end - numeral.start > nearest->end - nearest->start) {
            whole.push_back(&numeral);
        }
    }

    std::vector<const extraction_numeral *> choices;
    if (!whole.empty()) {
        choices.push_back(whole[0]);
    }
    choices.push_back(nearest);

    if (gate * probability < CLAIRIC_COPY_MIN_CONFIDENCE) {
        return std::nullopt;
    }
    const bool sure = gate >= CLAIRIC_COPY_CONFIDENT;
    const std::optional<std::string> convention = extraction_numeral_convention(text);

    std::optional<json> value;
    int64_t numeral_start = (int64_t) nearest->start;
    int64_t numeral_end   = (int64_t) nearest->end;
    for (const auto * choice : choices) {
        // the printed number: up to the end of the numeral run at the start
        size_t run_end = 0;
        const std::string printed = extraction_numeral_run_at(text, choice->start, run_end)
                ? text.substr(choice->start, std::min(choice->end, run_end) - choice->start)
                : std::string();
        // settled: the convention is known and the printed number reads two ways
        const bool settled = convention && extraction_numeral_values(printed, std::nullopt).size() > 1;
        const bool enclosing = !whole.empty() && choice == whole[0];
        value = extraction_number_from_numerals(choice->values, row, proc, spec, readout,
                settled || (sure && enclosing && choice->values.size() == 1));
        if (value) {
            numeral_start = (int64_t) choice->start;
            numeral_end   = (int64_t) choice->end;
            break;
        }
    }
    if (!value && sure) {
        // the reference retries the first choice, confident
        const auto * choice = choices[0];
        numeral_start = (int64_t) choice->start;
        numeral_end   = (int64_t) choice->end;
        value = extraction_number_from_numerals(choice->values, row, proc, spec, readout, true);
    }
    if (!value || extraction_rescaled(readout, value->get<double>())) {
        return std::nullopt;
    }
    return extraction_copied { *value, gate * probability, numeral_start, numeral_end };
}

// the reference numeral_spans(text, value, every=False): the value printed as a whole numeral
static bool extraction_value_printed_verbatim(const std::string & text, double value) {
    const double target = std::fabs(value);
    for (const auto & numeral : extraction_numeral_candidates(text)) {
        if (numeral.whole && std::find(numeral.values.begin(), numeral.values.end(), target) != numeral.values.end()) {
            return true;
        }
    }
    return false;
}

json server_extraction_context::format_answers(const server_extraction_request & request, const std::vector<float> & rows, bool & truncated) const {
    truncated = false;

    // the chain-seam domain (server-integration.h "typed head-readout format"):
    // query-keyed typed predictions - one decode per head query, keyed by the
    // query name (scalars and estimates by the field name, list items by
    // "parent.itemN", forecast steps by "parent.N"). The run_chain tail
    // assembles the list parents and collapses the forecast groups
    // (schema.py:62-97, model.py:2984-3001) and the scalar predictions pass
    // through to the wire answers as-is. The list-parent placeholders
    // (row -1) are not read by the head and stay out of the domain; the
    // head-readout truncation never reaches the full-chain response - the
    // tail scans compute it (pin 11).
    json answers = json::object();
    for (const auto & query : request.queries) {
        if (query.row < 0) {
            continue;
        }
        GGML_ASSERT((size_t) (query.row + 1) * LLAMA_EXTRACT_ROW_SIZE <= rows.size());
        const float * row = rows.data() + (size_t) query.row * LLAMA_EXTRACT_ROW_SIZE;
        json res = extraction_decode_query(row, query.spec, !cpu_readout);
        if (!request.include_quantiles && res.contains("quantiles")) {
            res.erase("quantiles");
        }

        // the verbatim number copy (number_pointer) of the number-kind queries: the gate
        // opened and the model readout is not already printed verbatim, the prediction
        // is the printed number the pointer landed on
        // the vocab is required for the token offsets of the copy; a unit-test context
        // without a model has none and keeps the plain readout
        if (extraction_is_number_kind(query.spec.at("type")) && !request.state.empty() && vocab != nullptr) {
            const int gate_at = cpu_readout ? int(LLAMA_EXTRACT_ROW_COPY_GATE) : int(LLAMA_EXTRACT_ROW_PROC_COPY_GATE);
            if (extraction_sigmoid(double(row[gate_at])) >= 0.5) {
                // the character offsets of the state tokens, the pointer lands on one of them
                const std::vector<llama_token> tokens = common_tokenize(vocab, request.state, false, false);
                std::vector<std::pair<size_t, size_t>> offsets;
                offsets.reserve(tokens.size() + 1);
                size_t position = 0;
                for (const llama_token token : tokens) {
                    const std::string piece = common_detokenize(vocab, { token }, true);
                    offsets.emplace_back(position, position + piece.size());
                    position += piece.size();
                }

                std::optional<extraction_copied> copied;
                if (res.contains("guess") && res.at("guess").is_number()) {
                    const double readout = res.at("guess").get<double>();
                    copied = extraction_copied_number(request.state, offsets, row, !cpu_readout, query.spec, readout);
                    // the veto: the model readout is already printed verbatim in the state
                    static const bool veto = [] {
                        const char * env = std::getenv("PALADIN_EXTRACT_NUMBER_COPY_VETO");
                        return env == nullptr || std::atoi(env) != 0;
                    }();
                    if (copied && veto && extraction_value_printed_verbatim(request.state, readout)) {
                        copied = std::nullopt;
                    }
                }
                if (copied) {
                    res["guess"]      = copied->value;
                    res["confidence"] = copied->confidence;
                    if (!res.contains("value") || !res.at("value").is_null()) {
                        res["value"] = copied->value;
                    }
                    res["source"] = "input";
                    res["span"]   = json::array({ copied->start, copied->end });
                }
            }
        }

        answers[query.name] = std::move(res);
    }
    return answers;
}
