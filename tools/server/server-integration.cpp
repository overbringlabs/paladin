// GEN-5 S2c: the planning half of the text-only /v1/extraction chain —
// server_integration::plan_request (server-integration.h:53-92) plus the
// expand_request port (backend.py:72-209) it is built on. Pure, HTTP-thread:
// no llama context, no model pass; the extraction context supplies the
// template render, the raw tokenize and the vocab-id resolution
// (server-extraction.h:74-81, the entries built for this step).
//
// Reference map (the Python oracle in /tmp/clairic-ref/clairic_runtime/):
// - expand_request (backend.py:72-209): the record port below. The reference
//   runs contracts.validate_public_fields + zs.validate_reference_date inside
//   expand_request; parse_request already ran both over the same body
//   (server-extraction.cpp:1290-1524, S2a), so they are not repeated.
// - the encode()-level record keys (backend.py:524, 782-798, 1293-1367):
//   _list_source_bounds, _ar_tasks, _ar_source(s), _ar_constraints,
//   _receipt_sum_fields. _cache_salt / _ar_task_salts / _ar_prefix /
//   _ar_group_prefixes are image-cache or token-prefix artifacts with no
//   consumer on the text-only path (the runner's unguarded _cache_salt read
//   has no port either, server-extraction-generative.cpp:614); the INT-1
//   media path attaches none of them either - the GEN-5 decode layer that
//   landed consumes no salt (a recorded deviation).
// - clairic-flash model constants (backend.py:400-418): DATE_ROLE_GUIDANCE =
//   True, SOURCE_ROW_ELIGIBILITY = False, LOCAL_SOURCE_SCOPE = True,
//   FINANCIAL_FEE_GUIDANCE = False, FINANCIAL_SERVICE_GUIDANCE = True,
//   LITERAL_IMAGE_PAYMENT_ROWS = False, EXPLICIT_TEMPORAL_READS = True,
//   COMPACT_LIST_PROMPTS = True (server-extraction-generative.h:96-98).
//   zs = schema.py (backend.py:51).
//
// Missing-dependency ports (the S2c write-set; each cites its reference):
// - si_expand_forecasts   schema.py:182-222 (+ forecast_instructions :176-179)
// - si_financial_scope_prepare  financial_scope.py:1-94
// - si_list_query_budget  lists.py:17-49
// - EVIDENCE_CONSTRUCTION schema.py:11; MAX_LIST_ITEMS schema.py:17 (the
//   committed shared constant image_rows_max_list_items, server-image-rows.h:115)
//
// Tokenization placement (the S1 verdict defers it to S2/S6, plan file
// "Steps" intro): the HTTP thread at plan time. The AR task ids land in
// record._ar_tasks exactly where the reference's encode() puts them
// (backend.py:742-761, 782), and the two admission facts are the head-only
// ENCODE-guard numbers (server-context.cpp:4079-4092 checks exactly these:
// task.n_tokens() vs n_ubatch, span_types.size() vs EXTRACT_MAX_POOL_SPANS);
// the head-only handler already tokenizes on the HTTP thread
// (server-context.cpp:6148-6156), so the chain adds no new thread cost.

#include "server-integration.h"

#include "server-extraction.h"
#include "server-extraction-media.h"  // INT-1 S3a: prepare/grids/tails/variants (the media engine)
#include "server-media-decode.h"  // lever B1: media_prompt (pad token) for the shared-prefix walk
#include "server-grounding.h"
#include "server-identifier-spelling.h"  // INT-1 S3a2: transform-chain legs + normalize stamp
#include "server-image-financial-lines.h"  // ifl_assemble (the S5 tail)
#include "server-image-focus.h"  // INT-1 S3a: preserve_scalar_fields (backend.py:480-484)
#include "server-image-identifier.h"   // S3c: iir_prepare (the dispatch)
#include "server-image-party-names.h"  // S3c: ipn_fields/ipn_views (the party orchestration)
#include "server-pdf-number-focus.h"   // S3c: pnf_prepare (the dispatch)
#include "server-image-rows.h"  // json_value_truthy, image_rows_max_list_items
#include "server-image-ragged-rows.h"  // irr_assemble (the S5 tail)
#include "server-image-table-rows.h"   // itr_assemble (the S5 tail)
#include "server-printed-numbers.h"
#include "server-printed-temporal.h"
#include "server-receipt-totals.h"
#include "server-source-dates.h"
#include "server-source-rows.h"
#include "server-table-rows.h"
#include "server-unicode-classes.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <map>
#include <regex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using unicode_classes::uc_digit;
using unicode_classes::uc_nd_value;
using unicode_classes::uc_space;
using unicode_classes::uc_word;

namespace {

// The record-side schema constants (schema.py, zs).
const char * const si_evidence_construction = "evidence-v1";  // schema.py:11
constexpr int64_t si_max_forecast_horizon = 64;               // schema.py:23
constexpr int si_list_item_name_max = 64;                     // schema.py:33-36 (inside the port)

// FORECAST_INTERVALS (schema.py:24-33).
const char * const si_forecast_intervals[] = {
    "step", "minute", "hour", "day", "week", "month", "quarter", "year",
};

// The date-role guidance sentence (backend.py:99); the same string the
// head-side queries carry (EXTRACT_DATE_ROLE, server-extraction.cpp:34 -
// file-local there, transcribed here per the per-module constant precedent).
const char * const si_date_role_guidance =
    "Follow field instructions. Match the requested date role; null if unavailable.";

// financial_scope.py:4-6, verbatim.
const char * const si_tax_instruction =
    " A separately printed tax row is present even when its amount is zero or negative, "
    "including a tax refund. Copy every matching printed tax row. Do not return null or end "
    "the list while a matching printed tax row remains.";
const char * const si_fee_instruction =
    " A separately printed fee or surcharge row is present even when its amount is zero or negative, "
    "including a fee refund. Copy every matching printed fee or surcharge row. Do not return null or end "
    "the list while a matching printed fee or surcharge row remains.";
const char * const si_service_instruction =
    " Use the row's own printed label. Include an ordinary billed product or service charge. "
    "Exclude a row whose own label identifies it as a separately printed tax, fee, surcharge, "
    "subtotal, total or payment. A neighboring fee or tax does not exclude an otherwise eligible "
    "service row.";

// Pointer read mirroring server-executor.cpp:27-32 (missing key or non-object
// -> nullptr; the reference's .get() domain).
const json * si_jget(const json & obj, const std::string & key) {
    if (!obj.is_object() || !obj.contains(key)) {
        return nullptr;
    }
    return &obj.at(key);
}

// Decode one UTF-8 sequence at pos; advances pos past it. Invalid bytes pass
// through as single-byte codepoints (server-printed-numbers.cpp:58-82, the
// house lenient decode; subjects are JSON strings and instruction free text).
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

// Byte position where the sequence containing idx-1 ends backward-safely
// (server-printed-numbers.cpp:84-92).
size_t si_utf8_seq_start(const std::string & s, size_t idx) {
    size_t start = idx - 1;
    while (start > 0 && (static_cast<unsigned char>(s[start]) & 0xc0) == 0x80) {
        start--;
    }
    return start;
}

// \w membership word-boundary checks over original codepoints
// (server-printed-numbers.cpp:150-168: the hand-written scanners run on
// ORIGINAL bytes because normalization erases the \n triggers).
bool si_word_boundary_before(const std::string & s, size_t i) {
    if (i == 0) {
        return true;
    }
    size_t p = si_utf8_seq_start(s, i);
    return !uc_word(si_utf8_next(s, p));
}

bool si_word_boundary_after(const std::string & s, size_t i) {
    if (i >= s.size()) {
        return true;
    }
    size_t p = i;
    return !uc_word(si_utf8_next(s, p));
}

// The regex-subject normalization (server-printed-temporal.cpp:179-233, the
// shared mapping over the generated utility): whitespace -> ' ', Nd -> ASCII
// digit, \w -> 'a', the three currencies -> '$', everything else -> '#'. One
// byte per input codepoint, so a normalized byte index IS the Python
// character index; std::regex's ASCII classes then agree with Python's
// Unicode classes on the original text (word stays word, non-word stays
// non-word - the SPURIOUS \b class retired with the normalization, resume#4
// ruling (a)). Patterns that depend on a specific whitespace character
// (\n inside a class or a split trigger) do NOT run on the normalized copy;
// they use the hand-written scanners below.
std::string si_regex_normalize(const std::string & s) {
    std::string out;
    out.reserve(s.size());
    size_t pos = 0;
    while (pos < s.size()) {
        const unsigned char c0 = static_cast<unsigned char>(s[pos]);
        uint32_t cp = c0;
        size_t len = 1;
        if ((c0 & 0xe0) == 0xc0) { cp = c0 & 0x1f; len = 2; }
        else if ((c0 & 0xf0) == 0xe0) { cp = c0 & 0x0f; len = 3; }
        else if ((c0 & 0xf8) == 0xf0) { cp = c0 & 0x07; len = 4; }
        if (pos + len > s.size()) {
            out += static_cast<char>(c0);
            ++pos;
            continue;
        }
        for (size_t k = 1; k < len; ++k) {
            cp = (cp << 6) | (static_cast<unsigned char>(s[pos + k]) & 0x3f);
        }
        pos += len;
        if (uc_space(cp)) {
            out += ' ';
        } else if (cp < 0x80) {
            out += static_cast<char>(cp);
        } else if (uc_digit(cp)) {
            out += static_cast<char>('0' + uc_nd_value(cp));
        } else if (uc_word(cp)) {
            out += 'a';
        } else if (cp == 0x00a3 || cp == 0x00a5 || cp == 0x20ac) {
            out += '$';
        } else {
            out += '#';
        }
    }
    return out;
}

// re.match semantics: anchored at position 0, no end anchor.
bool si_regex_match(const std::string & s, const std::regex & re) {
    std::smatch m;
    if (!std::regex_search(s, m, re)) {
        return false;
    }
    return m.position(0) == 0;
}

// The hand-written "[.\n]|\bExclude\b" split scanner over the ORIGINAL bytes
// (server-printed-numbers.cpp:358-384, the same pattern financial_scope.py:47
// splits on): '.' and '\n' are ASCII and can never be UTF-8 continuation
// bytes; Exclude is matched case-insensitively (the ASCII tolower fold, the
// pn precedent) with py-word-boundary checks decoded per codepoint. Returns
// the byte position of the first trigger (npos when none) - re.split
// (maxsplit=1)[0] is the prefix before it.
size_t si_split_first(const std::string & s) {
    static const char word[] = "Exclude";
    for (size_t i = 0; i < s.size(); ++i) {
        const char c = s[i];
        if (c == '.' || c == '\n') {
            return i;
        }
        if (c != 'E' && c != 'e') {
            continue;
        }
        bool ok = i + 7 <= s.size();
        for (size_t k = 0; ok && k < 7; ++k) {
            ok = std::tolower(static_cast<unsigned char>(s[i + k])) ==
                 std::tolower(static_cast<unsigned char>(word[k]));
        }
        if (ok && si_word_boundary_before(s, i) && si_word_boundary_after(s, i + 7)) {
            return i;
        }
    }
    return std::string::npos;
}

// \bExclude\b[^.\n]*\b(?:fees?|surcharges?)\b (IGNORECASE) over the ORIGINAL
// instructions (financial_scope.py:88-91 - the one financial_scope pattern
// that runs on the full instructions, so the \n trigger of [^.\n] must
// survive; normalization cannot serve it). Byte scan: the ASCII literals and
// the '.' / '\n' gap stops can never land inside a multi-byte sequence; the
// word boundaries decode per codepoint.
bool si_exclude_fees_search(const std::string & s) {
    static const char word[] = "Exclude";
    for (size_t i = 0; i + 7 <= s.size(); ++i) {
        bool ok = true;
        for (size_t k = 0; ok && k < 7; ++k) {
            ok = std::tolower(static_cast<unsigned char>(s[i + k])) ==
                 std::tolower(static_cast<unsigned char>(word[k]));
        }
        if (!ok || !si_word_boundary_before(s, i) || !si_word_boundary_after(s, i + 7)) {
            continue;
        }
        // the gap: up to the next '.' or '\n'
        for (size_t j = i + 7; j < s.size(); ++j) {
            const char c = s[j];
            if (c == '.' || c == '\n') {
                break;
            }
            // fees? | surcharges? at j, word-bounded, case-insensitive. The
            // alternation order is the regex's: the longer form first.
            static const char * cands[] = { "surcharges", "surcharge", "fees", "fee" };
            for (const char * cand : cands) {
                const size_t len = std::strlen(cand);
                if (j + len > s.size()) {
                    continue;
                }
                bool hit = true;
                for (size_t k = 0; hit && k < len; ++k) {
                    hit = std::tolower(static_cast<unsigned char>(s[j + k])) ==
                          std::tolower(static_cast<unsigned char>(cand[k]));
                }
                if (hit && si_word_boundary_before(s, j) && si_word_boundary_after(s, j + len)) {
                    return true;
                }
            }
        }
    }
    return false;
}

// financial_scope.prepare (financial_scope.py:9-94). The has_media early
// return (financial_scope.py:17-18) fires from INT-1 on: a media request
// skips the tax/fee/service overwrites entirely. fee_guidance /
// service_guidance are the clairic-flash constants (backend.py:407-408:
// False / True) - the fee branch stays inert, the service branch is live.
json si_financial_scope_prepare(const json & fields, bool has_media,
                                bool fee_guidance, bool service_guidance) {
    // financial_scope.py:17-18: media requests return the fields untouched.
    if (has_media) {
        return fields;
    }
    // financial_scope.py:19: result = dict(fields), so every field survives;
    // only the tax/fee/service-matched lists are overwritten below (audit F1).
    json result = fields;
    for (auto e : fields.items()) {
        const json & spec = e.v;
        // the guard chain (financial_scope.py:22-31), short-circuit order.
        // A non-object spec is out of domain (contracts.py:37-40 rejects it
        // before the record exists); it skips here like the reference's
        // AttributeError never reaches.
        if (!spec.is_object()) {
            continue;
        }
        const json * item_p = si_jget(spec, "items");
        const json * instructions_p = si_jget(spec, "instructions");
        const std::string instructions =
            instructions_p != nullptr && instructions_p->is_string()
                ? instructions_p->get<std::string>()
                : std::string();
        if (!spec.contains("type") || !spec.at("type").is_string() ||
                spec.at("type").get<std::string>() != "list" ||
                item_p == nullptr || !item_p->is_object() ||
                !item_p->contains("type") || !item_p->at("type").is_string() ||
                item_p->at("type").get<std::string>() != "object" ||
                (spec.contains("instructions") && !instructions_p->is_string()) ||
                !item_p->contains("properties") || !item_p->at("properties").is_object()) {
            continue;
        }
        const json & item = *item_p;
        const json & props = item.at("properties");
        if (props.size() != 2) {
            continue;
        }
        // exactly one number child + exactly one text child, all dict
        // (financial_scope.py:33-40); child.get("type") == "number" never
        // matches a non-str type.
        int n_number = 0;
        int n_text = 0;
        bool all_dict = true;
        bool knowledge_child = false;
        for (auto ce : props.items()) {
            if (!ce.v.is_object()) {
                all_dict = false;
                break;
            }
            const std::string ct = ce.v.contains("type") && ce.v.at("type").is_string()
                ? ce.v.at("type").get<std::string>() : std::string();
            if (ct == "number") {
                n_number++;
            } else if (ct == "text") {
                n_text++;
            }
            const json * child_knowledge = si_jget(ce.v, "knowledge");
            if (child_knowledge != nullptr && json_value_truthy(*child_knowledge)) {
                knowledge_child = true;
            }
        }
        if (!all_dict || n_number != 1 || n_text != 1) {
            continue;
        }
        const json * spec_knowledge = si_jget(spec, "knowledge");
        if ((spec_knowledge != nullptr && json_value_truthy(*spec_knowledge)) || knowledge_child) {
            continue;
        }
        // positive = re.split("[.\n]|\bExclude\b", instructions, maxsplit=1,
        // IGNORECASE)[0] (financial_scope.py:47-49)
        const size_t cut = si_split_first(instructions);
        const std::string positive =
            cut == std::string::npos ? instructions : instructions.substr(0, cut);
        const std::string positive_norm = si_regex_normalize(positive);

        // The pattern classes on `positive` run on the normalized copy: the
        // split guarantees the prefix holds no '.' and no '\n', so the
        // [^.\n] class there is equivalent to "any character" on both sides,
        // and \s/\b/\w agree through the normalization.
        static const std::regex only_tax_re(
            R"re(\s*Only\b[^.\n]*\btax(?:es)?\b[^.\n]*\brows\b)re", std::regex::icase);
        static const std::regex tax_negatives_re(
            R"re(\b(?:fees?|products?|services?|goods|summar\w*|calculat\w*|group\w*)\b)re",
            std::regex::icase);
        static const std::regex only_fees_re(
            R"re(\s*Only\b[^.\n]*\bfees?\b[^.\n]*\brows\b)re", std::regex::icase);
        static const std::regex fee_negatives_re(
            R"re(\b(?:tax(?:es)?|products?|services?|goods|summar\w*|calculat\w*|group\w*|deduplicat\w*|aggregat\w*|combin\w*|normaliz\w*)\b)re",
            std::regex::icase);
        static const std::regex only_billed_re(
            R"re(\s*Only\s+billed\b[^.\n]*\brows\b)re", std::regex::icase);
        static const std::regex goods_re(
            R"re(\b(?:goods|products?|services?)\b)re", std::regex::icase);
        static const std::regex service_negatives_re(
            R"re(\b(?:tax(?:es)?|fees?|surcharges?|summar\w*|calculat\w*|group\w*|deduplicat\w*|aggregat\w*|combin\w*|normaliz\w*)\b)re",
            std::regex::icase);

        json rewritten = spec;  // {**spec, "instructions": ...}
        if (si_regex_match(positive_norm, only_tax_re) &&
                !std::regex_search(positive_norm, tax_negatives_re)) {
            rewritten["instructions"] = instructions + si_tax_instruction;
        } else if (fee_guidance &&
                si_regex_match(positive_norm, only_fees_re) &&
                !std::regex_search(positive_norm, fee_negatives_re)) {
            rewritten["instructions"] = instructions + si_fee_instruction;
        } else if (service_guidance &&
                si_regex_match(positive_norm, only_billed_re) &&
                std::regex_search(positive_norm, goods_re) &&
                !std::regex_search(positive_norm, service_negatives_re) &&
                si_exclude_fees_search(instructions)) {
            rewritten["instructions"] = instructions + si_service_instruction;
        } else {
            continue;
        }
        result[e.k] = std::move(rewritten);
    }
    return result;
}

// forecast_instructions (schema.py:176-179). The head-side steps carry the
// same sentence (server-extraction.cpp:1405-1433); the ASCII std::isspace
// collapse mirrors that landed implementation so the head query and the
// record step can never diverge.
std::string si_forecast_instructions(const std::string & instructions, int64_t step,
                                     const std::string & interval) {
    std::string what;
    bool is_space = true;
    for (const char c : instructions) {
        if (std::isspace(static_cast<unsigned char>(c))) {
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
    const std::string unit = interval == "step" ? "step" : interval;
    return string_format("Forecast %s %lld %s%s after the last observation.",
                         what.c_str(), (long long) step, unit.c_str(),
                         step > 1 ? "s" : "");
}

// zs.expand_forecasts (schema.py:182-222): every forecast replaced by its
// horizon estimate steps; (expanded fields, groups: name -> step names).
// The horizon/interval/collision throws mirror the reference's messages and
// are unreachable via plan_request (parse_request validates the same rules
// first, server-extraction.cpp:1385-1393, 1428-1431); they stay for the
// standalone domain. A non-str interval is out of domain (parse_request's
// get<std::string> throws first); the repr branch documents it.
std::pair<json, json> si_expand_forecasts(const json & fields) {
    json expanded = json::object();
    json groups = json::object();
    for (auto e : fields.items()) {
        const json & spec = e.v;
        const bool is_forecast = spec.is_object() && spec.contains("type") &&
                spec.at("type").is_string() && spec.at("type").get<std::string>() == "forecast";
        if (!is_forecast) {
            expanded[e.k] = spec;
            continue;
        }
        const std::string name = e.k;
        // the horizon gate (schema.py:189-197): a JSON bool is not an int
        const json * horizon_p = si_jget(spec, "horizon");
        if (horizon_p == nullptr || horizon_p->is_boolean() ||
                !horizon_p->is_number_integer()) {
            throw std::invalid_argument("forecast " + name +
                    " needs an integer horizon from 1 to " +
                    std::to_string(si_max_forecast_horizon));
        }
        const int64_t horizon = horizon_p->get<int64_t>();
        if (horizon < 1 || horizon > si_max_forecast_horizon) {
            throw std::invalid_argument("forecast " + name +
                    " needs an integer horizon from 1 to " +
                    std::to_string(si_max_forecast_horizon));
        }
        std::string interval = "step";
        if (spec.contains("interval")) {
            const json & iv = spec.at("interval");
            if (!iv.is_string()) {
                throw std::invalid_argument("forecast " + name +
                        " has an unknown interval (out of domain: parse_request rejects it first)");
            }
            interval = iv.get<std::string>();
        }
        bool known_interval = false;
        for (const char * known : si_forecast_intervals) {
            known_interval = known_interval || interval == known;
        }
        if (!known_interval) {
            throw std::invalid_argument("forecast " + name + " has an unknown interval '" +
                    interval + "'");
        }
        // base: the spec minus type/horizon/interval/instructions
        // (schema.py:201-205)
        json base = json::object();
        for (auto be : spec.items()) {
            if (be.k != "type" && be.k != "horizon" && be.k != "interval" &&
                    be.k != "instructions") {
                base[be.k] = be.v;
            }
        }
        const std::string instructions =
            spec.contains("instructions") && spec.at("instructions").is_string()
                ? spec.at("instructions").get<std::string>()
                : std::string();
        std::vector<std::string> step_names;
        for (int64_t step = 1; step <= horizon; step++) {
            const std::string step_name = name + "." + std::to_string(step);
            if (fields.contains(step_name) || expanded.contains(step_name)) {
                throw std::invalid_argument("forecast " + name + " step " + step_name +
                        " collides with another field");
            }
            json step_spec = json::object();
            step_spec["type"] = "estimate";
            for (auto be : base.items()) {
                step_spec[be.k] = be.v;
            }
            step_spec["instructions"] = si_forecast_instructions(instructions, step, interval);
            expanded[step_name] = std::move(step_spec);
            step_names.push_back(step_name);
        }
        json name_list = json::array();
        for (const std::string & step_name : step_names) {
            name_list.push_back(json(step_name));
        }
        groups[name] = std::move(name_list);
    }
    return { expanded, groups };
}

// ---------------------------------------------------------------------------
// The S5 assembly-tail ports (schema.py / model.py / api.py helpers). The
// run_chain call sites carry the reference line mapping.
// ---------------------------------------------------------------------------

// The reference's dict reads raise KeyError into predict()'s generic
// handler (backend.py:1646-1649 -> ClairInferenceError); the port keeps
// every read loud and local. Field names are FIELD_NAME-validated
// (schema.py:105: ^[A-Za-z_][A-Za-z0-9_.\-]{0,63}$), so the message
// quoting needs no Python repr escaping - the !r of a validated name is
// always 'name'.
const json & si_require(const json & obj, const std::string & key,
                        const char * what) {
    const json * found = si_jget(obj, key);
    if (found == nullptr) {
        throw std::runtime_error(std::string("run_chain: ") + what + " '" +
                                 key + "' missing (reference KeyError)");
    }
    return *found;
}

// list_query_fields (schema.py:41-59): the contiguous scalar child names
// of a list parent, in index order. The rpartition(".item") scan is the
// rfind of the last occurrence; the ordinal gate is isascii+isdigit. An
// ordinal over 18 digits can only reach the contiguity check in the
// reference (the name match requires str(int(ordinal)) == ordinal, i.e.
// no leading zero), so it throws the same ValueError there.
std::vector<std::string> si_list_query_fields(const json & fields,
                                              const std::string & parent) {
    const json * spec_p = si_jget(fields, parent);
    if (spec_p == nullptr) {
        throw std::runtime_error("run_chain: list field '" + parent +
                                 "' missing (reference KeyError)");
    }
    // item_type: spec["items"].get("type") when items is a dict, else the
    // items value itself (schema.py:44-46). spec["items"] is the
    // reference's unguarded read - the contract layer guarantees it for
    // every list (the si_item_spec note).
    const json & items = si_require(*spec_p, "items", "list spec");
    json item_type = json(nullptr);
    if (items.is_object()) {
        const json * type_p = si_jget(items, "type");
        if (type_p != nullptr) {
            item_type = *type_p;
        }
    } else {
        item_type = items;
    }
    // the scan (schema.py:47-56).
    std::map<int, std::string> queries;
    for (const auto & field : fields.items()) {
        const std::string & name = field.k;
        const size_t sep = name.rfind(".item");
        if (sep == std::string::npos) {
            continue;  // rpartition: no separator
        }
        const std::string ordinal = name.substr(sep + 5);
        if (ordinal.empty()) {
            continue;  // "".isdigit() is False
        }
        bool digits = true;
        for (const char c : ordinal) {
            if (c < '0' || c > '9') {
                digits = false;
                break;
            }
        }
        if (!digits) {
            continue;
        }
        if (ordinal.size() > 18) {
            if (ordinal[0] != '0') {
                throw std::invalid_argument(
                        "noncontiguous scalar list queries for '" + parent +
                        "'");
            }
            continue;  // leading zeros: the name can never match
        }
        const int index = static_cast<int>(std::stoll(ordinal));
        if (index <= 0) {
            continue;
        }
        if (name != source_rows_list_item_name(parent, index)) {
            continue;
        }
        // child.get("type") == item_type (schema.py:55): None on either
        // side when the child lacks "type" / the items dict lacks it.
        const json * child_type_p = si_jget(field.v, "type");
        const json child_type =
                child_type_p != nullptr ? *child_type_p : json(nullptr);
        bool equal = false;
        if (child_type.is_null() && item_type.is_null()) {
            equal = true;
        } else if (child_type.is_string() && item_type.is_string()) {
            equal = child_type.get<std::string>() ==
                    item_type.get<std::string>();
        }
        if (equal) {
            queries[index] = name;
        }
    }
    // sorted(queries) == list(range(1, len(queries) + 1)) (schema.py:
    // 57-59): with every key 1..n present among n keys, the set is
    // exactly it (pigeonhole).
    const size_t count = queries.size();
    for (size_t i = 1; i <= count; ++i) {
        if (queries.find(static_cast<int>(i)) == queries.end()) {
            throw std::invalid_argument(
                    "noncontiguous scalar list queries for '" + parent +
                    "'");
        }
    }
    std::vector<std::string> result;
    result.reserve(count);
    for (size_t i = 1; i <= count; ++i) {
        result.push_back(queries[static_cast<int>(i)]);
    }
    return result;
}

// assemble_list_predictions (schema.py:62-97): the list parents assemble
// from their contiguous scalar children. The construction gate returns
// the predictions unchanged; the per-parent accumulation breaks at the
// first null value (the reference's break, schema.py:84-86).
json si_assemble_list_predictions(const json & record,
                                  const json & predictions) {
    // (record.get("_meta") or {}).get("construction") !=
    // EVIDENCE_CONSTRUCTION -> return predictions (schema.py:67-68).
    const json * meta_p = si_jget(record, "_meta");
    const json * construction_p =
            meta_p != nullptr ? si_jget(*meta_p, "construction") : nullptr;
    if (construction_p == nullptr || !construction_p->is_string() ||
            construction_p->get<std::string>() != si_evidence_construction) {
        return predictions;
    }
    const json & fields = record.at("fields");  // KeyError domain (:69)
    json merged = predictions;                   // dict(predictions) (:70)
    for (const auto & field : fields.items()) {
        const json * type_p = si_jget(field.v, "type");  // spec.get("type")
        if (type_p == nullptr || !type_p->is_string() ||
                type_p->get<std::string>() != "list") {
            continue;
        }
        const std::vector<std::string> queries =
                si_list_query_fields(fields, field.k);
        if (queries.empty()) {
            continue;
        }
        json value_list = json::array();
        json confidence_list = json::array();
        std::vector<double> probabilities;
        std::vector<bool> probability_present;
        for (const std::string & name : queries) {
            // predictions.get(name): missing -> the ValueError (:77-80).
            const json * item_p = si_jget(predictions, name);
            const json * value_p = item_p != nullptr ? si_jget(*item_p, "value")
                                                     : nullptr;
            if (item_p == nullptr || value_p == nullptr) {
                throw std::invalid_argument(
                        "missing scalar list prediction for '" + name + "'");
            }
            if (value_p->is_null()) {
                // probabilities.append(item.get("p_null")); break - the
                // appended value is None when the key is missing.
                const json * p_null_p = si_jget(*item_p, "p_null");
                const bool p_null_number =
                        p_null_p != nullptr && p_null_p->is_number();
                probabilities.push_back(p_null_number ? p_null_p->get<double>()
                                                      : 0.0);
                probability_present.push_back(p_null_number);
                break;
            }
            value_list.push_back(*value_p);
            // confidences.append(item.get("confidence")) (:88) - None when
            // the key is missing.
            const json * conf_p = si_jget(*item_p, "confidence");
            confidence_list.push_back(conf_p != nullptr ? *conf_p
                                                        : json(nullptr));
            // (1.0 - item["p_null"]) * item["confidence"] when both keys
            // are present, else None (:89-93). A present-but-non-number
            // value is out of domain (the pass-1 gather pins p_null).
            const json * p_null_p = si_jget(*item_p, "p_null");
            if (p_null_p != nullptr && conf_p != nullptr &&
                    p_null_p->is_number() && conf_p->is_number()) {
                probabilities.push_back(
                        (1.0 - p_null_p->get<double>()) * conf_p->get<double>());
                probability_present.push_back(true);
            } else {
                probabilities.push_back(0.0);
                probability_present.push_back(false);
            }
        }
        json assembled = json::object();
        assembled["value"] = std::move(value_list);
        // if all((value is not None for value in confidences)): (:95-96) -
        // the empty accumulation is vacuously true (the first-item-null
        // break leaves it empty).
        bool confidences_all = true;
        for (const json & conf : confidence_list) {
            if (conf.is_null()) {
                confidences_all = false;
                break;
            }
        }
        if (confidences_all) {
            assembled["confidences"] = confidence_list;
        }
        // if probabilities and all((value is not None ...)): (:97-98) -
        // math.prod over the surviving probabilities.
        bool probabilities_all = !probabilities.empty();
        for (const bool present : probability_present) {
            probabilities_all = probabilities_all && present;
        }
        if (probabilities_all) {
            double product = 1.0;
            for (const double probability : probabilities) {
                product *= probability;
            }
            assembled["confidence"] = product;
        }
        merged[field.k] = std::move(assembled);
    }
    return merged;
}

// merge_forecasts (model.py:2984-3001): the group parents collapse their
// step predictions into per-key lists (value/median/p10/p90); the steps
// ride along verbatim. Insertion order: the non-group predictions first,
// then the groups.
json si_merge_forecasts(const json & predictions, const json & groups) {
    json merged = json::object();
    for (const auto & prediction : predictions.items()) {
        bool in_group = false;
        for (const auto & group : groups.items()) {
            if (!group.v.is_array()) {
                continue;  // out of domain: groups are name -> [step names]
            }
            for (const json & step : group.v) {
                if (step.is_string() &&
                        step.get<std::string>() == prediction.k) {
                    in_group = true;
                    break;
                }
            }
            if (in_group) {
                break;
            }
        }
        if (!in_group) {
            merged[prediction.k] = prediction.v;
        }
    }
    for (const auto & group : groups.items()) {
        if (!group.v.is_array()) {
            continue;
        }
        std::vector<const json *> steps;
        for (const json & step : group.v) {
            const std::string step_name =
                    step.is_string() ? step.get<std::string>() : std::string();
            // predictions[step]: the KeyError domain (:2992).
            const json * step_p = si_jget(predictions, step_name);
            if (step_p == nullptr) {
                throw std::runtime_error("run_chain: forecast step '" +
                                         step_name +
                                         "' missing (reference KeyError)");
            }
            steps.push_back(step_p);
        }
        json collapsed = json::object();
        for (const char * key : {"value", "median", "p10", "p90"}) {
            json column = json::array();
            for (const json * step : steps) {
                column.push_back(si_require(*step, key, "forecast step"));
            }
            collapsed[key] = std::move(column);
        }
        json step_list = json::array();
        for (const json * step : steps) {
            step_list.push_back(*step);
        }
        collapsed["steps"] = std::move(step_list);
        merged[group.k] = std::move(collapsed);
    }
    return merged;
}

// _without_quantiles (api.py:169-174): drops the "quantiles" key and
// recurses into the "steps" list. serialize_response applies it per
// answer unless options.include_quantiles (api.py:180-185).
json si_strip_quantiles(const json & answer) {
    if (!answer.is_object()) {
        return answer;  // out of domain: the answers are objects
    }
    json out = json::object();
    for (const auto & entry : answer.items()) {
        if (entry.k == "quantiles") {
            continue;
        }
        if (entry.k == "steps" && entry.v.is_array()) {
            json steps = json::array();
            for (const json & step : entry.v) {
                steps.push_back(si_strip_quantiles(step));
            }
            out["steps"] = std::move(steps);
        } else {
            out[entry.k] = entry.v;
        }
    }
    return out;
}

// contracts.item_spec (contracts.py:25-27): the items dict, or {"type": the
// items string}. spec["items"] is the reference's unguarded read - the
// contract layer guarantees it for every list (common_json_error on miss).
json si_item_spec(const json & spec) {
    const json & item = spec.at("items");
    if (item.is_object()) {
        return item;
    }
    json out = json::object();
    out["type"] = item;
    return out;
}

// sum((not char.isspace() for char in text)) (lists.py:31) over codepoints.
int64_t si_non_space_count(const std::string & text) {
    int64_t count = 0;
    size_t pos = 0;
    while (pos < text.size()) {
        const uint32_t cp = si_utf8_next(text, pos);
        if (!uc_space(cp)) {
            count++;
        }
    }
    return count;
}

// len([line for line in text.splitlines() if line.strip()]) (lists.py:32-44):
// the splitlines boundary set is the house one (\n \r \r\n \v \f \x1c \x1d
// \x1e NEL LS PS, server-table-rows.cpp:170-199), the strip check the full
// isspace set. A line counts when it holds one non-space codepoint.
int64_t si_nonblank_line_count(const std::string & text) {
    int64_t lines = 0;
    bool line_has_value = false;
    size_t pos = 0;
    size_t prev = 0;  // the \r\n pair consumes the \n after a \r
    while (pos < text.size()) {
        const size_t seq = pos;
        const uint32_t cp = si_utf8_next(text, pos);
        bool boundary = false;
        size_t consume = 0;  // extra codepoints the boundary eats (\r\n)
        switch (cp) {
            case U'\n': case U'\v': case U'\f': case U'\x1c':
            case U'\x1d': case U'\x1e': case U'\x85':
            case U'\u2028': case U'\u2029':
                boundary = true;
                break;
            case U'\r':
                boundary = true;
                consume = 1;
                break;
            default:
                break;
        }
        if (boundary) {
            if (line_has_value) {
                lines++;
            }
            line_has_value = false;
            if (consume && pos < text.size()) {
                // a \n right after the \r belongs to the pair
                size_t next = pos;
                const uint32_t cp2 = si_utf8_next(text, next);
                if (cp2 == U'\n') {
                    pos = next;
                }
            }
            (void) seq;
            (void) prev;
            continue;
        }
        if (!uc_space(cp)) {
            line_has_value = true;
        }
    }
    if (line_has_value) {
        lines++;
    }
    return lines;
}

// lists.list_query_budget (lists.py:17-49): the query budget of one list
// field. The reference returns (budget, source); backend.py:123 takes [0].
// The instructions patterns run on the normalized copy (they hold no
// whitespace-specific class: \s+ runs normalize 1:1, \b/\w stay word/
// non-word); the character-index slice of the prefix check is exact because
// the normalization emits one byte per codepoint.
int64_t si_list_query_budget(const std::string & text, const json & spec) {
    // the explicit max_items gate (lists.py:18-22): a bool or a non-int or a
    // negative is the RejectRecord ValueError; parse_request already rejects
    // those with the contracts message (server-extraction.cpp:1442-1444), so
    // the throw is unreachable via plan_request and stays for the standalone
    // domain.
    if (spec.contains("max_items")) {
        const json & mi = spec.at("max_items");
        if (mi.is_boolean() || !mi.is_number_integer() || mi.get<int64_t>() < 0) {
            throw std::invalid_argument("invalid_explicit_list_budget");
        }
        // saturating: the +1 would wrap at INT64_MAX. parse_request caps
        // max_items below that on the served path (EXTRACT_MAX_LIST_ITEMS);
        // this function is also called directly by its own battery
        const int64_t items = mi.get<int64_t>();
        return items == INT64_MAX ? items : items + 1;
    }
    // instructions = str(spec.get("instructions", "")) (lists.py:23); the
    // str() coercion of a non-str is out of domain (contracts.py:44-45
    // validates the string).
    const std::string instructions =
        spec.contains("instructions") && spec.at("instructions").is_string()
            ? spec.at("instructions").get<std::string>()
            : std::string();
    const std::string instr_norm = si_regex_normalize(instructions);

    // the character-list request scan (lists.py:7-10, 24-31)
    static const std::regex char_list_re(
        R"re(\b(?:(?:extract|list|return|split|read)\s+(?:(?:the|of)\s+)?|(?:each|every|all|individual|separate)\s+)(?:(?:single|individual)\s+)?(?:characters?|letters?|digits?|symbols?)\b)re",
        std::regex::icase);
    static const std::regex preserve_re(
        R"re(\b(?:preserv\w*|keep|retain\w*|including|with)\s*$)re", std::regex::icase);
    for (auto it = std::sregex_iterator(instr_norm.begin(), instr_norm.end(), char_list_re);
            it != std::sregex_iterator(); ++it) {
        const size_t start = (size_t) it->position(0);
        const size_t from = start >= 25 ? start - 25 : 0;
        const std::string prefix = instr_norm.substr(from, start - from);
        if (!std::regex_search(prefix, preserve_re)) {
            return si_non_space_count(text) + 1;  // source_characters
        }
    }

    // the row-list detection (lists.py:32-45)
    static const std::regex row_list_a(
        R"re(\b(?:rows?|top to bottom|line items?|item lines?|receipt order|printed row order)\b)re",
        std::regex::icase);
    static const std::regex row_list_b(R"re(\b(?:receipt|invoice|table)\b)re", std::regex::icase);
    static const std::regex row_list_c(
        R"re(\b(?:items?|products?|quantit\w*|prices?|amounts?|names?)\b)re",
        std::regex::icase);
    const bool row_list = std::regex_search(instr_norm, row_list_a) ||
            (std::regex_search(instr_norm, row_list_b) &&
             std::regex_search(instr_norm, row_list_c));
    if (row_list) {
        const int64_t n_lines = si_nonblank_line_count(text);
        if (n_lines > 1) {
            return n_lines + 1;  // nonblank_source_lines
        }
    }

    // source_lexical_units (lists.py:49): len(re.findall(r"\w+|[^\w\s]", text)) + 1
    // over the normalized text (one byte per codepoint, classes preserved).
    static const std::regex lexical_re(R"re(\w+|[^\w\s])re");
    const std::string text_norm = si_regex_normalize(text);
    int64_t count = 0;
    for (auto it = std::sregex_iterator(text_norm.begin(), text_norm.end(), lexical_re);
            it != std::sregex_iterator(); ++it) {
        count++;
    }
    return count + 1;
}

}  // namespace

namespace server_integration {

chain_plan plan_request(const json & body, const server_extraction_context & extraction,
                        const view_flags & flags) {
    // ------------------------------------------------------------------
    // 1. the boundary: validation + the head/generated routing
    //    (server-extraction.cpp:1182-1524). Malformed input keeps throwing
    //    std::invalid_argument in the parse_request domain; media is
    //    validated there and rides in res.images / res.documents (INT-1
    //    S3a). The handler's 501 gate stays until S4 replaces it
    //    (server-context.cpp:6394-6403); the plan side prepares regardless.
    // ------------------------------------------------------------------
    const server_extraction_request res = extraction.parse_request(body);
    const json & body_fields = body.at("fields");  // parse_request guarantees it

    // INT-1 S3a: has_media = the request carried media (every gate reads
    // bool(request.images or request.documents), backend.py:86 and kin).
    // The prepare call itself follows the reference order - after the field
    // transforms + list_bounds, before the task assembly (:528-543).
    const bool has_media = !res.images.empty() || !res.documents.empty();

    // The shared-image-row-description flag (backend.py:1299-1303): every
    // _encode_request builds a fresh ImageCache and sets
    // cache._share_image_row_description = (ClairicFlashModel and exactly
    // one image and no documents) - paladin IS ClairicFlash, so the type
    // leg is constant-true. The flag feeds image_rows.prepare (:517-522)
    // and the _first_item_list_gating tail stamp (:874-876); a child
    // request is the base with fields replaced (model_copy, :905) -
    // images/documents preserved - so the child inherits the base's flag.
    const bool share_description =
        res.images.size() == 1 && res.documents.empty();

    // ------------------------------------------------------------------
    // 2. the record: the expand_request port (backend.py:72-209).
    //    EXPLICIT_TEMPORAL_READS (backend.py:459-466): explicit_fields
    //    rewrites the printed-date specs before expand_request; the typed
    //    head item sees the originals - paladin's head reads the body specs
    //    directly (parse_request), so the automatic_temporal restoration of
    //    backend.py:212-226 is inherent.
    // ------------------------------------------------------------------
    json fields = printed_temporal_explicit_fields(body_fields);
    // INT-1 S3a2: the entity_scope / identifier_scope legs (backend.py:467-480).
    // entity_scope gates on PRESERVE_IMAGE_ENTITY_NAMES (backend.py:416 pins
    // False for clairic-flash - the leg stays ported, the pin keeps the
    // wiring faithful); identifier_scope always runs (:476-478) and yields
    // the query labels the spelling legs consume.
    json query_labels;
    if (server_identifier_spelling::preserve_image_entity_names) {
        fields = server_identifier_spelling::entity_scope_prepare(fields, has_media);
    }
    std::pair<json, json> scoped =
        server_identifier_spelling::identifier_scope_prepare_fields(fields, has_media);
    fields = std::move(scoped.first);
    query_labels = std::move(scoped.second);
    // image_focus.preserve_scalar_fields (backend.py:480-484): the gate is
    // (FOCUS_SPARSE_IMAGES and request.images) or pdf_spelling_view -
    // FOCUS_SPARSE_IMAGES = True pinned (backend.py:411); S3c: the pdf
    // spelling child fires it without request images - the reference's
    // precedence is (FOCUS_SPARSE_IMAGES and request.images) or
    // pdf_spelling_view (backend.py:481).
    if (!res.images.empty() || flags.pdf_spelling_view) {
        fields = server_image_focus::preserve_scalar_fields(fields);
    }

    // the fields as encode() holds them at the _list_source_bounds call
    // (backend.py:524-528, the post-transform request fields)
    const json bounds_fields = fields;

    // financial_scope.prepare (backend.py:84-89; the clairic-flash guidance
    // constants backend.py:407-408: fee False, service True). The has_media
    // early return (financial_scope.py:17-18) skips the overwrites on media.
    fields = si_financial_scope_prepare(fields, has_media, /*fee_guidance=*/false,
                                        /*service_guidance=*/true);

    // zs.expand_forecasts (backend.py:83-90; pin 10): the record-side steps
    // + the forecasts groups (merge_forecasts input, model.py:2984).
    json forecasts;
    {
        std::pair<json, json> ex = si_expand_forecasts(fields);
        fields = std::move(ex.first);
        forecasts = std::move(ex.second);
    }

    // zs.validate_fields (backend.py:91) - the shared record-side validator
    // (server-extraction.h:47-52: the chain plan runs it over the expanded
    // record fields).
    extraction_validate_fields(fields);

    // date-role guidance (backend.py:94-100; DATE_ROLE_GUIDANCE = True,
    // backend.py:403). The flag is model-derived (server-extraction.cpp:513)
    // and the record port lives outside the context - the accessor exposes
    // it so the record and the head queries can never diverge.
    if (extraction.date_guidance_enabled()) {
        for (auto e : fields.items()) {
            json & spec = e.v;
            if (!spec.is_object() || !spec.contains("type") || !spec.at("type").is_string() ||
                    spec.at("type").get<std::string>() != "date") {
                continue;
            }
            const std::string instructions =
                spec.contains("instructions") && spec.at("instructions").is_string()
                    ? spec.at("instructions").get<std::string>()
                    : std::string();
            spec["instructions"] = (instructions.empty() ? "" : instructions + "\n") +
                    si_date_role_guidance;
        }
    }

    // table_rows.prepare (backend.py:105-110): SOURCE_ROW_ELIGIBILITY =
    // False, LOCAL_SOURCE_SCOPE = True (backend.py:405-406) ->
    // allow_scoped_pairs = true. has_media: the annotation pass flips on
    // INT-1 (backend.py:108).
    const json source_tables =
        tr_prepare(res.state, fields, has_media, /*allow_scoped_pairs=*/true);

    // ------------------------------------------------------------------
    // the list expansion (backend.py:111-171): one child field per budgeted
    // item, the annotations, the local-scope row inputs/names.
    // ------------------------------------------------------------------
    json annotations = json::object();
    json row_inputs = json::object();
    json row_names = json::object();
    {
        // the iteration snapshot: Python iterates list(fields.items()) while
        // the children land in the live dict (backend.py:111).
        std::vector<std::pair<std::string, json>> snapshot;
        for (auto e : fields.items()) {
            snapshot.emplace_back(e.k, e.v);
        }
        for (const auto & [name, spec] : snapshot) {
            if (!spec.is_object() || !spec.contains("type") || !spec.at("type").is_string() ||
                    spec.at("type").get<std::string>() != "list") {
                continue;
            }
            const json * cand_p = si_jget(source_tables, name);
            const bool has_cand = cand_p != nullptr && !cand_p->empty();
            // row_eligibility (backend.py:115-117): source_row_eligibility
            // is False; any eligibility_only row makes it true.
            bool row_eligibility = false;
            if (has_cand) {
                for (const json & row : *cand_p) {
                    const json * eo = si_jget(row, "eligibility_only");
                    if (eo != nullptr && json_value_truthy(*eo)) {
                        row_eligibility = true;
                        break;
                    }
                }
            }
            // the budget (backend.py:118-124): the candidates' count, else
            // (media and no max_items) MAX_LIST_ITEMS + 1, else
            // list_query_budget. The media branch is live from INT-1.
            int64_t budget;
            if (has_cand) {
                budget = (int64_t) cand_p->size();
            } else if (has_media && !spec.contains("max_items")) {
                budget = image_rows_max_list_items + 1;
            } else {
                budget = si_list_query_budget(res.state, spec);
            }
            const json item_spec = si_item_spec(spec);
            const std::string item_type =
                item_spec.at("type").get<std::string>();  // KeyError domain: contracts guarantees
            const std::string list_instructions =
                spec.contains("instructions") && spec.at("instructions").is_string()
                    ? spec.at("instructions").get<std::string>()
                    : std::string();
            std::vector<std::string> queries;
            for (int64_t index = 1; index <= budget; index++) {
                const std::string child =
                    source_rows_list_item_name(name, (int) index);
                if (fields.contains(child)) {
                    throw std::invalid_argument(
                        "Generated list field conflicts with " + child);
                }
                // the child spec (backend.py:131-144): the list spec minus
                // type/items/instructions/max_items, then the item spec, then
                // the type + the item instructions.
                json child_spec = json::object();
                for (auto se : spec.items()) {
                    if (se.k != "type" && se.k != "items" && se.k != "instructions" &&
                            se.k != "max_items") {
                        child_spec[se.k] = se.v;
                    }
                }
                for (auto ie : item_spec.items()) {
                    child_spec[ie.k] = ie.v;
                }
                child_spec["type"] = item_type;
                child_spec["instructions"] = string_strip(
                    string_format("Item %d of %s, following requested order and duplicate policy. ",
                                  (int) index, name.c_str()) +
                    list_instructions + " Return null if this item does not exist.");
                if (has_cand) {
                    child_spec = tr_row_spec(spec, (*cand_p)[(size_t) (index - 1)], row_eligibility);
                }
                // the nullable + enum-null append (backend.py:149-154)
                if ((item_type == "text" || item_type == "number" || item_type == "object") &&
                        !(has_cand && row_eligibility)) {
                    child_spec["nullable"] = true;
                    const json * en = si_jget(child_spec, "enum");
                    if (en != nullptr && en->is_array()) {
                        bool has_null = false;
                        for (const json & v : *en) {
                            if (v.is_null()) {
                                has_null = true;
                                break;
                            }
                        }
                        if (!has_null) {
                            json extended = *en;
                            extended.push_back(json());  // None
                            child_spec["enum"] = std::move(extended);
                        }
                    }
                }
                fields[child] = std::move(child_spec);
                json child_annotation = json::object();
                child_annotation["parent"] = name;
                child_annotation["index"] = index;
                annotations[child] = std::move(child_annotation);
                queries.push_back(child);
            }
            // the parent annotation (backend.py:157-165)
            json annotation = json::object();
            if (has_cand) {
                json source_fields = json::array();
                for (const std::string & q : queries) {
                    source_fields.push_back(json(q));
                }
                annotation["source_fields"] = std::move(source_fields);
                annotation["source_rows"] = *cand_p;
                annotation["source_row_eligibility"] = row_eligibility;
            } else {
                json query_fields = json::array();
                for (const std::string & q : queries) {
                    query_fields.push_back(json(q));
                }
                annotation["query_fields"] = std::move(query_fields);
            }
            annotations[name] = std::move(annotation);
            // the local-scope context (backend.py:166-171): LOCAL_SOURCE_SCOPE
            // = True, the offset is the current row_names length.
            if (has_cand) {
                json query_list = json::array();
                for (const std::string & q : queries) {
                    query_list.push_back(json(q));
                }
                std::pair<json, json> ctx =
                    tr_local_scope_context(*cand_p, query_list, row_names.size());
                for (auto ie : ctx.first.items()) {
                    row_inputs[ie.k] = ie.v;
                }
                for (auto ne : ctx.second.items()) {
                    row_names[ne.k] = ne.v;
                }
            }
        }
    }

    // printed_temporal.prepare (backend.py:172): the source_only specs ->
    // text contracts + the kinds map.
    {
        std::pair<json, json> pt = printed_temporal_prepare(fields);
        fields = std::move(pt.first);
        json temporal_kinds = std::move(pt.second);

        // the payment rows (backend.py:173-185): LITERAL_IMAGE_PAYMENT_ROWS =
        // False (backend.py:414) and text-only anyway -> payments = [] ->
        // payment_rows = [].
        json payment_rows = json::array();
        std::pair<json, json> pn = pn_prepare(fields, payment_rows);
        fields = std::move(pn.first);
        json number_contracts = std::move(pn.second);

        // the meta + the record (backend.py:186-209)
        json extraction_contract = json::object();
        extraction_contract["fields"] = annotations;
        json meta = json::object();
        meta["category"] = "extraction";
        meta["construction"] = si_evidence_construction;
        meta["extraction_contract"] = std::move(extraction_contract);
        meta["printed_temporal"] = std::move(temporal_kinds);
        meta["printed_numbers"] = std::move(number_contracts);

        // _source_row_gates (backend.py:201-206): the queries of every
        // eligible annotation, in annotations insertion order.
        json gates = json::array();
        for (auto ae : annotations.items()) {
            const json * elig = si_jget(ae.v, "source_row_eligibility");
            if (elig == nullptr || !json_value_truthy(*elig)) {
                continue;
            }
            const json * source_fields = si_jget(ae.v, "source_fields");
            if (source_fields != nullptr && source_fields->is_array()) {
                for (const json & q : *source_fields) {
                    gates.push_back(q);
                }
            }
        }

        json record = json::object();
        record["input"] = res.state;
        record["fields"] = fields;
        // api.py:123: reference_date is StrictStr | None - absent is null
        record["reference_date"] =
            res.reference_date.empty() ? json() : json(res.reference_date);
        record["_meta"] = std::move(meta);
        record["_source_row_inputs"] = std::move(row_inputs);
        record["_source_row_names"] = std::move(row_names);
        record["_source_row_gates"] = std::move(gates);

        // INT-1 S3a2: identifier_spelling.prepare (backend.py:499-505) + the
        // _source_row_names update (:506-513). The SPELL_VISUAL_PO_REFERENCES
        // pin is True (backend.py:410); identifier_spelling_disabled is the
        // encode() kwarg (backend.py:454) - S3c threads it through the view
        // flags: the spelling-fallback child encodes with it True and the
        // reference's :499 gate skips the stamp there (the fallback check
        // requires the child to carry NO truthy contracts).
        // public_fields = original_request.fields (:502) = the pre-transform
        // body fields.
        if (server_identifier_spelling::spell_visual_po_references
            && !flags.identifier_spelling_disabled) {
            record = server_identifier_spelling::prepare(std::move(record), body_fields,
                                                         query_labels, has_media);
        }
        if (!query_labels.empty()) {
            const json * spelling = nullptr;
            if (record.contains("_meta") && record.at("_meta").is_object() &&
                record.at("_meta").contains("identifier_spelling") &&
                record.at("_meta").at("identifier_spelling").is_object()) {
                spelling = &record.at("_meta").at("identifier_spelling");
            }
            json & source_row_names = record["_source_row_names"];
            for (const auto & label_entry : query_labels.items()) {
                // name if name in spelling else label (:510)
                source_row_names[label_entry.k] =
                    (spelling != nullptr && spelling->contains(label_entry.k))
                        ? json(label_entry.k)
                        : json(label_entry.v);
            }
        }

        // physical_row_view (backend.py:515-517; S3c): the row-view child's
        // stamp - every spec carries _physical_row_scope True (the readers:
        // server-grounding.cpp:1253, server-ar-schema.cpp:571). The base
        // call's flag is false (the reference's kwarg default, backend.py:
        // 450); the row builders' child encodes set it.
        if (flags.physical_row_view) {
            for (const auto & field : record["fields"].items()) {
                field.v["_physical_row_scope"] = true;
            }
        }

        // image_rows.prepare (backend.py:516-522; image_rows.py:17-46): the
        // has_media-gated annotation pass - the text-only no-op is the port's
        // early return (server-image-rows.cpp:711-713). share_description =
        // self._image_cache._share_image_row_description (backend.py:519-521)
        // - the per-request cache flag, computed above (backend.py:1299-1303).
        record = image_rows_prepare(std::move(record), has_media,
                                    share_description);

        // the encode-level keys (backend.py:523-527)
        record["_list_source_bounds"] =
            source_rows_list_bounds(res.state, bounds_fields, has_media);

        // ------------------------------------------------------------------
        // 3. the media prepare (backend.py:528-611; INT-1 S3a). The order
        //    follows the reference: sources -> image_key -> cache/decode ->
        //    grids -> payload. S3c threads the view flags: the identifier/
        //    po_detail focus params, the view-key suffix, and the
        //    raster_source channel (the child view encodes' image_views,
        //    backend.py:544-550 - the prepare_input pin,
        //    server-extraction-media.h:78-83). The base call carries the
        //    default flags (all false, null source).
        // ------------------------------------------------------------------
        server_extraction_media::prepared_set prepared;
        std::vector<server_extraction_media::image_grid> media_grids;
        json media_payload_json;  // the record's _media_payload; null = text-only
        if (has_media) {
            // aggregate init: the reference members bind the validated
            // vectors in place (prepare_input has no default ctor).
            const server_extraction_media::prepare_input pin{
                res.images, res.documents,
                flags.identifier_view, flags.po_detail_view,
                flags.pdf_spelling_view,
                flags.image_view_key.empty() ? nullptr : &flags.image_view_key,
                flags.raster_source};
            std::string prepare_error;
            if (!server_extraction_media::prepare(pin, prepared, prepare_error)) {
                throw std::invalid_argument(prepare_error);
            }
            media_grids = server_extraction_media::prepared_grids(prepared);
            // media_payload (backend.py:926-945): the single-entry list;
            // pixel_values excluded - the rasters ride in chain_plan (the
            // plan's deviation list), image_grid_thw carries the geometry.
            json grid_rows = json::array();
            for (const auto & grid : media_grids) {
                json row = json::array();
                row.push_back(1);  // grid_t = 1 for images (media.h:147)
                row.push_back(grid.grid_h);
                row.push_back(grid.grid_w);
                grid_rows.push_back(std::move(row));
            }
            json entry = json::object();
            entry["format"] = "processor_output";
            entry["clair_media_digest"] = prepared.payload_digest;
            entry["image_grid_thw"] = std::move(grid_rows);
            media_payload_json = json::array();
            media_payload_json.push_back(std::move(entry));
            record["_media_payload"] = media_payload_json;
        }
        // the assembly branch key: the reference branches on the prepared
        // image list (:607+613), not the request - a media request whose
        // documents render zero pages falls through to the text path.
        const bool images_ready = !prepared.images.empty();

        // ------------------------------------------------------------------
        // 4. the AR routing (backend.py:613-762: the media marker path when
        //    the prepared set carries images, the text-only marker path
        //    otherwise) + the task tokenization (backend.py:737-761, 782).
        // ------------------------------------------------------------------
        server_extraction_generative::ar_routing_context ctx;
        ctx.state = res.state;
        const std::string template_text = extraction.render_chat_template(
            server_extraction_generative::ar_content_marker);
        // the marker split (backend.py:736): template.split(marker) unpacks
        // to two, so the marker occurs exactly once; the unpack ValueError
        // domain is a paladin message (unreachable in-domain - the model's
        // template carries the marker).
        const std::string marker(server_extraction_generative::ar_content_marker);
        const size_t marker_pos = template_text.find(marker);
        const size_t marker_next = marker_pos == std::string::npos
            ? std::string::npos
            : template_text.find(marker, marker_pos + marker.size());
        if (marker_pos == std::string::npos || marker_next != std::string::npos) {
            throw std::invalid_argument(
                "the chat template must contain the AR content marker exactly once");
        }
        ctx.header_text = template_text.substr(0, marker_pos);
        ctx.footer_text = template_text.substr(marker_pos + marker.size());

        // The grounding constraint provider (GEN-2b; backend.py:786-799):
        // the reference's Source(request.state, normalize_whitespace=True)
        // closure over Source.constraint (grounding.py:335-351;
        // server-grounding.h:219-227 - the same construction the decode
        // path rebuilds at :2833-2837). The ar_route_tasks gate runs on
        // media=false (the text semantics, server-extraction-generative.h
        // :203): the media tasks are overridden to the fallback in the
        // task loop below (applies(spec, media) is False for a non-null
        // payload, backend.py:792-797).
        server_grounding::Source grounding_source(
            res.state, /*normalize_whitespace=*/true);
        server_extraction_generative::ar_constraint_provider provider =
            [&grounding_source](const json & spec) {
                return grounding_source.constraint(spec);
            };
        std::vector<server_extraction_generative::ar_task> tasks =
            server_extraction_generative::ar_route_tasks(record, ctx, &provider);

        // the tokenization placement: HTTP thread at plan time (the module
        // header). Polarity contract (the HF source is authoritative): the
        // oracle's split_special_tokens=True means "do NOT split" - markers
        // in the text decompose into fragments as raw content; the default
        // False splits on added tokens - markers stay atomic
        // (tokenization_python.py:636-644; tokenization_utils_base.py
        // :959-963). Paladin's split_special parameter IS llama's
        // parse_special (true = split = atomic), so paladin_split = NOT
        // oracle_split. The oracle sites: the source encodes with
        // split_special_tokens=True (backend.py:738, raw user text); the
        // header+instruction+joiner and the footer carry the default
        // (backend.py:743-748 / :740, markers atomic).
        std::vector<int32_t> source_ids;
        extraction.encode(res.state, /*add_special=*/false, /*split_special=*/false, source_ids);
        std::vector<int32_t> tail_ids;
        extraction.encode(ctx.footer_text, /*add_special=*/false, /*split_special=*/true, tail_ids);

        json ar_tasks = json::array();
        json ar_constraints = json::object();
        int64_t ar_max_prompt_tokens = 0; // the served-context admission gate (plan field)
        // the media precompute (backend.py:615-727): shared across the tasks.
        std::vector<int32_t> media_prefix_ids;
        std::vector<size_t> media_pad_offsets;
        std::vector<server_extraction_media::media_tail> media_tails;
        std::vector<server_extraction_media::media_state_variant> media_variants;
        if (images_ready) {
            // the image template header: the rendered head + N vision blocks
            // - the render pin (media.h:126-129), the caller owns rendering
            // (the GEN-2a seam). The footer is the text template's footer
            // (the same render, media.h:130-133): tail_ids encodes it.
            std::string image_header = ctx.header_text;
            for (size_t block = 0; block < media_grids.size(); ++block) {
                image_header += "<|vision_start|>";
                image_header += server_extraction_media::image_pad_token;
                image_header += "<|vision_end|>";
            }
            // the prefix polarity (the S1 pin 7): the oracle encodes the
            // expanded-pad text with the DEFAULT (atomic markers,
            // backend.py:648) = paladin split_special=true; the media branch
            // does NOT copy the text path's source flags.
            const std::string prefix_text = server_extraction_media::
                media_prefix_text(image_header, media_grids);
            extraction.encode(prefix_text, /*add_special=*/false,
                              /*split_special=*/true, media_prefix_ids);
            // the pad-run scan: one run per grid, run length = grid tokens
            // (the render pin; media_prefix_text builds the runs - a
            // mismatch is template drift, loud).
            const std::optional<int32_t> pad_id_opt =
                extraction.token_id(server_extraction_media::image_pad_token);
            if (!pad_id_opt.has_value()) {
                // the GGUF vocab carries every special (strings-verified);
                // a miss is a binding contract violation - loud (the
                // runner-seam precedent, run_chain's token_id wrapper).
                throw std::runtime_error("plan seam: the vocab lacks the "
                                         "image pad token '<|image_pad|>'");
            }
            const int32_t pad_id = *pad_id_opt;
            std::vector<size_t> run_lengths;
            for (size_t i = 0; i < media_prefix_ids.size();) {
                if (media_prefix_ids[i] != pad_id) {
                    ++i;
                    continue;
                }
                const size_t start = i;
                while (i < media_prefix_ids.size() && media_prefix_ids[i] == pad_id) {
                    ++i;
                }
                media_pad_offsets.push_back(start);
                run_lengths.push_back(i - start);
            }
            if (media_pad_offsets.size() != media_grids.size()) {
                throw std::logic_error("the image template's pad runs do not "
                                       "match the prepared grid count");
            }
            for (size_t i = 0; i < media_grids.size(); ++i) {
                if (run_lengths[i] != static_cast<size_t>(media_grids[i].tokens)) {
                    throw std::logic_error("the image pad run lengths do not "
                                           "match the prepared grid tokens");
                }
            }
            // the tails (backend.py:659-682): per name in ar order; the
            // scoped_media set reads the ORIGINAL request fields
            // (backend.py:457+654-658 - original_request is the body
            // fields, pre-transform).
            // aggregate init: the reference members bind in place.
            const server_extraction_media::media_tail_context tail_ctx{
                record, body_fields, res.state, image_header, ctx.footer_text};
            media_tails = server_extraction_media::media_tail_texts(tail_ctx);
            // the state variants (backend.py:690-727): text-only prompts
            // replacing the media tasks for the state_only names.
            media_variants = server_extraction_media::media_state_variant_tasks(
                record, body_fields, ctx.header_text);
            // the source presence (backend.py:783-788): a media request
            // nulls _ar_source (:786); the state tasks carry the marker in
            // _ar_sources (:788, the Source presence the runner tests). The
            // state variants read source.constraint via the GEN-2b
            // provider wired at :1451 (backend.py:792-793); the media
            // tasks are overridden to the fallback in the task loop
            // (applies is False for a non-null payload).
            record["_ar_source"] = json();
            json ar_sources = json::object();
            for (const auto & variant : media_variants) {
                ar_sources[variant.name] = json(true);
            }
            record["_ar_sources"] = std::move(ar_sources);
        }
        for (size_t ti = 0; ti < tasks.size(); ++ti) {
            const auto & task = tasks[ti];
            std::vector<int32_t> ids;
            json media_slot;  // json() = the None of the text path (backend.py:762)
            if (!images_ready) {
                std::vector<int32_t> prefix_ids;
                // the header+instruction+joiner: the rendered template carries
                // the markers; the oracle encodes them with the default polarity
                // (atomic, backend.py:743-748).
                extraction.encode(task.prompt_prefix, /*add_special=*/false,
                                  /*split_special=*/true, prefix_ids);
                ids = std::move(prefix_ids);
                // the row-input override membership (backend.py:752-759): the
                // dict holds the name -> its text, encoded raw (the oracle's
                // split_special_tokens=True, backend.py:755 -> paladin
                // split_special=false); else the state.
                const json * row_input = si_jget(record["_source_row_inputs"], task.name);
                if (row_input != nullptr) {
                    std::vector<int32_t> row_ids;
                    extraction.encode(row_input->get<std::string>(), /*add_special=*/false,
                                      /*split_special=*/false, row_ids);
                    ids.insert(ids.end(), row_ids.begin(), row_ids.end());
                } else {
                    ids.insert(ids.end(), source_ids.begin(), source_ids.end());
                }
                ids.insert(ids.end(), tail_ids.begin(), tail_ids.end());
            } else {
                const auto variant_it = std::find_if(
                    media_variants.begin(), media_variants.end(),
                    [&](const server_extraction_media::media_state_variant & variant) {
                        return variant.name == task.name;
                    });
                if (variant_it != media_variants.end()) {
                    // the variant: text_header + instruction + joiner (no
                    // rstrip - backend.py:711-718), then source + footer
                    // unconditionally (:720-721); payload None (:724).
                    extraction.encode(variant_it->task_text, /*add_special=*/false,
                                      /*split_special=*/true, ids);
                    ids.insert(ids.end(), source_ids.begin(), source_ids.end());
                    ids.insert(ids.end(), tail_ids.begin(), tail_ids.end());
                } else {
                    // the media task: the shared expanded-pad prefix + the
                    // per-name tail (backend.py:686-690); the state appends
                    // source + footer (:684-685).
                    ids = media_prefix_ids;
                    std::vector<int32_t> tail_ids_one;
                    extraction.encode(media_tails[ti].tail_text, /*add_special=*/false,
                                      /*split_special=*/true, tail_ids_one);
                    ids.insert(ids.end(), tail_ids_one.begin(), tail_ids_one.end());
                    if (!res.state.empty()) {
                        ids.insert(ids.end(), source_ids.begin(), source_ids.end());
                        ids.insert(ids.end(), tail_ids.begin(), tail_ids.end());
                    }
                    media_slot = media_payload_json;  // the shared payload object
                }
            }
            // The per-task payload flag (backend.py:792-797): captured
            // before media_slot is moved into the triple (:1645).
            const bool task_media = !media_slot.is_null();
            ar_max_prompt_tokens = std::max(ar_max_prompt_tokens, static_cast<int64_t>(ids.size()));
            json ids_json = json::array();
            for (const int32_t id : ids) {
                ids_json.push_back(id);
            }
            json triple = json::array();
            triple.push_back(json(task.name));
            triple.push_back(std::move(ids_json));
            triple.push_back(std::move(media_slot));
            ar_tasks.push_back(std::move(triple));
            // backend.py:790-797 per task: a non-null media payload makes
            // grounding.applies(spec, media) False -> the fallback grammar.
            // ar_route_tasks' gate runs on media=false (the text semantics,
            // server-extraction-generative.h:203) - correct for the text
            // tasks and the state variants (payload None); only the media
            // tasks are overridden here.
            ar_constraints[task.name] =
                task_media
                    ? server_extraction_generative::ar_task_grammar_fallback(
                          record.at("fields").at(task.name))
                    : task.grammar;
        }
        // record._ar_tasks: [[name, ids, media], ...] (server-executor.h:373,
        // backend.py:782). _ar_constraints: the per-task grammar the runner
        // reads (backend.py:790-797, 1003-1009).
        record["_ar_tasks"] = std::move(ar_tasks);
        record["_ar_constraints"] = std::move(ar_constraints);
        // the source presence markers (backend.py:783-789): text-only
        // state_tasks is empty (:613; the image path only, :690), so every
        // task reads the _ar_source marker, present iff there are tasks.
        // The runner tests non-null presence only, never reads a marker
        // value (server-extraction-generative.cpp:847-857). The media path
        // set _ar_source/_ar_sources above (backend.py:786-788).
        if (!images_ready) {
            record["_ar_source"] = tasks.empty() ? json() : json(true);
            record["_ar_sources"] = json::object();
        }

        // ------------------------------------------------------------------
        // 4b. the detail_view dispatch (backend.py:814-880) + the tail
        //     (:874-880). S3c. The view chains fire on the base call only:
        //     a child encode carries a view flag -> detail_view -> every
        //     builder passes (the reference gates each module on
        //     `not detail_view` - :821/:826/:831/:857 - and the pnf/pdf/
        //     many/fallback quartet inside one `if not detail_view`,
        //     :863-873). The reference's detail_view expression (:815-819):
        //     po_detail_view and pdf_spelling_view are NOT members - those
        //     children re-run the dispatch (faithful by recursion). The row
        //     modules see the four-transform fields (the reference's
        //     `request`, :821-829 - the transforms are copy-on-write,
        //     backend.py:457/:467-485, and expand_request never touches
        //     request: financial_scope returns the dict verbatim on media
        //     and a copy on text, expand_forecasts builds a new dict);
        //     paladin's `bounds_fields` (:1072) is that snapshot. The
        //     identifier/pnf/pdf/many/fallback/party modules see the
        //     ORIGINAL fields (the reference's `original_request`,
        //     :831-873, :886) = paladin's `body_fields`.
        // ------------------------------------------------------------------
        // The view table (hoisted above the gate: the plan-assembly rebuild
        // reads it): handle -> the rasters + grids a view child encoded over.
        // The association rides the child's payload-slot triples (the
        // "paladin_view" handle inside the payload entry) - mirroring the
        // reference's per-task media identity (the triple's third element,
        // backend.py:986 batch_image_data([media for (_, _, media) in
        // tasks])): the builders rename (itr/irr/ifl) or replace (iir/ipn/
        // pnf/spelling) the task, but the payload rides every path. A
        // name-keyed log cannot carry it: the child plan's task name
        // ("source_row") is not the parent's post-replacement name
        // ("line_items_3"). The reference's equivalent surface is the
        // ImageCache warmup (_ar_media_groups, backend.py:877-883) - ruled
        // out (the salt deviation: no warmup consumer port).
        std::vector<std::pair<std::vector<clair_vision::rgb_bitmap>,
                              std::vector<server_extraction_media::image_grid>>>
            view_table;
        int64_t child_salt_seq = 0;
        // The child-encode adapter (backend.py:444-456 self.encode): the
        // field subset + view flags -> the plan_request recursion (the
        // child re-runs the full encode - faithful); the views channel
        // carries the rasters the child encodes over (the reference's
        // image_views kwarg, :449). The _cache_salt is the adapter's
        // synthesis (identifier-spelling.cpp:762: inert under the salt
        // ruling - no consumer reads it). The "_typed"/"_eos" report keys
        // are null by construction: the builders select wire-contract
        // fields and the head-read split never intersects (the reference's
        // child_typed is None), and the eos passes through - the
        // scalar-contract checks accept null/equal (:667-674). The
        // module-side options["views"] log is never read by the adapter
        // (identifier-spelling.cpp:644-646).
        const itr_encode_fn child_encode =
            [&](const json & fields, const json & options,
                const std::vector<clair_vision::rgb_bitmap> * views) -> json {
                view_flags child_flags;
                const auto flag_true = [&options](const char * key) {
                    return options.contains(key) && options.at(key).is_boolean() &&
                           options.at(key).get<bool>();
                };
                child_flags.physical_row_view = flag_true("physical_row_view");
                child_flags.identifier_view = flag_true("identifier_view");
                child_flags.identifier_spelling_disabled =
                    flag_true("identifier_spelling_disabled");
                child_flags.po_detail_view = flag_true("po_detail_view");
                child_flags.pdf_spelling_view = flag_true("pdf_spelling_view");
                child_flags.party_name_view = flag_true("party_name_view");
                const json * view_key = si_jget(options, "image_view_key");
                if (view_key != nullptr && view_key->is_string()) {
                    child_flags.image_view_key = view_key->get<std::string>();
                }
                child_flags.raster_source = views;
                // the child request: the body with the fields replaced (the
                // reference's model_copy(update={"fields": ...}), :905).
                // The transforms only ever touched fields, so the original
                // body + the child field subset is the child request.
                json child_body = body;
                child_body["fields"] = fields;
                chain_plan child_plan =
                    plan_request(child_body, extraction, child_flags);
                // The child return the builders read: the record surface
                // (fields, constraints, meta, salt) + the task triples.
                // The tail stamp (backend.py:874-876): the base's cache flag
                // (model_copy keeps images/documents, :905 - the child's
                // _encode_request computes the same value, :1299-1303).
                json child_record = json::object();
                child_record["fields"] = child_plan.record.at("fields");
                child_record["_ar_constraints"] =
                    child_plan.record.at("_ar_constraints");
                child_record["_meta"] = child_plan.record.at("_meta");
                child_record["_cache_salt"] =
                    "paladin-child-" + std::to_string(++child_salt_seq);
                child_record["_first_item_list_gating"] = share_description;
                json child = json::object();
                child["record"] = std::move(child_record);
                child["tasks"] = child_plan.record.at("_ar_tasks");
                child["_typed"] = json();
                child["_eos"] = json();
                // The view association (S3c-2d): a view child (views handed
                // over) stamps its handle into every non-null payload triple
                // - the payload rides the builders' rename/replace paths
                // (the rebuild side resolves the table). A null payload
                // (variant/state task) stays unassociated: it decodes
                // text-only.
                if (views != nullptr) {
                    const int64_t handle = static_cast<int64_t>(view_table.size());
                    // The child's FOCUSED rasters - what the child actually
                    // encoded over (backend.py:560-595: images = [focus(...)
                    // for image in images], then encode_media(images); the
                    // child grids derive from the focused set) - not the
                    // builder's pre-focus input (S6 QA F1: pre-focus pixels
                    // against post-focus grids silently mis-encoded every
                    // view child on sparse media).
                    view_table.push_back({std::move(child_plan.media_images),
                                          std::move(child_plan.media_grids)});
                    for (size_t ti = 0; ti < child.at("tasks").size(); ++ti) {
                        json & payload = child.at("tasks").at(ti).at(2);
                        if (payload.is_array() && !payload.empty()
                            && payload.at(0).is_object()) {
                            payload.at(0)["paladin_view"] = handle;
                        }
                    }
                }
                return child;
            };
        // The EncodedRequest wrapper (the reference's 5-tuple,
        // backend.py:813-814): the bundle is UNCONDITIONAL - the builders
        // mutate record + tasks only; forecasts/typed/eos pass through.
        // typed/eos: null - the plan side owns neither (the runner
        // resolves eos downstream). Hoisted above the detail_view gate:
        // the reference bundles at :814, before the gate at :815 - the
        // merge-back + tail stamp run unconditionally after it.
        const json dispatch_tasks = record.at("_ar_tasks");
        itr_encoded encoded{std::move(record), std::move(forecasts),
                            dispatch_tasks, json(), json()};
        // backend.py:815-819 - the reference's detail_view expression.
        const bool detail_view = flags.identifier_view || flags.party_name_view
                                 || flags.physical_row_view
                                 || flags.identifier_spelling_disabled;
        if (!detail_view) {
            // The caller-resolved originals (the reference's
            // record["_original_images"] channel - the paladin port takes
            // it as a parameter: ragged-rows.h:130, image-identifier.h:71,
            // image-financial-lines.h:72).
            std::vector<clair_vision::rgb_bitmap> empty_originals; // unused off-media
            const std::vector<clair_vision::rgb_bitmap> & dispatch_originals =
                has_media ? prepared.original_images : empty_originals;
            const clair_vision::rgb_bitmap empty_image; // unused off-media
            const clair_vision::rgb_bitmap & dispatch_image =
                !dispatch_originals.empty() ? dispatch_originals[0] : empty_image;
            const size_t image_count = res.images.size();
            const bool has_documents = !res.documents.empty();
            // BIND_IMAGE_TABLE_ROWS / BIND_IMAGE_RAGGED_ROWS /
            // BIND_IMAGE_FINANCIAL_LINES (backend.py:415/417-418 pin True;
            // :821-829) - the four-transform fields; the shared row scale
            // (IMAGE_TABLE_ROW_SCALE, backend.py:419 pin 2; ifl takes no
            // scale). The std::move-into-param pattern: each builder takes
            // the tuple by value and returns the mutated one.
            encoded = itr_prepare(bounds_fields, std::move(encoded), child_encode,
                                  image_count, has_documents, dispatch_image,
                                  /*scale=*/2);
            encoded = irr_prepare(bounds_fields, std::move(encoded), child_encode,
                                  image_count, has_documents, dispatch_image,
                                  /*scale=*/2);
            encoded = ifl_prepare(bounds_fields, std::move(encoded), child_encode,
                                  image_count, has_documents, dispatch_image);
            // FOCUS_IMAGE_IDENTIFIERS (backend.py:412 pins True; :831-855) -
            // the original fields. The _invoice_prefix_overlap getattr is
            // dead in the reference (the attribute is never assigned - :832
            // is its only site). The unfocused branch: the base model +
            // FOCUS_SPARSE_IMAGES + one image + no documents + the prepared
            // single image IS the prepared source image (the reference's `is`
            // identity - the dimension-equality proxy, media.cpp:45-50:
            // focus returns the input when scale <= 1). The module compares
            // unfocused against its resolved image (the same object here).
            const clair_vision::rgb_bitmap * unfocused = nullptr;
            if (has_media && prepared.images.size() == 1
                && !prepared.original_images.empty() && image_count == 1
                && !has_documents
                && prepared.images[0].width == prepared.original_images[0].width
                && prepared.images[0].height == prepared.original_images[0].height) {
                unfocused = &prepared.original_images[0];
            }
            encoded = iir_prepare(body_fields, std::move(encoded), child_encode,
                                  image_count, has_documents, dispatch_image,
                                  unfocused);
            // FOCUS_IMAGE_PARTY_NAMES (backend.py:413 pins True; :857-858 ->
            // _party_name_tasks :886-924) - the original fields.
            const std::vector<std::string> party_selected =
                ipn_fields(body_fields);
            if (!party_selected.empty() && image_count == 1 && !has_documents
                && !dispatch_originals.empty()) {
                const std::vector<clair_vision::rgb_bitmap> views =
                    ipn_views(dispatch_image);
                if (views.size() > 1) {
                    json party_fields = json::object();
                    for (const std::string & name : party_selected) {
                        const json & spec = body_fields.at(name);
                        json child_spec = spec;
                        const json * instructions = si_jget(spec, "instructions");
                        child_spec["instructions"] =
                            (instructions != nullptr && instructions->is_string()
                                 ? instructions->get<std::string>()
                                 : std::string())
                            + ipn_view_instruction;
                        party_fields[name] = std::move(child_spec);
                    }
                    json options = json::object();
                    options["physical_row_view"] = false;
                    options["identifier_view"] = false;
                    options["party_name_view"] = true;
                    options["image_view_key"] = ipn_view_id;
                    const json child = child_encode(party_fields, options, &views);
                    // :909-912: by_name replacement - the last child task
                    // wins a duplicate name, first position kept (the
                    // spelling_by_name semantics, identifier-spelling.cpp:
                    // 678-685).
                    json by_name = json::object();
                    for (const json & task : child.at("tasks")) {
                        by_name[task.at(0).get<std::string>()] = task;
                    }
                    for (json & task : encoded.tasks) {
                        const json * replacement =
                            si_jget(by_name, task.at(0).get<std::string>());
                        if (replacement != nullptr) {
                            task = *replacement;
                        }
                    }
                    // :913-918: the selected fields/constraints merge + the
                    // salts (inert - the salt ruling).
                    json salts = encoded.record.contains("_ar_task_salts")
                                     ? encoded.record.at("_ar_task_salts")
                                     : json::object();
                    const json & child_record = child.at("record");
                    for (const std::string & name : party_selected) {
                        encoded.record["fields"][name] =
                            child_record.at("fields").at(name);
                        encoded.record["_ar_constraints"][name] =
                            child_record.at("_ar_constraints").at(name);
                        salts[name] = child_record.at("_cache_salt");
                    }
                    // :919-922: record.update(_ar_tasks, _ar_task_salts,
                    // _ar_prefix=[], _ar_group_prefixes=[]).
                    encoded.record["_ar_tasks"] = encoded.tasks;
                    encoded.record["_ar_task_salts"] = std::move(salts);
                    encoded.record["_ar_prefix"] = json::array();
                    encoded.record["_ar_group_prefixes"] = json::array();
                }
            }
            // The quartet (backend.py:863-873) - the original fields. The
            // enabled pin: FOCUS_SPARSE_IMAGES (backend.py:411 True).
            encoded = pnf_prepare(body_fields, std::move(encoded), child_encode,
                                  /*enabled=*/true, image_count, has_documents,
                                  dispatch_originals);
            encoded = server_identifier_spelling::prepare_pdf_tasks(
                body_fields, std::move(encoded), child_encode,
                /*enabled=*/true, has_documents, image_count, dispatch_originals);
            encoded = server_identifier_spelling::prepare_many_image_tasks(
                body_fields, std::move(encoded), child_encode, image_count,
                has_documents, dispatch_originals);
            encoded = server_identifier_spelling::prepare_fallback(
                body_fields, std::move(encoded), child_encode);
        }
        // The merge-back (backend.py:874): the builders' record/tasks land
        // on the plan surface. The reference merges and stamps OUTSIDE the
        // builders' `if not detail_view` block (:846-872, :874-877): under
        // detail_view the builders were skipped, so the merge is the
        // identity - but the tail stamp adds a key unconditionally.
        record = std::move(encoded.record);
        forecasts = std::move(encoded.forecasts);
        record["_ar_tasks"] = std::move(encoded.tasks);
        // The tail stamp (backend.py:874-876): the cache's per-request flag
        // (backend.py:1299-1303), computed above - not a lazy-cache default.
        record["_first_item_list_gating"] = share_description;
        // _ar_media_groups (backend.py:877-883): ruled out - the salt
        // deviation (S5): the warmup consumer (the runner's
        // cache preload) has no port; the salts are inert.

        // ------------------------------------------------------------------
        // 5. the stage triggers (encode-time gates; the runners are S4).
        //    Pin 5 / pin 6.
        // ------------------------------------------------------------------
        // date supplement (backend.py:1307-1350): the eligible fields (the
        // ORIGINAL request fields), minus the printed_temporal names, the
        // ones the DateSource allows. The media guard (backend.py:1312:
        // fields and no images and no documents) is explicit from INT-1.
        bool date_supplement = false;
        {
            std::vector<std::string> eligible;
            for (auto fe : body_fields.items()) {
                if (source_dates_eligible(fe.v)) {
                    eligible.push_back(fe.k);
                }
            }
            if (!eligible.empty() && !has_media) {
                std::vector<std::pair<std::string, json>> filtered;
                for (const std::string & name : eligible) {
                    if (!record["_meta"]["printed_temporal"].contains(name)) {
                        filtered.emplace_back(name, body_fields.at(name));
                    }
                }
                if (!filtered.empty()) {
                    source_date_source source(res.state);
                    std::vector<std::string> allowed;
                    for (const auto & [name, spec] : filtered) {
                        if (source.allows(spec)) {
                            allowed.push_back(name);
                        }
                    }
                    if (!allowed.empty()) {
                        // F2 (backend.py:1319-1350): the reference stores
                        // the FULL supplement (dated re-encode, source,
                        // names, date_eos) at encode time; the executor's
                        // date stage reads source_text/names/dated off it
                        // (server-executor.cpp:1064-1074) and the runner
                        // decodes dated. The re-encode needs the planning
                        // side's tokenization placement (the HTTP-thread
                        // encode above, :989-996): run_chain has no
                        // prompt-encode seam (chain_seams.encode is the
                        // raw surgery surface only), so the plan half
                        // produces dated + date_eos here (evolution (g)).
                        // the internal fields (backend.py:1322-1329):
                        // type:text, the original nullable (default
                        // True), INSTRUCTION + "\n" + the original
                        // instructions.
                        json internal_fields = json::object();
                        for (const auto & [name, spec] : filtered) {
                            if (std::find(allowed.begin(), allowed.end(), name)
                                    == allowed.end()) {
                                continue;
                            }
                            const json * nullable_p = si_jget(spec, "nullable");
                            const json * instructions_p = si_jget(spec, "instructions");
                            json internal_spec = json::object();
                            internal_spec["type"] = "text";
                            internal_spec["nullable"] = nullable_p == nullptr
                                ? true
                                : json_value_truthy(*nullable_p);
                            std::string instructions(source_dates_instruction);
                            instructions += "\n";
                            if (instructions_p != nullptr
                                    && instructions_p->is_string()) {
                                instructions += instructions_p->get<std::string>();
                            }
                            internal_spec["instructions"] = std::move(instructions);
                            internal_fields[name] = std::move(internal_spec);
                        }
                        // the re-encode (backend.py:1330-1333): the
                        // ValueError domain is std::invalid_argument; on
                        // throw the reference returns the main encode with
                        // NO supplement (:1332-1333) - mirrored (the flag
                        // stays false, the record keeps no supplement).
                        bool dated_ok = false;
                        json dated = json::object();
                        try {
                            json dated_rec = json::object();
                            dated_rec["fields"] = internal_fields;
                            dated_rec["input"] = res.state;
                            // ar_route_tasks reads _source_row_inputs (its
                            // KeyError domain); the gates key feeds
                            // ar_score_tokens (empty -> no "false" score,
                            // backend.py:962-967).
                            dated_rec["_source_row_inputs"] = json::object();
                            dated_rec["_source_row_gates"] = json::array();
                            // the routing grammars are the fallback's (the
                            // constraint provider stays null - GEN-2a
                            // state, :982-985); the per-name overwrite
                            // below replaces every entry (the internal
                            // fields ARE the allowed names).
                            std::vector<server_extraction_generative::ar_task>
                                dated_tasks =
                                    server_extraction_generative::ar_route_tasks(
                                        dated_rec, ctx, /*provider=*/nullptr);
                            // the tokenization loop mirrors the main
                            // record's (the polarity contract at the source
                            // encode above): the prefix's template markers
                            // atomic (backend.py:743-748), the state's source
                            // ids reused (the same text, the same raw encode,
                            // backend.py:738), the footer tail reused
                            // (atomic, backend.py:740). The internal fields
                            // carry no row inputs.
                            json ar_tasks = json::array();
                            json ar_constraints = json::object();
                            for (const auto & task : dated_tasks) {
                                std::vector<int32_t> prefix_ids;
                                extraction.encode(task.prompt_prefix,
                                                  /*add_special=*/false,
                                                  /*split_special=*/true,
                                                  prefix_ids);
                                std::vector<int32_t> ids = std::move(prefix_ids);
                                ids.insert(ids.end(), source_ids.begin(),
                                           source_ids.end());
                                ids.insert(ids.end(), tail_ids.begin(),
                                           tail_ids.end());
                                json ids_json = json::array();
                                for (const int32_t id : ids) {
                                    ids_json.push_back(id);
                                }
                                json triple = json::array();
                                triple.push_back(json(task.name));
                                triple.push_back(std::move(ids_json));
                                triple.push_back(json());  // media: text-only None
                                ar_tasks.push_back(std::move(triple));
                                ar_constraints[task.name] = task.grammar;
                            }
                            dated_rec["_ar_tasks"] = std::move(ar_tasks);
                            dated_rec["_ar_constraints"] = std::move(ar_constraints);
                            // the runner-facing minimal _meta (the receipt
                            // auxiliary's shape, backend.py:1219): the date
                            // path reads no _meta key - ar_cap_for reads
                            // fields + _ar_max_output_tokens (absent on
                            // both records -> the default cap),
                            // ar_score_tokens reads _source_row_gates, the
                            // runner reads the markers + tasks. Full-encode
                            // _meta parity is fixture territory.
                            json dated_meta = json::object();
                            json dated_contract = json::object();
                            dated_contract["fields"] = json::object();
                            dated_meta["extraction_contract"] =
                                std::move(dated_contract);
                            dated_rec["_meta"] = std::move(dated_meta);
                            dated = std::move(dated_rec);
                            dated_ok = true;
                        } catch (const std::invalid_argument &) {
                            dated_ok = false;
                        }
                        if (dated_ok) {
                            // the constraints overwrite (backend.py:1334-
                            // 1340, OUTSIDE the encode try):
                            // source.constraint for every allowed name.
                            // The marker + flag update (backend.py:1341-
                            // 1345): _ar_source/_ar_sources present (the
                            // runner tests presence only, :1036-1037),
                            // _null_recovery true (the date batch skips
                            // null recovery, backend.py:1066).
                            for (const std::string & name : allowed) {
                                const json & internal_spec =
                                    internal_fields.at(name);
                                dated["_ar_constraints"][name] =
                                    source.constraint(
                                        internal_spec.at("nullable").get<bool>());
                            }
                            dated["_ar_source"] =
                                dated.at("_ar_tasks").empty() ? json() : json(true);
                            dated["_ar_sources"] = json::object();
                            for (const std::string & name : allowed) {
                                dated["_ar_sources"][name] = json(true);
                            }
                            dated["_null_recovery"] = true;
                            date_supplement = true;
                            json names_json = json::array();
                            for (const std::string & name : allowed) {
                                names_json.push_back(json(name));
                            }
                            json supplement = json::object();
                            supplement["source_text"] = res.state;
                            supplement["names"] = std::move(names_json);
                            supplement["dated"] = std::move(dated);
                            // date_eos: the encode tuple's eos (backend.py:
                            // 1331) = the ar_eos vocab id; the context
                            // resolves it (server-extraction.h:77-81). A
                            // miss leaves the supplement without date_eos
                            // -> the runner throws loudly (the stage
                            // swallows + traces).
                            const std::optional<int32_t> date_eos =
                                extraction.token_id("ar_eos");
                            if (date_eos.has_value()) {
                                supplement["date_eos"] = *date_eos;
                            }
                            record["_date_supplement"] = std::move(supplement);
                        }
                    }
                }
            }
        }
        // receipt totals (backend.py:1351-1366): the ClairicFlashModel
        // identity gate - paladin IS the clairic-flash server (the fork's
        // purpose; the extraction-head support gate lives at the handler),
        // and the media guard is explicit from INT-1.
        std::vector<std::string> receipt_names;
        {
            json gate_source = json::object();
            gate_source["input"] = res.state;
            gate_source["fields"] = body_fields;
            for (auto fe : body_fields.items()) {
                if (server_receipt_totals::eligible(gate_source, fe.k, has_media)) {
                    receipt_names.push_back(fe.k);
                }
            }
        }
        const bool receipt_totals = !receipt_names.empty();
        if (receipt_totals) {
            json names_json = json::array();
            for (const std::string & name : receipt_names) {
                names_json.push_back(json(name));
            }
            record["_receipt_sum_fields"] = std::move(names_json);
        }

        // ------------------------------------------------------------------
        // 6. the admission facts (the ENCODE-guard shape,
        //    server-executor.h:352-356): the typed-item prompt length and the
        //    pooled span count - exactly the two numbers the head-only path
        //    checks at server-context.cpp:4079-4092. fill_task on a
        //    throwaway task: the HTTP-thread tokenization recorded above.
        // ------------------------------------------------------------------
        chain_plan plan;
        plan.record = std::move(record);
        // S3c: the dispatch may restructure the task list (the row builders
        // drop the parent + previous children and append the row children;
        // party replaces in place) and the children's grammars merge into
        // _ar_constraints -> rebuild plan.tasks from the post-dispatch
        // triples (the pass-1 loop pairs them index-aligned). The typed
        // prompt fields are encode-time inputs, consumed by the task loop
        // above; the post-plan consumers read name + grammar only. The
        // text-only path keeps the moved typed tasks.
        if (has_media) {
            plan.tasks.clear();
            plan.task_view_images.clear();
            plan.task_view_grids.clear();
            const json & dispatched = plan.record.at("_ar_tasks");
            const json & constraints = plan.record.at("_ar_constraints");
            for (const json & triple : dispatched) {
                const std::string name = triple.at(0).get<std::string>();
                server_extraction_generative::ar_task task;
                task.name = name;
                const json * grammar = si_jget(constraints, name);
                task.grammar = grammar != nullptr ? *grammar : json();
                plan.tasks.push_back(std::move(task));
                // The view association: the payload-slot handle (S3c-2d) -
                // no handle = a base-media task (the shared surface; the
                // pre-S3c behavior).
                std::vector<clair_vision::rgb_bitmap> view_rasters;
                std::vector<server_extraction_media::image_grid> view_grids;
                const json & payload = triple.at(2);
                if (payload.is_array() && !payload.empty()
                    && payload.at(0).is_object()) {
                    const json * handle = si_jget(payload.at(0), "paladin_view");
                    if (handle != nullptr && handle->is_number_integer()) {
                        const int64_t idx = handle->get<int64_t>();
                        if (idx < 0
                            || static_cast<size_t>(idx) >= view_table.size()) {
                            throw std::runtime_error(
                                "server_integration: view handle "
                                + std::to_string(idx) + " out of range");
                        }
                        view_rasters = view_table[static_cast<size_t>(idx)].first;
                        view_grids = view_table[static_cast<size_t>(idx)].second;
                    }
                }
                plan.task_view_images.push_back(std::move(view_rasters));
                plan.task_view_grids.push_back(std::move(view_grids));
                // the admission fact follows the post-dispatch ids (the
                // pre-dispatch value under-reports a view child's longer
                // prompt; the F3 max_length gate re-checks at decode).
                ar_max_prompt_tokens = std::max(ar_max_prompt_tokens,
                                                static_cast<int64_t>(triple.at(1).size()));
            }
        } else {
            plan.tasks = std::move(tasks);
        }
        plan.forecasts = std::move(forecasts);
        plan.date_supplement = date_supplement;
        plan.receipt_totals = receipt_totals;
        plan.ar_max_prompt_tokens = ar_max_prompt_tokens;
        // INT-1 S3a: the media surface (the S2 evolution (j) fields). The
        // head side (head_has_media) + the usage seed are S3b (the
        // typed-item splice, fill_task).
        plan.has_media = has_media;
        plan.media_images = std::move(prepared.images);
        plan.media_original_images = std::move(prepared.original_images);
        plan.media_grids = std::move(media_grids);
        // Evolution 2026-12-18 (c, the authorized template-surgery site):
        // the chat-template header/footer — the date-supplement re-encode
        // prefixes (server-integration.h:104-110); task-prefix surgery
        // recovers them only while tasks is non-empty.
        plan.header_text = ctx.header_text;
        plan.footer_text = ctx.footer_text;
        plan.has_head = !res.fields.empty();
        plan.head_request = res;  // fill_task input, valid iff has_head
        // Evolution 2026-12-18 (h): the S5 answers domain — every request
        // field as (name, type) in body order. The reference iterates
        // request.fields.items() for the answers (backend.py:1562-1565);
        // parse_request splits the fields into the head + generated
        // vectors and the body order across the two is lost, so the
        // tail's iteration domain is captured here, where the body is
        // still in hand. parse_request has validated every spec's type.
        for (const auto & body_field : body_fields.items()) {
            plan.answer_fields.emplace_back(
                    body_field.k, body_field.v.at("type").get<std::string>());
        }
        if (plan.has_head) {
            server_task task;
            // INT S3b: the head-side media splice. The prepared grids ride
            // the plan (moved above); the pad id resolves through the vocab
            // seam - a miss is loud (the S3a contract, the AR side's scan).
            server_extraction_media_head media_head;
            if (plan.has_media) {
                media_head.has_media = true;
                media_head.pad_run_tokens.reserve(plan.media_grids.size());
                for (const auto & grid : plan.media_grids) {
                    media_head.pad_run_tokens.push_back(
                        static_cast<size_t>(grid.tokens));
                }
                const std::optional<int32_t> pad_id =
                    extraction.token_id(server_extraction_media::image_pad_token);
                if (!pad_id.has_value()) {
                    throw std::runtime_error("plan seam: the vocab lacks the "
                                             "image pad token '<|image_pad|>'");
                }
                media_head.pad_id = *pad_id;
            }
            // S6 QA F5: the write-only pad-offset descriptor is gone - the
            // serve side re-scans the head's pad runs (the record-only out
            // param would feed nobody).
            extraction.fill_task(plan.head_request, task, media_head, nullptr);
            plan.head_prompt_tokens = task.n_tokens();
            plan.head_span_count = (int64_t) task.decision.span_types.size();
            // Evolution 2026-12-18 (ac38f4618, the authorized head-fill
            // site): the head_read seam's actual inputs — the fill_task'd
            // prompt ids + the span types (chain_plan.head_tokens /
            // head_span_types) + the per-token span map (head_span,
            // evolution (i)).
            plan.head_tokens = task.tokens.get_tokens();
            plan.head_span_types = task.decision.span_types;
            plan.head_span = task.decision.span;
            if (media_head.has_media) {
                // the head-side media flag (S2): the typed-item prompt
                // carries the pad-expanded media splice; the serve side
                // re-scans the pad runs (S6 QA F5).
                plan.head_has_media = true;
            }
        }
        return plan;
    }
    // unreachable: the scoping block above always returns
}

namespace {

// ---------------------------------------------------------------------------
// S4 integration-side helpers + the d/e runners (the date/receipt _ar_all
// mirrors over the shared runner primitives; the integration-side write-set: this
// module - the generative factories cover a/b/c only).
// ---------------------------------------------------------------------------

// backend.py:63-69 common_prefix: (first, last) = the lexicographic min/
// max of the id lists, then first[:length] up to the first divergence
// (the default: the shorter length). The empty sequence is the
// reference's min() ValueError domain (the stage swallows).
std::vector<int32_t> si_common_prefix(const std::vector<std::vector<int32_t>> & all) {
    if (all.empty()) {
        throw std::runtime_error("common_prefix: min() arg is an empty sequence");
    }
    const std::vector<int32_t> & first = *std::min_element(all.begin(), all.end());
    const std::vector<int32_t> & last = *std::max_element(all.begin(), all.end());
    size_t length = 0;
    while (length < first.size() && length < last.size()
            && first[length] == last[length]) {
        ++length;
    }
    return std::vector<int32_t>(first.begin(),
                                first.begin() + static_cast<ptrdiff_t>(length));
}

// The decode adapter's fact mapping: decode_result -> ar_answer_meta
// (generative.h:351-355: llama_token -> int64, LLAMA_TOKEN_NULL -> -1;
// the six decode facts; the runner owns the eos/null id overwrites).
server_extraction_generative::ar_answer_meta si_runner_meta(
    const server_generative_decode::decode_result & decoded) {
    server_extraction_generative::ar_answer_meta meta;
    meta.text = decoded.text;
    meta.finished_by_stop = decoded.finished_by_stop;
    meta.matched_stop_token = decoded.matched_stop_token == LLAMA_TOKEN_NULL
        ? -1 : static_cast<int64_t>(decoded.matched_stop_token);
    meta.completion_tokens = decoded.completion_tokens;
    for (const auto & entry : decoded.output_token_logprobs) {
        meta.output_token_logprobs.push_back(
            {entry.first, entry.second == LLAMA_TOKEN_NULL ? -1 : entry.second});
    }
    for (const auto & entry : decoded.first) {
        meta.first_token_logprobs.push_back(
            {entry.first, entry.second == LLAMA_TOKEN_NULL ? -1 : entry.second});
    }
    meta.eos_token_id = -1;
    meta.null_token_id = -1;
    return meta;
}

// Stage d (backend.py:1424-1454 + the _ar_all mirror): decode the dated
// re-encode over the dated record. The repair IS the supplement
// {source_text, names, dated, date_eos} (server-executor.cpp:1114-1118).
server_executor::stage_runner si_date_runner(
    server_extraction_generative::runner_seams seams) {
    return [seams = std::move(seams)](const json & repair,
                                      int64_t /*budget_ms*/) {
        // budget_ms is deliberately NOT inspected (the runner precedent,
        // server-extraction-generative.h:372-375): the binding's context
        // owns the deadline; the runner decodes synchronously per task.
        const json * dated_p = si_jget(repair, "dated");
        const json * eos_p = si_jget(repair, "date_eos");
        if (dated_p == nullptr || !dated_p->is_object()
                || eos_p == nullptr || !eos_p->is_number()) {
            // machine-built contract: the plan side stamps both at encode
            // (evolution (g)); a miss is loud (the stage swallows +
            // traces it, server-executor.cpp:1148-1153).
            throw std::runtime_error(
                "date runner: the supplement lacks dated/date_eos");
        }
        const json & dated = *dated_p;
        const int64_t date_eos = eos_p->get<int64_t>();
        const json & tasks = dated.at("_ar_tasks");
        if (!tasks.is_array()) {
            throw std::runtime_error("date runner: dated._ar_tasks is missing");
        }

        // the per-run token resolutions (once each - the runner_seams
        // precedent): the score names over the dated record's gates
        // (empty by construction -> ["null"] only, backend.py:962-967).
        const std::vector<std::string> score_names =
            server_extraction_generative::ar_score_tokens(dated);
        std::vector<int64_t> score_ids;
        std::optional<int64_t> null_id;
        for (const std::string & score_name : score_names) {
            const int64_t id = seams.token_id(score_name);
            score_ids.push_back(id);
            if (score_name == "null") {
                null_id = id;
            }
        }
        // backend.py:1001: stops = {date_eos} - the runner_seams id
        // domain is int64 (runner_decode_request, generative.h:336-349).
        const std::vector<int64_t> stop_token_ids = {date_eos};

        // one Source per run (pin 6): the encode-time construction
        // (server-extraction-generative.cpp:799-803) - the S3 precedent
        // (server-integration.cpp:1231-1240): normalize_whitespace =
        // true. The dated record carries the presence marker (the plan
        // side, :1038 pattern).
        const json * marker_p = si_jget(dated, "_ar_source");
        const bool has_source = marker_p != nullptr && !marker_p->is_null();
        std::optional<server_grounding::Source> source;
        if (has_source) {
            source.emplace(dated.at("input").get<std::string>(),
                           /*normalize_whitespace=*/true);
        }

        std::map<std::string, server_executor::requery_answer> answers;
        for (const json & triple : tasks) {
            const std::string name = triple.at(0).get<std::string>();
            std::vector<int64_t> ids;
            for (const json & id : triple.at(1)) {
                ids.push_back(id.get<int64_t>());
            }
            const json & spec = dated.at("fields").at(name);

            // the grammar: the dated record's constraints (the plan side
            // overwrote every allowed name with source.constraint -
            // backend.py:1334-1340); the fallback else-branch mirrors the
            // _ar_all contract (backend.py:1006-1009).
            const json * constraint_p =
                si_jget(dated.at("_ar_constraints"), name);
            json grammar = constraint_p != nullptr
                ? *constraint_p
                : server_extraction_generative::ar_task_grammar_fallback(spec);

            // the decode request (the runner core's shape,
            // server-extraction-generative.cpp:830-838): the binding maps
            // onto the live-context entry; the media passes through as-is
            // (the dated tasks are text-only by construction - triple [2]
            // is null, but the mirror reads it).
            const json * media_p = &triple.at(2);
            server_extraction_generative::runner_decode_request request;
            request.name = name;
            request.prompt_tokens = ids;
            request.grammar = std::move(grammar);
            request.max_new_tokens =
                server_extraction_generative::ar_cap_for(
                    dated, name, static_cast<int64_t>(ids.size()),
                    seams.max_length);
            request.stop_token_ids = stop_token_ids;
            request.score_ids = score_ids;
            request.media = media_p->is_null() ? nullptr : media_p;
            // the seam returns the meta directly (the binding's
            // decode_result -> ar_answer_meta mapping, generative.h:351-355).
            server_extraction_generative::ar_answer_meta meta =
                seams.decode(request);
            // the runner owns the id resolution (the core's :839-843).
            meta.eos_token_id = date_eos;
            meta.null_token_id = null_id.has_value() ? *null_id : -1;

            // the ctx (backend.py:1029-1043; the runner core's mirror,
            // server-extraction-generative.cpp:847-885): evidence when
            // the grounding gate applies over the marker; provenance when
            // the media is null (always - text-only) and the spec's
            // "knowledge" is not truthy; ctx.source = the record's
            // input. The dated gates are empty by construction -> no
            // excluded_token_id.
            server_extraction_generative::ar_answer_context ctx;
            if (has_source
                    && server_extraction_generative::ar_grounding_applies(
                           spec, media_p != nullptr)) {
                ctx.evidence = &*source;
            }
            const json * knowledge = si_jget(spec, "knowledge");
            const bool knowledge_truthy =
                knowledge != nullptr && json_value_truthy(*knowledge);
            if (media_p == nullptr && has_source && !knowledge_truthy) {
                ctx.provenance = &*source;
            }
            ctx.source = dated.at("input").get<std::string>();

            // the envelope (the core's :886-896): tokens =
            // completion_tokens (incl. EOS, native.py:433),
            // retry_task_len = the task's id count, prediction = the
            // scalar_result. Duplicate names: last wins (pin 8).
            server_executor::requery_answer answer;
            answer.tokens = meta.completion_tokens;
            answer.retry_task_len = static_cast<int64_t>(ids.size());
            answer.prediction = server_extraction_generative::ar_scalar_result(
                meta, spec, ctx);
            answers[name] = std::move(answer);
        }

        // the guards (backend.py:1046-1065): AFTER the full assembly pass
        // - the confidence scan first, then the p_null scan (the runner
        // precedent, server-extraction-generative.cpp:899-918).
        for (const auto & entry : answers) {
            if (!entry.second.prediction.contains("confidence")) {
                throw std::runtime_error(
                    "Transformers omitted generation log probabilities");
            }
        }
        for (const auto & entry : answers) {
            if (!entry.second.prediction.contains("p_null")) {
                throw std::runtime_error(
                    "Transformers omitted null-token log probabilities");
            }
        }
        return answers;
    };
}

// Stage e (backend.py:1455-1482 + the _complete_receipt_sums mirror
// :1226-1291): the selector batches over the prepared packets. The repair
// carries {record, predictions, prepared: [{name, packet}]}
// (server-executor.cpp:1229-1238); the runner builds each field's
// auxiliary (backend.py:1206-1220), tokenizes the selector prompts
// through the chat-template seam, decodes in batches of 32 (cap 8),
// reports the progress, and returns the per-occurrence decisions - the
// executor stamps raw_json + validates + updates
// (server-executor.cpp:1245-1318).
server_executor::receipt_runner si_receipt_runner(
    server_extraction_generative::runner_seams seams,
    std::function<std::vector<int32_t>(const std::string &)> selector_encode) {
    return [seams = std::move(seams),
            selector_encode = std::move(selector_encode)](
               const json & repair, int64_t /*budget_ms*/,
               server_executor::receipt_progress & progress) {
        // budget_ms is deliberately NOT inspected (the runner precedent,
        // server-extraction-generative.h:372-375).
        if (!selector_encode) {
            throw std::runtime_error(
                "receipt runner: the selector_encode seam is required "
                "(caller contract)");
        }
        // the per-run token resolutions (once each): the receipt eos is
        // the chain's ar_eos (backend.py:1460 passes the pass-1 eos).
        // The auxiliary carries no _source_row_gates -> ar_score_tokens
        // is ["null"] only (backend.py:962-967).
        const int64_t eos = seams.token_id("ar_eos");
        const int64_t null_id = seams.token_id("null");
        // backend.py:1001/:962-967: stops = {ar_eos}; the auxiliary
        // carries no _source_row_gates -> score = ["null"] only. The
        // runner_seams id domain is int64 (generative.h:336-349).
        const std::vector<int64_t> stop_token_ids = {eos};
        const std::vector<int64_t> score_ids = {null_id};

        std::map<std::string,
                 std::map<std::string,
                          server_executor::receipt_selector_answer>> decisions_all;
        const json * prepared_p = si_jget(repair, "prepared");
        if (prepared_p == nullptr || !prepared_p->is_array()) {
            throw std::runtime_error(
                "receipt runner: the repair lacks prepared");
        }
        for (const json & entry : *prepared_p) {
            const std::string name = entry.at("name").get<std::string>();
            const json & packet = entry.at("packet");
            // the auxiliary (backend.py:1206-1220): the selector tasks
            // (prompt -> chat-template render + encode; the context gate
            // is the exact ValueError message), the boolean field specs,
            // the per-occurrence grammars, the common prefix, the fixed
            // cap 8 + the recovery flag. _cache_salt (backend.py:1216):
            // no port consumer (the stateless decode note,
            // server-extraction-generative.cpp:614) - skipped.
            std::vector<json> aux_tasks;
            json aux_fields = json::object();
            json aux_constraints = json::object();
            std::vector<std::vector<int32_t>> all_ids;
            const json & packet_tasks = packet.at("tasks");
            for (const json & task : packet_tasks) {
                const std::string occurrence =
                    task.at("occurrence_id").get<std::string>();
                const std::vector<int32_t> ids =
                    selector_encode(task.at("prompt").get<std::string>());
                // backend.py:1201-1205: the empty-or-overlong gate.
                if (ids.empty()
                        || (seams.max_length > 0
                            && static_cast<int64_t>(ids.size())
                                   > seams.max_length)) {
                    throw std::runtime_error(
                        "Receipt selector exceeds the model context; "
                        "no input was truncated");
                }
                json ids_json = json::array();
                for (const int32_t id : ids) {
                    ids_json.push_back(id);
                }
                json triple = json::array();
                triple.push_back(json(occurrence));
                triple.push_back(std::move(ids_json));
                triple.push_back(json());  // media: text-only None
                aux_tasks.push_back(std::move(triple));
                aux_constraints[occurrence] = task.at("grammar");
                json field_spec = json::object();
                field_spec["type"] = "boolean";
                field_spec["nullable"] = true;
                aux_fields[occurrence] = std::move(field_spec);
                all_ids.push_back(ids);
            }
            json auxiliary = json::object();
            auxiliary["input"] = repair.at("record").at("input");
            auxiliary["fields"] = std::move(aux_fields);
            auxiliary["_ar_tasks"] = std::move(aux_tasks);
            auxiliary["_ar_constraints"] = std::move(aux_constraints);
            {
                const std::vector<int32_t> prefix = si_common_prefix(all_ids);
                json prefix_json = json::array();
                for (const int32_t id : prefix) {
                    prefix_json.push_back(id);
                }
                auxiliary["_ar_prefix"] = std::move(prefix_json);
            }
            auxiliary["_null_recovery"] = true;
            auxiliary["_ar_max_output_tokens"] = 8;
            json aux_meta = json::object();
            json aux_contract = json::object();
            aux_contract["fields"] = json::object();
            aux_meta["extraction_contract"] = std::move(aux_contract);
            auxiliary["_meta"] = std::move(aux_meta);

            auto & decisions = decisions_all[name];
            const size_t total = auxiliary.at("_ar_tasks").size();
            for (size_t start = 0; start < total; start += 32) {
                // the batch ({**auxiliary} + the slice + the first-batch
                // prefix, backend.py:1250-1255). _completed_generation_
                // usage (backend.py:1254): the reference hands the
                // progress dict to the engine for usage stamping; the
                // ported sequential decode has no engine-side accounting
                // - the runner owns progress (the key skipped).
                json batch = auxiliary;
                json slice = json::array();
                const size_t end = std::min(total, start + 32);
                for (size_t i = start; i < end; ++i) {
                    slice.push_back(auxiliary.at("_ar_tasks").at(i));
                }
                batch["_ar_tasks"] = std::move(slice);
                batch["_ar_prefix"] = start == 0 ? auxiliary.at("_ar_prefix")
                                                 : json();  // None

                // the _ar_all mirror over the batch, in the reference's
                // exact order (backend.py:1013-1065): decode every task,
                // THEN the usage extend (:1015-1027 - the internal site
                // the receipt path fires; the outer :1258-1260 site is
                // dead here, the internal extend already moved the
                // count), THEN the assembly (:1028-1044), THEN the
                // guards (:1046-1065) - a throw past the extend still
                // counts this batch (the executor's partial accounting,
                // backend.py:1478-1481 reads the progress outside the
                // try, server-executor.cpp:1325-1348).
                const json & batch_tasks = batch.at("_ar_tasks");
                struct decoded_task {
                    std::string occurrence;
                    int64_t task_len = 0;
                    server_extraction_generative::ar_answer_meta meta;
                    const json * spec = nullptr;  // into batch fields (alive)
                };
                std::vector<decoded_task> tasks_decoded;
                tasks_decoded.reserve(batch_tasks.size());
                for (const json & triple : batch_tasks) {
                    const std::string occurrence =
                        triple.at(0).get<std::string>();
                    std::vector<int64_t> ids;
                    for (const json & id : triple.at(1)) {
                        ids.push_back(id.get<int64_t>());
                    }
                    const json & spec = batch.at("fields").at(occurrence);
                    const json * constraint_p =
                        si_jget(batch.at("_ar_constraints"), occurrence);
                    json grammar = constraint_p != nullptr
                        ? *constraint_p
                        : server_extraction_generative::
                              ar_task_grammar_fallback(spec);
                    // the decode request (the runner core's shape,
                    // server-extraction-generative.cpp:830-838); the cap:
                    // the auxiliary's _ar_max_output_tokens = 8
                    // (backend.py:1218) - the selector's fixed cap. The
                    // selector tasks are text-only (aux triple [2] =
                    // null) -> media stays null.
                    server_extraction_generative::runner_decode_request request;
                    request.name = occurrence;
                    request.prompt_tokens = ids;
                    request.grammar = std::move(grammar);
                    request.max_new_tokens =
                        server_extraction_generative::ar_cap_for(
                            batch, occurrence,
                            static_cast<int64_t>(ids.size()),
                            seams.max_length);
                    request.stop_token_ids = stop_token_ids;
                    request.score_ids = score_ids;
                    request.media = nullptr;
                    server_extraction_generative::ar_answer_meta meta =
                        seams.decode(request);
                    meta.eos_token_id = eos;
                    meta.null_token_id = null_id;
                    tasks_decoded.push_back(
                        {occurrence, static_cast<int64_t>(ids.size()), meta,
                         &spec});
                }
                // the usage extend (backend.py:1015-1027): tasks += the
                // batch triples, readings += {"tokens": completion_tokens}
                // per task - parallel by construction. The executor reads
                // task_ids_len(triple) + readings[i]["tokens"]
                // (server-executor.cpp:1329-1348).
                for (const json & triple : batch_tasks) {
                    progress.tasks.push_back(
                        {triple.at(0), triple.at(1), triple.at(2)});
                }
                for (const decoded_task & task : tasks_decoded) {
                    progress.readings.push_back(
                        json{{"tokens", task.meta.completion_tokens}});
                }
                // the assembly (backend.py:1028-1044): the scalar result
                // per task. The ctx: the auxiliary carries no _ar_source
                // -> no evidence/provenance (the presence gate, gen
                // cpp:853-885); no gates -> no excluded; ctx.source =
                // the batch's input. Duplicate occurrences: last wins
                // (pin 8).
                std::map<std::string,
                         server_executor::receipt_selector_answer> batch_answers;
                for (const decoded_task & task : tasks_decoded) {
                    server_extraction_generative::ar_answer_context ctx;
                    ctx.source = batch.at("input").get<std::string>();
                    server_executor::receipt_selector_answer answer;
                    answer.tokens = task.meta.completion_tokens;
                    answer.task_len = task.task_len;
                    answer.prediction =
                        server_extraction_generative::ar_scalar_result(
                            task.meta, *task.spec, ctx);
                    batch_answers[task.occurrence] = std::move(answer);
                }
                // the guards (backend.py:1046-1065): AFTER the full
                // assembly pass - the confidence scan first, then the
                // p_null scan (the runner precedent). A throw skips the
                // decisions merge below; the extend above already
                // counted the batch.
                for (const auto & answer_entry : batch_answers) {
                    if (!answer_entry.second.prediction.contains("confidence")) {
                        throw std::runtime_error(
                            "Transformers omitted generation log "
                            "probabilities");
                    }
                }
                for (const auto & answer_entry : batch_answers) {
                    if (!answer_entry.second.prediction.contains("p_null")) {
                        throw std::runtime_error(
                            "Transformers omitted null-token log "
                            "probabilities");
                    }
                }
                // decisions.update (backend.py:1261-1267): the executor
                // stamps raw_json from "raw" itself
                // (server-executor.cpp:1244-1253).
                for (auto & [occ, answer] : batch_answers) {
                    decisions[occ] = std::move(answer);
                }
            }
        }
        return decisions_all;
    };
}

}  // namespace

chain_result run_chain(const chain_plan & plan, const chain_seams & seams) {
    // === Pass 1 (backend.py:1397-1411) + the normalize chain (:1412-1414) ===
    // S3 (orchestrator, inline). The reference gathers concurrently through
    // one shared _ar_all future (backend.py:952-955); the sequential seam is
    // order-independent (server-generative-decode.h:67-75) and the launch
    // order is mirrored: tasks first, the typed item last (:1397-1403).
    const json & record = plan.record;

    // Caller contracts, loud and local (server-integration.h:148-150).
    if (plan.has_head && (!seams.head_read || !seams.format_answers)) {
        throw std::runtime_error(
            "run_chain: has_head requires the head_read + format_answers "
            "seams (caller contract)");
    }
    if (!plan.tasks.empty() && !seams.decode) {
        throw std::runtime_error(
            "run_chain: the decode seam is required for AR tasks "
            "(caller contract)");
    }

    // the pass-1 deadline (backend.py:1377 + :1403-1406): the reference
    // fails the request when the gather outlives admission + 600 s
    // (REQUEST_TIMEOUT_SECONDS, backend.py:420); the serial loop mirrors
    // the wait_for at task boundaries + before the typed read. The origin
    // and the constant mirror the executor's chain_budget (server-
    // executor.cpp's deadline_ms, ref::request_timeout_s); admission_ms
    // == 0 (the battery) falls back to the chain-entry clock, the same
    // rule as opts.start_ms below.
    const int64_t start_ms = plan.admission_ms != 0
        ? plan.admission_ms
        : std::chrono::duration_cast<std::chrono::milliseconds>(
              std::chrono::steady_clock::now().time_since_epoch())
              .count();
    const int64_t deadline_ms =
        start_ms + server_executor::ref::request_timeout_s * 1000;
    const auto now_ms = []() {
        return std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    };

    // --- the task ids + the F3 gate (backend.py:778-781) ---
    // The plan half tokenized the prompts on the HTTP thread (integration
    // cpp: the record._ar_tasks build, [[name, ids, media], ...], the same
    // loop as plan.tasks - index-aligned). The reference gates ANY overlong
    // task before ANY decode; the gate fires here, before the loop.
    // max_length: chain_seams evolution (d) - 0 disables (test affordance;
    // every binding fills it from settings.max_length).
    std::vector<std::vector<llama_token>> task_ids(plan.tasks.size());
    for (size_t i = 0; i < plan.tasks.size(); ++i) {
        const json & triple = record.at("_ar_tasks").at(i);
        for (const json & id : triple.at(1)) {
            task_ids[i].push_back(static_cast<llama_token>(id.get<int64_t>()));
        }
        if (seams.max_length > 0
            && static_cast<int64_t>(task_ids[i].size()) > seams.max_length) {
            throw std::runtime_error(
                "AR input exceeds the model context; no input was truncated");
        }
    }

    // --- the per-run token resolutions (backend.py:962-967, 1001) ---
    // Once per run (the runner precedent, server-extraction-generative.h:294):
    // the ar_eos stop + the score names through the seam.
    const std::optional<int32_t> eos = seams.token_id("ar_eos");
    std::vector<llama_token> stop_token_ids;
    if (eos.has_value()) {
        stop_token_ids.push_back(static_cast<llama_token>(*eos));
    }
    std::vector<llama_token> score_ids;
    std::optional<int64_t> null_id;
    for (const std::string & score_name :
         server_extraction_generative::ar_score_tokens(record)) {
        const std::optional<int32_t> id = seams.token_id(score_name);
        if (!id.has_value()) {
            // unknown name -> no entry; the omission guards downstream
            // surface the domain (backend.py:341-353).
            continue;
        }
        score_ids.push_back(static_cast<llama_token>(*id));
        if (score_name == "null") {
            null_id = static_cast<int64_t>(*id);
        }
    }
    // The excluded "false" id (backend.py:963-966, 1037): resolved only with
    // non-empty gates; membership is per-name (the in_row_gates pattern,
    // server-extraction-generative.cpp:638-650).
    const json * gates = si_jget(record, "_source_row_gates");
    std::optional<int64_t> false_id;
    if (gates != nullptr && gates->is_array() && !gates->empty()) {
        const std::optional<int32_t> fid = seams.token_id("false");
        if (fid.has_value()) {
            false_id = static_cast<int64_t>(*fid);
        }
    }

    // --- one Source per run (backend.py:783-787; generative.h:296-304) ---
    // The record carries the source PRESENCE markers: _ar_source for a
    // text-only run, _ar_sources per state-variant name for a media run
    // (backend.py:783-788; cpp:1563-1574). A media request without state
    // tasks carries NO marker at all - the runner tests presence only, so
    // there is no Source, no grounding, no provenance (the S5 live probe
    // caught the unconditional build: a receipt's text tasks got grounded
    // against the state text and nulled). The object is rebuilt here from
    // record["input"] (= request.state, cpp:1311; the reference's
    // Source(request.state, normalize_whitespace=True)).
    std::optional<server_grounding::Source> source;
    const json * ar_source_p = si_jget(record, "_ar_source");
    const json * ar_sources_p = si_jget(record, "_ar_sources");
    const bool run_marker =
        (ar_source_p != nullptr && !ar_source_p->is_null())
        || (ar_sources_p != nullptr && ar_sources_p->is_object()
            && !ar_sources_p->empty());
    if (run_marker && !plan.tasks.empty()) {
        source.emplace(record.at("input").get<std::string>(),
                       /*normalize_whitespace=*/true);
    }

    // --- the decode loop: per-task cap + assembly ---
    // The shared per-task contract (generative.h:288-313, the runner pins):
    // cap ar_cap_for, the task's routing-resolved grammar, stops {ar_eos},
    // scores ar_score_tokens, assembly ar_scalar_result over the record's
    // markers. Seam exceptions propagate unchanged (generative.h:355).
    std::vector<std::pair<std::string, json>> task_outputs;
    task_outputs.reserve(plan.tasks.size());

    // --- build all decode requests (per-task grammar; cheap). The
    // deadline boundary (backend.py:1403-1406) is checked at every task
    // boundary here, before the batch's decode.
    std::vector<server_generative_decode::decode_request> requests;
    requests.reserve(plan.tasks.size());
    for (size_t i = 0; i < plan.tasks.size(); ++i) {
        if (now_ms() >= deadline_ms) {
            throw std::runtime_error(
                "the request deadline elapsed during pass-1");
        }
        const server_extraction_generative::ar_task & task = plan.tasks[i];
        server_generative_decode::decode_request request;
        request.grammar = task.grammar;
        request.prompt_tokens = task_ids[i];
        request.max_new_tokens = static_cast<int>(
            server_extraction_generative::ar_cap_for(
                record, task.name,
                static_cast<int64_t>(task_ids[i].size()), seams.max_length));
        request.stop_token_ids = stop_token_ids;
        request.score_ids = score_ids;
        request.capture_logprobs = true;  // backend.py:990-992 always captures
        // S3c: the view tasks decode over their own rasters - the child's
        // pad-runs map to the view grid, and the chain's shared surface
        // would inject the wrong rows (a run/row drift is loud at prefill,
        // server-generative-decode.h:216-219). The binding resolves (and
        // caches) the encoded rows; null = the shared surface rides.
        if (seams.task_media) {
            request.media = seams.task_media(i);
        }
        requests.push_back(std::move(request));
    }

    // --- Lever B1 (shared-prefix prefill): the common prefix across the
    // pass-1 prompts, stamped per request. The serial seam owns the
    // chain's seq state (capture after the first stamped field, restore
    // per field); the BATCH seam cannot carry it (its per-wave whole-seq
    // clear cannot roll the recurrent state back, n_rs_seq=0) - so a
    // stamped chain routes serial. The walk is a per-token common
    // prefix across ALL tasks (the media tasks share the expanded-pad
    // prefix verbatim; text tasks share header+instruction up to the
    // first divergence), with ONE extension: at the first pad token
    // (shared by every media task - the same image rows) the walk
    // CONTINUES past the whole shared pad run, so the stamp spans the
    // image prefix too - the 5,883-token waste the lever exists to
    // cut. The capture re-prefill injects the image rows through the
    // same media surface, so the state is row-identical. A task whose
    // media differs (view tasks) or a single-task chain stamps nothing.
    // The recovery re-queries rebuild prompts separately and ride
    // serial-no-share by design (plan step 3).
    size_t shared_prefix_len = 0;
    // the stamp rides only when every task's media surface is the
    // chain-shared one (or all text-only): a view task's own rasters
    // inject DIFFERENT rows at the shared pad runs, so the prefix KV
    // would not be comparable across fields (the capture's rows and
    // the restore's rows must be the same image). Mixed surfaces drop
    // the stamp entirely - the chain rides the pre-B1 path.
    bool media_uniform = true;
    {
        const server_generative_decode::decode_request & first = requests[0];
        for (size_t i = 1; i < requests.size(); ++i) {
            const bool a = first.media != nullptr;
            const bool b = requests[i].media != nullptr;
            if (a != b || (a && first.media != requests[i].media)) {
                media_uniform = false;
                break;
            }
        }
    }
    // PALADIN_B1_STAMP=0 is the A/B kill-switch (the before/after
    // gate times the same binary with the stamp off); unset = on.
    const char * b1_env = std::getenv("PALADIN_B1_STAMP");
    const bool b1_enabled = b1_env == nullptr || std::string(b1_env) != "0";
    if (requests.size() > 1 && seams.decode && media_uniform && b1_enabled) {
        // The chain-shared media surface attaches inside the decode
        // seams, NOT on the request (request.media carries only a
        // task view override), so on a media chain the walk keys the
        // pad continuation off the vocab constant - the same id the
        // seam encodes with (server-context.cpp:480-491). Text chains
        // keep LLAMA_TOKEN_NULL (no pad runs exist).
        const std::optional<int32_t> pad_vocab =
            plan.has_media
                ? seams.token_id(server_extraction_media::image_pad_token)
                : std::nullopt;
        const llama_token pad_token =
            pad_vocab.has_value()
                ? static_cast<llama_token>(*pad_vocab)
                : LLAMA_TOKEN_NULL;
        const std::vector<llama_token> & first = requests[0].prompt_tokens;
        for (size_t t = 0; t < first.size(); ) {
            bool common = true;
            for (size_t i = 1; i < requests.size(); ++i) {
                const std::vector<llama_token> & other = requests[i].prompt_tokens;
                if (t >= other.size() || other[t] != first[t]) {
                    common = false;
                    break;
                }
            }
            if (!common) {
                break;
            }
            if (first[t] == pad_token) {
                // the shared pad run: every task carries the same image
                // rows (uniform media), so the run spans identically -
                // continue past it. A run that drifts between tasks is
                // template drift; the common check above already fired
                // on any divergence inside the run.
                size_t run = 1;
                while (t + run < first.size() && first[t + run] == pad_token) {
                    ++run;
                }
                t += run;
                shared_prefix_len = t;
                continue;
            }
            ++t;
            shared_prefix_len = t;
        }
        // every stamped prompt must carry a tail (the decode layer is
        // loud on a whole-prompt prefix); a task with NO common token
        // drops the stamp entirely rather than splitting one field out.
        for (const server_generative_decode::decode_request & request : requests) {
            if (shared_prefix_len >= request.prompt_tokens.size()) {
                shared_prefix_len = 0;
                break;
            }
        }
    }
    // Routing (B1 batch-stamp experiment REVERTED 2026-12-26): the
    // stamped-media-chain-on-batch route was measured on the 4070
    // SUPER (T47 18-field fixture): 50 s vs 21 s stamped-serial -
    // 2.4x SLOWER - with a seller_name value drift (ΚΕΦΑΛΟΥΧΙΚΗ ->
    // ΚΕΦΑΛΙΟΥΧΙΚΗ) that no pad-token fix removed. The batch route's
    // per-field prefix restore (llama_state_seq_set_data on 16 seqs)
    // plus the post-batch capture prefill costs more than the serial
    // capture's single re-prefill, and the restored-state decode is
    // not bit-identical to the serial one. Stamped chains ride the
    // SERIAL seam (the pre-B1 routing). The batch-stamp mechanism
    // stays in generative_decode_batch behind the stamp fields (zero
    // by default - byte-identical to pre-B1 when unused).
    const bool route_serial = shared_prefix_len > 0;
    if (shared_prefix_len > 0) {
        for (server_generative_decode::decode_request & request : requests) {
            request.shared_prefix_len = shared_prefix_len;
        }
    }
    if (shared_prefix_len > 0) {
        SRV_INF("lever B1: stamped %zu shared-prefix tokens on a %zu-task chain (%s route)\n",
                shared_prefix_len, requests.size(),
                route_serial ? "serial" : "batch");
    }

    // --- decode: a batch of tasks runs on a context pool in parallel
    // (per-field sequences isolate the per-task grammars; the CPU-bound
    // per-step vocab work overlaps across fields). Media tasks ride the
    // same batch - the batch prefill injects each field's encoded image
    // rows at pad runs on its own sequence. A single task still rides the
    // serial seam, as does a stamped (shared-prefix) chain.
    std::vector<server_generative_decode::decode_result> decoded_all;
    if (!route_serial && seams.decode_parallel && requests.size() > 1) {
        if (now_ms() >= deadline_ms) {
            throw std::runtime_error(
                "the request deadline elapsed during pass-1");
        }
        decoded_all = seams.decode_parallel(requests);
    } else {
        decoded_all.reserve(requests.size());
        // Phase-split probe (plan 20261226_ar-hoist step 1): per-task ms on
        // the serial seam - first task carries the prefix capture, the rest
        // ride restored state (tail prefill + decode). Sums to the chain
        // decode wall; prices decode-parallel routing vs the serial floor.
        int64_t phase_ms_first = 0;
        int64_t phase_ms_rest = 0;
        int64_t phase_ms_rest_max = 0;
        for (size_t i = 0; i < requests.size(); ++i) {
            const int64_t t0 = now_ms();
            decoded_all.push_back(seams.decode(requests[i]));
            const int64_t dt = now_ms() - t0;
            if (i == 0) {
                phase_ms_first = dt;
            } else {
                phase_ms_rest += dt;
                if (dt > phase_ms_rest_max) phase_ms_rest_max = dt;
            }
        }
        SRV_INF("probe: serial chain %zu tasks - first(capture) %lld ms, "
                "rest %lld ms total (avg %.1f, max %lld)\n",
                requests.size(),
                static_cast<long long>(phase_ms_first),
                static_cast<long long>(phase_ms_rest),
                requests.size() > 1
                    ? static_cast<double>(phase_ms_rest) /
                          static_cast<double>(requests.size() - 1)
                    : 0.0,
                static_cast<long long>(phase_ms_rest_max));
    }

    // --- assemble (per-task meta + ar_answer_context + scalar result) ---
    for (size_t i = 0; i < plan.tasks.size(); ++i) {
        const server_extraction_generative::ar_task & task = plan.tasks[i];
        const json & spec = record.at("fields").at(task.name);
        const server_generative_decode::decode_result & decoded = decoded_all[i];

        // decode_result -> ar_answer_meta (generative.h:351-354:
        // llama_token -> int64, LLAMA_TOKEN_NULL -> -1).
        server_extraction_generative::ar_answer_meta meta;
        meta.text = decoded.text;
        meta.finished_by_stop = decoded.finished_by_stop;
        meta.matched_stop_token =
            decoded.matched_stop_token == LLAMA_TOKEN_NULL
                ? -1 : static_cast<int64_t>(decoded.matched_stop_token);
        meta.eos_token_id = eos.has_value() ? static_cast<int64_t>(*eos) : -1;
        meta.completion_tokens = decoded.completion_tokens;
        for (const auto & entry : decoded.output_token_logprobs) {
            meta.output_token_logprobs.push_back(
                {entry.first,
                 entry.second == LLAMA_TOKEN_NULL
                     ? -1 : static_cast<int64_t>(entry.second)});
        }
        for (const auto & entry : decoded.first) {
            meta.first_token_logprobs.push_back(
                {entry.first,
                 entry.second == LLAMA_TOKEN_NULL
                     ? -1 : static_cast<int64_t>(entry.second)});
        }
        meta.null_token_id = null_id.has_value() ? *null_id : -1;

        // ar_answer_context (backend.py:1029-1043; generative.h:296-304):
        // evidence when the grounding gate applies over the marker;
        // provenance when the task's media is null (triple [2],
        // backend.py:1041-1044) and the spec's "knowledge" is not
        // truthy; ctx.source = record["input"] (:1033, the :376
        // text-span fallback); excluded = the "false" id for a gated name.
        server_extraction_generative::ar_answer_context ctx;
        // backend.py:1033-1044: the source argument is the task's marker
        // value (_ar_sources[name] ?? _ar_source - absent for a media
        // request without state tasks, :783-788), gated by
        // applies(spec, the task's media) for the evidence and by
        // media-is-None for the provenance. The media binding is triple
        // [2] of _ar_tasks (index-aligned with plan.tasks, cpp:2186-2194).
        const json & triple = record.at("_ar_tasks").at(i);
        const json * media_p = &triple.at(2);
        const bool task_media = !media_p->is_null();
        const json * marker_p = ar_sources_p != nullptr
            ? si_jget(*ar_sources_p, task.name)
            : nullptr;
        if (marker_p == nullptr) {
            marker_p = ar_source_p;
        }
        const bool marker = marker_p != nullptr && !marker_p->is_null()
            && source.has_value();
        if (marker
            && server_extraction_generative::ar_grounding_applies(
                   spec, task_media)) {
            ctx.evidence = &*source;
        }
        const json * knowledge = si_jget(spec, "knowledge");
        const json knowledge_value =
            knowledge != nullptr ? *knowledge : json();
        if (marker && !task_media && !json_value_truthy(knowledge_value)) {
            ctx.provenance = &*source;
        }
        ctx.source = record.at("input").get<std::string>();
        if (false_id.has_value() && gates != nullptr && gates->is_array()) {
            for (const json & gate : *gates) {
                if (gate.is_string()
                    && gate.get<std::string>() == task.name) {
                    ctx.excluded_token_id = false_id;
                    break;
                }
            }
        }

        task_outputs.emplace_back(
            task.name,
            server_extraction_generative::ar_scalar_result(meta, spec, ctx));
    }

    // --- the guards (backend.py:1046-1065) ---
    // Two any-passes over the AR predictions (confidence, then p_null), the
    // exact ClairInferenceError messages as std::runtime_error. The
    // _unused_row_proposal skip is structurally absent: batch_completion's
    // cohort gating has no port counterpart and a sequential-seam result
    // never carries the flag (the runner precedent, generative.h:305-306).
    for (const auto & output : task_outputs) {
        if (!output.second.contains("confidence")) {
            throw std::runtime_error(
                "Transformers omitted generation log probabilities");
        }
    }
    for (const auto & output : task_outputs) {
        if (!output.second.contains("p_null")) {
            throw std::runtime_error(
                "Transformers omitted null-token log probabilities");
        }
    }

    // --- the merge (backend.py:1407-1411) ---
    // The typed item is the base when present; the task outputs assign in
    // order. Routing keeps the name sets disjoint (head-read vs generated).
    json predictions = json::object();
    if (plan.has_head) {
        // the deadline covers the typed read too: the reference gathers it
        // with the AR tasks under one wait_for (backend.py:1397-1403).
        if (now_ms() >= deadline_ms) {
            throw std::runtime_error(
                "the request deadline elapsed during pass-1");
        }
        const std::vector<float> rows =
            seams.head_read(plan.head_tokens, plan.head_span_types);
        bool head_truncated = false;
        predictions = seams.format_answers(plan.head_request, rows,
                                           head_truncated);
        // The reference's typed path (_typed -> engine.read_typed,
        // backend.py:1398-1408) returns the predictions only - the
        // head-readout's own truncation never reaches the full-chain
        // response; pin 11's truncated is the tail scans alone
        // (backend.py:1503-1578 -> :1623). Dropped, as the reference
        // drops it (the head-only handler's use of the flag belongs to
        // its own serving path, not predict()).
        (void) head_truncated;
    }
    for (const auto & output : task_outputs) {
        predictions[output.first] = output.second;
    }

    // --- the normalize chain (backend.py:1412-1414; pin 3) ---
    // Post-gather, never inside the runners (GEN-4 pin 1). The identifier_
    // spelling stamp is media-gated on the prepare side
    // (identifier_spelling.py:38 `if not has_media or not query_labels:
    // return record`), so the text-only record carries no contracts and the
    // pass is the identity; with media it stamps the codepoint-spelling
    // decode (INT-1 S3a2).
    predictions = printed_temporal_normalize_predictions(record, predictions);
    predictions = pn_normalize_predictions(record, predictions);
    predictions = server_identifier_spelling::normalize_predictions(record, predictions);

    // === S4 (the runner seams + run_pass_chain) ===
    // The GEN-4 factories (a/b/c) + the integration-side d/e runners over
    // one runner_seams built from the chain seams (the decode adapter:
    // si_runner_meta; the token_id wrapper throws on an unknown name -
    // evolution (f)).
    if (!seams.encode) {
        throw std::runtime_error(
            "run_chain: the encode seam is required (state_tokens + the "
            "runner surgery; caller contract)");
    }
    server_extraction_generative::runner_seams runner;
    runner.encode = [&seams](const std::string & text) {
        const std::vector<int32_t> ids = seams.encode(text);
        return std::vector<int64_t>(ids.begin(), ids.end());
    };
    runner.token_id = [&seams](const std::string & token_name) -> int64_t {
        const std::optional<int32_t> id = seams.token_id(token_name);
        if (!id.has_value()) {
            // unknown name: the production vocab always resolves the
            // three names (backend.py:962-967); a miss is a binding
            // contract violation - loud at the seam (the battery scripts
            // stub ids).
            throw std::runtime_error("runner seam: unknown token name '"
                                     + token_name + "'");
        }
        return static_cast<int64_t>(*id);
    };
    runner.max_length = seams.max_length;
    runner.decode =
        [&seams, &plan](const server_extraction_generative::runner_decode_request & req) {
            server_generative_decode::decode_request request;
            request.grammar = req.grammar;
            request.prompt_tokens.reserve(req.prompt_tokens.size());
            for (const int64_t id : req.prompt_tokens) {
                request.prompt_tokens.push_back(static_cast<llama_token>(id));
            }
            request.max_new_tokens = static_cast<int>(req.max_new_tokens);
            for (const int64_t id : req.stop_token_ids) {
                request.stop_token_ids.push_back(static_cast<llama_token>(id));
            }
            for (const int64_t id : req.score_ids) {
                request.score_ids.push_back(static_cast<llama_token>(id));
            }
            request.capture_logprobs = true;  // backend.py:990-992
            // req.media: the repair/requery tasks carry their triple's
            // media identity (backend.py:984 - the reference's _ar_all
            // batches the per-task media). S3c: a view task resolves
            // through the task_media seam by name (the plan's task_view_*
            // surface); a base-media task resolves to null (the chain's
            // shared surface rides - the S4 wiring); an unknown name keeps
            // the shared surface (the pre-S3c behavior). Injection is
            // pad-run driven, so a text-only prompt passes through
            // untouched.
            if (seams.task_media && req.media != nullptr) {
                for (size_t ti = 0; ti < plan.tasks.size(); ++ti) {
                    if (plan.tasks[ti].name == req.name) {
                        request.media = seams.task_media(ti);
                        break;
                    }
                }
            }
            return si_runner_meta(seams.decode(request));
        };

    server_executor::pass_chain_options opts;
    // the pass-1 accounting seed (backend.py:1584-1600): the state tokens
    // (the RAW encode - the chain seam's surface, backend.py:1584-1586)
    // + the per-task units (input_length = the task's id count; tokens =
    // completion_tokens incl. EOS - the scalar envelope, gen cpp:479).
    // The typed item is live whenever has_head (the reference's `item`:
    // input_tokens += len(item.input_ids) at backend.py:1587, input_work
    // +1 at :1606 - the head-only handler sets the same pair,
    // server-context.cpp:6182-6186); its prompt ids are plan.head_tokens.
    // The cohort gating stays structurally absent (no list cohorts); the
    // media counts land with INT S3b below.
    opts.pass1_seed.state_tokens = static_cast<int64_t>(
        seams.encode(record.at("input").get<std::string>()).size());
    opts.pass1_seed.has_typed_item = plan.has_head;
    opts.pass1_seed.typed_item_length =
        static_cast<int64_t>(plan.head_tokens.size());
    // INT S3b: the media counts (backend.py:1613-1620). has_media rides
    // the plan; the first task's count = the pad-id occurrences in
    // task_ids[0] (the reference counts image_id in tasks[0][1] - a state
    // variant first counts 0); the typed item's = the occurrences in
    // plan.head_tokens. The id resolves through the vocab seam - loud on
    // a miss (the S3a contract).
    opts.pass1_seed.has_media = plan.has_media;
    if (plan.has_media) {
        const std::optional<int32_t> pad_id =
            seams.token_id(server_extraction_media::image_pad_token);
        if (!pad_id.has_value()) {
            throw std::runtime_error("run_chain: the vocab lacks the image "
                                     "pad token '<|image_pad|>'");
        }
        if (!task_ids.empty()) {
            int64_t count = 0;
            for (const llama_token id : task_ids[0]) {
                count += (id == static_cast<llama_token>(*pad_id)) ? 1 : 0;
            }
            opts.pass1_seed.image_tokens_first_task = count;
        }
        if (plan.has_head) {
            int64_t count = 0;
            for (const int32_t id : plan.head_tokens) {
                count += (id == *pad_id) ? 1 : 0;
            }
            opts.pass1_seed.image_tokens_typed_item = count;
        }
    }
    opts.pass1_seed.pass1.reserve(task_outputs.size());
    for (size_t i = 0; i < task_outputs.size(); ++i) {
        server_executor::usage_unit unit;
        unit.name = task_outputs[i].first;
        unit.input_length = static_cast<int64_t>(task_ids[i].size());
        const json * tokens_p = si_jget(task_outputs[i].second, "tokens");
        unit.tokens = tokens_p != nullptr && tokens_p->is_number()
            ? tokens_p->get<int64_t>()
            : 0;
        opts.pass1_seed.pass1.push_back(std::move(unit));
    }
    // the admission origin: start_ms computed at the function top (the
    // pass-1 deadline shares it; evolution (e)).
    opts.start_ms = start_ms;
    opts.now_ms = nullptr;  // the executor's steady-clock default
    opts.null_recovery =
        server_extraction_generative::make_null_recovery_runner(runner);
    opts.row_omission =
        server_extraction_generative::make_row_omission_runner(runner);
    opts.identifier_fallback =
        server_extraction_generative::make_identifier_fallback_runner(runner);
    opts.date_supplement = si_date_runner(runner);
    opts.receipt_totals = si_receipt_runner(runner, seams.selector_encode);

    const server_executor::pass_chain_result chain =
        server_executor::run_pass_chain(record, predictions, opts);

    // === S5 (assembly + response; backend.py:1483-1590) ===
    // The pass chain is done; the tail assembles in the reference's exact
    // order (pin 9), merges the forecasts (pin 10), computes the
    // truncated flags (pin 11) and serializes the wire (pin 12).
    //
    // Inertness (pin 9: "verify, don't assume"): the four image assembles
    // are gated on the media-derived annotation keys (image_row_fields /
    // geometric_row_fields / ragged_row_fields / _financial_line_queries)
    // and each returns {} when its gate is falsy (server-image-rows.cpp:
    // 974+, image-table-rows.cpp:547+, image-ragged-rows.cpp:917+,
    // image-financial-lines.cpp:1424+); the text-only annotation build
    // writes none of those keys (zero construction sites in this file).
    // They are still called, in order - the inertness is exercised, not
    // assumed.
    const json & record_fields = plan.record.at("fields");

    // (1) bounded_predictions (:1483-1488): the overflow-item resets. The
    // result is the read-only `bounded` view for the whole tail - the
    // reference never rebinds `predictions` after it; `merged`
    // accumulates the assembly writes.
    const json * bounds_p = si_jget(plan.record, "_list_source_bounds");
    const json bounds = bounds_p != nullptr ? *bounds_p : json::object();
    json bounded = source_rows_bounded_predictions(
            chain.predictions, record_fields, bounds,
            [](const std::string & parent, int index) {
                return source_rows_list_item_name(parent, index);
            });

    // (2) assemble_list_predictions (:1489; the port above).
    json merged = si_assemble_list_predictions(plan.record, bounded);

    // (3) the image assembles (:1490-1493): merged.update(...) each.
    json (*const assembles[4])(const json &, const json &) = {
        &image_rows_assemble, &itr_assemble, &irr_assemble, &ifl_assemble,
    };
    for (json (*assemble)(const json &, const json &) : assembles) {
        const json updates = assemble(plan.record, bounded);
        for (const auto & update : updates.items()) {
            merged[update.k] = update.v;
        }
    }

    // (4) the table loop (:1494-1502): the source_fields annotations.
    const json & annotations = plan.record.at("_meta")
                                       .at("extraction_contract")
                                       .at("fields");
    for (const auto & entry : annotations.items()) {
        const json & annotation = entry.v;
        const json * source_fields = si_jget(annotation, "source_fields");
        if (source_fields == nullptr || !json_value_truthy(*source_fields)) {
            continue;
        }
        // eligibility: annotation.get("source_row_eligibility", False).
        const json * eligibility_p =
                si_jget(annotation, "source_row_eligibility");
        const bool eligibility =
                eligibility_p != nullptr && json_value_truthy(*eligibility_p);
        merged[entry.k] = tr_assemble(
                bounded,
                si_require(annotation, "source_rows", "annotation"),
                *source_fields, eligibility);
    }

    // (5) truncated: the two any() scans (:1503-1513).
    bool truncated = false;
    // scan 1: every pass-1 task whose annotation lacks "parent" must be
    // valid (.get("valid", False) - a missing key counts as invalid).
    for (const auto & output : task_outputs) {
        const std::string & name = output.first;
        const json * annotation_p = si_jget(annotations, name);
        const json * parent_p = annotation_p != nullptr
                ? si_jget(*annotation_p, "parent") : nullptr;
        if (parent_p != nullptr && json_value_truthy(*parent_p)) {
            continue;  // a list child: not a scan subject
        }
        const json & prediction =
                si_require(bounded, name, "pass-1 prediction");
        const json * valid = si_jget(prediction, "valid");
        if (valid == nullptr || !json_value_truthy(*valid)) {
            truncated = true;
        }
    }
    // scan 2: the financial-line plans (absent in the text-only window).
    const json * plans_p = si_jget(plan.record, "_financial_line_plans");
    if (plans_p != nullptr && plans_p->is_object()) {
        for (const auto & plan_entry : plans_p->items()) {
            const json & assembled =
                    si_require(merged, plan_entry.k, "assembled prediction");
            truncated = truncated ||
                    !json_value_truthy(
                            si_require(assembled, "valid", "prediction")) ||
                    !json_value_truthy(
                            si_require(assembled, "complete", "prediction"));
        }
    }

    // (6) the annotation scan + the query_fields merge (:1516-1578).
    for (const auto & entry : annotations.items()) {
        const std::string & name = entry.k;
        const json & annotation = entry.v;
        if (!annotation.is_object()) {
            continue;  // out of domain: read as missing (the sibling ports)
        }
        // source_fields: the table's completeness is a truncated subject.
        const json * source_fields = si_jget(annotation, "source_fields");
        if (source_fields != nullptr && json_value_truthy(*source_fields)) {
            const json & assembled =
                    si_require(merged, name, "assembled prediction");
            truncated = truncated ||
                    !json_value_truthy(si_require(assembled, "complete",
                                                  "prediction"));
        }
        // the image-row annotation kinds: any truthy gate -> the pair.
        bool image_kind = false;
        for (const char * key : {"image_row_fields", "geometric_row_fields",
                                 "ragged_row_fields"}) {
            const json * kind = si_jget(annotation, key);
            if (kind != nullptr && json_value_truthy(*kind)) {
                image_kind = true;
                break;
            }
        }
        if (image_kind) {
            const json & assembled =
                    si_require(merged, name, "assembled prediction");
            truncated = truncated ||
                    !json_value_truthy(
                            si_require(assembled, "valid", "prediction")) ||
                    !json_value_truthy(
                            si_require(assembled, "complete", "prediction"));
        }
        const json * queries_p = si_jget(annotation, "query_fields");
        if (queries_p == nullptr || !queries_p->is_array() ||
                queries_p->empty()) {
            continue;  // `if queries:` - the empty list is falsy
        }
        // the child accumulation (:1529-1534): the used prefix up to and
        // including the first null value.
        std::vector<const json *> used;
        for (const json & child_name : *queries_p) {
            const std::string child = child_name.is_string()
                    ? child_name.get<std::string>() : std::string();
            const json * child_p = si_jget(bounded, child);
            if (child_p == nullptr) {
                throw std::runtime_error("run_chain: query child '" + child +
                                         "' missing (reference KeyError)");
            }
            used.push_back(child_p);
            const json * value = si_jget(*child_p, "value");
            if (value == nullptr) {
                throw std::runtime_error("run_chain: query child '" + child +
                                         "' has no value (reference KeyError)");
            }
            if (value->is_null()) {
                break;
            }
        }
        // merged[name].update(...) (:1541-1549): the list parent (or the
        // field itself) - the reference's direct read, KeyError domain.
        if (si_jget(merged, name) == nullptr) {
            throw std::runtime_error("run_chain: assembled prediction '" +
                                     name + "' missing (reference KeyError)");
        }
        json & parent = merged[name];
        // valid: all(child.get("valid", True)) (:1535) - missing is True.
        bool valid = true;
        for (const json * child : used) {
            const json * child_valid = si_jget(*child, "valid");
            if (child_valid != nullptr && !json_value_truthy(*child_valid)) {
                valid = false;
                break;
            }
        }
        // complete: valid and the last value null and its complete
        // (:1536-1540) - .get("complete", True).
        const json * last_value = si_jget(*used.back(), "value");
        const json * last_complete = si_jget(*used.back(), "complete");
        const bool complete = valid && last_value != nullptr &&
                last_value->is_null() &&
                (last_complete == nullptr ||
                        json_value_truthy(*last_complete));
        parent["valid"] = valid;
        parent["complete"] = complete;
        // p_null: the first used child's, the method pinned (:1541-1549).
        parent["p_null"] =
                si_require(*used.front(), "p_null", "child prediction");
        parent["p_null_method"] = "first_item_null_probability";
        json p_nulls = json::array();
        for (const json * child : used) {
            const json * value = si_jget(*child, "value");
            if (value != nullptr && !value->is_null()) {
                p_nulls.push_back(
                        si_require(*child, "p_null", "child prediction"));
            }
        }
        parent["p_nulls"] = std::move(p_nulls);
        // the decoder gate (:1550-1575): every used child carries the AR
        // decoder -> the confidence block; the spans ride inside it
        // (outside the log-probability gate).
        bool all_decoder = true;
        for (const json * child : used) {
            const json * decoder = si_jget(*child, "decoder");
            if (decoder == nullptr || !decoder->is_string() ||
                    decoder->get<std::string>() !=
                            server_executor::ref::ar_version) {
                all_decoder = false;
                break;
            }
        }
        if (all_decoder) {
            parent["confidence"] = 0.0;
            bool all_log_probability = true;
            for (const json * child : used) {
                if (si_jget(*child, "log_probability") == nullptr) {
                    all_log_probability = false;
                    break;
                }
            }
            if (all_log_probability) {
                double log_probability = 0.0;
                for (const json * child : used) {
                    log_probability +=
                            si_require(*child, "log_probability",
                                       "child prediction")
                                    .get<double>();
                }
                // the structural-end selector (:1562-1567).
                bool structural_end = false;
                for (const json * child : used) {
                    const json * grounding = si_jget(*child, "grounding_method");
                    if (grounding != nullptr && grounding->is_string() &&
                            grounding->get<std::string>() ==
                                    "source_row_bound") {
                        structural_end = true;
                        break;
                    }
                }
                parent["confidence"] = complete
                        ? std::exp(std::min(0.0, log_probability))
                        : 0.0;
                parent["log_probability"] = log_probability;
                parent["confidence_method"] = structural_end
                        ? "ar_sequence_probability_with_structural_end"
                        : "ar_sequence_probability";
            }
            // the spans (:1568-1572): a missing span rides as None.
            json spans = json::array();
            for (const json * child : used) {
                const json * value = si_jget(*child, "value");
                if (value != nullptr && !value->is_null()) {
                    const json * span = si_jget(*child, "span");
                    spans.push_back(span != nullptr ? *span : json(nullptr));
                }
            }
            parent["spans"] = std::move(spans);
        }
        truncated = truncated || !complete;
    }

    // (7) the forecasts merge (:1579; pin 10) - empty groups = no merge.
    if (plan.forecasts.is_object() && !plan.forecasts.empty()) {
        merged = si_merge_forecasts(merged, plan.forecasts);
    }

    // (8) the answers (:1580-1584): {"type": spec["type"], **merged[name]}
    // over the body-order domain (evolution (h)). A "type" inside the
    // merged overwrites in place - the dict-literal semantics.
    json answers = json::object();
    for (const auto & answer_field : plan.answer_fields) {
        const json & assembled =
                si_require(merged, answer_field.first, "assembled prediction");
        json answer = json::object();
        answer["type"] = answer_field.second;
        for (const auto & entry : assembled.items()) {
            answer[entry.k] = entry.v;
        }
        answers[answer_field.first] = std::move(answer);
    }

    // (9) the quantile strip (api.py:169-186): serialize_response drops
    // the quantiles unless options.include_quantiles.
    if (!plan.head_request.include_quantiles) {
        json stripped = json::object();
        for (const auto & answer : answers.items()) {
            stripped[answer.k] = si_strip_quantiles(answer.v);
        }
        answers = std::move(stripped);
    }

    // (10) the wire (api.py:179-201 serialize_response; pin 12): the
    // head-only handler's template adds "model" - the S6 handler stamps
    // it at the call site. The usage numbers are compute_usage's (the
    // seed fix above + the stage fills); the state text is the request's
    // own (PredictOutput.state_text = request.state, backend.py:1644).
    json response = json::object();
    response["answers"] = std::move(answers);
    response["truncated"] = truncated;
    json usage_json = json::object();
    usage_json["state_tokens"] = chain.usage.state_tokens;
    usage_json["image_tokens"] = chain.usage.image_tokens;
    usage_json["schema_tokens"] = chain.usage.schema_tokens;
    usage_json["input_tokens"] = chain.usage.input_tokens;
    usage_json["output_tokens"] = chain.usage.output_tokens;
    usage_json["passes"] = chain.usage.passes;
    response["usage"] = std::move(usage_json);
    if (plan.head_request.return_state_text) {
        response["state_text"] = plan.head_request.state;
    }

    chain_result result;
    result.response = std::move(response);
    result.trace = chain.trace;
    return result;
}

}  // namespace server_integration