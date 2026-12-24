// G3 phase-1 (GEN-2a): AR field routing + task descriptors - the text-only
// marker path. Contract + reference pins: server-extraction-generative.h.

#include "server-extraction-generative.h"

#include "server-ar-schema.h"  // ar_names / ar_instruction / ar_schema / ar_eos
#include "server-grounding.h"  // server_grounding::state_only / document_only
#include "server-image-rows.h" // image_rows_is_inventory / image_rows_output_limit / json_value_truthy
#include "server-receipt-totals.h"  // server_receipt_totals::py_strip_default (raw.strip())
#include "server-regex-vm.h"  // server_regex_vm::utf8_decode (the span fallbacks)

#include <algorithm>
#include <cmath>
#include <cstdint>

#include <functional>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace server_extraction_generative {
namespace {

// Python json.dumps ensure_ascii escaping over UTF-8 (the c-encoder
// contract): " -> \", \ -> \\, \n \r \t \b \f short escapes; every other C0
// and everything >= 0x7F -> \u00xx lowercase hex; > 0xFFFF -> UTF-16
// surrogate pair. Invalid UTF-8 passes its bytes through (out of domain -
// the reference's str layer cannot hold it).
void py_dumps_ascii_into(std::string & out, const std::string & s) {
    out.push_back('"');
    size_t i = 0;
    while (i < s.size()) {
        const unsigned char b = static_cast<unsigned char>(s[i]);
        uint32_t cp = b;
        size_t len = 1;
        if ((b & 0xE0) == 0xC0) {
            cp = b & 0x1Fu;
            len = 2;
        } else if ((b & 0xF0) == 0xE0) {
            cp = b & 0x0Fu;
            len = 3;
        } else if ((b & 0xF8) == 0xF0) {
            cp = b & 0x07u;
            len = 4;
        }
        if (len > 1) {
            // Truncated/invalid continuation: decode the valid prefix, the
            // stray bytes stay as their own (pass-through) units.
            size_t k = 1;
            for (; k < len && i + k < s.size(); ++k) {
                if ((static_cast<unsigned char>(s[i + k]) & 0xC0) != 0x80) {
                    break;
                }
            }
            for (size_t j = 1; j < k; ++j) {
                cp = (cp << 6) | (static_cast<unsigned char>(s[i + j]) & 0x3Fu);
            }
            len = k;
        }
        i += len;
        switch (cp) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            default:
                if (cp < 0x20 || cp >= 0x7F) {
                    // Manual lowercase \uXXXX emission (snprintf's
                    // -Wformat-truncation cannot bound %04x; the width is
                    // exact by construction).
                    static const char digits[] = "0123456789abcdef";
                    auto emit_u4 = [&out](uint32_t v) {
                        out.push_back('\\');
                        out.push_back('u');
                        out.push_back(digits[(v >> 12) & 0xF]);
                        out.push_back(digits[(v >> 8) & 0xF]);
                        out.push_back(digits[(v >> 4) & 0xF]);
                        out.push_back(digits[v & 0xF]);
                    };
                    if (cp < 0xFFFF) {
                        emit_u4(cp);
                    } else {
                        const uint32_t v = cp - 0x10000u;
                        emit_u4(0xD800u + (v >> 10));
                        emit_u4(0xDC00u + (v & 0x3FFu));
                    }
                } else {
                    out.push_back(static_cast<char>(cp));
                }
        }
    }
    out.push_back('"');
}

// json.dumps(value) - Python DEFAULT separators (", ", ": ") + ensure_ascii
// (the backend.py:795/:1006 fallback contract; NOT the compact instruction
// dumps ar.py:169/:189/:200, NOT grounding's ensure_ascii=False
// grounding.py:343/:408). Object iteration = insertion order
// (common_json = ordered_json, matching the Python dict). Scalar rendering:
// int -> decimal, bool -> true/false, null -> null; floats use nlohmann's
// shortest round-trip == Python repr (the image-rows convention);
// schema-payload floats are out of domain (golden meta).
void py_dumps_default_into(std::string & out, const json & v) {
    if (v.is_null()) {
        out += "null";
        return;
    }
    if (v.is_boolean()) {
        out += v.get<bool>() ? "true" : "false";
        return;
    }
    if (v.is_number_integer()) {
        out += std::to_string(v.get<int64_t>());
        return;
    }
    if (v.is_number_float()) {
        out += v.dump();
        return;
    }
    if (v.is_string()) {
        py_dumps_ascii_into(out, v.get<std::string>());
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
            py_dumps_default_into(out, element);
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
        py_dumps_ascii_into(out, it.key());
        out += ": ";
        py_dumps_default_into(out, it.value());
    }
    out.push_back('}');
}

}  // namespace

std::vector<ar_task> ar_route_tasks(const json & record,
                                    const ar_routing_context & ctx,
                                    const ar_constraint_provider * provider) {
    // The reference splits assembly into phases: the task loop (backend.py:
    // 740-760) runs ar.instruction for EVERY name first; the constraint
    // comprehension (:790-796) then evaluates gate + constraint-or-fallback
    // in task order (the typed-readout/length-check phases :771-786 land
    // between them with GEN-3/4). Two passes keep that crash order: an
    // instruction-domain error on field N precedes any constraint-domain
    // error on field M.
    const std::vector<std::string> names = ar_names(record);
    const json & fields = record.at("fields");
    const json & row_inputs = record.at("_source_row_inputs");
    std::vector<ar_task> tasks;
    tasks.reserve(names.size());
    // Pass 1 (backend.py:740-760): prompt assembly, fields insertion order.
    // The reference reads record["_source_row_inputs"] unguarded (:757
    // membership; the record builder always sets it, :199).
    for (const std::string & name : names) {
        ar_task task;
        task.name = name;
        task.prompt_prefix = ctx.header_text
            + ar_instruction(record, name, ar_compact_list_prompts)
            + ar_document_joiner;
        // Non-object _source_row_inputs is out of domain (the builder always
        // sets a dict); membership degrades to "no override" rather than
        // mirroring Python's `in` polymorphism. A non-str override value ->
        // common_json_error (the reference's tokenizer.encode TypeError).
        const bool has_override =
            row_inputs.is_object() && row_inputs.contains(name);
        task.prompt_source =
            has_override ? row_inputs.at(name).get<std::string>() : ctx.state;
        task.prompt_suffix = ctx.footer_text;
        const json & spec = fields.at(name);
        task.inventory = image_rows_is_inventory(spec);
        task.stop_tokens = {ar_eos};
        tasks.push_back(std::move(task));
    }
    // Pass 2 (backend.py:790-796): gate + constraint-or-fallback per task,
    // after every instruction succeeded. The gate-true path is the
    // provider's (GEN-2b); a null provider (GEN-2a) delivers the fallback
    // for every field - the reference's else branch, byte-pinned by the
    // golden.
    for (ar_task & task : tasks) {
        const json & spec = fields.at(task.name);
        const bool gated = provider != nullptr && ar_grounding_applies(spec, false);
        task.grammar = gated ? (*provider)(spec) : ar_task_grammar_fallback(spec);
    }
    return tasks;
}

int64_t ar_cap_for(const json & record, const std::string & name,
                   int64_t prompt_len, int64_t max_length) {
    // backend.py:997-1000.
    const json & fields = record.at("fields");  // KeyError domain
    if (image_rows_is_inventory(fields.at(name))) {
        return image_rows_output_limit(record, name, prompt_len, max_length);
    }
    // Present-but-wrong-type (incl. null) -> common_json_error: the
    // reference's None-default max_new_tokens is an HF crash domain.
    return record.contains("_ar_max_output_tokens")
               ? record.at("_ar_max_output_tokens").get<int64_t>()
               : ar_max_output_tokens;
}

std::vector<std::string> ar_score_tokens(const json & record) {
    // backend.py:962-967: ["null"] + "false" iff the gate set is non-empty.
    // The reference's set() over the raw value is Python-polymorphic; the
    // array domain (the record builder, backend.py:200-205) is what the
    // golden pins - non-arrays degrade to no-"false" (out of domain).
    std::vector<std::string> score = {"null"};
    if (record.contains("_source_row_gates")) {
        const json & gates = record.at("_source_row_gates");
        if (gates.is_array() && gates.size() > 0) {
            score.push_back("false");
        }
    }
    return score;
}

bool ar_grounding_applies(const json & spec, bool has_media) {
    // grounding.py:132-143 applies(spec, media) with the text-only media
    // condition: has_media=false is the reference's `media is None` (the
    // identity check Python would FAIL for False - the reference never
    // passes False; the C++ bool folds the two).
    const json & type_v = spec.at("type");  // KeyError domain (spec["type"])
    if (!type_v.is_string()) {
        return false;  // the reference's tuple `in` never matches a non-str
    }
    const std::string type = type_v.get<std::string>();
    if (type != "text" && type != "number") {
        return false;
    }
    if (has_media) {
        return false;
    }
    if (spec.contains("knowledge") && json_value_truthy(spec.at("knowledge"))) {
        return false;
    }
    if (type == "text") {
        return true;
    }
    if (spec.contains("source_only") && json_value_truthy(spec.at("source_only"))) {
        return true;
    }
    return server_grounding::state_only(spec) || server_grounding::document_only(spec);
}

json ar_task_grammar_fallback(const json & spec) {
    // backend.py:795/:1006: {"json_schema": json.dumps(ar.schema(spec))} -
    // default separators + ensure_ascii (py_dumps_default_into above).
    std::string dumps;
    py_dumps_default_into(dumps, ar_schema(spec));
    json result = json::object();
    result["json_schema"] = dumps;
    return result;
}

namespace {

// schema.py:150-153 allowed_decimals (zs): integer truthy -> 0; decimals
// absent/null -> None; else int(decimals). The contract layer owns the
// decimals typing (precedent: max_items, server-ar-schema.h:39-41): the
// battery seeds int/absent only; a float truncates toward zero (the
// reference int()'s), any other type is out of domain (loud throw).
std::optional<int64_t> zs_allowed_decimals(const json & spec) {
    if (spec.contains("integer") && json_value_truthy(spec.at("integer"))) {
        return 0;
    }
    if (!spec.contains("decimals") || spec.at("decimals").is_null()) {
        return std::nullopt;
    }
    const json & d = spec.at("decimals");
    if (d.is_number_integer()) {
        return d.get<int64_t>();
    }
    if (d.is_number_float()) {
        return static_cast<int64_t>(std::trunc(d.get<double>()));
    }
    throw std::logic_error(
        "server_extraction_generative: spec decimals must be numeric "
        "(reference int() TypeError/ValueError domain - out of contract)");
}

}  // namespace

json ar_scalar_result(const ar_answer_meta & meta, const json & spec,
                      const ar_answer_context & ctx) {
    // :241-244: complete = finish type "stop" AND matched == eos. The
    // decode layer folds finish_reason into finished_by_stop +
    // matched_stop_token; -1 (LLAMA_TOKEN_NULL) never equals a resolved
    // eos id, and a null matched (None) folds the same way.
    const bool complete =
        meta.finished_by_stop && meta.matched_stop_token == meta.eos_token_id;

    // :252-255: raw = result["text"], the trailing-EOS strip when
    // complete, then str.strip() unconditionally. The output_ids path
    // (:245-250) is decode-layer territory (decode_result.text already
    // excludes the stop token when stopped).
    std::string raw = meta.text;
    if (complete) {
        const std::string eos = ar_eos;
        if (raw.size() >= eos.size() &&
            raw.compare(raw.size() - eos.size(), eos.size(), eos) == 0) {
            raw.erase(raw.size() - eos.size());
        }
    }
    raw = server_receipt_totals::py_strip_default(raw);

    json value;
    bool valid = false;
    std::optional<server_grounding::number_span> span;
    std::string failure_reason;
    bool has_failure = false;

    if (complete) {
        // The reference try (:261-292): except (ValueError, TypeError,
        // ValidationError) -> value None. KeyError-parity reads throw
        // common_json_error (std::runtime_error) and PROPAGATE - the
        // broad catch misses them (header contract).
        bool aborted = false;
        try {
            // :262-264 json.loads(raw, parse_constant -> ValueError):
            // the wrapper parse rejects NaN/Infinity literals and every
            // syntax error alike (common_json_error -> ValueError
            // parity).
            try {
                value = json::parse(raw);
            } catch (const common_json_error &) {
                aborted = true;
            }
            if (!aborted) {
                // :265 Draft202012Validator(ar.schema(spec)).validate
                // (value) - the verdict is a return value; ar_schema's
                // KeyError domain propagates.
                if (!server_grounding::js_schema_is_valid(value,
                                                          ar_schema(spec))) {
                    value = json();  // ValidationError parity
                    aborted = true;
                }
            }
            if (!aborted && value.is_number_float() &&
                !std::isfinite(value.get<double>())) {
                // :266-267 (a float JSON literal outside the finite
                // domain - "1e999" parses to inf without throwing).
                throw std::invalid_argument("Nonfinite number");
            }
            if (!aborted && !value.is_null() && ctx.evidence != nullptr) {
                // :268-277: the grounding evidence span. The reference
                // re-parses raw with parse_float=Decimal for the
                // literal; Source::span consumes the parsed value (int
                // exact, double via the CPython repr - value-equal in
                // the double-exact battery domain; bool/array/object
                // -> the InvalidOperation parity (False, None)). The
                // spec argument follows :272-273: the constructor flag
                // picks the spec-carrying call; span() re-checks
                // whitespace_normalization(spec).
                server_grounding::span_hit hit;
                try {
                    hit = ctx.evidence->span(
                        value,
                        ctx.evidence->normalize_whitespace() ? &spec
                                                             : nullptr);
                } catch (const common_json_error &) {
                    // The reachable common_json_error inside span():
                    // the allows_whitespace_normalization instructions
                    // read (the reference TypeError domain, :272-274
                    // -> except -> value None). The :293-294 except
                    // nulls value on EVERY caught path - the parsed
                    // answer must not survive into the prediction
                    // (GEN-3b; golden span_instructions_typeerror).
                    value = json();
                    aborted = true;
                }
                if (!aborted) {
                    span = hit.span;
                    if (!hit.found) {
                        failure_reason = "not_in_source";
                        has_failure = true;
                        throw std::invalid_argument(
                            "AR extraction is not a literal source value");
                    }
                }
            }
            if (!aborted) {
                // :278: decimals - the spec["type"] read fires
                // unconditionally inside the try (KeyError parity
                // propagates); allowed_decimals only for number specs.
                std::optional<int64_t> decimals;
                const json & type_v = spec.at("type");
                if (type_v.is_string() &&
                    type_v.get<std::string>() == "number") {
                    decimals = zs_allowed_decimals(spec);
                }
                if (!value.is_null() && decimals.has_value()) {
                    // :279-282: the top-level raw IS the number token
                    // (schema-validated, stripped) -> ar_normalize_number's
                    // string branch parses it as the exact Decimal, the
                    // reference's literal path. The passthrough domain
                    // (decimals None) never reaches here - :279 gates on
                    // decimals not None, so the first parse stands.
                    value = ar_normalize_number(json(raw), spec);
                    if (!server_grounding::js_schema_is_valid(
                            value, ar_schema(spec))) {
                        value = json();
                        aborted = true;
                    }
                }
            }
            if (!aborted && !value.is_null()) {
                // :283-291 object recursion: the reference rebuilds the
                // value in spec["properties"] order - number children
                // normalize from the Decimal re-parse (`precise`), other
                // children keep the first-parse value. In C++ the two
                // parses are the same json (the normalize branch above
                // never ran: type cannot be both number and object), so
                // `value` serves as both.
                const json & type_v = spec.at("type");
                if (type_v.is_string() &&
                    type_v.get<std::string>() == "object") {
                    const json & props = spec.at("properties");  // :289 KeyError
                    json precise = json::object();
                    for (const auto & [name, child] : props.items()) {
                        const json & ct = child.at("type");  // :287 KeyError
                        if (ct.is_string() &&
                            ct.get<std::string>() == "number") {
                            precise[name] =
                                ar_normalize_number(value.at(name), child);
                        } else {
                            precise[name] = value.at(name);  // :288
                        }
                    }
                    value = precise;
                    // :291 re-validate
                    if (!server_grounding::js_schema_is_valid(
                            value, ar_schema(spec))) {
                        value = json();
                        aborted = true;
                    }
                }
            }
            if (!aborted) {
                valid = true;  // :292
            }
        } catch (const std::invalid_argument &) {
            // ValueError + ValidationError-parity throws (:293): value
            // None; failure_reason (set before its raise) is kept.
            value = json();
        } catch (const std::logic_error &) {
            // TypeError parity + the validator pattern limit + the
            // normalize crash-equivalents (out-of-contract domain).
            value = json();
        }
    }

    // :295-303 the base prediction dict.
    json pred = json::object();
    pred["value"] = value;
    pred["valid"] = valid;
    pred["complete"] = complete;
    pred["decoder"] = ar_version;
    pred["tokens"] = static_cast<int64_t>(meta.completion_tokens);
    pred["raw"] = raw;
    pred["span"] = (valid && span)
                       ? json::array({json(static_cast<int64_t>(span->start)),
                                      json(static_cast<int64_t>(span->end))})
                       : json();
    if (has_failure) {
        pred["failure_reason"] = failure_reason;  // :304-305
    }
    // :306-317 grounding_method / span_method.
    if (valid && ctx.evidence != nullptr && !value.is_null()) {
        pred["grounding_method"] = "literal_source";
        if (span) {
            pred["span_method"] = "unique_literal_match";
        }
        if (ctx.evidence->normalize_whitespace() && value.is_string()) {
            const server_regex_vm::u32s needle =
                server_regex_vm::utf8_decode(value.get<std::string>());
            // :312-314 `value not in evidence.text` - the empty needle
            // is Python-containment (skip); else codepoint containment.
            if (!needle.empty() &&
                !server_grounding::cp_find_from(ctx.evidence->text(),
                                                needle, 0)) {
                pred["grounding_method"] = "whitespace_normalized_source";
                if (span) {
                    pred["span_method"] =
                        "unique_whitespace_normalized_match";
                }
            }
        }
    }
    // :318-340 p_excluded (the row-exclusion "false" id).
    const bool has_first_scores = !meta.first_token_logprobs.empty();
    if (ctx.excluded_token_id.has_value()) {
        std::optional<double> score;
        if (has_first_scores) {
            for (const auto & row : meta.first_token_logprobs) {
                if (row.second == *ctx.excluded_token_id) {
                    score = row.first;
                    break;
                }
            }
        }
        if (!score.has_value() || std::isnan(*score) || *score > 1e-06) {
            throw std::invalid_argument(
                "Transformers omitted a valid row-exclusion log probability");
        }
        pred["p_excluded"] = std::exp(std::min(0.0, *score));
        pred["p_excluded_method"] = "ar_first_token_false_probability";
    }
    // :341-353 p_null.
    const bool nullable = !spec.contains("nullable") ||
                          json_value_truthy(spec.at("nullable"));
    if (!nullable) {
        pred["p_null"] = 0.0;
        pred["p_null_method"] = "schema_disallows_null";
    } else if (has_first_scores) {
        std::optional<double> score;
        for (const auto & row : meta.first_token_logprobs) {
            if (row.second == meta.null_token_id) {
                score = row.first;
                break;
            }
        }
        if (!score.has_value() || std::isnan(*score) || *score > 1e-06) {
            throw std::invalid_argument(
                "Transformers omitted a valid null-token log probability");
        }
        pred["p_null"] = std::exp(std::min(0.0, *score));
        pred["p_null_method"] = "ar_first_token_null_probability";
    }
    // :354-364 confidence.
    if (valid && !meta.output_token_logprobs.empty()) {
        double log_probability = 0.0;
        for (const auto & row : meta.output_token_logprobs) {
            log_probability += row.first;  // sum(generator) - list order
        }
        if (!std::isfinite(log_probability) || log_probability > 1e-06) {
            throw std::invalid_argument(
                "Transformers returned invalid token log probabilities");
        }
        pred["confidence"] = std::exp(std::min(0.0, log_probability));
        pred["log_probability"] = log_probability;
        pred["confidence_method"] = "ar_sequence_probability";
    } else if (!valid) {
        pred["confidence"] = 0.0;
    }
    // :365-375 the provenance number-span fallback.
    if (valid && ctx.evidence == nullptr && ctx.provenance != nullptr &&
        !value.is_null()) {
        const json & type_v = spec.at("type");  // :370 short-circuit order
        if (type_v.is_string() && type_v.get<std::string>() == "number") {
            const server_grounding::span_hit hit = ctx.provenance->span(value);
            if (hit.found && hit.span) {
                pred["span"] = json::array(
                    {json(static_cast<int64_t>(hit.span->start)),
                     json(static_cast<int64_t>(hit.span->end))});
                pred["span_method"] = "unique_literal_match";
            }
        }
    }
    // :376-381 the text source-span fallback (unique codepoint find).
    if (valid && ctx.evidence == nullptr && value.is_string() &&
        ctx.source.has_value() && !ctx.source->empty()) {
        const std::string s = value.get<std::string>();
        if (!s.empty()) {
            const server_regex_vm::u32s hay =
                server_regex_vm::utf8_decode(*ctx.source);
            const server_regex_vm::u32s needle = server_regex_vm::utf8_decode(s);
            const std::optional<size_t> start =
                server_grounding::cp_find_from(hay, needle, 0);
            if (start.has_value() &&
                !server_grounding::cp_find_from(hay, needle, *start + 1)
                     .has_value()) {
                pred["span"] = json::array(
                    {json(static_cast<int64_t>(*start)),
                     json(static_cast<int64_t>(*start + needle.size()))});
                pred["span_method"] = "unique_literal_match";
            }
        }
    }
    return pred;  // :382
}

// ---------------------------------------------------------------------------
// GEN-4 (landed 2026-12-17): executor activation - the three stage runners
// over the decode seam. The header's GEN-4 section (:270-331) is the
// contract; reference domain: backend.py:949-1158 (_ar_all +
// null_recovery_record), batch_completion.py:331-360 (the _null_recovery
// straight-to-_generate route). NOT implemented (header pins, mirrored):
// - the unused-row-proposal branch (backend.py:1027-1029): structurally
//   absent on the recovery repairs (no cohort gating reaches them);
// - the cache-salt/rid/frontier plumbing (backend.py:961, 973-978,
//   985-989): engine
//   scheduling - the port's decode seam is sequential and per-request
//   stateless; the reference's unguarded _cache_salt read has no port
//   counterpart (out-of-domain equivalence);
// - normalize (pin 1): repair runs NEVER normalize - batch_completion.py:345-
//   350 routes _null_recovery records straight to _generate, and the
//   pass-1 normalize chain is predict_async's own post-gather step
//   (backend.py:1412-1414, INT territory). The runner answers are raw
//   ar_scalar_result predictions + the guards.
// ---------------------------------------------------------------------------

namespace {

// Pointer read mirroring server-executor.cpp:27-32 jget: missing key or
// non-object -> nullptr. The .at() KeyError domain lives at the sites the
// reference reads unguarded (backend.py:960, :1033, :1130).
const json * jget(const json & obj, const std::string & key) {
    if (!obj.is_object() || !obj.contains(key)) {
        return nullptr;
    }
    return &obj.at(key);
}

// `name in record.get("_source_row_gates", ())` - the gates are a LIST
// (backend.py:201-206), membership is string equality over the array;
// missing/non-array -> false (server-executor.cpp:175-186).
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

// One task of the repair run: the field name, the final prompt ids
// (post-surgery for stage a) and the task's media payload (null = text
// task). The repair task triple is [name, ids, media] (backend.py:1130;
// the executor's record shape, server-executor.h:373).
struct repair_run_task {
    std::string name;
    std::vector<int64_t> ids;
    const json * media = nullptr;
};

// The shared per-task core (pins 4-10): one repair execution of _ar_all
// (backend.py:957-1065) over the repair record's task list. `surgery`
// marks stage a (the null-recovery prompt surgery, backend.py:1123-1158);
// stages b/c decode every repair["_ar_tasks"] entry unchanged (backend.py:
// 1117-1120 / :1415-1420). Returns the per-name requery_answer map
// (duplicate task names: last wins, pin 8). Throw domains (pin 10): .at()
// reads -> common_json_error (KeyError domain); contract violations
// (unknown instruction) + the guards -> std::runtime_error; seam exceptions
// propagate unchanged.
std::map<std::string, server_executor::requery_answer> run_repair_tasks(
    const json & repair, const runner_seams & seams, bool surgery) {
    // backend.py:960: tasks = record["_ar_tasks"] (KeyError domain).
    const json & tasks = repair.at("_ar_tasks");

    // Stage-a surgery input (backend.py:1123-1158): the executor's pure
    // half precomputes the instruction rule (server-executor.cpp:843-861);
    // the runner never re-derives it from the markers. name -> the
    // instruction text; an unknown value is a contract violation (pin 4);
    // duplicates last-wins (the dict convention).
    std::map<std::string, std::string> field_instructions;
    if (surgery) {
        for (const json & entry : repair.at("_null_recovery_fields")) {
            const std::string name = entry.at("name").get<std::string>();
            const std::string instruction =
                entry.at("instruction").get<std::string>();
            std::string instruction_text;
            if (instruction == "computation") {
                instruction_text = ar_computation_instruction;
            } else if (instruction == "recovery") {
                instruction_text = ar_recovery_instruction;
            } else {
                throw std::runtime_error(
                    "server_extraction_generative: unknown null-recovery "
                    "instruction '" + instruction
                    + "' (the executor precomputes computation/recovery)");
            }
            field_instructions[name] = std::move(instruction_text);
        }
    }

    // The surgery pass (backend.py:1129-1150): tasks whose name is absent
    // from the field list are skipped (:1131-1132); the extraction-
    // instruction token subsequence is replaced (:1126-1128, :1139-1148);
    // exactly one match is required (:1145-1146); the length gate skips
    // over-long prompts (:1149-1150). Stages b/c keep every task as-is.
    std::vector<repair_run_task> work;
    // The surgery encodes the extraction instruction ONCE per run
    // (backend.py:1126-1128); the replacement encodes per referenced task
    // (backend.py:1139).
    const std::vector<int64_t> original =
        surgery ? seams.encode(ar_extraction_instruction)
                : std::vector<int64_t>();
    if (surgery && original.empty()) {
        // The reference's original[0] read (backend.py:1143) would IndexError
        // on an empty encoding - out of domain (a correct seam never empties
        // a non-empty constant); the port throws instead of reading out of
        // bounds (pin 10's contract-violation family).
        throw std::runtime_error(
            "server_extraction_generative: the encode seam returned an empty "
            "extraction-instruction encoding");
    }
    for (const json & task : tasks) {
        repair_run_task run_task;
        run_task.name = task.at(0).get<std::string>();
        for (const json & id : task.at(1)) {
            run_task.ids.push_back(id.get<int64_t>());
        }
        const json & media_v = task.at(2);
        run_task.media = media_v.is_null() ? nullptr : &media_v;
        if (!surgery) {
            work.push_back(std::move(run_task));
            continue;
        }
        const auto field_it = field_instructions.find(run_task.name);
        if (field_it == field_instructions.end()) {
            continue;  // backend.py:1131-1132: name not in fields
        }
        const std::vector<int64_t> replacement =
            seams.encode(field_it->second);
        // backend.py:1140-1146: keyed on first-token equality + full-
        // sequence equality; exactly one match required (zero/many ->
        // skip the task).
        size_t matches = 0;
        size_t start = 0;
        for (size_t i = 0; i + original.size() <= run_task.ids.size(); ++i) {
            if (run_task.ids[i] == original[0]
                && std::equal(run_task.ids.begin() + i,
                              run_task.ids.begin() + i + original.size(),
                              original.begin())) {
                ++matches;
                start = i;
            }
        }
        if (matches != 1) {
            continue;  // backend.py:1145-1146
        }
        // backend.py:1148: ids[:start] + replacement + ids[start + len:].
        std::vector<int64_t> prompt;
        prompt.reserve(run_task.ids.size() - original.size()
                       + replacement.size());
        prompt.insert(prompt.end(), run_task.ids.begin(),
                      run_task.ids.begin() + start);
        prompt.insert(prompt.end(), replacement.begin(), replacement.end());
        prompt.insert(prompt.end(),
                      run_task.ids.begin() + start + original.size(),
                      run_task.ids.end());
        if (static_cast<int64_t>(prompt.size()) > seams.max_length) {
            continue;  // backend.py:1149-1150: the length gate
        }
        run_task.ids = std::move(prompt);
        work.push_back(std::move(run_task));
    }
    // The reference's gate (backend.py:1092 `if repair["_ar_tasks"]:`): a
    // null-recovery repair with zero surviving tasks skips the whole
    // _ar_all - no decode, no assembly, no guards. Stages b/c carry no
    // such gate (:1119 calls _ar_all unconditionally).
    if (surgery && work.empty()) {
        return {};
    }

    // backend.py:962-967: the score names ("null" [+ "false" iff the gates
    // are a non-empty array - ar_score_tokens' domain, backend.py:200-205]),
    // resolved through token_id ONCE per run. The false id resolves ONLY
    // when the gates exist (pin 2, backend.py:963); the reference's call
    // order is false (:963) then null (:964).
    const std::vector<std::string> score_names = ar_score_tokens(repair);
    std::optional<int64_t> false_id;
    if (score_names.size() > 1) {
        false_id = seams.token_id("false");
    }
    const int64_t null_id = seams.token_id("null");
    std::vector<int64_t> score_ids = {null_id};
    if (false_id.has_value()) {
        score_ids.push_back(*false_id);
    }
    // backend.py:1001: stops = {eos}, resolved once per run.
    const int64_t eos_id = seams.token_id(ar_eos);

    // One Source per run (pin 6): the encode-time construction
    // (backend.py:783-785) - Source(record["input"],
    // normalize_whitespace=True).
    const std::string input = repair.at("input").get<std::string>();
    server_grounding::Source source(input, true);

    std::map<std::string, server_executor::requery_answer> answers;
    for (const repair_run_task & run_task : work) {
        const std::string & name = run_task.name;
        // backend.py:996-1000: the cap resolution (inventory / ordinary /
        // _ar_max_output_tokens override) over the FINAL prompt length.
        const int64_t cap =
            ar_cap_for(repair, name,
                       static_cast<int64_t>(run_task.ids.size()),
                       seams.max_length);
        const json & spec = repair.at("fields").at(name);  // :1006/:1031 KeyError
        // backend.py:1002-1009: the constraint-or-fallback grammar - the
        // fallback's schema read fires only when the key is absent (a
        // non-object _ar_constraints degrades to the fallback, out of
        // domain).
        json grammar;
        const json * constraints = jget(repair, "_ar_constraints");
        if (constraints != nullptr && constraints->is_object()
            && constraints->contains(name)) {
            grammar = constraints->at(name);  // :1003
        } else {
            grammar = ar_task_grammar_fallback(spec);  // :1005-1007
        }
        // The decode request (the binding maps onto the live-context
        // entry); the media passes through as-is (pin 11 - the reference
        // passed image_data, backend.py:986).
        runner_decode_request request;
        request.name = name;
        request.prompt_tokens = run_task.ids;
        request.grammar = std::move(grammar);
        request.max_new_tokens = cap;
        request.stop_token_ids = {eos_id};
        request.score_ids = score_ids;
        request.media = run_task.media;
        ar_answer_meta meta = seams.decode(request);
        // The runner owns the id resolution (header :351-355): the binding
        // fills the six decode-fact fields; the runner overwrites the two
        // token ids.
        meta.eos_token_id = eos_id;
        meta.null_token_id = null_id;
        // The assembly context (backend.py:1027-1044, pin 6).
        ar_answer_context ctx;
        ctx.source = input;  // :1033 record["input"]
        // The source PRESENCE marker (_ar_sources[name] ?? _ar_source),
        // resolved as the executor does (server-executor.cpp:848-858): the
        // runner tests non-null presence only, never reads a marker value.
        const json * sources = jget(repair, "_ar_sources");
        const json * marker =
            sources != nullptr ? jget(*sources, name) : nullptr;
        if (marker == nullptr) {
            marker = jget(repair, "_ar_source");
        }
        const bool has_source = marker != nullptr && !marker->is_null();
        // :1034-1036: evidence when grounding applies (the task's media is
        // the reference's `media` argument) and the marker is present.
        ctx.evidence = (ar_grounding_applies(spec, run_task.media != nullptr)
                        && has_source)
                           ? &source
                           : nullptr;
        // :1037: excluded_token_id = the "false" id iff the name is a
        // member of the gates (pin 3). Membership implies a non-empty
        // gates array, so false_id resolved.
        ctx.excluded_token_id =
            (false_id.has_value() && in_row_gates(repair, name))
                ? false_id
                : std::nullopt;
        // :1038-1042: provenance when the task's media is null and the
        // spec's "knowledge" is not truthy. The reference's provenance
        // argument IS the marker value (None when absent -> the same
        // nullptr fold), so the presence gate applies here too.
        const json * knowledge = jget(spec, "knowledge");
        // json_value_truthy - the shared Python-truthiness helper (the
        // evidence gate's applies() uses it too): containers by size, so
        // knowledge [] / {} is falsy exactly as the reference's
        // `not ...get("knowledge")` (backend.py:1041). The local jtruthy
        // copy that said otherwise is gone (GEN-4 review F1).
        const bool knowledge_truthy =
            knowledge != nullptr && json_value_truthy(*knowledge);
        ctx.provenance =
            (run_task.media == nullptr && !knowledge_truthy && has_source)
                ? &source
                : nullptr;
        // :1029-1033: the typed assembly (the unused-row-proposal branch
        // :1027-1028 is structurally absent, pin 12). The envelope (pin 8):
        // tokens = completion_tokens, retry_task_len = len(final prompt
        // ids), prediction = the scalar_result output.
        server_executor::requery_answer answer;
        answer.tokens = meta.completion_tokens;
        answer.retry_task_len = static_cast<int64_t>(run_task.ids.size());
        answer.prediction = ar_scalar_result(meta, spec, ctx);
        // Duplicate task names: last wins (pin 8 - map assignment in task
        // order, the reference's dict-comprehension semantics).
        answers[name] = std::move(answer);
    }

    // The guards (backend.py:1046-1065, pin 7): AFTER the full assembly
    // pass - the confidence scan over every prediction fires first, then
    // the p_null scan (the reference's two sequential any() scans; the
    // messages embed no name, so the iteration order is not observable).
    // The unused-row-proposal filter (:1050/:1060) is structurally absent
    // (pin 12).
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
}

}  // namespace

server_executor::stage_runner make_null_recovery_runner(runner_seams seams) {
    // Stage a (backend.py:1066-1116): the surgery, then the shared core
    // over the surviving tasks.
    return [seams = std::move(seams)](const json & repair,
                                      int64_t /*budget_ms*/) {
        // budget_ms is deliberately NOT inspected (pin 9): the binding's
        // context owns the deadline (the reference's wait_for layer is
        // backend.py:1419-1420); the runner decodes synchronously per
        // task in task order.
        return run_repair_tasks(repair, seams, true);
    };
}

server_executor::stage_runner make_row_omission_runner(runner_seams seams) {
    // Stage b (backend.py:1117-1120): every repair task decoded, no
    // surgery.
    return [seams = std::move(seams)](const json & repair,
                                      int64_t /*budget_ms*/) {
        // budget_ms is deliberately NOT inspected (pin 9) - as above.
        return run_repair_tasks(repair, seams, false);
    };
}

server_executor::stage_runner make_identifier_fallback_runner(runner_seams seams) {
    // Stage c (backend.py:1415-1420): every repair task decoded, no
    // surgery.
    return [seams = std::move(seams)](const json & repair,
                                      int64_t /*budget_ms*/) {
        // budget_ms is deliberately NOT inspected (pin 9) - as above.
        return run_repair_tasks(repair, seams, false);
    };
}

}  // namespace server_extraction_generative