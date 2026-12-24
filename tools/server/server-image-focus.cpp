// D7 ph3 S11 Cluster C port of clairic_runtime/image_focus.py.
//
// Transcription oracle: /tmp/clairic-ref/clairic_runtime/image_focus.py
// (sha256 d62c8aa2373b581ff645edfc2939aaa8bc974dfcd3491221f671030b4cacc168).
// The focus pixel surface is the S12a-verified clair_vision::focus_document
// (mtmd-vision-focus.cpp) - delegated, never re-derived (header contract).

#include "server-image-focus.h"

#include <stdexcept>
#include <utility>

#include "server-image-rows.h"  // json_value_truthy (the knowledge gate)

namespace server_image_focus {

// image_focus.py:5 - verified byte-exact against the live reference by the
// golden generator (tests/heuristics/gen_image_focus.py records
// sha256(copy_instruction) in the golden meta).
const std::string copy_instruction =
    " Copy the complete printed value verbatim, including every digit, "
    "punctuation and suffix. Do not shorten, sanitize or canonicalize it.";

json preserve_scalar_fields(const json & fields) {
    // (17) fields.items() - a non-object fields reads .items() as
    // AttributeError in the reference.
    if (!fields.is_object()) {
        throw std::logic_error(
            "image_focus: fields must be an object (reference: "
            "AttributeError)");
    }
    json out = json::object();
    for (auto it = fields.begin(); it != fields.end(); ++it) {
        const json & spec = it.value();
        // (12) spec.get on a non-object spec: AttributeError.
        if (!spec.is_object()) {
            throw std::logic_error(
                "image_focus: field spec must be an object (reference: "
                "AttributeError)");
        }
        // (13) spec.get("type") == "text": missing reads None (unequal),
        // a non-string compares unequal - only the exact string matches.
        bool type_text = spec.contains("type") && spec.at("type").is_string() &&
                         spec.at("type").get<std::string>() == "text";
        // (14) not spec.get("knowledge"): missing reads None (falsy);
        // json_value_truthy is the reference truthiness.
        bool knowledge = spec.contains("knowledge") &&
                         json_value_truthy(spec.at("knowledge"));
        // (15) isinstance(spec.get("instructions", ""), str): missing
        // defaults to "" (a str); a present non-string fails the gate.
        bool instructions_str = true;
        std::string instructions;
        if (spec.contains("instructions")) {
            if (spec.at("instructions").is_string()) {
                instructions = spec.at("instructions").get<std::string>();
            } else {
                instructions_str = false;
            }
        }
        if (type_text && !knowledge && instructions_str) {
            // (12) {**spec, "instructions": <existing-or-""> + COPY_
            // INSTRUCTION} - a new dict; the input spec is never mutated.
            json appended = spec;
            appended["instructions"] = instructions + copy_instruction;
            out[it.key()] = std::move(appended);
        } else {
            // (16) else spec - the same object (the port: the same value).
            out[it.key()] = spec;
        }
    }
    return out;
}

clair_vision::rgb_bitmap focus_document(const clair_vision::rgb_bitmap & image,
                                        int64_t max_pixels, double max_scale) {
    // (21-48) the S12a-verified port; the mode gate (24-25) is out of
    // domain (rgb_bitmap is RGB by construction - header contract).
    return clair_vision::focus_document(image, max_pixels, max_scale);
}

}  // namespace server_image_focus
