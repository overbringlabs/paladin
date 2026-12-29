// D7 ph1 dependency-closure port of the clairic_runtime/image_rows.py
// selection subset, extended by D7 ph2 S11f Cluster B segment 3 to the
// full entry surface (prepare / instruction / shared_description_
// instruction / output_limit / assemble). See server-image-rows.h for the
// domain limits and reference line map; every constant below was probed
// against the reference (L-20261215-03: derive, don't eyeball).

#include "server-image-rows.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>

#include "server-image-patterns.h"
#include "server-regex-vm.h"
#include "server-unicode-classes.h"

namespace {

// UTF-8 decode into codepoints. Input is valid UTF-8 by domain (reference
// strings always come from JSON); malformed bytes become U+FFFD rather than
// crashing (documented, out of domain).
std::vector<uint32_t> utf8_decode(const std::string & s) {
    std::vector<uint32_t> cps;
    cps.reserve(s.size());
    for (size_t i = 0; i < s.size();) {
        const unsigned char b = static_cast<unsigned char>(s[i]);
        uint32_t cp;
        size_t len;
        if (b < 0x80) {
            cp = b;
            len = 1;
        } else if ((b & 0xE0) == 0xC0) {
            cp = b & 0x1F;
            len = 2;
        } else if ((b & 0xF0) == 0xE0) {
            cp = b & 0x0F;
            len = 3;
        } else if ((b & 0xF8) == 0xF0) {
            cp = b & 0x07;
            len = 4;
        } else {
            cps.push_back(0xFFFD);
            ++i;
            continue;
        }
        if (i + len > s.size()) {
            cps.push_back(0xFFFD);
            ++i;
            continue;
        }
        uint32_t v = cp;
        bool ok = true;
        for (size_t k = 1; k < len; ++k) {
            const unsigned char c = static_cast<unsigned char>(s[i + k]);
            if ((c & 0xC0) != 0x80) {
                ok = false;
                break;
            }
            v = (v << 6) | (c & 0x3F);
        }
        if (!ok || (len == 2 && v < 0x80) || (len == 3 && v < 0x800)
            || (len == 3 && v >= 0xD800 && v <= 0xDFFF)
            || (len == 4 && v < 0x10000) || v > 0x10FFFF) {
            cps.push_back(0xFFFD);
            ++i;
            continue;
        }
        cps.push_back(v);
        i += len;
    }
    return cps;
}

void utf8_append(std::string & out, uint32_t cp) {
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

// unicodedata.normalize("NFKC", value) restricted to the probed domain:
// NBSP -> space; ordinals -> a/o; superscripts -> digits; vulgar fractions
// -> digit U+2044 digit (the fraction slash is a separator, probed);
// U+FB00-U+FB06 ligatures -> ASCII expansions; U+FF01-U+FF5E fullwidth
// forms -> codepoint - 0xFEE0. Everything else is NFKC-fixed-point in the
// domain (precomposed Latin-1 letters re-compose to themselves); out of
// domain the reference diverges (documented, not modelled).
std::vector<uint32_t> nfkc_pinned(const std::vector<uint32_t> & in) {
    static const char * const ligatures[7] = {"ff", "fi", "fl", "ffi", "ffl", "st", "st"};
    std::vector<uint32_t> out;
    out.reserve(in.size());
    for (const uint32_t cp : in) {
        switch (cp) {
        case 0x00A0: out.push_back(0x20); break;   // NO-BREAK SPACE
        case 0x00AA: out.push_back('a'); break;    // FEMININE ORDINAL
        case 0x00BA: out.push_back('o'); break;    // MASCULINE ORDINAL
        case 0x00B2: out.push_back('2'); break;    // SUPERSCRIPT TWO
        case 0x00B3: out.push_back('3'); break;    // SUPERSCRIPT THREE
        case 0x00B9: out.push_back('1'); break;    // SUPERSCRIPT ONE
        case 0x00BC:                                  // VULGAR ONE QUARTER
            out.push_back('1'); out.push_back(0x2044); out.push_back('4');
            break;
        case 0x00BD:                                  // VULGAR ONE HALF
            out.push_back('1'); out.push_back(0x2044); out.push_back('2');
            break;
        case 0x00BE:                                  // VULGAR THREE QUARTERS
            out.push_back('3'); out.push_back(0x2044); out.push_back('4');
            break;
        default:
            if (cp >= 0xFB00 && cp <= 0xFB06) {
                for (const char * p = ligatures[cp - 0xFB00]; *p != '\0'; ++p) {
                    out.push_back(static_cast<uint8_t>(*p));
                }
            } else if (cp >= 0xFF01 && cp <= 0xFF5E) {
                out.push_back(cp - 0xFEE0);
            } else {
                out.push_back(cp);
            }
            break;
        }
    }
    return out;
}

// str.casefold() restricted to the probed domain: ASCII A-Z and Latin-1
// upper letters fold +0x20 (U+00D7 MULTIPLICATION SIGN is not in the
// ranges and stays); U+00DF SHARP S expands to "ss". Everything else is
// casefold-fixed-point in the domain. (Probed out: U+00B5, U+1E9E,
// U+0130, U+0149, U+0345 - documented, not modelled.)
std::vector<uint32_t> casefold_pinned(const std::vector<uint32_t> & in) {
    std::vector<uint32_t> out;
    out.reserve(in.size());
    for (const uint32_t cp : in) {
        if (cp >= 'A' && cp <= 'Z') {
            out.push_back(cp + 0x20);
        } else if (cp >= 0x00C0 && cp <= 0x00D6) {
            out.push_back(cp + 0x20);
        } else if (cp >= 0x00D8 && cp <= 0x00DE) {
            out.push_back(cp + 0x20);
        } else if (cp == 0x00DF) {
            out.push_back('s');
            out.push_back('s');
        } else {
            out.push_back(cp);
        }
    }
    return out;
}

// re \w+ membership over the post-normalisation stream. The domain stream
// only carries ASCII + Latin-1 letters + U+2044 + separators (NFKC folds
// ordinals/superscripts/ligatures/fullwidth to ASCII before this scan), so
// the word set is exactly: ASCII alnum + underscore, and the Latin-1
// letter ranges (U+00D7, U+00F7, U+2044 are non-word, probed).
bool is_word_cp(uint32_t cp) {
    if (cp < 0x80) {
        return (cp >= '0' && cp <= '9') || (cp >= 'A' && cp <= 'Z')
            || (cp >= 'a' && cp <= 'z') || cp == '_';
    }
    return (cp >= 0x00C0 && cp <= 0x00D6) || (cp >= 0x00D8 && cp <= 0x00F6)
        || (cp >= 0x00F8 && cp <= 0x00FF);
}


}  // namespace

std::string image_rows_words(const std::string & value) {
    const std::vector<uint32_t> folded =
        casefold_pinned(nfkc_pinned(utf8_decode(value)));
    std::string out;
    bool in_word = false;
    for (const uint32_t cp : folded) {
        if (is_word_cp(cp)) {
            if (in_word) {
                utf8_append(out, cp);
            } else {
                if (!out.empty()) {
                    out += ' ';
                }
                utf8_append(out, cp);
                in_word = true;
            }
        } else {
            in_word = false;
        }
    }
    return out;
}

std::vector<int> image_rows_assignment(const std::vector<std::vector<double>> & costs) {
    if (costs.empty()) {
        return {};
    }
    // Reference lines 173-178: count/width from the first row; the dual
    // potentials u/v, the assignment p and the augmenting-path back-links
    // way. Column 0 is the virtual column holding the row being augmented.
    const size_t count = costs.size();
    const size_t width = costs[0].size();
    const double inf = std::numeric_limits<double>::infinity();
    std::vector<double> u(count + 1, 0.0), v(width + 1, 0.0);
    std::vector<int> p(width + 1, 0), way(width + 1, 0);
    for (size_t index = 1; index <= count; ++index) {
        p[0] = static_cast<int>(index);
        int column = 0;
        std::vector<double> minimum(width + 1, inf);
        std::vector<bool> used(width + 1, false);
        while (true) {
            used[column] = true;
            const int row = p[column];
            double delta = inf;
            int next_column = 0;
            // Reference lines 186-193: reduced costs over the unused
            // candidates, strict < on both the minimum and the delta
            // update (exact double comparisons - the operation order is
            // the reference's, line for line).
            for (size_t candidate = 1; candidate <= width; ++candidate) {
                if (!used[candidate]) {
                    const double cost =
                        costs[static_cast<size_t>(row) - 1][candidate - 1]
                        - u[static_cast<size_t>(row)] - v[candidate];
                    if (cost < minimum[candidate]) {
                        minimum[candidate] = cost;
                        way[candidate] = column;
                    }
                    if (minimum[candidate] < delta) {
                        delta = minimum[candidate];
                        next_column = static_cast<int>(candidate);
                    }
                }
            }
            // Reference lines 194-199: potential updates on the visited
            // path, reduced-cost shifts on the rest.
            for (size_t candidate = 0; candidate <= width; ++candidate) {
                if (used[candidate]) {
                    u[static_cast<size_t>(p[candidate])] += delta;
                    v[candidate] -= delta;
                } else {
                    minimum[candidate] -= delta;
                }
            }
            column = next_column;
            if (p[column] == 0) {
                break;
            }
        }
        // Reference lines 200-202: walk the augmenting path back.
        while (column != 0) {
            const int previous = way[column];
            p[column] = p[previous];
            column = previous;
        }
    }
    // Reference lines 203-211: result[i] = the column row i got. Every row
    // is assigned in the width >= count domain (each augmentation gives the
    // new row a column); -1 would mean the reference hung or crashed.
    std::vector<int> result(count, -1);
    for (size_t column = 1; column <= width; ++column) {
        if (p[column] != 0) {
            result[static_cast<size_t>(p[column]) - 1] = static_cast<int>(column) - 1;
        }
    }
    return result;
}

image_rows_selection image_rows_select(const std::vector<std::string> & labels,
                                       const std::vector<json> & proposals,
                                       const std::vector<std::string> & text_keys) {
    image_rows_selection sel;
    // Reference lines 217-226: no text keys -> positional passthrough, no
    // conflicts. The port records the positional assignment in `chosen`
    // (documented convention; row_omission never reaches the identity
    // reduction on this branch - it skips keyless parents earlier).
    if (text_keys.empty()) {
        for (size_t i = 0; i < labels.size(); ++i) {
            if (i < proposals.size()) {
                sel.selected.push_back(proposals[i]);
            } else {
                sel.selected.push_back(json(nullptr));
            }
            sel.chosen.push_back(static_cast<int>(i));
        }
        return sel;
    }
    const size_t n_labels = labels.size();
    const size_t n_props = proposals.size();
    // Reference lines 227-247: the cost matrix. Row i is label i; column j
    // is proposal j; the last len(labels) columns are dummies at 1e8. A
    // cell matches when the word-boundary-padded normalised label appears
    // in the word-boundary-padded normalised text of any text key; a match
    // costs 10*|position-index|, a mismatch 1e9. An empty label never
    // matches (Python `label and any(...)`).
    std::vector<std::vector<double>> costs;
    costs.reserve(n_labels);
    for (size_t index = 0; index < n_labels; ++index) {
        const std::string label = image_rows_words(labels[index]);
        std::vector<double> row;
        row.reserve(n_props + n_labels);
        for (size_t position = 0; position < n_props; ++position) {
            const json & proposal = proposals[position];
            bool valid = false;
            if (proposal.is_object() && proposal.contains("valid")) {
                valid = json_value_truthy(proposal.at("valid"));
            }
            // value = proposal.get("value") if valid else None; texts are
            // the text_keys lookups when value is an object, else empty.
            // Missing keys read as null (reference .get semantics); null
            // is not a string, so it never matches.
            std::vector<const json *> texts;
            if (valid && proposal.contains("value")) {
                const json & value = proposal.at("value");
                if (value.is_object()) {
                    texts.reserve(text_keys.size());
                    for (const std::string & key : text_keys) {
                        texts.push_back(value.contains(key) ? &value.at(key) : nullptr);
                    }
                }
            }
            bool matches = false;
            if (!label.empty()) {
                const std::string needle = " " + label + " ";
                for (const json * text : texts) {
                    if (text != nullptr && text->is_string()) {
                        const std::string hay =
                            " " + image_rows_words(text->get<std::string>()) + " ";
                        if (hay.find(needle) != std::string::npos) {
                            matches = true;
                            break;
                        }
                    }
                }
            }
            row.push_back(matches
                              ? static_cast<double>(
                                    std::abs(static_cast<long>(position) - static_cast<long>(index)) * 10)
                              : 1000000000.0);
        }
        for (size_t d = 0; d < n_labels; ++d) {
            row.push_back(100000000.0);
        }
        costs.push_back(std::move(row));
    }
    sel.chosen = image_rows_assignment(costs);
    // Reference lines 248-254: conflicts are the rows assigned to a dummy
    // column (>= len(proposals)) or at a >= 1e8 cost; selected is null
    // there, the chosen proposal copy elsewhere.
    std::vector<char> is_conflict(n_labels, 0);
    for (size_t index = 0; index < n_labels; ++index) {
        const int column = sel.chosen[index];
        if (static_cast<size_t>(column) >= n_props
            || costs[index][static_cast<size_t>(column)] >= 100000000.0) {
            is_conflict[index] = 1;
        }
    }
    for (size_t index = 0; index < n_labels; ++index) {
        if (is_conflict[index]) {
            sel.conflicts.push_back(static_cast<int>(index));
            sel.selected.push_back(json(nullptr));
        } else {
            sel.selected.push_back(proposals[static_cast<size_t>(sel.chosen[index])]);
        }
    }
    return sel;
}

bool json_value_truthy(const json & v) {
    if (v.is_null()) {
        return false;
    }
    if (v.is_boolean()) {
        return v.get<bool>();
    }
    if (v.is_number_integer()) {
        return v.get<int64_t>() != 0;
    }
    if (v.is_number_float()) {
        return v.get<double>() != 0.0;
    }
    if (v.is_string()) {
        return !v.get<std::string>().empty();
    }
    if (v.is_array() || v.is_object()) {
        return v.size() != 0;
    }
    return true;
}

bool image_rows_is_inventory(const json & spec) {
    // bool(spec.get("_image_row_inventory")) - a missing key reads None
    // (falsy); a present value gates on Python truthiness.
    return spec.contains("_image_row_inventory")
        && json_value_truthy(spec.at("_image_row_inventory"));
}

json image_rows_inventory_schema(const json & spec) {
    // Reference image_rows.py:59-70, key order verbatim. max_items is a
    // contract-validated nonnegative int upstream (contracts.py:101-106,
    // lists.py:18-22) - this port adds NO validation and NO <=32 clamp
    // (reference-probed); a non-int max_items is a TypeError
    // crash-equivalent upstream and out of domain here.
    int64_t max_items = image_rows_max_list_items;
    if (spec.contains("max_items")) {
        max_items = spec.at("max_items").get<int64_t>();
    }
    json label = json::object();
    label["type"] = "string";
    json properties = json::object();
    properties["label"] = label;
    json required = json::array();
    required.push_back("label");
    json items = json::object();
    items["type"] = "object";
    items["properties"] = properties;
    items["required"] = required;
    items["additionalProperties"] = false;
    json type = json::array();
    type.push_back("array");
    type.push_back("null");
    json result = json::object();
    result["type"] = type;
    result["minItems"] = 1;
    result["maxItems"] = max_items + 1;
    result["items"] = items;
    return result;
}

// ---------------------------------------------------------------------------
// D7 ph2 S11f Cluster B segment 3: the full-entry surface. See
// server-image-rows.h for the error contracts and domain limits.
// ---------------------------------------------------------------------------

namespace {

using server_regex_vm::u32s;
using server_regex_vm::u32sv;

// ci_lit / ws_run - the same kit server-image-financial-lines.cpp uses
// (ci_fold from server-image-patterns.h, uc_space from
// server-unicode-classes.h).
std::optional<size_t> ifr_ci_lit(u32sv s, size_t pos, const u32s & word) {
    if (pos + word.size() > s.size()) {
        return std::nullopt;
    }
    for (size_t i = 0; i < word.size(); ++i) {
        if (server_image_patterns::ci_fold(s[pos + i]) != word[i]) {
            return std::nullopt;
        }
    }
    return pos + word.size();
}

// \s run (uc_space, full domain): min_count 1 -> nullopt on an empty run.
std::optional<size_t> ifr_ws_run(u32sv s, size_t pos, size_t min_count) {
    size_t q = pos;
    while (q < s.size() && unicode_classes::uc_space(s[q])) {
        ++q;
    }
    if (q - pos < min_count) {
        return std::nullopt;
    }
    return q;
}

u32s ifr_fold(const char * ascii) {
    u32s out;
    for (const char * p = ascii; *p; ++p) {
        out.push_back(server_image_patterns::ci_fold(
            static_cast<uint32_t>(static_cast<unsigned char>(*p))));
    }
    return out;
}

// The _ROW_REQUEST literals (11-14), folded once.
const u32s & ifr_w_one() { static const u32s w = ifr_fold("one"); return w; }
const u32s & ifr_w_object() { static const u32s w = ifr_fold("object"); return w; }
const u32s & ifr_w_entry() { static const u32s w = ifr_fold("entry"); return w; }
const u32s & ifr_w_record() { static const u32s w = ifr_fold("record"); return w; }
const u32s & ifr_w_per() { static const u32s w = ifr_fold("per"); return w; }
const u32s & ifr_w_for() { static const u32s w = ifr_fold("for"); return w; }
const u32s & ifr_w_each() { static const u32s w = ifr_fold("each"); return w; }
const u32s & ifr_w_row() { static const u32s w = ifr_fold("row"); return w; }

// _ROW_REQUEST (11-14): \bone\s+(?:object|entry|record)\s+(?:per|for\s+each)
// \b[^.\n]*\brow\b - search existence over all start positions.
bool ifr_row_request(const std::string & instructions) {
    const u32s s = server_regex_vm::utf8_decode(instructions);
    const size_t n = s.size();
    for (size_t p = 0; p < n; ++p) {
        if (!server_image_patterns::word_boundary_before(s, p)) {
            continue;
        }
        const auto e1 = ifr_ci_lit(s, p, ifr_w_one());
        if (!e1) {
            continue;
        }
        const auto ws1 = ifr_ws_run(s, *e1, 1);
        if (!ws1) {
            continue;
        }
        for (const u32s * noun : {&ifr_w_object(), &ifr_w_entry(), &ifr_w_record()}) {
            const auto e2 = ifr_ci_lit(s, *ws1, *noun);
            if (!e2) {
                continue;
            }
            const auto ws2 = ifr_ws_run(s, *e2, 1);
            if (!ws2) {
                continue;
            }
            // (?:per|for\s+each): "per" first, then "for" \s+ "each".
            std::optional<size_t> e3;
            if (const auto c = ifr_ci_lit(s, *ws2, ifr_w_per())) {
                e3 = c;
            } else if (const auto f = ifr_ci_lit(s, *ws2, ifr_w_for())) {
                if (const auto wsf = ifr_ws_run(s, *f, 1)) {
                    e3 = ifr_ci_lit(s, *wsf, ifr_w_each());
                }
            }
            if (!e3) {
                continue;
            }
            // \b at e3: the preceding char is a word char ('r'/'h'), so the
            // boundary holds only when e3 < n and s[e3] is non-word.
            if (*e3 >= n || server_image_patterns::is_word(s[*e3])) {
                continue;
            }
            // [^.\n]*\brow\b: the gap scan. q > e3 only - the empty gap
            // cannot bound (\b(e3) already failed on the word char 'r' of
            // "row"); a gap char that is '.'/'\n' ends the run for good.
            for (size_t q = *e3 + 1; q < n; ++q) {
                if (s[q - 1] == U'.' || s[q - 1] == U'\n') {
                    break;
                }
                if (server_image_patterns::is_word(s[q - 1])) {
                    continue;
                }
                const auto cr = ifr_ci_lit(s, q, ifr_w_row());
                if (cr && server_image_patterns::word_boundary_after(s, *cr)) {
                    return true;
                }
            }
        }
    }
    return false;
}

// ---------------------------------------------------------------- literals

// The instruction bodies and fragments (image_rows.py:15-16, 44-47,
// 80-83, 105-107 == 139-141), verbatim.
const char * const IFR_LABEL_INSTRUCTIONS =
    "Brief exact printed identifier of this requested row, without secondary "
    "description or numeric cells. Follow the requested field scope: the "
    "label may name a product, service, tax, fee, payment or other row.";
const char * const IFR_INVENTORY_INSTRUCTION =
    "Extract the requested value from the supplied input, following the field "
    "instructions and scope. Return all matching rows together as one JSON "
    "array. Return null only if there are no matching rows. Each object "
    "describes one physical row. Missing cells are null inside that object; "
    "they do not make the row absent. Keep wrapped text in its row and "
    "preserve distinct duplicate rows. Stop after the last matching row and "
    "close the array. End immediately after the array or null.";
const char * const IFR_ROW_INSTRUCTION =
    "Extract one complete requested row from the supplied document. Return "
    "one JSON object matching the schema. Keep all properties on the same "
    "physical row. Use null for a missing cell in an existing row. Preserve "
    "distinct rows with identical values. Follow the requested row scope and "
    "exclusions. End immediately after the object.";
const char * const IFR_ROW_SUFFIX =
    " Return null for each missing cell, including absent entire columns. If "
    "this physical row does not exist return an object with every cell null.";

json ifr_label_spec() {
    // LABEL (15-16), key order verbatim.
    json label = json::object();
    label["type"] = "text";
    label["nullable"] = false;
    label["instructions"] = IFR_LABEL_INSTRUCTIONS;
    return label;
}

// spec.get("instructions", ""): missing reads ""; non-str is the reference's
// str-concat / re.search / .startswith TypeError-AttributeError crash
// boundary (the contract layer owns typing upstream) -> std::logic_error.
std::string ifr_instructions_str(const json & spec) {
    if (!spec.contains("instructions")) {
        return std::string();
    }
    const json & v = spec.at("instructions");
    if (!v.is_string()) {
        throw std::logic_error("image_rows: non-str instructions (reference TypeError)");
    }
    return v.get<std::string>();
}

// ------------------------------------------------------- py json.dumps parity

// Python's ensure_ascii=False string escaping: \" \\ \b \f \n \r \t plus
// \u00XX for the remaining <0x20 controls; every other byte (incl. raw
// UTF-8) passes through.
void ifr_py_escape(std::string & out, const std::string & s) {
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
// ": ") - the reference's property-instructions dumps (image_rows.py
// :91/:107/:149). The Schema: instruction lines use the compact
// separators = the nlohmann v.dump() (image_rows.py :85/:103/:145);
// grammar/constraint schema dumps do NOT - default separators, with
// ensure_ascii=True for the AR grammar fallback and False for grounding
// constraints (grounding.py :343/:401-408). Scalar rendering:
// int -> decimal, bool -> true/false, null -> null; float is out of domain
// for the schema payloads (the nlohmann scalar is the shortest round-trip
// but NOT always Python's spelling - exponent thresholds differ, e.g. 1e15
// renders '1000000000000000.0' in Python vs '1e+15' in nlohmann).
void ifr_py_dumps_into(std::string & out, const json & v) {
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
        ifr_py_escape(out, v.get<std::string>());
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
            ifr_py_dumps_into(out, element);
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
        ifr_py_escape(out, it.key());
        out += ": ";
        ifr_py_dumps_into(out, it.value());
    }
    out.push_back('}');
}

std::string ifr_py_dumps(const json & v) {
    std::string out;
    ifr_py_dumps_into(out, v);
    return out;
}

}  // namespace

json image_rows_prepare(json record, bool has_media, bool share_description) {
    // (18) not has_media -> the record passes through unchanged.
    if (!has_media) {
        return record;
    }
    // (19) annotations = record["_meta"]["extraction_contract"]["fields"]:
    // the KeyError domain (common_json_error via at()).
    json & annotations = record.at("_meta").at("extraction_contract").at("fields");
    // (20) record["fields"].items(): the KeyError domain, insertion order.
    // The body never inserts/erases record["fields"] keys (the spec/row
    // mutations are child-internal, the annotation mutations live in the
    // other object), so the iterator stays valid; the spec re-bind follows
    // the L-20261216-02 discipline anyway.
    json & fields = record.at("fields");
    const json empty_obj = json::object();
    const json null_val = json(nullptr);
    for (auto fit = fields.begin(); fit != fields.end(); ++fit) {
        const std::string & name = fit.key();
        json & spec = fields.at(name);
        // (21) annotation = annotations.get(name, {}): missing reads the
        // empty dict; a non-object annotation is out of domain (the
        // reference's .get chain raises AttributeError) - read as missing
        // (the ragged parents-filter precedent: skip).
        const json & annotation =
            annotations.contains(name) && annotations.at(name).is_object()
                ? annotations.at(name)
                : empty_obj;
        // Out of domain (contract layer): a non-object spec is skipped
        // (the reference's spec.get raises AttributeError; no crash
        // equivalence recorded).
        if (!spec.is_object()) {
            continue;
        }
        // (22-24) the spec gate: type == "list", items an object,
        // items.type == "object". A non-str type never crashes (the
        // reference's != on arbitrary objects).
        const json & type_v = spec.contains("type") ? spec.at("type") : null_val;
        if (!type_v.is_string() || type_v.get<std::string>() != "list") {
            continue;
        }
        if (!spec.contains("items") || !spec.at("items").is_object()) {
            continue; // isinstance gate
        }
        const json & items = spec.at("items");
        const json & itype = items.contains("type") ? items.at("type") : null_val;
        if (!itype.is_string() || itype.get<std::string>() != "object") {
            continue;
        }
        // (26) not annotation.get("query_fields"): falsy -> skip.
        if (!annotation.contains("query_fields") ||
            !json_value_truthy(annotation.at("query_fields"))) {
            continue;
        }
        // (27) annotation.get("source_fields"): truthy -> skip.
        if (annotation.contains("source_fields") &&
            json_value_truthy(annotation.at("source_fields"))) {
            continue;
        }
        // (28) not _ROW_REQUEST.search(spec.get("instructions", "")): the
        // non-str instructions crash boundary lands here (the reference's
        // re.search TypeError).
        if (!ifr_row_request(ifr_instructions_str(spec))) {
            continue;
        }
        // (30) spec.update(nullable=True, _image_row_inventory=True):
        // replace-in-place-or-append (ordered_map assignment semantics).
        spec["nullable"] = true;
        spec["_image_row_inventory"] = true;
        // (31) annotation["image_row_fields"] = annotation.pop("query_fields")
        // - the pop is an ERASE into the annotation's children (L-20261216-
        // 02): the value is copied out first.
        // The gate above guarantees the annotation exists in `annotations`
        // (the empty_obj fallback has no query_fields and skips at (26)),
        // so the mutation binds the live child. L-20261216-02: the popped
        // value is copied out before the erase; the annotation object's
        // own address (a child of `annotations`) does not shift when its
        // interior children do.
        json & live_annotation = annotations.at(name);
        const json query_fields = live_annotation.at("query_fields");
        live_annotation.erase("query_fields");
        live_annotation["image_row_fields"] = query_fields;
        // (32) the child loop: enumerate(..., 1). A non-array query_fields
        // is out of domain (the contract layer validates arrays) - skip.
        if (!annotation.at("image_row_fields").is_array()) {
            continue;
        }
        const std::string spec_instructions = ifr_instructions_str(spec);
        size_t index = 0;
        for (const json & child : annotation.at("image_row_fields")) {
            ++index;
            // The reference's record["fields"][child]: a non-str child is a
            // crash domain upstream; get<std::string> raises the equivalent.
            const std::string child_name = child.get<std::string>();
            // (33) row = record["fields"][child]: the KeyError domain.
            json & row = fields.at(child_name);
            // (34) row.update(nullable=False, _image_row_proposal=True).
            row["nullable"] = false;
            row["_image_row_proposal"] = true;
            // (35-36) the optional share flag.
            if (share_description) {
                row["_share_image_row_description"] = true;
            }
            // (37-41) the instructions.
            row["instructions"] = "Item " + std::to_string(index) + " of " + name +
                                  " in the supplied document. " + spec_instructions +
                                  IFR_ROW_SUFFIX;
        }
    }
    // (46) return record.
    return record;
}

std::optional<std::string> image_rows_instruction(const json & record,
                                                  const std::string & name,
                                                  const image_rows_schema_fn & schema) {
    // (78) spec = record["fields"][name]: the KeyError domain.
    const json & spec = record.at("fields").at(name);
    if (image_rows_is_inventory(spec)) {
        // (79-88): the compact inventory_schema dump + the default-
        // separators {"label": LABEL} dumps.
        json label_props = json::object();
        label_props["label"] = ifr_label_spec();
        return std::string(IFR_INVENTORY_INSTRUCTION) +
               "\nField: " + name +
               "\nSchema: " + image_rows_inventory_schema(spec).dump() +
               "\nInstructions: " + ifr_instructions_str(spec) +
               "\nProperty instructions: " + ifr_py_dumps(label_props);
    }
    // (89) spec.get("_image_row_proposal"): truthiness gate.
    if (spec.contains("_image_row_proposal") &&
        json_value_truthy(spec.at("_image_row_proposal"))) {
        // (90-94) the shared-description branch: the shared instruction
        // wins when it resolves (schema(spec) is never evaluated then).
        if (spec.contains("_share_image_row_description") &&
            json_value_truthy(spec.at("_share_image_row_description"))) {
            const std::optional<std::string> shared =
                image_rows_shared_description_instruction(record, name, schema);
            if (shared) {
                return shared;
            }
        }
        // (95-103): schema(spec) compact + spec["properties"] default
        // separators (the KeyError domain at 102).
        return std::string(IFR_ROW_INSTRUCTION) +
               "\nField: " + name +
               "\nSchema: " + schema(spec).dump() +
               "\nInstructions: " + ifr_instructions_str(spec) +
               "\nProperty instructions: " + ifr_py_dumps(spec.at("properties"));
    }
    // (104)
    return std::nullopt;
}

std::optional<std::string> image_rows_shared_description_instruction(
    const json & record, const std::string & name, const image_rows_schema_fn & schema) {
    // (108) spec = record["fields"][name]: the KeyError domain.
    const json & spec = record.at("fields").at(name);
    // (109-110) not spec.get("_image_row_proposal") -> None.
    if (!spec.contains("_image_row_proposal") ||
        !json_value_truthy(spec.at("_image_row_proposal"))) {
        return std::nullopt;
    }
    // (111-116) the annotation chain record.get("_meta",{}).get(...)...
    // .get(name,{}): non-object intermediates are out of domain (the
    // reference's .get chain raises AttributeError) - read as missing.
    const json empty_obj = json::object();
    const json null_val = json(nullptr);
    const json * fields_node = nullptr;
    const json * node = &record;
    if (node->is_object() && node->contains("_meta") && node->at("_meta").is_object()) {
        node = &node->at("_meta");
        if (node->contains("extraction_contract") &&
            node->at("extraction_contract").is_object()) {
            node = &node->at("extraction_contract");
            if (node->contains("fields") && node->at("fields").is_object()) {
                fields_node = &node->at("fields");
            }
        }
    }
    const json & annotation =
        fields_node && fields_node->contains(name) && fields_node->at(name).is_object()
            ? fields_node->at(name)
            : empty_obj;
    // (117) (parent, index) = (annotation.get("parent"), annotation.get("index"))
    const json & parent = annotation.contains("parent") ? annotation.at("parent") : null_val;
    const json & index = annotation.contains("index") ? annotation.at("index") : null_val;
    // (118-124) the gate: a non-empty str parent; type(index) is int (the
    // bool exclusion - type(True) is not int) and index >= 1.
    if (!parent.is_string() || parent.get<std::string>().empty()) {
        return std::nullopt;
    }
    if (!index.is_number() || index.is_boolean() || !index.is_number_integer() ||
        index.get<int64_t>() < 1) {
        return std::nullopt;
    }
    // (125-127) properties = spec.get("properties", {}); description =
    // properties.get("description", {}). Non-object values are the
    // reference's AttributeError crash boundary (the contract layer owns
    // typing upstream).
    if (spec.contains("properties") && !spec.at("properties").is_object()) {
        throw std::logic_error("image_rows: non-object properties (reference AttributeError)");
    }
    const json & properties = spec.contains("properties") ? spec.at("properties") : empty_obj;
    if (properties.contains("description") && !properties.at("description").is_object()) {
        throw std::logic_error("image_rows: non-object description (reference AttributeError)");
    }
    const json & description =
        properties.contains("description") ? properties.at("description") : empty_obj;
    // (128-130) description.type == "text" (a non-str type never crashes -
    // the reference's != on arbitrary objects) and truthy instructions.
    const json & dtype = description.contains("type") ? description.at("type") : null_val;
    if (!dtype.is_string() || dtype.get<std::string>() != "text") {
        return std::nullopt;
    }
    if (!description.contains("instructions") ||
        !json_value_truthy(description.at("instructions"))) {
        return std::nullopt;
    }
    // (131) the ordinal.
    const std::string ordinal = "Item " + std::to_string(index.get<int64_t>()) +
                                " of " + parent.get<std::string>() +
                                " in the supplied document. ";
    // (132-134) scope = spec.get("instructions", "") - the non-str crash
    // boundary (the reference's .startswith AttributeError).
    const std::string scope = ifr_instructions_str(spec);
    if (scope.size() < ordinal.size() ||
        scope.compare(0, ordinal.size(), ordinal) != 0) {
        return std::nullopt;
    }
    // (135-155) the return string. ordinal.rstrip(): the template's trailing
    // run is the single ASCII space (the fixed tail "document. ") - the
    // byte-wise ASCII-whitespace strip is exact here.
    std::string ordinal_stripped = ordinal;
    while (!ordinal_stripped.empty()) {
        const char last = ordinal_stripped.back();
        if (last != ' ' && last != '\t' && last != '\n' && last != '\r' &&
            last != '\f' && last != '\v') {
            break;
        }
        ordinal_stripped.pop_back();
    }
    json desc_props = json::object();
    desc_props["description"] = description;
    return std::string(IFR_ROW_INSTRUCTION) +
           "\nSchema: " + schema(spec).dump() +
           "\nInstructions: " + scope.substr(ordinal.size()) +
           "\nProperty instructions: " + ifr_py_dumps(properties) +
           "\nRequested row: " + ordinal_stripped +
           "\nField: " + name +
           "\nProperty instructions: " + ifr_py_dumps(desc_props);
}

int64_t image_rows_output_limit(const json & record, const std::string & name,
                                int64_t length, int64_t max_input) {
    // (160) record["fields"][name]: the KeyError domain.
    const json & spec = record.at("fields").at(name);
    // (161-163) the desired budget.
    const int64_t desired = image_rows_is_inventory(spec)
                                ? image_rows_inventory_output_tokens
                                : image_rows_max_output_tokens;
    // (164-165) min(desired, max_input + MAX_OUTPUT_TOKENS - length).
    return std::min(desired, max_input + image_rows_max_output_tokens - length);
}

json image_rows_assemble(const json & record, const json & predictions) {
    json answers = json::object();
    // (259) annotations: the KeyError domain.
    const json & annotations = record.at("_meta").at("extraction_contract").at("fields");
    const json false_val = json(false);
    const json null_val = json(nullptr);
    for (auto ait = annotations.begin(); ait != annotations.end(); ++ait) {
        const std::string & name = ait.key();
        // (260-262) queries = annotation.get("image_row_fields"); falsy ->
        // skip. A non-object annotation is out of domain (the reference's
        // .get raises AttributeError) - read as missing.
        if (!ait.value().is_object() || !ait.value().contains("image_row_fields")) {
            continue;
        }
        const json & queries = ait.value().at("image_row_fields");
        if (!json_value_truthy(queries)) {
            continue;
        }
        // (263) the KeyError domains.
        const json & inventory = predictions.at(name);
        // (264) labels = [row["label"] for row in inventory.get("value") or
        // []]: a non-object inventory / truthy non-array value is the
        // reference's AttributeError/TypeError crash boundary.
        if (!inventory.is_object()) {
            throw std::logic_error("image_rows: non-object inventory (reference AttributeError)");
        }
        const json & value = inventory.contains("value") ? inventory.at("value") : null_val;
        std::vector<std::string> labels;
        if (json_value_truthy(value)) {
            if (!value.is_array()) {
                throw std::logic_error("image_rows: non-array inventory value (reference TypeError)");
            }
            for (const json & row : value) {
                // row["label"]: the KeyError domain; a non-object/non-str
                // row is a crash domain upstream (get/at raise the equivalent).
                labels.push_back(row.at("label").get<std::string>());
            }
        }
        // (265) maximum = spec.get("max_items", MAX_LIST_ITEMS).
        const json & spec = record.at("fields").at(name);
        if (!spec.is_object()) {
            throw std::logic_error("image_rows: non-object spec (reference AttributeError)");
        }
        const int64_t maximum = spec.contains("max_items")
                                    ? spec.at("max_items").get<int64_t>()
                                    : image_rows_max_list_items;
        // (266-270) inventory_complete - Python `and` operand semantics:
        // the first falsy operand IS the result (a non-bool falsy inventory
        // value leaks into the answer's complete/valid).
        const json & inv_valid = inventory.contains("valid") ? inventory.at("valid") : false_val;
        const json & inv_complete = inventory.contains("complete") ? inventory.at("complete") : false_val;
        json inventory_complete;
        if (!json_value_truthy(inv_valid)) {
            inventory_complete = inv_valid;
        } else if (!json_value_truthy(inv_complete)) {
            inventory_complete = inv_complete;
        } else {
            inventory_complete = json(static_cast<int64_t>(labels.size()) <= maximum);
        }
        // (271-275) properties/text_keys: the KeyError domains (a non-object
        // items/properties/child is a crash domain upstream).
        const json & items = spec.at("items");
        if (!items.is_object()) {
            throw std::logic_error("image_rows: non-object items (reference TypeError)");
        }
        const json & properties = items.at("properties");
        if (!properties.is_object()) {
            throw std::logic_error("image_rows: non-object properties (reference AttributeError)");
        }
        std::vector<std::string> text_keys;
        for (auto pit = properties.begin(); pit != properties.end(); ++pit) {
            const json & child = pit.value();
            // child["type"]: the KeyError domain; a non-str type != "text"
            // never crashes (the reference's != on arbitrary objects).
            if (child.at("type").is_string() && child.at("type").get<std::string>() == "text") {
                text_keys.push_back(pit.key());
            }
        }
        // (276-280) _select on the sliced labels (Python labels[:maximum]
        // slice semantics, negative maximum included) + the child
        // predictions (the KeyError domain; a non-array queries / non-str
        // child is a crash domain upstream).
        const int64_t n_labels = static_cast<int64_t>(labels.size());
        const int64_t end = maximum < 0 ? std::max<int64_t>(0, n_labels + maximum)
                                        : std::min<int64_t>(maximum, n_labels);
        std::vector<std::string> sliced(labels.begin(), labels.begin() + end);
        if (!queries.is_array()) {
            throw std::logic_error("image_rows: non-array queries (reference TypeError)");
        }
        std::vector<json> proposals;
        for (const json & child : queries) {
            proposals.push_back(predictions.at(child.get<std::string>()));
        }
        const image_rows_selection selection = image_rows_select(sliced, proposals, text_keys);
        const std::vector<json> & selected = selection.selected;
        const std::vector<int> & conflicts = selection.conflicts;
        // (281-283) complete = inventory_complete and all(row and
        // row.get("complete", False) ...) - operand semantics.
        bool all_complete = true;
        for (const json & row : selected) {
            if (!json_value_truthy(row)) {
                all_complete = false;
                break;
            }
            const json & rc = row.contains("complete") ? row.at("complete") : false_val;
            if (!json_value_truthy(rc)) {
                all_complete = false;
                break;
            }
        }
        json complete;
        if (!json_value_truthy(inventory_complete)) {
            complete = inventory_complete;
        } else {
            complete = json(all_complete);
        }
        // (284-295) valid: complete and (not conflicts) and all(row and
        // row.get("valid") and isinstance(row.get("value"), dict) and
        // any(value is not None ...) ...) - operand semantics.
        bool all_valid = true;
        for (const json & row : selected) {
            if (!json_value_truthy(row)) {
                all_valid = false;
                break;
            }
            // row.get("valid"): missing reads None (falsy).
            const json & rv = row.contains("valid") ? row.at("valid") : null_val;
            if (!json_value_truthy(rv)) {
                all_valid = false;
                break;
            }
            // isinstance(row.get("value"), dict): missing reads None.
            const json & rval = row.contains("value") ? row.at("value") : null_val;
            if (!rval.is_object()) {
                all_valid = false;
                break;
            }
            // any((value is not None for value in row["value"].values()))
            bool any_non_null = false;
            for (auto vit = rval.begin(); vit != rval.end(); ++vit) {
                if (!vit.value().is_null()) {
                    any_non_null = true;
                    break;
                }
            }
            if (!any_non_null) {
                all_valid = false;
                break;
            }
        }
        json valid;
        if (!json_value_truthy(complete)) {
            valid = complete;
        } else if (!conflicts.empty()) {
            valid = json(false); // not conflicts
        } else {
            valid = json(all_valid);
        }
        // (296-307) the answer dict, key order verbatim.
        json answer = json::object();
        json value_arr = json::array();
        json confidences = json::array();
        for (const json & row : selected) {
            if (!json_value_truthy(row)) {
                value_arr.push_back(nullptr);
                confidences.push_back(0.0);
                continue;
            }
            // row["value"]: the KeyError domain; row.get("confidence", 0.0).
            value_arr.push_back(row.at("value"));
            confidences.push_back(row.contains("confidence") ? row.at("confidence") : json(0.0));
        }
        answer["value"] = std::move(value_arr);
        answer["valid"] = valid;
        answer["complete"] = complete;
        answer["confidence"] = 0.0;
        answer["confidences"] = std::move(confidences);
        answer["confidence_method"] = "ar_sequence_probability_with_source_row_labels";
        // (303) inventory["p_null"]: the KeyError domain.
        answer["p_null"] = inventory.at("p_null");
        answer["p_null_method"] = "source_row_labels_null_probability";
        json spans = json::array();
        for (size_t i = 0; i < selected.size(); ++i) {
            spans.push_back(nullptr);
        }
        answer["spans"] = std::move(spans);
        // (308-318) the probability update: scores = [inventory, *selected];
        // the sum keeps Python's int-vs-float promotion (0 + left-to-right);
        // isfinite gates; exp(min(0.0, probability)) replaces confidence
        // in place, log_probability appends.
        if (json_value_truthy(valid)) {
            // The reference's all() generator subjects EVERY scores element
            // - inventory (scores[0]) included - to `row and
            // "log_probability" in row`: a missing inventory log_probability
            // skips the block, it does not raise. (The reconciliation
            // battery caught the port skipping the inventory check.)
            bool all_lp = json_value_truthy(inventory) &&
                          inventory.contains("log_probability");
            std::vector<const json *> scores;
            scores.push_back(&inventory);
            if (all_lp) {
                for (const json & row : selected) {
                    // row and "log_probability" in row.
                    if (!json_value_truthy(row) ||
                        !row.contains("log_probability")) {
                        all_lp = false;
                        break;
                    }
                    scores.push_back(&row);
                }
            }
            if (all_lp) {
                bool all_int = true;
                for (const json * sc : scores) {
                    if (!sc->at("log_probability").is_number_integer()) {
                        all_int = false;
                        break;
                    }
                }
                json probability;
                if (all_int) {
                    int64_t total = 0;
                    for (const json * sc : scores) {
                        total += sc->at("log_probability").get<int64_t>();
                    }
                    probability = json(total);
                } else {
                    double total = 0.0;
                    for (const json * sc : scores) {
                        const json & lp = sc->at("log_probability");
                        total += lp.is_number_integer()
                                     ? static_cast<double>(lp.get<int64_t>())
                                     : lp.get<double>();
                    }
                    probability = json(total);
                }
                // math.isfinite: an int is always finite.
                const bool finite = all_int || std::isfinite(probability.get<double>());
                if (finite) {
                    // min(0.0, probability): the operand type never changes
                    // the exp result.
                    const double arg = all_int
                                           ? static_cast<double>(std::min<int64_t>(
                                                 0, probability.get<int64_t>()))
                                           : std::min(0.0, probability.get<double>());
                    answer["log_probability"] = probability;
                    answer["confidence"] = std::exp(arg);
                }
            }
        }
        // (319-320) failure_reason.
        if (!conflicts.empty()) {
            answer["failure_reason"] = "source_row_alignment";
        }
        answers[name] = std::move(answer);
    }
    // (323)
    return answers;
}
