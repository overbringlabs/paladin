// D7 ph2 S11f Cluster B image_ragged_rows port - see
// server-image-ragged-rows.h for the surface, error contract and documented
// limits. Reference: clairic_runtime/image_ragged_rows.py @ sha256 in
// tests/goldens/image-ragged-rows.json.

#include "server-image-ragged-rows.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "hash/hash.h"
#include "mtmd-resize.h"
#include "mtmd-vision-pixels.h"
#include "server-image-patterns.h"
#include "server-image-rows.h"
#include "server-table-rows.h"

using server_image_patterns::ci_fold;
using server_image_patterns::ci_word_search;
using server_image_patterns::crop_clamped;
using server_image_patterns::is_word;
using server_image_patterns::split_first;
using server_image_patterns::u32;
using server_image_patterns::u32s;
using server_image_patterns::u32sv;
using server_image_patterns::word_boundary_after;
using server_image_patterns::word_boundary_before;
using server_regex_vm::is_py_space;
using server_regex_vm::utf8_decode;
using clair_vision::rgb_bitmap;

namespace {

// Python str() of an int tuple - the view-key f-string (209) formats the
// band tuple with repr semantics: "(top, bottom)".
std::string py_tuple_str(std::pair<int, int> t) {
    return "(" + std::to_string(t.first) + ", " + std::to_string(t.second) + ")";
}

// (189-193) view.resize((int(w*factor), int(h*factor)), BICUBIC) when factor
// > 1; int() truncates toward zero (positive domain -> floor).
rgb_bitmap resize_view_bicubic(const rgb_bitmap & src, double factor) {
    rgb_bitmap dst;
    dst.width  = static_cast<int>(static_cast<double>(src.width) * factor);
    dst.height = static_cast<int>(static_cast<double>(src.height) * factor);
    dst.pixels.resize(static_cast<size_t>(dst.width) * dst.height * 3);
    mtmd::resize_pillow_rgb(src.pixels.data(), src.width, src.height,
                            dst.pixels.data(), dst.width, dst.height,
                            RESIZE_ALGO_BICUBIC);
    return dst;
}

// ci literal compare at position i (lit lowercase = pre-folded).
bool ci_lit_at(u32sv s, size_t i, u32sv lit) {
    if (i + lit.size() > s.size()) {
        return false;
    }
    for (size_t k = 0; k < lit.size(); ++k) {
        if (ci_fold(s[i + k]) != lit[k]) {
            return false;
        }
    }
    return true;
}

std::vector<u32s> fold_list(std::initializer_list<const char *> xs) {
    std::vector<u32s> out;
    for (const char * x : xs) {
        out.push_back(server_image_patterns::ci_folded(u32s(utf8_decode(x))));
    }
    return out;
}

// ---------------------------------------------------------------- scanners

// \b(?:not|never|\w+n['\u2019]t)(?:\s+\w+){0,2}\s*$ (ci) - the
// negation-tail scanner (101-103). Hand-written over the generated Unicode
// classes (header documents the determinism argument: the \s+/\w+ runs are
// maximal because a leftover whitespace/word char rejects every continuation;
// the {0,2} unrolls to the greedy 2/1/0-rep check; the \w+ before the
// contraction backtracks the maximal run length down to 1).
bool negation_tail(u32sv s) {
    const size_t n = s.size();
    auto group_at = [&](size_t i) -> std::optional<size_t> {
        if (ci_lit_at(s, i, U"not")) {
            return i + 3;
        }
        if (ci_lit_at(s, i, U"never")) {
            return i + 5;
        }
        // \w+ n ['\u2019] t (the quote class is exactly {U+0027, U+2019} -
        // source hexdump 27 e2 80 99).
        size_t run_end = i;
        while (run_end < n && is_word(s[run_end])) {
            ++run_end;
        }
        for (size_t len = run_end - i; len >= 1; --len) {
            const size_t p = i + len;
            if (p + 2 >= n) {
                continue;
            }
            if (ci_fold(s[p]) != U'n') {
                continue;
            }
            if (s[p + 1] != U'\'' && s[p + 1] != U'\u2019') {
                continue;
            }
            if (ci_fold(s[p + 2]) != U't') {
                continue;
            }
            return p + 3;
        }
        return std::nullopt;
    };
    // One (?:\s+\w+) rep: maximal \s+ then maximal \w+ (deterministic).
    auto rep_once = [&](size_t pos) -> std::optional<size_t> {
        size_t ws = pos;
        while (ws < n && is_py_space(s[ws])) {
            ++ws;
        }
        if (ws == pos) {
            return std::nullopt;
        }
        size_t we = ws;
        while (we < n && is_word(s[we])) {
            ++we;
        }
        if (we == ws) {
            return std::nullopt;
        }
        return we;
    };
    // \s*$: consume whitespace, then end (or just before a final newline -
    // the VM ANCHOR_E semantics).
    auto ws_end = [&](size_t pos) -> bool {
        size_t q = pos;
        while (q < n && is_py_space(s[q])) {
            ++q;
        }
        return q == n || (q + 1 == n && s[q] == U'\n');
    };
    for (size_t i = 0; i <= n; ++i) {
        if (!word_boundary_before(s, i)) {
            continue;
        }
        const std::optional<size_t> p = group_at(i);
        if (!p) {
            continue;
        }
        for (int reps = 2; reps >= 0; --reps) { // greedy {0,2}
            std::optional<size_t> cur = p;
            bool ok = true;
            for (int r = 0; r < reps && ok; ++r) {
                cur = rep_once(*cur);
                ok = cur.has_value();
            }
            if (ok && ws_end(*cur)) {
                return true;
            }
        }
    }
    return false;
}

// \b(?:line[ _-]?items?|billed\s+(?:products?|services?|items?|goods))\b
// (ci) - the _BILLED_SCOPE scanner (22-25). Alternative order = alternation
// order; the greedy s? tries with-s first (the \b check decides; without-s
// can only succeed when no s follows).
std::optional<std::pair<size_t, size_t>> billed_scope(u32sv s) {
    const size_t n = s.size();
    for (size_t i = 0; i <= n; ++i) {
        if (!word_boundary_before(s, i)) {
            continue;
        }
        // line[ _-]?items?
        if (ci_lit_at(s, i, U"line")) {
            size_t j = i + 4;
            if (j < n && (s[j] == U' ' || s[j] == U'_' || s[j] == U'-')) {
                ++j;
            }
            if (ci_lit_at(s, j, U"item")) {
                const size_t end = j + 4;
                if (end < n && ci_fold(s[end]) == U's' &&
                    word_boundary_after(s, end + 1)) {
                    return std::pair<size_t, size_t>(i, end + 1);
                }
                if (word_boundary_after(s, end)) {
                    return std::pair<size_t, size_t>(i, end);
                }
            }
        }
        // billed\s+(products?|services?|items?|goods)
        if (ci_lit_at(s, i, U"billed")) {
            size_t ws = i + 6;
            const size_t ws_start = ws;
            while (ws < n && is_py_space(s[ws])) {
                ++ws;
            }
            if (ws > ws_start) { // \s+ >= 1, maximal run (deterministic)
                for (u32sv noun : {u32sv(U"product"), u32sv(U"service"),
                                   u32sv(U"item")}) {
                    if (!ci_lit_at(s, ws, noun)) {
                        continue;
                    }
                    const size_t end = ws + noun.size();
                    if (end < n && ci_fold(s[end]) == U's' &&
                        word_boundary_after(s, end + 1)) {
                        return std::pair<size_t, size_t>(i, end + 1);
                    }
                    if (word_boundary_after(s, end)) {
                        return std::pair<size_t, size_t>(i, end);
                    }
                }
                if (ci_lit_at(s, ws, U"goods")) {
                    const size_t end = ws + 5;
                    if (word_boundary_after(s, end)) {
                        return std::pair<size_t, size_t>(i, end);
                    }
                }
            }
        }
    }
    return std::nullopt;
}

const std::vector<u32s> & financial_words() {
    static const std::vector<u32s> words = fold_list(
        {"tax", "taxes", "fee", "fees", "surcharge", "surcharges", "payment",
         "payments"});
    return words;
}

const std::vector<u32s> & include_words() {
    static const std::vector<u32s> words = fold_list(
        {"include", "including", "keep", "retain", "except", "unless", "not",
         "no", "none"});
    return words;
}

const std::vector<u32s> & exclude_words() {
    static const std::vector<u32s> words = fold_list({"exclude"});
    return words;
}

bool financial_scope(u32sv s) {
    return ci_word_search(s, financial_words()).has_value();
}

// ---------------------------------------------------------------- assemble kit

struct row_pair {
    const json * gate;
    const json * copy;
};

// _score (261-267): numeric (not bool), finite, and within the mode's range
// (probability: 0 <= v <= 1; else v <= 0).
bool irr_score(const json & v, bool probability) {
    if (!v.is_number() || v.is_boolean()) {
        return false;
    }
    const double d = v.get<double>();
    if (!std::isfinite(d)) {
        return false;
    }
    return probability ? (d >= 0.0 && d <= 1.0) : (d <= 0.0);
}

json json_or_null(const json & obj, const char * key) {
    return obj.contains(key) ? obj.at(key) : json(nullptr);
}

bool json_complete_truthy(const json & obj) {
    // all((obj.get("complete", False) ...)): the default False is falsy;
    // truthiness decides (json_value_truthy).
    return obj.contains("complete") ? json_value_truthy(obj.at("complete")) : false;
}

// math.prod over the rows' p_excluded (325): int 1 start; int*int stays int,
// any float operand promotes to float (the table_rows prod pattern, key
// p_excluded).
json prod_p_excluded(const std::vector<row_pair> & rows) {
    bool all_int = true;
    for (const row_pair & rp : rows) {
        if (!rp.gate->at("p_excluded").is_number_integer()) {
            all_int = false;
            break;
        }
    }
    if (all_int) {
        int64_t prod = 1;
        for (const row_pair & rp : rows) {
            prod *= rp.gate->at("p_excluded").get<int64_t>();
        }
        return json(prod);
    }
    double prod = 1.0;
    for (const row_pair & rp : rows) {
        prod *= rp.gate->at("p_excluded").get<double>();
    }
    return json(prod);
}

// sum() over the relevant answers' log_probability (292-294): int 0 start,
// left-to-right; all-int -> int64 sum, else sequential float64 from 0.0.
json sum_log_probability(const std::vector<const json *> & answers) {
    bool all_int = true;
    for (const json * a : answers) {
        if (!a->at("log_probability").is_number_integer()) {
            all_int = false;
            break;
        }
    }
    if (all_int) {
        int64_t total = 0;
        for (const json * a : answers) {
            total += a->at("log_probability").get<int64_t>();
        }
        return json(total);
    }
    double total = 0.0;
    for (const json * a : answers) {
        total += a->at("log_probability").get<double>();
    }
    return json(total);
}

}  // namespace

// ---------------------------------------------------------------- detect/views

std::optional<irr_ragged_rows> irr_detect(const rgb_bitmap & image) {
    // (48-49) mutual exclusion: a clean table is never ragged.
    if (itr_detect(image)) {
        return std::nullopt;
    }
    // (50-51) mode gate: rgb_bitmap is RGB by construction (documented
    // limit); the dimension gates transcribe directly.
    if (image.width < 100 || image.height < 60) {
        return std::nullopt;
    }
    // (52-54) grey = convert("L"); mean(grey < 245) > 0.22 -> None. The mean
    // of a bool array is an exact integer count / count in float64.
    const clair_pix::gray_image grey = clair_pix::to_grayscale(image);
    const size_t total = static_cast<size_t>(grey.width) * grey.height;
    size_t below = 0;
    for (uint8_t g : grey.pixels) {
        if (g < 245) {
            ++below;
        }
    }
    if (static_cast<double>(below) / static_cast<double>(total) > 0.22) {
        return std::nullopt;
    }
    // (55) ink = grey < 200 (0/1 raster, row-major).
    std::vector<uint8_t> ink(total);
    for (size_t i = 0; i < total; ++i) {
        ink[i] = grey.pixels[i] < 200 ? 1 : 0;
    }
    // (56-57) bands = _runs(ink.any(axis=1)); per-band candidates.
    std::vector<int> row_any(grey.height, 0);
    for (int y = 0; y < grey.height; ++y) {
        for (int x = 0; x < image.width; ++x) {
            if (ink[static_cast<size_t>(y) * image.width + x]) {
                row_any[y] = 1;
                break;
            }
        }
    }
    const auto bands = itr_runs(row_any);
    struct candidate {
        int                            index;
        int                            top;
        int                            bottom;
        std::vector<std::pair<int, int>> separators;
        std::vector<int>               columns; // per-column ink-any (width)
    };
    std::vector<candidate> candidates;
    for (size_t index = 0; index < bands.size(); ++index) {
        const int top    = bands[index].first;
        const int bottom = bands[index].second;
        const int height = bottom - top;
        if (height < 10) { // (58-59)
            continue;
        }
        // (60-61) band = ink[top:bottom]; columns = band.any(axis=0) + sums.
        std::vector<int> col_any(image.width, 0);
        std::vector<int> col_sum(image.width, 0);
        for (int y = top; y < bottom; ++y) {
            for (int x = 0; x < image.width; ++x) {
                if (ink[static_cast<size_t>(y) * image.width + x]) {
                    col_any[x] = 1;
                    ++col_sum[x];
                }
            }
        }
        // (62-63) _runs(band.sum(axis=0) >= 0.9 * height): int64 column sums
        // compared against the float64 threshold (numpy promotes).
        std::vector<int> sep_mask(image.width, 0);
        const double sep_threshold = 0.9 * static_cast<double>(height);
        for (int x = 0; x < image.width; ++x) {
            sep_mask[x] = static_cast<double>(col_sum[x]) >= sep_threshold ? 1 : 0;
        }
        std::vector<std::pair<int, int>> separators;
        for (const auto & run : itr_runs(sep_mask)) {
            const int left  = run.first;
            const int right = run.second;
            // (64-72) the or-chain short-circuits in reference order; the
            // columns slices are only reached with left >= 3 and
            // right <= width - 3 (in bounds).
            const double max_sep_width =
                std::max(3.0, static_cast<double>(height) * 0.18);
            if (static_cast<double>(right - left) > max_sep_width || left < 3 ||
                right > image.width - 3) {
                continue;
            }
            bool adjacent_ink = false;
            for (int x = left - 3; x < left; ++x) {
                if (col_any[x]) {
                    adjacent_ink = true;
                    break;
                }
            }
            if (!adjacent_ink) {
                for (int x = right; x < right + 3 && x < image.width; ++x) {
                    if (col_any[x]) {
                        adjacent_ink = true;
                        break;
                    }
                }
            }
            if (adjacent_ink) {
                continue;
            }
            separators.emplace_back(left, right); // (73)
        }
        // (74-76) a candidate needs >= 2 separators.
        if (separators.size() >= 2) {
            candidates.push_back(
                candidate{(int) index, top, bottom, std::move(separators),
                          std::move(col_any)});
        }
    }
    // (77-78) at least two candidates.
    if (candidates.size() < 2) {
        return std::nullopt;
    }
    // (79-80) contiguous band indices (pairwise).
    for (size_t i = 1; i < candidates.size(); ++i) {
        if (candidates[i].index != candidates[i - 1].index + 1) {
            return std::nullopt;
        }
    }
    // (81-82) one separator count across candidates.
    const size_t sep_count = candidates.front().separators.size();
    for (const candidate & c : candidates) {
        if (c.separators.size() != sep_count) {
            return std::nullopt;
        }
    }
    // (83-84) no ink past the last separator + 3 (columns slice .any()).
    for (const candidate & c : candidates) {
        const int start = c.separators.back().second + 3;
        for (int x = start; x < image.width; ++x) {
            if (c.columns[x]) {
                return std::nullopt;
            }
        }
    }
    // (85-89) uniform heights (<= 1.2x min) and tops spacing (<= 1.3x min);
    // spacing = np.diff of the candidate tops.
    int min_height = std::numeric_limits<int>::max();
    int max_height = std::numeric_limits<int>::min();
    for (const candidate & c : candidates) {
        const int h = c.bottom - c.top;
        min_height = std::min(min_height, h);
        max_height = std::max(max_height, h);
    }
    int min_spacing = std::numeric_limits<int>::max();
    int max_spacing = std::numeric_limits<int>::min();
    for (size_t i = 1; i < candidates.size(); ++i) {
        const int sp = candidates[i].top - candidates[i - 1].top;
        min_spacing = std::min(min_spacing, sp);
        max_spacing = std::max(max_spacing, sp);
    }
    if (static_cast<double>(max_height) >
            1.2 * static_cast<double>(min_height) ||
        static_cast<double>(max_spacing) > 1.3 * static_cast<double>(min_spacing)) {
        return std::nullopt;
    }
    // (90) the row bands (top, bottom).
    irr_ragged_rows plan;
    for (const candidate & c : candidates) {
        plan.rows.emplace_back(c.top, c.bottom);
    }
    return plan;
}

std::vector<rgb_bitmap> irr_views(const rgb_bitmap & image,
                                  const irr_ragged_rows & plan) {
    // (35-42) full-width crops with the 3px vertical margin clamped.
    std::vector<rgb_bitmap> out;
    out.reserve(plan.rows.size());
    for (const auto & [top, bottom] : plan.rows) {
        out.push_back(crop_clamped(image, 0, std::max(0, top - 3), image.width,
                                   std::min(image.height, bottom + 3)));
    }
    return out;
}

// ---------------------------------------------------------------- eligible

static std::string eligible_instructions(const json & spec) {
    // (97) spec.get("instructions", "") - the reference's re.split raises
    // TypeError on a non-str; the port raises std::logic_error (documented
    // crash-equivalent; the contract layer owns instructions typing).
    const json & v = spec.contains("instructions") ? spec.at("instructions")
                                                   : json("");
    if (!v.is_string()) {
        throw std::logic_error(
            "image_ragged_rows: instructions must be a string (reference: "
            "TypeError)");
    }
    return v.get<std::string>();
}

bool irr_eligible(const json & spec) {
    // (94-95) item + properties (item non-dict -> properties stays {}).
    const json item_v = spec.contains("items") ? spec.at("items") : json(nullptr);
    const bool item_is_dict = item_v.is_object();
    std::vector<std::pair<std::string, const json *>> props;
    if (item_is_dict && item_v.contains("properties")) {
        // Direct reference into item_v (no ternary temporary: the child
        // pointers below must outlive this block).
        const json & props_v = item_v.at("properties");
        if (!props_v.is_object()) {
            // properties.values() at (131) would raise AttributeError; the
            // contract layer guarantees object properties.
            throw std::logic_error(
                "image_ragged_rows: items.properties must be an object "
                "(reference: AttributeError)");
        }
        for (auto it = props_v.begin(); it != props_v.end(); ++it) {
            props.emplace_back(it.key(), &it.value());
        }
    }
    // (96-98) scope/exclusions split on \bExclude\b (ci, maxsplit=1).
    const u32s instructions = utf8_decode(eligible_instructions(spec));
    u32s scope_owned = instructions; // owned buffer: a view over a substr
                                    // temporary would dangle (the view below
                                    // binds AFTER the last reassignment)
    std::optional<u32s> exclusions_first;
    if (const auto hit = ci_word_search(instructions, exclude_words())) {
        scope_owned = instructions.substr(0, hit->first);
        exclusions_first = instructions.substr(hit->second);
    }
    const u32sv scope = scope_owned;
    // (100-110) the exclusion tail gates.
    if (exclusions_first) {
        if (negation_tail(scope)) {
            return false;
        }
        const std::vector<u32s> pieces = split_first(*exclusions_first, U".;\n");
        const u32sv excluded = pieces[0];
        const bool fin_later =
            pieces.size() > 1 && financial_scope(pieces[1]);
        const bool fin_excluded_and_include =
            financial_scope(excluded) &&
            ci_word_search(excluded, include_words()).has_value();
        if (fin_later || fin_excluded_and_include) {
            return false;
        }
    }
    // (112-133) the main gate chain (Python and short-circuit order).
    if (!spec.contains("type") || !spec.at("type").is_string() ||
        spec.at("type").get<std::string>() != "list") {
        return false;
    }
    if (!item_is_dict) {
        return false;
    }
    if (!item_v.contains("type") || !item_v.at("type").is_string() ||
        item_v.at("type").get<std::string>() != "object") {
        return false;
    }
    if (tr_join_wrapped_descriptions(eligible_instructions(spec))) {
        return false;
    }
    if (spec.contains("knowledge") && json_value_truthy(spec.at("knowledge"))) {
        return false;
    }
    if (props.size() < 3) {
        return false;
    }
    if (!billed_scope(scope)) {
        return false;
    }
    if (financial_scope(scope)) {
        return false;
    }
    for (const auto & [key, child] : props) {
        (void) key;
        if (!child->is_object()) {
            throw std::logic_error(
                "image_ragged_rows: property child must be an object "
                "(reference: AttributeError)");
        }
        if (!child->contains("type") || !child->at("type").is_string()) {
            return false; // None in ("text", "number") -> False
        }
        const std::string child_type = child->at("type").get<std::string>();
        if (child_type != "text" && child_type != "number") {
            return false;
        }
        if (child->contains("knowledge") &&
            json_value_truthy(child->at("knowledge"))) {
            return false;
        }
    }
    return true;
}

json irr_row_fields(const json & spec) {
    // (137-147) the wrapped-conditional clauses.
    const std::string instructions = eligible_instructions(spec);
    const bool wrapped = tr_join_wrapped_descriptions(instructions);
    const char * membership = wrapped
        ? "A logical item can span several printed bands. Include it exactly "
          "once, at its first description band. Return false for a later "
          "continuation band belonging to that preceding item, even when its "
          "numeric cells are printed on the continuation band. Distinct "
          "separate source rows remain separate even if they repeat. "
        : "";
    const char * readout = wrapped
        ? "For the target item's first band, use the full document to read "
          "its complete wrapped description and cells from its continuation "
          "bands. Never borrow from a neighboring logical item. "
        : "";
    // (160) deepcopy(spec["items"]["properties"]) - KeyError domain; json
    // copy assignment deep-copies.
    const json & properties = spec.at("items").at("properties");
    // (148-165) the field pair, gate first (dict literal order).
    json gate = json::object();
    gate["type"]         = "boolean";
    gate["nullable"]     = false;
    gate["instructions"] = std::string(irr_target_instruction) + membership +
        "Is the target row a billed product or service row? Return false for "
        "the column header, totals, tax, fees, or payment rows. " +
        instructions;
    json row = json::object();
    row["type"]         = "object";
    row["nullable"]     = false;
    row["properties"]   = properties;
    row["instructions"] = std::string(irr_target_instruction) + readout +
        "Read the complete printed target row as an object. Whether it "
        "belongs in the requested list is decided separately. Always return "
        "an object with every requested cell. Missing cells and absent "
        "columns are null. Do not relabel an Amount column as Unit price. "
        "Never compute missing values.";
    json out = json::object();
    out[irr_target_gate] = std::move(gate);
    out[irr_target_row]  = std::move(row);
    return out;
}

// ---------------------------------------------------------------- prepare

itr_encoded irr_prepare(const json & request_fields, itr_encoded encoded,
                        const itr_encode_fn & encode, size_t image_count,
                        bool has_documents, const rgb_bitmap & image,
                        int scale) {
    json & record = encoded.record;
    // (175) annotations = record["_meta"]["extraction_contract"]["fields"].
    json & annotations = record.at("_meta").at("extraction_contract").at("fields");
    // (176-180) parents: eligible fields with a truthy image_row_fields
    // annotation (request-fields insertion order).
    std::vector<std::string> parents;
    for (auto it = request_fields.begin(); it != request_fields.end(); ++it) {
        if (!irr_eligible(it.value())) {
            continue;
        }
        if (!annotations.contains(it.key()) || !annotations.at(it.key()).is_object()) {
            continue;
        }
        const json & ann = annotations.at(it.key());
        if (!ann.contains("image_row_fields") ||
            !json_value_truthy(ann.at("image_row_fields"))) {
            continue;
        }
        parents.push_back(it.key());
    }
    // (181-182) passthrough: no parents / not exactly one image / documents.
    if (parents.empty() || image_count != 1 || has_documents) {
        return encoded;
    }
    // (183-185) detect; None -> passthrough. The image resolution
    // (record["_original_images"][0] vs request.images[0].to_pil()) is the
    // caller's job (documented).
    auto plan = irr_detect(image);
    if (!plan) {
        return encoded;
    }
    // (186-193) views: crops, upscaled by min(scale, sqrt(1600000/area))
    // when > 1.
    std::vector<rgb_bitmap> views;
    for (rgb_bitmap view : irr_views(image, *plan)) {
        const double area   = static_cast<double>(view.width) *
                              static_cast<double>(view.height);
        const double factor = std::min(static_cast<double>(scale),
                                       std::pow(1600000.0 / area, 0.5));
        if (factor > 1.0) {
            view = resize_view_bicubic(view, factor);
        }
        views.push_back(std::move(view));
    }
    // (194-197) salts + gates copies; the changed flag; the accumulating
    // tasks binding (rebuilt per parent, final value stored/returned).
    json salts = record.contains("_ar_task_salts")
                     ? record.at("_ar_task_salts")
                     : json::object();
    json gates = record.contains("_source_row_gates")
                     ? record.at("_source_row_gates")
                     : json::array();
    bool changed = false;
    json out_tasks = encoded.tasks;
    json & fields       = record.at("fields");          // KeyError domain
    json & constraints  = record.at("_ar_constraints"); // KeyError domain
    for (const std::string & name : parents) {
        const json & spec = request_fields.at(name); // present by construction
        // (199) previous = annotation["image_row_fields"] (guaranteed by the
        // parents filter). COPIED, not referenced: ordered_map is a
        // std::vector (nlohmann json.hpp:19997) - the views-loop inserts
        // below move every element, so a reference bound here would dangle.
        const json previous = annotations.at(name).at("image_row_fields");
        // (200) maximum = spec.get("max_items", MAX_LIST_ITEMS).
        const int64_t maximum = spec.contains("max_items")
                                    ? spec.at("max_items").get<int64_t>()
                                    : image_rows_max_list_items;
        // (201-202) view-count gates: skip the field untouched.
        if (views.size() > static_cast<size_t>(maximum) + 1 ||
            views.size() > previous.size()) {
            continue;
        }
        std::vector<json> replacements; // [target, ids, payload]
        std::vector<json> pairs;        // [gate, child]
        for (size_t index = 0; index < views.size(); ++index) {
            const rgb_bitmap & view         = views[index];
            const std::pair<int, int> band = plan->rows[index]; // zip strict
            // (205-207) child + gate name: sha256(child utf-8)[:16],
            // "_"-suffix collision loop over record["fields"].
            const std::string child = previous.at(index).get<std::string>();
            const std::string digest = hash_sha256_hex(
                reinterpret_cast<const uint8_t *>(child.data()), child.size())
                                           .substr(0, 16);
            std::string gate = "ragged_gate_" + digest;
            while (fields.contains(gate)) {
                gate += "_";
            }
            // (208-209) row_request fields = row_fields(spec); encode with
            // the physical-row options (image_views = (image, view): the
            // stub sees the full source image + the row crop).
            const json child_fields = irr_row_fields(spec);
            json options = json::object();
            options["physical_row_view"] = true;
            options["identifier_view"]   = false;
            options["image_view_key"]    = std::string(irr_view_id) + ":" +
                                           py_tuple_str(band) + ":scale" +
                                           std::to_string(scale);
            json view_log = json::array();
            json full_entry = json::object();
            full_entry["width"]  = image.width;
            full_entry["height"] = image.height;
            full_entry["sha256"] =
                hash_sha256_hex(image.pixels.data(), image.pixels.size());
            view_log.push_back(std::move(full_entry));
            json row_entry = json::object();
            row_entry["width"]  = view.width;
            row_entry["height"] = view.height;
            row_entry["sha256"] =
                hash_sha256_hex(view.pixels.data(), view.pixels.size());
            view_log.push_back(std::move(row_entry));
            options["views"] = std::move(view_log);
            // The views channel (S3c): the (image, view) pair the log
            // fingerprinted - the reference's child image_views tuple.
            std::vector<rgb_bitmap> row_views;
            row_views.push_back(image);
            row_views.push_back(view);
            const json child_encoded = encode(child_fields, options, &row_views);
            // (211) assert len(row_tasks) == 2.
            const json & row_tasks = child_encoded.at("tasks");
            if (row_tasks.size() != 2) {
                throw std::logic_error("assert len(row_tasks) == 2");
            }
            const json & row_record = child_encoded.at("record");
            // (212-220) the target map + per-task writes.
            for (const json & task : row_tasks) {
                const std::string & source = task.at(0).get<std::string>();
                std::string target;
                if (source == irr_target_gate) {
                    target = gate;
                } else if (source == irr_target_row) {
                    target = child;
                } else {
                    throw common_json_error("KeyError: " + source);
                }
                fields[target]          = row_record.at("fields").at(source);
                constraints[target]     =
                    row_record.at("_ar_constraints").at(source);
                salts[target]           = row_record.at("_cache_salt");
                json ann                = json::object();
                ann["parent"]           = name;
                annotations[target]     = std::move(ann);
                json replacement        = json::array();
                replacement.push_back(json(target));
                replacement.push_back(task.at(1));
                replacement.push_back(task.at(2));
                replacements.push_back(std::move(replacement));
            }
            // (221-222) gates + pairs accumulate per view.
            gates.push_back(json(gate));
            json pair = json::array();
            pair.push_back(json(gate));
            pair.push_back(json(child));
            pairs.push_back(std::move(pair));
        }
        // (223) drop {name, *previous} from tasks, then append replacements
        // (survivors first).
        json survivors = json::array();
        for (const json & task : out_tasks) {
            const std::string task_name = task.at(0).get<std::string>();
            if (task_name == name) {
                continue;
            }
            bool in_previous = false;
            for (const auto & p : previous) {
                if (p.get<std::string>() == task_name) {
                    in_previous = true;
                    break;
                }
            }
            if (!in_previous) {
                survivors.push_back(task);
            }
        }
        out_tasks = std::move(survivors);
        for (json & replacement : replacements) {
            out_tasks.push_back(replacement);
        }
        // (224-229) every non-retained previous child pops from fields /
        // constraints / annotations / salts (pop(child, None): the reference
        // iterates a hash-randomised set; every key is removed regardless of
        // order, so previous-order iteration is state-equivalent).
        std::vector<std::string> retained;
        for (const json & pair : pairs) {
            retained.push_back(pair.at(1).get<std::string>());
        }
        for (const auto & p : previous) {
            const std::string child = p.get<std::string>();
            if (std::find(retained.begin(), retained.end(), child) !=
                retained.end()) {
                continue;
            }
            if (fields.contains(child)) {
                fields.erase(child);
            }
            if (constraints.contains(child)) {
                constraints.erase(child);
            }
            if (annotations.contains(child)) {
                annotations.erase(child);
            }
            if (salts.contains(child)) {
                salts.erase(child);
            }
        }
        // (230-233) annotation updates + the inventory pop. Fresh binding:
        // the pop loop above erased from annotations (ordered_map is a
        // std::vector - elements shift on erase), so a pre-loop annotation
        // reference would dangle here (nlohmann json.hpp:19997).
        json & annotation = annotations.at(name);
        annotation.erase("image_row_fields"); // pop() without default
        annotation["ragged_row_fields"]    = pairs;
        annotation["ragged_row_max_items"] = json(maximum);
        json & name_fields = fields.at(name); // KeyError domain (233)
        if (!name_fields.is_object()) {
            throw std::logic_error(
                "image_ragged_rows: record field must be an object "
                "(reference: AttributeError)");
        }
        if (name_fields.contains("_image_row_inventory")) {
            name_fields.erase("_image_row_inventory");
        }
        changed = true;
    }
    // (234-235) no processed parent -> passthrough (the tuple, whose record
    // carries only the shared-object mutations already made - unreachable
    // without a processed parent, which would set the keys).
    if (!changed) {
        return encoded;
    }
    // (236-241) the final record update + the media-groups pop.
    record["_ar_tasks"]           = out_tasks;
    record["_ar_task_salts"]      = salts;
    record["_source_row_gates"]   = gates;
    record["_ar_prefix"]          = json::array();
    record["_ar_group_prefixes"]  = json::array();
    if (record.contains("_ar_media_groups")) {
        record.erase("_ar_media_groups");
    }
    encoded.tasks = out_tasks;
    return encoded;
}

// ---------------------------------------------------------------- assemble

json irr_assemble(const json & record, const json & predictions) {
    json result = json::object();
    const json & annotations =
        record.at("_meta").at("extraction_contract").at("fields");
    for (auto it = annotations.begin(); it != annotations.end(); ++it) {
        const std::string & name = it.key();
        const json & annotation  = it.value();
        // (277-280) the pairs gate (missing / falsy -> skip).
        if (!annotation.contains("ragged_row_fields") ||
            !json_value_truthy(annotation.at("ragged_row_fields"))) {
            continue;
        }
        const json & pairs = annotation.at("ragged_row_fields");
        // (281) rows = [(predictions[gate], predictions[copy]) ...] -
        // KeyError domain.
        std::vector<row_pair> rows;
        rows.reserve(pairs.size());
        for (const json & pair : pairs) {
            rows.push_back(row_pair{&predictions.at(pair.at(0).get<std::string>()),
                                    &predictions.at(pair.at(1).get<std::string>())});
        }
        // (282) selected: gate value is True (identity - bool true only).
        std::vector<row_pair> selected;
        for (const row_pair & rp : rows) {
            const json & value = json_or_null(*rp.gate, "value");
            if (value.is_boolean() && value.get<bool>()) {
                selected.push_back(rp);
            }
        }
        // (283-285) complete: every gate complete AND every selected copy
        // complete (truthiness).
        bool complete = true;
        for (const row_pair & rp : rows) {
            if (!json_complete_truthy(*rp.gate)) {
                complete = false;
                break;
            }
        }
        if (complete) {
            for (const row_pair & rp : selected) {
                if (!json_complete_truthy(*rp.copy)) {
                    complete = false;
                    break;
                }
            }
        }
        // (286-288) exclusion_scored: every gate p_excluded in [0, 1].
        bool exclusion_scored = true;
        for (const row_pair & rp : rows) {
            if (!irr_score(json_or_null(*rp.gate, "p_excluded"), true)) {
                exclusion_scored = false;
                break;
            }
        }
        // (289-291) relevant = all gates + selected copies; scored needs
        // exclusion_scored + every log_probability <= 0 finite.
        std::vector<const json *> relevant;
        for (const row_pair & rp : rows) {
            relevant.push_back(rp.gate);
        }
        for (const row_pair & rp : selected) {
            relevant.push_back(rp.copy);
        }
        bool scored = exclusion_scored;
        if (scored) {
            for (const json * answer : relevant) {
                if (!irr_score(json_or_null(*answer, "log_probability"), false)) {
                    scored = false;
                    break;
                }
            }
        }
        // (292-295) probability sum + the finiteness demotion.
        json probability; // null = None
        if (scored) {
            probability = sum_log_probability(relevant);
        }
        if (!probability.is_null() &&
            !std::isfinite(probability.get<double>())) {
            scored    = false;
            probability = json(nullptr);
        }
        // (296-309) valid: complete + scored + every gate valid with a bool
        // value + every selected copy valid with an object value.
        bool valid = complete && scored;
        if (valid) {
            for (const row_pair & rp : rows) {
                const json & v = json_or_null(*rp.gate, "valid");
                const json & value = json_or_null(*rp.gate, "value");
                if (!json_value_truthy(v) || !value.is_boolean()) {
                    valid = false;
                    break;
                }
            }
        }
        if (valid) {
            for (const row_pair & rp : selected) {
                const json & v = json_or_null(*rp.copy, "valid");
                const json & value = json_or_null(*rp.copy, "value");
                if (!json_value_truthy(v) || !value.is_object()) {
                    valid = false;
                    break;
                }
            }
        }
        // (310-311) within_limit + fold (KeyError domain on the annotation).
        if (!annotation.contains("ragged_row_max_items")) {
            throw common_json_error("KeyError: ragged_row_max_items");
        }
        const int64_t max_items =
            annotation.at("ragged_row_max_items").get<int64_t>();
        const bool within_limit =
            static_cast<int64_t>(selected.size()) <= max_items;
        valid = valid && within_limit;
        // (312-330) the answer dict (literal insertion order).
        json answer = json::object();
        json values = json::array();
        for (const row_pair & rp : selected) {
            values.push_back(rp.copy->at("value")); // KeyError domain
        }
        answer["value"]             = std::move(values);
        answer["valid"]             = valid;
        answer["complete"]          = complete;
        answer["confidence"] =
            (valid && !probability.is_null())
                ? std::exp(probability.get<double>())
                : 0.0;
        answer["confidence_method"] =
            "ar_physical_image_row_eligibility_and_copy_probability";
        json confidences = json::array();
        for (const row_pair & rp : selected) {
            if (scored) {
                const double lp = rp.gate->at("log_probability").get<double>() +
                                  rp.copy->at("log_probability").get<double>();
                confidences.push_back(std::exp(lp));
            } else {
                confidences.push_back(0.0);
            }
        }
        answer["confidences"] = std::move(confidences);
        answer["p_null"] = exclusion_scored ? prod_p_excluded(rows) : json(0.0);
        answer["p_null_method"] =
            exclusion_scored
                ? "product_physical_image_row_exclusion_probabilities"
                : "unavailable_physical_image_row_exclusion_probability";
        json p_nulls = json::array();
        for (const row_pair & rp : selected) {
            p_nulls.push_back(
                exclusion_scored ? rp.gate->at("p_excluded") : json(0.0));
        }
        answer["p_nulls"] = std::move(p_nulls);
        json spans = json::array();
        for (size_t i = 0; i < selected.size(); ++i) {
            spans.push_back(json(nullptr));
        }
        answer["spans"] = std::move(spans);
        // (331-332) log_probability when scored.
        if (!probability.is_null()) {
            answer["log_probability"] = probability;
        }
        // (333-339) failure_reason precedence.
        if (!valid) {
            answer["failure_reason"] =
                !within_limit ? "ragged_row_output_exceeds_max_items"
                : !scored      ? "ragged_row_unscored"
                               : "ragged_row_read_incomplete";
        }
        result[name] = std::move(answer);
    }
    return result;
}
