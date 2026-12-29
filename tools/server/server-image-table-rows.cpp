// D7 ph2 S11f Cluster B image_table_rows port - see server-image-table-rows.h
// for the surface, error contract and documented limits. Reference:
// clairic_runtime/image_table_rows.py @ sha256 in tests/goldens/image-table-rows.json.

#include "server-image-table-rows.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "hash/hash.h"
#include "mtmd-resize.h"
#include "mtmd-vision-pixels.h"
#include "server-image-rows.h" // json_value_truthy, image_rows_max_list_items

using clair_vision::rgb_bitmap;

namespace {

// Python str() of an int tuple - the view-key f-strings (165) format the
// header/row tuples with repr semantics: "(top, bottom)".
std::string py_tuple_str(std::pair<int, int> t) {
    return "(" + std::to_string(t.first) + ", " + std::to_string(t.second) + ")";
}

// (146-149) view.resize((int(w*factor), int(h*factor)), BICUBIC) when factor
// > 1; int() truncates toward zero (positive domain -> floor).
rgb_bitmap resize_view_bicubic(const rgb_bitmap & src, double factor) {
    rgb_bitmap dst;
    dst.width  = static_cast<int>(static_cast<double>(src.width) * factor);
    dst.height = static_cast<int>(static_cast<double>(src.height) * factor);
    dst.pixels.resize(static_cast<size_t>(dst.width) * dst.height * 3);
    mtmd::resize_pillow_rgb(src.pixels.data(), src.width, src.height, dst.pixels.data(),
                            dst.width, dst.height, RESIZE_ALGO_BICUBIC);
    return dst;
}

// math.prod over the rows' p_null (212): int 1 start; int*int stays int,
// any float operand promotes the result to float. All-int -> int64 product
// (bignum/overflow beyond int64 documented out of domain); mixed/float ->
// sequential float64 product from 1.0 (1.0*x and int->double conversions are
// exact in the battery domain, matching CPython's promotion order).
json prod_p_null(const std::vector<const json *> & rows) {
    bool all_int = true;
    for (const json * row : rows) {
        if (!row->at("p_null").is_number_integer()) {
            all_int = false;
            break;
        }
    }
    if (all_int) {
        int64_t prod = 1;
        for (const json * row : rows) {
            prod *= row->at("p_null").get<int64_t>();
        }
        return json(prod);
    }
    double prod = 1.0;
    for (const json * row : rows) {
        prod *= row->at("p_null").get<double>();
    }
    return json(prod);
}

// sum() over the rows' log_probability (218): int 0 start, left-to-right;
// all-int -> int64 sum, else sequential float64 from 0.0 (0+a is exact).
json sum_log_probability(const std::vector<const json *> & rows) {
    bool all_int = true;
    for (const json * row : rows) {
        if (!row->at("log_probability").is_number_integer()) {
            all_int = false;
            break;
        }
    }
    if (all_int) {
        int64_t total = 0;
        for (const json * row : rows) {
            total += row->at("log_probability").get<int64_t>();
        }
        return json(total);
    }
    double total = 0.0;
    for (const json * row : rows) {
        total += row->at("log_probability").get<double>();
    }
    return json(total);
}

}  // namespace

// _runs(values) (44-49): np.pad(int8, (1, 1)) + np.diff + np.flatnonzero,
// reshaped (-1, 2). The padded stream starts and ends with 0, so the nonzero
// diff indices always pair up into (start, end) run boundaries.
std::vector<std::pair<int, int>> itr_runs(const std::vector<int> & values) {
    std::vector<int> edges;
    int prev = 0; // padded[0] = 0
    for (size_t i = 0; i <= values.size(); ++i) {
        const int cur = i < values.size() ? values[i] : 0; // padded[n] = 0
        if ((cur - prev) != 0) {
            edges.push_back(static_cast<int>(i));
        }
        prev = cur;
    }
    std::vector<std::pair<int, int>> result;
    result.reserve(edges.size() / 2);
    for (size_t i = 0; i + 1 < edges.size(); i += 2) {
        result.emplace_back(edges[i], edges[i + 1]);
    }
    return result;
}

std::optional<itr_row_table> itr_detect(const rgb_bitmap & image) {
    // (53) mode gate: rgb_bitmap is RGB by construction (documented limit);
    // the dimension gates transcribe directly.
    if (image.width < 100 || image.height < 60) {
        return std::nullopt;
    }
    // (55-57) grey = convert("L"); mean(grey < 245) > 0.22 -> None. The mean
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
    // (58) ink = grey < 200 (0/1 raster, row-major)
    std::vector<uint8_t> ink(total);
    for (size_t i = 0; i < total; ++i) {
        ink[i] = grey.pixels[i] < 200 ? 1 : 0;
    }
    // (59) bands = _runs(ink.any(axis=1))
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
        int                  index;
        int                  top;
        int                  bottom;
        std::vector<double>  separators;
    };
    std::vector<candidate> candidates;
    for (size_t index = 0; index < bands.size(); ++index) {
        const int top    = bands[index].first;
        const int bottom = bands[index].second;
        const int height = bottom - top;
        if (height < 10) {
            continue;
        }
        // (66-67) band = ink[top:bottom]; columns = band.any(axis=0)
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
        // (69) _runs(band.sum(axis=0) >= 0.9 * height): int64 column sums
        // compared against the float64 threshold (numpy promotes to float64).
        std::vector<int> sep_mask(image.width, 0);
        const double sep_threshold = 0.9 * static_cast<double>(height);
        for (int x = 0; x < image.width; ++x) {
            sep_mask[x] = static_cast<double>(col_sum[x]) >= sep_threshold ? 1 : 0;
        }
        std::vector<double> separators;
        for (const auto & run : itr_runs(sep_mask)) {
            const int left  = run.first;
            const int right = run.second;
            // (70-77) the or-chain short-circuits in reference order; the
            // columns[left-3:left] slice is only reached with left >= 3 and
            // columns[right:right+3] with right <= width-3 (in bounds).
            const double max_sep_width = std::max(3.0, static_cast<double>(height) * 0.18);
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
            separators.push_back((static_cast<double>(left) + static_cast<double>(right)) / 2.0);
        }
        if (separators.size() >= 2) {
            candidates.push_back(candidate{static_cast<int>(index), top, bottom, std::move(separators)});
        }
    }
    if (candidates.size() < 4) {
        return std::nullopt;
    }
    // (83-89) groups of contiguous candidate indices; exactly one group.
    std::vector<std::vector<candidate>> groups;
    for (const auto & c : candidates) {
        if (groups.empty() || c.index != groups.back().back().index + 1) {
            groups.emplace_back();
        }
        groups.back().push_back(c);
    }
    if (groups.size() != 1) {
        return std::nullopt;
    }
    // (90-109) the single group must be eligible; every failure path leaves
    // `eligible` empty and returns None (110).
    const auto & group = groups[0];
    if (group.size() < 4) {
        return std::nullopt;
    }
    const size_t sep_count = group[0].separators.size();
    for (const auto & row : group) {
        if (row.separators.size() != sep_count) {
            return std::nullopt; // len({len(row[3]) ...}) != 1
        }
    }
    const candidate & header = group[0];
    // (95-96) heights = np.array([bottom - top ...]); height = float(np.median(heights))
    std::vector<double> heights;
    heights.reserve(group.size());
    for (const auto & row : group) {
        heights.push_back(static_cast<double>(row.bottom - row.top));
    }
    const double height = clair_pix::median_double(heights);
    // (97-98) positions = body rows' separator midpoints; middle = per-column
    // np.median(positions, axis=0).
    std::vector<double> middle(sep_count, 0.0);
    for (size_t j = 0; j < sep_count; ++j) {
        std::vector<double> column;
        column.reserve(group.size() - 1);
        for (size_t i = 1; i < group.size(); ++i) {
            column.push_back(group[i].separators[j]);
        }
        middle[j] = clair_pix::median_double(std::move(column));
    }
    // (99) spacing = np.diff([row[1] for row in group]) (int tops)
    std::vector<int> spacing;
    spacing.reserve(group.size() - 1);
    for (size_t i = 1; i < group.size(); ++i) {
        spacing.push_back(group[i].top - group[i - 1].top);
    }
    // (100-106) the rejection gates (float64 arithmetic as in the reference;
    // max/min of exact small ints are exact).
    {
        double max_h = heights[0];
        double min_h = heights[0];
        for (double h : heights) {
            max_h = std::max(max_h, h);
            min_h = std::min(min_h, h);
        }
        if (max_h > 1.2 * min_h) {
            return std::nullopt;
        }
        int max_s = spacing[0];
        int min_s = spacing[0];
        for (int s : spacing) {
            max_s = std::max(max_s, s);
            min_s = std::min(min_s, s);
        }
        if (static_cast<double>(max_s) > 1.3 * static_cast<double>(min_s)) {
            return std::nullopt;
        }
        double max_dev = 0.0;
        for (size_t i = 1; i < group.size(); ++i) {
            for (size_t j = 0; j < sep_count; ++j) {
                max_dev = std::max(max_dev, std::fabs(group[i].separators[j] - middle[j]));
            }
        }
        if (max_dev > height * 1.2) {
            return std::nullopt;
        }
        if (std::fabs(header.separators[0] - middle[0]) < height * 2.0) {
            return std::nullopt;
        }
    }
    // (107-109) RowTable((header[1], header[2]), body (top, bottom) pairs)
    itr_row_table table;
    table.header = {header.top, header.bottom};
    table.rows.reserve(group.size() - 1);
    for (size_t i = 1; i < group.size(); ++i) {
        table.rows.emplace_back(group[i].top, group[i].bottom);
    }
    return table;
}

std::vector<rgb_bitmap> itr_views(const rgb_bitmap & image, const itr_row_table & table) {
    std::vector<rgb_bitmap> result;
    result.reserve(table.rows.size());
    for (const auto & [top, bottom] : table.rows) {
        // (24-34) crop boxes clamp to the image bounds; full width.
        const int h_top = std::max(0, table.header.first - 3);
        const int h_bot = std::min(image.height, table.header.second + 3);
        const int r_top = std::max(0, top - 3);
        const int r_bot = std::min(image.height, bottom + 3);
        const int header_h = h_bot - h_top;
        const int row_h    = r_bot - r_top;
        // (35-36) Image.new("RGB", (width, header.height + row.height + 12), "white")
        rgb_bitmap view;
        view.width  = image.width;
        view.height = header_h + row_h + 12;
        view.pixels.assign(static_cast<size_t>(view.width) * view.height * 3, 255);
        // (38) view.paste(header, (0, 0)) - unmasked copy
        for (int y = 0; y < header_h; ++y) {
            std::memcpy(&view.pixels[static_cast<size_t>(y) * view.stride()],
                        &image.pixels[static_cast<size_t>(h_top + y) * image.stride()],
                        image.stride());
        }
        // (39) view.paste(row, (0, header.height + 12))
        const size_t row_off = static_cast<size_t>(header_h + 12);
        for (int y = 0; y < row_h; ++y) {
            std::memcpy(&view.pixels[(row_off + y) * view.stride()],
                        &image.pixels[static_cast<size_t>(r_top + y) * image.stride()],
                        image.stride());
        }
        result.push_back(std::move(view));
    }
    return result;
}

itr_encoded itr_prepare(const json & request_fields, itr_encoded encoded,
                        const itr_encode_fn & encode, size_t image_count,
                        bool has_documents, const rgb_bitmap & image, int scale) {
    json & record = encoded.record;
    // (121) annotations = record["_meta"]["extraction_contract"]["fields"]
    json & annotations = record.at("_meta").at("extraction_contract").at("fields");
    // (122-126) parents: annotation entries with a truthy image_row_fields
    // (insertion order; an empty list is falsy and never a parent).
    std::vector<std::string> parents;
    for (auto it = annotations.begin(); it != annotations.end(); ++it) {
        const json & ann = it.value();
        if (ann.contains("image_row_fields") &&
            json_value_truthy(ann.at("image_row_fields"))) {
            parents.push_back(it.key());
        }
    }
    // (127-128) passthrough: no parents / not exactly one image / documents.
    if (parents.empty() || image_count != 1 || has_documents) {
        return encoded;
    }
    // (131-133) detect; None -> passthrough.
    auto table = itr_detect(image);
    if (!table) {
        return encoded;
    }
    // (134-135) views + a copy of the task salts.
    std::vector<rgb_bitmap> views = itr_views(image, *table);
    json salts = record.contains("_ar_task_salts") ? record.at("_ar_task_salts") : json::object();
    // Local `tasks` rebind per parent (174); the final record.update stores
    // the last binding (187-189).
    json out_tasks = encoded.tasks;
    for (const std::string & name : parents) {
        const json & spec = request_fields.at(name);
        // (138-139) max_items gate: more views than the item budget -> skip
        // the field untouched.
        const size_t maximum = spec.contains("max_items")
                                   ? static_cast<size_t>(spec.at("max_items").get<int64_t>())
                                   : static_cast<size_t>(image_rows_max_list_items);
        if (views.size() > maximum) {
            continue;
        }
        // (141) previous = annotation["image_row_fields"] - COPIED, not
        // referenced: ordered_map is a std::vector (nlohmann json.hpp:19997)
        // and the pop loop below erases from annotations, moving elements.
        const json previous = annotations.at(name).at("image_row_fields");
        std::vector<json> replacements;
        for (size_t index = 0; index < views.size(); ++index) {
            // (144-149) upscale by min(scale, sqrt(1600000/area)) when > 1.
            rgb_bitmap view = views[index];
            const double area   = static_cast<double>(view.width) * static_cast<double>(view.height);
            const double factor = std::min(static_cast<double>(scale),
                                           std::pow(1600000.0 / area, 0.5));
            if (factor > 1.0) {
                view = resize_view_bicubic(view, factor);
            }
            // (150) child = previous[index] (IndexError domain when views
            // outgrow previous - documented; the reference does not guard).
            const std::string child = previous.at(index).get<std::string>();
            // (152-159) row_spec - dict insertion order transcribed.
            json row_spec = json::object();
            row_spec["type"]      = "object";
            row_spec["nullable"]  = true;
            row_spec["properties"] = spec.at("items").at("properties");
            row_spec["instructions"] =
                std::string("Check whether the single data row below the column header matches the requested scope. Return null for an excluded row. Otherwise return the complete printed row. ") +
                (spec.contains("instructions") ? spec.at("instructions").get<std::string>() : std::string()) +
                " Missing cells are null. Do not count or select a different row.";
            // (160-166) row_request = request.model_copy(update={"fields":
            // {"source_row": row_spec}}); encode(...) with the physical-row
            // view options. The stub-visible view key interpolates the
            // tuples with Python repr semantics and the int scale (165).
            json child_fields = json::object();
            child_fields["source_row"] = row_spec;
            json options = json::object();
            options["physical_row_view"] = true;
            options["identifier_view"]   = false;
            options["image_view_key"] =
                "table-row-v1:" + py_tuple_str(table->header) + ":" +
                py_tuple_str(table->rows[index]) + ":" + std::to_string(scale);
            json view_log = json::array();
            json view_entry = json::object();
            view_entry["width"]  = view.width;
            view_entry["height"] = view.height;
            view_entry["sha256"] = hash_sha256_hex(view.pixels.data(), view.pixels.size());
            view_log.push_back(view_entry);
            options["views"] = view_log;
            // The views channel (S3c): the upscaled row crop the log
            // fingerprinted - the child's image_views (the reference's
            // lambda view=view); moved: view is dead after the call.
            std::vector<rgb_bitmap> row_views;
            row_views.push_back(std::move(view));
            const json child_encoded = encode(child_fields, options, &row_views);
            // (167) assert len(row_tasks) == 1
            const json & row_tasks = child_encoded.at("tasks");
            if (row_tasks.size() != 1) {
                throw std::logic_error("assert len(row_tasks) == 1");
            }
            const json & row_record = child_encoded.at("record");
            // (168-170) record["fields"][child] / record["_ar_constraints"]
            // [child]: the reference's operator[] CREATES the key when absent
            // (no KeyError domain here) - at() would diverge.
            record.at("fields")[child] = row_record.at("fields").at("source_row");
            record.at("_ar_constraints")[child] =
                row_record.at("_ar_constraints").at("source_row");
            salts[child] = row_record.at("_cache_salt");
            // (171-172) (_, ids, payload) = row_tasks[0]; append (child, ids, payload)
            json replacement = json::array();
            replacement.push_back(json(child));
            replacement.push_back(row_tasks.at(0).at(1));
            replacement.push_back(row_tasks.at(0).at(2));
            replacements.push_back(std::move(replacement));
        }
        // (173-174) replaced = {name, *previous}; drop them from tasks,
        // then append the replacements (order: survivors first).
        std::vector<std::string> replaced;
        replaced.push_back(name);
        for (const auto & p : previous) {
            replaced.push_back(p.get<std::string>());
        }
        json survivors = json::array();
        for (const auto & task : out_tasks) {
            const std::string task_name = task.at(0).get<std::string>();
            if (std::find(replaced.begin(), replaced.end(), task_name) == replaced.end()) {
                survivors.push_back(task);
            }
        }
        out_tasks = std::move(survivors);
        for (json & replacement : replacements) {
            out_tasks.push_back(replacement);
        }
        // (175-179) retained = replacement task names; every other previous
        // child is popped (fields: no default -> KeyError domain;
        // constraints/annotations: default None). The reference iterates a
        // hash-randomised set - every key is removed regardless of order,
        // so the port's previous-order iteration is state-equivalent.
        std::vector<std::string> retained;
        for (const auto & replacement : replacements) {
            retained.push_back(replacement.at(0).get<std::string>());
        }
        for (const auto & p : previous) {
            const std::string child = p.get<std::string>();
            if (std::find(retained.begin(), retained.end(), child) != retained.end()) {
                continue;
            }
            if (!record.at("fields").contains(child)) {
                throw common_json_error("KeyError: " + child);
            }
            record.at("fields").erase(child);
            if (record.at("_ar_constraints").contains(child)) {
                record.at("_ar_constraints").erase(child);
            }
            if (annotations.contains(child)) {
                annotations.erase(child);
            }
        }
        // (180-182)
        json geometric = json::array();
        for (const auto & replacement : replacements) {
            geometric.push_back(replacement.at(0));
        }
        // (180-182) Fresh binding: the pop loop above erased from
        // annotations (ordered_map = std::vector - elements shift on erase),
        // so the pre-loop annotation reference would dangle here.
        json & annotation = annotations.at(name);
        annotation["geometric_row_fields"] = geometric;
        annotation.erase("image_row_fields"); // pop() without default: present by construction
        // (182) record["fields"][name].pop("_image_row_inventory", None):
        // the reference's operator[] CREATES a null when name is missing and
        // .pop on null raises AttributeError - the port throws the equivalent
        // instead of silently skipping.
        if (!record.at("fields").contains(name)) {
            throw std::logic_error(
                "image_table_rows: record field must be an object "
                "(reference: AttributeError)");
        }
        if (record.at("fields").at(name).contains("_image_row_inventory")) {
            record.at("fields").at(name).erase("_image_row_inventory");
        }
    }
    // (183-186) no geometric_row_fields anywhere -> passthrough (the tuple,
    // whose record carries only the shared-object mutations already made -
    // unreachable without a processed parent, which would set the key).
    bool any_geometric = false;
    for (auto it = annotations.begin(); it != annotations.end(); ++it) {
        const json & ann = it.value();
        if (ann.contains("geometric_row_fields") &&
            json_value_truthy(ann.at("geometric_row_fields"))) {
            any_geometric = true;
            break;
        }
    }
    if (!any_geometric) {
        return encoded;
    }
    // (187-190)
    record["_ar_tasks"]      = out_tasks;
    record["_ar_task_salts"] = salts;
    record["_ar_prefix"]     = json::array();
    record["_ar_group_prefixes"] = json::array();
    encoded.tasks = out_tasks;
    return encoded;
}

json itr_assemble(const json & record, const json & predictions) {
    json result = json::object();
    const json & annotations = record.at("_meta").at("extraction_contract").at("fields");
    for (auto it = annotations.begin(); it != annotations.end(); ++it) {
        const json & annotation = it.value();
        // (198-200) queries = annotation.get("geometric_row_fields"); falsy
        // (missing/empty) -> skip.
        if (!annotation.contains("geometric_row_fields")) {
            continue;
        }
        const json & queries = annotation.at("geometric_row_fields");
        if (!json_value_truthy(queries) || queries.empty()) {
            continue;
        }
        // (201) rows = [predictions[query] for query in queries] (KeyError domain)
        std::vector<const json *> rows;
        rows.reserve(queries.size());
        for (const auto & q : queries) {
            rows.push_back(&predictions.at(q.get<std::string>()));
        }
        // (202) selected: rows whose "value" is not None (strict is-not-None).
        std::vector<const json *> selected;
        for (const json * row : rows) {
            if (row->contains("value") && !row->at("value").is_null()) {
                selected.push_back(row);
            }
        }
        // (203-204) complete/valid: all() over truthiness of
        // row.get("complete"/"valid", False).
        bool complete = true;
        for (const json * row : rows) {
            const bool ok = row->contains("complete") ? json_value_truthy(row->at("complete")) : false;
            if (!ok) {
                complete = false;
                break;
            }
        }
        bool valid = complete;
        if (valid) {
            for (const json * row : rows) {
                const bool ok = row->contains("valid") ? json_value_truthy(row->at("valid")) : false;
                if (!ok) {
                    valid = false;
                    break;
                }
            }
        }
        // (205-216) answer dict - insertion order transcribed.
        json answer = json::object();
        json value_arr = json::array();
        for (const json * row : selected) {
            value_arr.push_back(row->at("value"));
        }
        answer["value"] = std::move(value_arr);
        answer["complete"] = complete;
        answer["valid"]    = valid;
        answer["confidence"] = 0.0;
        json confidences = json::array();
        for (const json * row : selected) {
            confidences.push_back(row->contains("confidence") ? row->at("confidence") : json(0.0));
        }
        answer["confidences"] = std::move(confidences);
        answer["confidence_method"] = "ar_physical_image_row_sequence_probability";
        answer["p_null"] = prod_p_null(rows);
        json p_nulls = json::array();
        for (const json * row : selected) {
            p_nulls.push_back(row->at("p_null"));
        }
        answer["p_nulls"] = std::move(p_nulls);
        answer["p_null_method"] = "product_physical_image_row_exclusion_probabilities";
        json spans = json::array();
        for (size_t i = 0; i < selected.size(); ++i) {
            spans.push_back(json(nullptr));
        }
        answer["spans"] = std::move(spans);
        // (217-223) log_probability: gate on valid + the key present in
        // EVERY row; sum over all rows; finite -> update log_probability and
        // confidence (exp(min(0, p))).
        bool all_have_lp = valid;
        for (const json * row : rows) {
            if (!row->contains("log_probability")) {
                all_have_lp = false;
                break;
            }
        }
        if (all_have_lp) {
            const json probability = sum_log_probability(rows);
            const bool finite = probability.is_number_integer()
                                    ? true // bignum/int64 are always finite
                                    : std::isfinite(probability.get<double>());
            if (finite) {
                answer["log_probability"] = probability;
                const double p = probability.is_number_integer()
                                     ? static_cast<double>(probability.get<int64_t>())
                                     : probability.get<double>();
                answer["confidence"] = std::exp(std::min(0.0, p));
            }
        }
        result[it.key()] = std::move(answer);
    }
    return result;
}
