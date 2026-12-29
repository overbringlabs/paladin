#include "testing.h"

#include "../tools/server/server-extraction.h"

#include "../src/llama-ext.h" // staging API: llama_extract_row

#include <algorithm>
#include <cstdlib>
#include <string>
#include <vector>

// ported from PR #33729 tests/test-server-component.cpp.
// the chat and decision tests of that file depend on the decision server implementation, pruned from this tree;
// the extraction tests are self-contained and mirror the seed fixtures tests/fixtures/seed-pr33729
// (the case-parse request body and the PR-validated expected answers).


//
// server_extraction_context, the request checks and the answers
//

static void test_extraction_request(testing & t) {
    const server_extraction_context ctx;

    const auto request = ctx.parse_request(json::parse(R"({
        "state": "text",
        "fields": {
            "when":  {"type": "date"},
            "days":  {"type": "list", "items": "date", "max_items": 2, "instructions": "All days."},
            "sales": {"type": "forecast", "min": 0, "max": 10, "horizon": 2, "interval": "day", "instructions": "Units sold.\n"},
            "ratio": {"type": "compute", "decimals": 1}
        }
    })"));

    // the fields in order, the steps of the forecast in its place, then the items of the list
    const std::vector<std::string> names = {"when", "days", "sales.1", "sales.2", "ratio", "days.item1", "days.item2", "days.item3"};
    t.assert_equal("n_queries", names.size(), request.queries.size());
    for (size_t i = 0; i < std::min(names.size(), request.queries.size()); i++) {
        t.assert_equal("query name", names[i], request.queries[i].name);
    }
    t.assert_equal("the list has no row", -1, request.queries[1].row);
    t.assert_equal("last row", 6, request.queries[7].row);
    t.assert_equal("compute is a number", std::string("number"), request.queries[4].spec.at("type").get<std::string>());
    t.assert_equal("forecast instructions", std::string("Forecast Units sold 2 days after the last observation."),
            request.queries[3].spec.at("instructions").get<std::string>());
    t.assert_equal("item instructions", std::string("Item 3 of days, following requested order and duplicate policy. All days. Return null if this item does not exist."),
            request.queries[7].spec.at("instructions").get<std::string>());

    const std::vector<std::string> invalid = {
        R"({"state": "text", "fields": {}})",
        R"({"state": " ", "fields": {"a": {"type": "date"}}})",
        R"({"state": "text", "fields": {"1a": {"type": "date"}}})",
        R"({"state": "text", "fields": {"a": {"type": "date", "unit": "days"}}})",
        R"({"state": "text", "fields": {"a": {"type": "compute", "decimals": 7}}})",
        R"({"state": "text", "fields": {"a": {"type": "duration", "unit": "eons"}}})",
        R"({"state": "text", "fields": {"a": {"type": "estimate", "min": 2, "max": 1}}})",
        R"({"state": "text", "fields": {"a": {"type": "estimate", "min": 0, "max": 1, "scale": "log"}}})",
        R"({"state": "text", "fields": {"a": {"type": "estimate", "min": "2026-01-01", "max": "2026-02-30"}}})",
        R"({"state": "text", "fields": {"a": {"type": "forecast", "min": 0, "max": 1, "horizon": 65}}})",
        R"({"state": "text", "fields": {"a.item1": {"type": "date"}, "a": {"type": "list", "items": "date"}}})",
        R"({"state": "text", "fields": {"a.1": {"type": "date"}, "a": {"type": "forecast", "min": 0, "max": 1, "horizon": 1}}})",
        R"({"state": "text", "images": ["x"], "fields": {"a": {"type": "date"}}})",
        R"({"state": "text", "reference_date": "yesterday", "fields": {"a": {"type": "date"}}})",
        R"({"state": "text", "stream": true, "fields": {"a": {"type": "date"}}})",
    };
    for (const auto & body : invalid) {
        bool thrown = false;
        try {
            ctx.parse_request(json::parse(body));
        } catch (const std::invalid_argument &) {
            thrown = true;
        }
        t.assert_true(body, thrown);
    }

    // GEN-5 S2: the generation routing landed - text and lists of non-dates are no longer
    // head-only rejects; parse_request validates them with the contracts.py rules and routes
    // them to request.generated (the chain plan in server-integration.cpp answers them with
    // AR tasks), so they left the reject list above.
    for (const auto & body : {
            R"({"state": "text", "fields": {"a": {"type": "text"}}})",
            R"({"state": "text", "fields": {"a": {"type": "list", "items": "text"}}})",
         }) {
        bool routed = false;
        try {
            routed = !ctx.parse_request(json::parse(body)).generated.empty();
        } catch (const std::invalid_argument &) {
            routed = false;
        }
        t.assert_true(body, routed);
    }

    // max_items is a nonnegative extraction cap, not a request reject: the reference accepts 33
    // (golden case-invalid #12); the list reads one query per item plus a sentinel
    bool accepted = true;
    try {
        ctx.parse_request(json::parse(R"({"state": "text", "fields": {"a": {"type": "list", "items": "date", "max_items": 33}}})"));
    } catch (const std::invalid_argument &) {
        accepted = false;
    }
    t.assert_true("max_items 33 is accepted", accepted);
}

// a row where the given logits are high and the others are 0
static std::vector<float> extraction_row(const std::vector<int> & high) {
    std::vector<float> row(LLAMA_EXTRACT_ROW_SIZE, 0.0f);
    row[LLAMA_EXTRACT_ROW_NULL] = -20.0f;
    for (const int i : high) {
        row[i] = 20.0f;
    }
    return row;
}

static int extraction_digit(int slot, int digit) {
    return LLAMA_EXTRACT_ROW_DIGITS + 10 * slot + digit;
}

static void test_extraction_answers(testing & t) {
    // the golden rows encode the RAW layout: the CPU-readout debug aid is the intended
    // decode path of this surface, the ship default decodes PROC rows from the graph
    const char * const prev_cpu_readout = getenv("PALADIN_EXTRACT_CPU_READOUT");
    ::setenv("PALADIN_EXTRACT_CPU_READOUT", "1", 1);
    const server_extraction_context ctx;

    const auto request = ctx.parse_request(json::parse(R"({
        "state": "text",
        "fields": {
            "total": {"type": "compute", "decimals": 2},
            "delta": {"type": "compute"},
            "term":  {"type": "duration", "unit": "days", "integer": true},
            "start": {"type": "datetime"},
            "none":  {"type": "time"},
            "days":  {"type": "list", "items": "date", "max_items": 2},
            "users": {"type": "estimate", "min": 0, "max": 256}
        }
    })"));

    // the exponent class of 10^p is p + 13, the number slots are 0 to 11
    const std::vector<float> total = extraction_row({
        LLAMA_EXTRACT_ROW_SIGNS, LLAMA_EXTRACT_ROW_EXPONENT + 16,
        extraction_digit(0, 1), extraction_digit(1, 0), extraction_digit(2, 8), extraction_digit(3, 0), extraction_digit(4, 4), extraction_digit(5, 5), extraction_digit(6, 5),
    });
    const std::vector<float> delta = extraction_row({ LLAMA_EXTRACT_ROW_SIGNS + 1, LLAMA_EXTRACT_ROW_EXPONENT + 12, extraction_digit(0, 2), extraction_digit(1, 5) });
    const std::vector<float> term  = extraction_row({ LLAMA_EXTRACT_ROW_SIGNS, LLAMA_EXTRACT_ROW_EXPONENT + 14, extraction_digit(0, 2), extraction_digit(1, 9), extraction_digit(2, 6) });

    // year slots 12 to 15, day slots 16 and 17, then hour, minute and second
    const std::vector<int> leap_day = {
        extraction_digit(12, 2), extraction_digit(13, 0), extraction_digit(14, 2), extraction_digit(15, 8), LLAMA_EXTRACT_ROW_MONTHS + 1,
        extraction_digit(16, 2), extraction_digit(17, 9),
    };
    std::vector<int> start_high = leap_day;
    start_high.insert(start_high.end(), { extraction_digit(18, 1), extraction_digit(19, 5), extraction_digit(20, 3), extraction_digit(21, 0) });
    const std::vector<float> start = extraction_row(start_high);

    std::vector<float> none = extraction_row({});
    none[LLAMA_EXTRACT_ROW_NULL] = 20.0f;

    const std::vector<float> day = extraction_row(leap_day);

    // all the mass in one bin, the digits are not read
    std::vector<float> users = extraction_row({ LLAMA_EXTRACT_ROW_BINS + 100 });
    users[LLAMA_EXTRACT_ROW_ESTIMATE_GATE] = -40.0f;

    std::vector<float> rows;
    for (const auto & row : { total, delta, term, start, none, users, day, none, none }) {
        rows.insert(rows.end(), row.begin(), row.end());
    }

    bool truncated = true;
    const json answers = ctx.format_answers(request, rows, truncated);
    t.assert_true("not truncated", !truncated);

    // 1080.455 has 2 decimals, a value without fraction is an integer
    t.assert_equal("total",      1080.46, answers.at("total").at("value").get<double>());
    t.assert_equal("delta",      -0.25, answers.at("delta").at("value").get<double>());
    t.assert_true("term is an integer", answers.at("term").at("value").is_number_integer());
    t.assert_equal("term",       30, answers.at("term").at("value").get<int>());
    t.assert_equal("term unit",  std::string("days"), answers.at("term").at("unit").get<std::string>());

    t.assert_equal("start", std::string("2028-02-29T15:30:00"), answers.at("start").at("value").get<std::string>());

    t.assert_true("none is null", answers.at("none").at("value").is_null());
    t.assert_equal("none guess", std::string("00:00:00"), answers.at("none").at("guess").get<std::string>());

    // the seam domain is query-keyed: the items decode individually, the
    // parent assembles in the run_chain tail (battery a2/a3 pin it)
    t.assert_true("no list parent",  !answers.contains("days"));
    t.assert_equal("day item1",      std::string("2028-02-29"), answers.at("days.item1").at("value").get<std::string>());
    t.assert_true("item2 null",      answers.at("days.item2").at("value").is_null());

    const double value = answers.at("users").at("value").get<double>();
    t.assert_true("users value", value > 100.0 && value < 101.0);
    t.assert_true("no quantiles", !answers.at("users").contains("quantiles"));
    if (prev_cpu_readout) {
        ::setenv("PALADIN_EXTRACT_CPU_READOUT", prev_cpu_readout, 1);
    } else {
        ::unsetenv("PALADIN_EXTRACT_CPU_READOUT");
    }
}


int main(int argc, char ** argv) {
    testing t;

    const char * verbose = getenv("LLAMA_TEST_VERBOSE");
    if (verbose) {
        t.verbose = std::string(verbose) == "1";
    }

    if (argc > 1) {
        t.set_filter(argv[1]);
    }

    t.test("extraction_request", test_extraction_request);
    t.test("extraction_answers", test_extraction_answers);

    return t.summary();
}
