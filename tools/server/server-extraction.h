#pragma once

#include "server-common.h"
#include "server-task.h"
#include "mtmd-vision.h" // INT-1 S3a: clair_vision::media - the validated media ride the request

#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>
// typed extraction models (clairic, /v1/extraction API)
// the head of the model reads each field in one forward pass, no token is generated
//
// request-cost bounds (paladin hardening, not reference semantics): the python
// reference is a library whose caller is its own problem, paladin is a network
// service, so the sizes a request can drive are capped here. Every limit sits
// far above anything a real contract uses and far below what would exhaust the
// server. They reject with the same 400 as a malformed request. The reference
// deliberately does NOT validate max_items against MAX_LIST_ITEMS
// (server-image-rows.h:110-114), so that stays unvalidated - the bound below
// only stops the budget arithmetic from overflowing.
static constexpr size_t   EXTRACT_MAX_STATE_BYTES         = 1ull * 1024 * 1024;
static constexpr size_t   EXTRACT_MAX_FIELDS              = 128;
static constexpr size_t   EXTRACT_MAX_INSTRUCTIONS_BYTES  = 4096;
static constexpr int64_t  EXTRACT_MAX_LIST_ITEMS          = 1 << 20;
//
// note: the reference runtime answers the text, number, boolean, enum and object fields by generation;
// GEN-5 S2 routes them (server-extraction.cpp collects them in server_extraction_request::generated,
// the chain plan of server-integration.cpp answers them with AR tasks), the head-only serving path
// of parse_request alone keeps rejecting them at its call site

// a field of the prompt, read by the head
struct server_extraction_query {
    std::string name;
    json        spec;      // "type" is the type written in the prompt: date, time, datetime, number, duration, estimate, list
    int32_t     row = -1;  // index of its row in the result of the task, -1 if the row is not read
};

// a field of the request
struct server_extraction_field {
    std::string         name;
    json                spec;
    std::vector<size_t> queries; // forecast: its steps, list: its items, else the field itself
};

struct server_extraction_request {
    std::string state;
    std::string reference_date;
    bool        include_quantiles = false;
    bool        return_state_text = false;

    std::vector<server_extraction_field> fields;
    std::vector<server_extraction_query> queries; // in the order of the prompt

    // GEN-5 S2: the generated fields in body order - the types the head does not read
    // (text, number, boolean, enum, object) and every list that is not a list of dates.
    // parse_request validates each with the exact contracts.py rules and routes it here
    // instead of rejecting it; the chain plan (server-integration.cpp) answers them with AR tasks.
    std::vector<server_extraction_field> generated;

    // INT-1 S3a: the validated media, split by kind in request order (the
    // reference's request.images / request.documents, backend.py:524-527).
    // parse_request validates at the boundary; the chain plan prepares the
    // rasters + grids from these (server-integration.cpp).
    std::vector<clair_vision::media> images;
    std::vector<clair_vision::media> documents;
};

// schema.py validate_fields (:394-475), the record-side validator: the reference runs it inside
// expand_request (backend.py:90) over the expanded fields and inside contracts.py:85 over the row
// properties of an object field. The port is reference-faithful (the exact messages, the exact
// order), it throws std::invalid_argument, and server-integration.cpp shares it: the chain plan
// runs it over the expanded record fields, parse_request over the object children.
void extraction_validate_fields(const json & fields);

// INT S3b (model.py:669-671): the head-side media splice descriptor. The
// reference's encode_media processor path (model.py:347-373) tokenizes
// "<|vision_start|><|image_pad|><|vision_end|>" x N + "\n" through the image
// processor, which expands each image_pad to its grid's token count - the
// same expansion the AR prefix carries (the media.h render pin). fill_task
// splices that stream between EXTRACT_USER_PREFIX and the state; the call
// site resolves pad_id through the vocab seam (a miss is loud, the S3a
// contract) and receives the per-image pad-run start offsets.
struct server_extraction_media_head {
    bool has_media = false;
    std::vector<size_t> pad_run_tokens; // expanded token count per image, grids-aligned
    int32_t pad_id = 0;                 // the resolved <|image_pad|> vocab id
};

struct server_extraction_context {
    bool supported = false;

    // the process-wide debug aid switch of the parity harness, read here and again in init()
    server_extraction_context();

    // read the "<arch>.decision.type" metadata, supported stays false if the model has no extraction head
    void init(const llama_model * model);

    // throw std::invalid_argument on bad input
    server_extraction_request parse_request(const json & body) const;

    // set the prompt, and the spans that the head reads. media (default:
    // none) splices the expanded media stream between EXTRACT_USER_PREFIX
    // and the state (INT S3b); pad_offsets_out receives the per-image
    // pad-run start offsets into task.tokens (the head-side media
    // descriptor, S2 - recorded at the splice, exact by construction).
    void fill_task(const server_extraction_request & request, server_task & task,
                   const server_extraction_media_head & media = {},
                   std::vector<size_t> * pad_offsets_out = nullptr) const;

    // rows: the rows of the queries, see llama_extract_row. The output is the
    // chain-seam domain: query-keyed typed predictions (the list parents are
    // assembled by the run_chain tail, not here).
    json format_answers(const server_extraction_request & request, const std::vector<float> & rows, bool & truncated) const;

    size_t n_state_tokens(const server_extraction_request & request) const;

    // GEN-5 S2 chain planning (server-integration.cpp): the chat-template render of one user
    // message (the AR marker split of backend.py:729-735 is the caller's), the raw tokenize of
    // an AR task prompt part (backend.py:736-760), and the token-name resolution ("ar_eos",
    // "null", "false" - backend.py:964-966). nullopt = the name is not a single vocab entry.
    std::string render_chat_template(const std::string & user_text) const;
    void encode(const std::string & text, bool add_special, bool split_special,
                std::vector<int32_t> & out) const;
    std::optional<int32_t> token_id(const std::string & name) const;
    // public read of date_role_guidance (the 9B model's extra date role-guidance
    // sentence) for the chain plan in server-integration.cpp
    bool date_guidance_enabled() const { return date_role_guidance; }

private:
    const llama_vocab * vocab = nullptr;

    // the prompt of the 9B model has one more sentence in the instructions of a date
    bool date_role_guidance = false;

    // the chat templates of the model, for render_chat_template() (backend.py:730)
    common_chat_templates_ptr tmpls;

    // PALADIN_EXTRACT_CPU_READOUT: the rows stay raw and the server decodes them in double,
    // the debug aid of the parity harness, never the ship state
    bool cpu_readout = false;

    // token_id exact-match fallback cache: artifact vocab attrs can omit CONTROL on a
    // special string (observed: the clairic-flash GGUF's "<|im_end|>" BPE-splits into
    // 3 fragments, so the special pre-tokenizer never matches), while the reference's
    // convert_tokens_to_ids resolves it from the tokenizer vocab. A name that does not
    // tokenize to exactly one piece is resolved by scanning the vocab id space, cached
    // per name (one scan per distinct name; the HTTP and loop threads both call).
    // Heap-wrapped so the context stays move-assignable (init() resets via
    // *this = server_extraction_context()); a reload also resets the cache.
    struct cache_impl {
        std::mutex mutex;
        std::unordered_map<std::string, std::optional<int32_t>> map;
    };
    mutable std::shared_ptr<cache_impl> token_id_cache = std::make_shared<cache_impl>();
};
