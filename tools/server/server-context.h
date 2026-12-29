#pragma once

#include "server-http.h"
#include "server-task.h"
#include "server-queue.h"

#include "json.h"

#include <memory>
#include <set>
#include <string>
#include <vector>

struct server_context_impl;

struct server_context_meta {
    std::string build_info;
    std::string model_name;
    std::set<std::string> model_aliases;
    std::set<std::string> model_tags;
    std::string model_path;
    std::vector<std::string> model_output_modalities;
    bool has_mtmd;
    bool has_inp_image;
    int slot_n_ctx;
    enum llama_vocab_type model_vocab_type;
    int32_t model_vocab_n_tokens;
    int32_t model_n_ctx_train;
    int32_t model_n_embd_inp;
    uint64_t model_n_params;
    uint64_t model_size;
    std::string model_ftype;
};

struct server_context {
    std::unique_ptr<server_context_impl> impl;

    server_context();
    ~server_context();

    bool load_model(common_params & params);
    void start_loop();
    void terminate();
    llama_context * get_llama_context() const;
    server_context_meta get_meta() const;
};

struct server_res_generator;

struct server_routes {
    server_routes(const common_params & params, server_context & ctx_server);
    void init_routes();

    void update_meta(const server_context & ctx_server) {
        meta = std::make_unique<server_context_meta>(ctx_server.get_meta());
    }

    server_http_context::handler_t get_health;
    server_http_context::handler_t get_models;
    server_http_context::handler_t post_extraction;

private:
    std::unique_ptr<server_res_generator> create_response();
    std::unique_ptr<const server_context_meta> meta;
    const common_params & params;
    server_context_impl & ctx_server;
    server_queue & queue_tasks;
    server_response & queue_results;
};
