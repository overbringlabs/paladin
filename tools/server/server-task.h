#pragma once

#include "common.h"
#include "llama.h"
#include "server-common.h"

#include <memory>
#include <string>
#include <vector>

namespace server_integration {
struct chain_plan;
struct chain_result;
}

enum server_task_type {
    SERVER_TASK_TYPE_CHAIN,
};

struct server_task {
    int id = -1;
    size_t index = 0;
    int id_slot = -1;
    server_task_type type = SERVER_TASK_TYPE_CHAIN;

    // Used only while plan_request builds the typed-head prompt.
    server_tokens tokens;
    struct decision {
        bool extract = false;
        std::vector<int32_t> span;
        std::vector<int32_t> span_types;
    } decision;

    std::shared_ptr<server_integration::chain_plan> chain;

    server_task() = default;
    explicit server_task(server_task_type type) : type(type) {}

    int32_t n_tokens() const {
        return tokens.size();
    }
};

struct server_task_result {
    int id = -1;
    size_t index = 0;
    virtual bool is_error() { return false; }
    virtual bool is_stop() { return true; }
    virtual json to_json() = 0;
    virtual ~server_task_result() = default;
};

using server_task_result_ptr = std::unique_ptr<server_task_result>;

struct server_task_result_chain : server_task_result {
    std::shared_ptr<server_integration::chain_result> chain;
    json to_json() override;
};

struct server_task_result_error : server_task_result {
    error_type err_type = ERROR_TYPE_SERVER;
    std::string err_msg;
    bool is_error() override { return true; }
    json to_json() override;
};
