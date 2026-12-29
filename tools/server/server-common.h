#pragma once

#include "common.h"
#include "log.h"
#include "chat.h"
#include "llama.h"
#include "json.h"

#include <atomic>
#include <cinttypes>
#include <filesystem>
#include <functional>
#include <string>
#include <vector>

using json = common_json;

#define SRV_DBG(fmt, ...) LOG_DBG("srv  %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SRV_TRC(fmt, ...) LOG_TRC("srv  %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SRV_INF(fmt, ...) LOG_INF("srv  %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SRV_WRN(fmt, ...) LOG_WRN("srv  %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SRV_ERR(fmt, ...) LOG_ERR("srv  %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SRV_CNT(fmt, ...) LOG_CNT(""              fmt,               __VA_ARGS__)

template <typename T>
static T json_value(const json & body, const std::string & key, const T & default_value) {
    if (body.contains(key) && !body.at(key).is_null()) {
        try {
            return body.at(key).get<T>();
        } catch (const common_json_error & err) {
            LOG_WRN("Wrong type supplied for parameter '%s', using default value: %s\n", key.c_str(), err.what());
            return default_value;
        }
    }
    return default_value;
}

enum error_type {
    ERROR_TYPE_INVALID_REQUEST,
    ERROR_TYPE_AUTHENTICATION,
    ERROR_TYPE_SERVER,
    ERROR_TYPE_NOT_FOUND,
    ERROR_TYPE_PERMISSION,
    ERROR_TYPE_UNAVAILABLE,
    ERROR_TYPE_NOT_SUPPORTED,
    ERROR_TYPE_EXCEED_CONTEXT_SIZE,
};

json format_error_response(const std::string & message, error_type type);
std::string get_media_marker(bool use_global = true);

json server_model_architecture_json(
        bool inp_image,
        bool inp_audio,
        bool inp_video,
        const std::vector<std::string> & output_modalities);

struct server_tokens {
    llama_tokens tokens;

    server_tokens() = default;
    explicit server_tokens(const llama_tokens & tokens, bool = false) : tokens(tokens) {}

    void push_back(llama_token token) { tokens.push_back(token); }
    size_t size() const { return tokens.size(); }
    const llama_tokens & get_tokens() const { return tokens; }
};

std::string safe_json_to_str(const json & data);

struct server_fd_waiter {
    server_fd_waiter();
    ~server_fd_waiter();
    void wake();
    void wait();

private:
#ifndef _WIN32
    intptr_t wake_fd[2] = { -1, -1 };
#endif
};

void server_signal_notify(server_fd_waiter & waiter, std::atomic<int> & received, int sig);
[[noreturn]] void server_signal_exit(const char * msg);

std::string server_get_model_name(const common_params & params);

static constexpr size_t SERVER_JSON_MAX_DEPTH = 64;
json server_json_parse_body(const std::string & body);
