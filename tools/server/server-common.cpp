#include "server-common.h"

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <random>

#ifdef _WIN32
#include <windows.h>
#include <io.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

#include <poll.h>

json format_error_response(const std::string & message, const error_type type) {
    std::string type_str;
    int code = 500;
    switch (type) {
        case ERROR_TYPE_INVALID_REQUEST:
            type_str = "invalid_request_error";
            code = 400;
            break;
        case ERROR_TYPE_AUTHENTICATION:
            type_str = "authentication_error";
            code = 401;
            break;
        case ERROR_TYPE_NOT_FOUND:
            type_str = "not_found_error";
            code = 404;
            break;
        case ERROR_TYPE_SERVER:
            type_str = "server_error";
            break;
        case ERROR_TYPE_PERMISSION:
            type_str = "permission_error";
            code = 403;
            break;
        case ERROR_TYPE_NOT_SUPPORTED:
            type_str = "not_supported_error";
            code = 501;
            break;
        case ERROR_TYPE_UNAVAILABLE:
            type_str = "unavailable_error";
            code = 503;
            break;
        case ERROR_TYPE_EXCEED_CONTEXT_SIZE:
            type_str = "exceed_context_size_error";
            code = 400;
            break;
    }
    return json {
        {"code", code},
        {"message", message},
        {"type", type_str},
    };
}

static std::string random_string() {
    static const std::string chars("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz");
    std::random_device rd;
    std::mt19937 generator(rd());
    std::string result(32, ' ');
    for (char & c : result) {
        c = chars[generator() % chars.size()];
    }
    return result;
}

std::string get_media_marker(bool use_global) {
    if (!use_global) {
        return "<__media_" + random_string() + "__>";
    }
    static const std::string marker = []() {
        const char * env = getenv("LLAMA_MEDIA_MARKER");
        if (env && env[0] != '\0') {
            return std::string(env);
        }
        return get_media_marker(false);
    }();
    return marker;
}

json server_model_architecture_json(
        bool inp_image,
        bool inp_audio,
        bool inp_video,
        const std::vector<std::string> & output_modalities) {
    std::vector<std::string> input_modalities = {"text"};
    if (inp_image) {
        input_modalities.push_back("image");
    }
    if (inp_audio) {
        input_modalities.push_back("audio");
    }
    if (inp_video) {
        input_modalities.push_back("video");
    }
    return {
        {"input_modalities", input_modalities},
        {"output_modalities", output_modalities},
    };
}

std::string safe_json_to_str(const json & data) {
    return data.dump_safe();
}

server_fd_waiter::server_fd_waiter() {
#ifndef _WIN32
    int fds[2];
    GGML_ASSERT(pipe(fds) == 0);
    for (int fd : fds) {
        fcntl(fd, F_SETFL, fcntl(fd, F_GETFL, 0) | O_NONBLOCK);
    }
    wake_fd[0] = fds[0];
    wake_fd[1] = fds[1];
#endif
}

server_fd_waiter::~server_fd_waiter() {
#ifndef _WIN32
    close((int) wake_fd[0]);
    close((int) wake_fd[1]);
#endif
}

void server_fd_waiter::wake() {
#ifndef _WIN32
    char c = 1;
    (void) !write((int) wake_fd[1], &c, 1);
#endif
}

void server_fd_waiter::wait() {
#ifndef _WIN32
    char buf[64];
    while (read((int) wake_fd[0], buf, sizeof(buf)) > 0) {}
    pollfd pfd = { (int) wake_fd[0], POLLIN, 0 };
    while (poll(&pfd, 1, -1) < 0 && errno == EINTR) {}
    while (read((int) wake_fd[0], buf, sizeof(buf)) > 0) {}
#endif
}

void server_signal_notify(server_fd_waiter & waiter, std::atomic<int> & received, int sig) {
    const int saved_errno = errno;
    received.store(sig);
    waiter.wake();
    errno = saved_errno;
}

void server_signal_exit(const char * msg) {
#ifdef _WIN32
    fputs(msg, stderr);
#else
    (void) !write(STDERR_FILENO, msg, strlen(msg));
#endif
    std::_Exit(1);
}

std::string server_get_model_name(const common_params & params) {
    if (!params.model_alias.empty()) {
        return *params.model_alias.begin();
    }
    if (!params.model.get_name().empty()) {
        return params.model.get_name();
    }
    return std::filesystem::path(params.model.path).filename().string();
}

json server_json_parse_body(const std::string & body) {
    size_t depth = 0;
    size_t max_depth = 0;
    bool in_string = false;
    bool escaped = false;

    for (const char c : body) {
        if (in_string) {
            if (escaped) {
                escaped = false;
            } else if (c == '\\') {
                escaped = true;
            } else if (c == '"') {
                in_string = false;
            }
            continue;
        }

        switch (c) {
            case '"': in_string = true; break;
            case '{':
            case '[':
                ++depth;
                max_depth = std::max(max_depth, depth);
                break;
            case '}':
            case ']':
                if (depth > 0) {
                    --depth;
                }
                break;
            default: break;
        }

        if (max_depth > SERVER_JSON_MAX_DEPTH) {
            throw std::invalid_argument("the request is nested more deeply than " +
                    std::to_string(SERVER_JSON_MAX_DEPTH) + " levels");
        }
    }

    return json::parse(body);
}
