#include "server-context.h"
#include "server-http.h"

#include "arg.h"
#include "common.h"
#include "llama.h"
#include "log.h"

#include <atomic>
#include <clocale>
#include <exception>
#include <functional>
#include <mutex>
#include <signal.h>
#include <thread>

#if defined(_WIN32)
#include <windows.h>
#endif

static std::function<void(int)> shutdown_handler;
static std::atomic_flag is_terminating = ATOMIC_FLAG_INIT;

#if !defined(_WIN32)
static server_fd_waiter * signal_waiter = nullptr;
static std::atomic<int> signal_received{0};
#endif

static void signal_handler(int signal) {
    if (is_terminating.test_and_set()) {
        server_signal_exit("Received second interrupt, terminating immediately.\n");
    }
#if defined(_WIN32)
    shutdown_handler(signal);
#else
    server_signal_notify(*signal_waiter, signal_received, signal);
#endif
}

int llama_server(int argc, char ** argv);


static server_http_context::handler_t ex_wrapper(server_http_context::handler_t func) {
    return [func = std::move(func)](const server_http_req & req) -> server_http_res_ptr {
        std::string message;
        error_type error;
        try {
            return func(req);
        } catch (const std::invalid_argument & e) {
            error = ERROR_TYPE_INVALID_REQUEST;
            message = e.what();
        } catch (const common_json_error & e) {
            error = ERROR_TYPE_INVALID_REQUEST;
            message = e.what();
        } catch (const std::exception & e) {
            error = ERROR_TYPE_SERVER;
            message = e.what();
        } catch (...) {
            error = ERROR_TYPE_SERVER;
            message = "unknown error";
        }

        auto res = std::make_unique<server_http_res>();
        res->status = 500;
        try {
            json error_data = format_error_response(message, error);
            res->status = json_value(error_data, "code", 500);
            res->data = safe_json_to_str({{ "error", error_data }});
            SRV_WRN("got exception: %s\n", res->data.c_str());
        } catch (const std::exception & e) {
            SRV_ERR("got another exception: %s | while handling exception: %s\n", e.what(), message.c_str());
            res->data = "Internal Server Error";
        }
        return res;
    };
}

static void server_register_routes(server_http_context & ctx_http, server_routes & routes) {
    ctx_http.get ("/health",         ex_wrapper(routes.get_health));
    ctx_http.get ("/v1/health",      ex_wrapper(routes.get_health));
    ctx_http.get ("/models",         ex_wrapper(routes.get_models));
    ctx_http.get ("/v1/models",      ex_wrapper(routes.get_models));
    ctx_http.post("/v1/extraction",  ex_wrapper(routes.post_extraction));
    // alias: the fleet routes Jev-like decision models through /v1/systemone
    // (mainline llama-server precedent); paladin's wire protocol stays the
    // reference extraction API - same handler, no translation.
    ctx_http.post("/v1/systemone",   ex_wrapper(routes.post_extraction));
}

struct server_signal_handlers {
    std::thread th;
    std::atomic<bool> stopping{false};

    void install() {
#if defined(__unix__) || (defined(__APPLE__) && defined(__MACH__))
        if (signal_waiter == nullptr) {
            signal_waiter = new server_fd_waiter();
        }
        th = std::thread([this]() {
            while (!stopping.load()) {
                signal_waiter->wait();
                const int signal = signal_received.exchange(0);
                if (signal != 0) {
                    shutdown_handler(signal);
                }
            }
        });
        struct sigaction sigint_action;
        sigint_action.sa_handler = signal_handler;
        sigemptyset(&sigint_action.sa_mask);
        sigint_action.sa_flags = 0;
        sigaction(SIGINT, &sigint_action, NULL);
        sigaction(SIGTERM, &sigint_action, NULL);
#elif defined(_WIN32)
        auto console_ctrl_handler = +[](DWORD ctrl_type) -> BOOL {
            return (ctrl_type == CTRL_C_EVENT || ctrl_type == CTRL_BREAK_EVENT) ? (signal_handler(SIGINT), true) : false;
        };
        SetConsoleCtrlHandler(reinterpret_cast<PHANDLER_ROUTINE>(console_ctrl_handler), true);
#endif
    }

    ~server_signal_handlers() {
#if defined(__unix__) || (defined(__APPLE__) && defined(__MACH__))
        if (th.joinable()) {
            stopping.store(true);
            signal_waiter->wake();
            th.join();
        }
#endif
    }
};

static void server_on_listening(server_http_context & ctx_http) {
    for (const auto & address : ctx_http.listening_addresses) {
        SRV_INF("listening on %s\n", address.c_str());
    }
}

int llama_server(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");

#ifndef _WIN32
    signal(SIGPIPE, SIG_IGN);
#endif

    common_params params;
    common_init();

    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_SERVER)) {
        return 1;
    }
    if (params.model.path.empty()) {
        SRV_ERR("%s", "paladin requires a local clairic-flash GGUF: use -m /path/to/model.gguf\n");
        return 1;
    }

    SRV_INF("%s", "initializing ...\n");
    llama_backend_init();
    llama_numa_init(params.numa);

    if (params.n_parallel < 0) {
        params.n_parallel = 4;
        params.kv_unified = true;
    }
    if (params.kv_unified_per_slot > 0 && params.n_ctx == 0 &&
            (uint32_t) params.fit_params_min_ctx != UINT32_MAX) {
        params.n_ctx = params.n_parallel * params.kv_unified_per_slot;
    }
    auto model_name = params.model.get_name();
    if (params.model_alias.empty() && !model_name.empty()) {
        params.model_alias.insert(model_name);
    }
    common_params_print_info(params, true);

    if (params.cors_origins == "*" && params.api_keys.empty()) {
        SRV_WRN("%s", "security: no API key is set and CORS allows all origins\n");
    }

    server_context ctx_server;
    server_routes routes(params, ctx_server);
    server_http_context ctx_http;
    if (!ctx_http.init(params)) {
        SRV_ERR("%s", "failed to initialize HTTP server\n");
        llama_backend_free();
        return 1;
    }

    server_register_routes(ctx_http, routes);

    auto clean_up = [&]() {
        SRV_INF("%s: cleaning up before exit...\n", __func__);
        ctx_http.stop();
        ctx_server.terminate();
        llama_backend_free();
    };

    shutdown_handler = [&](int) {
        ctx_server.terminate();
    };

    if (!ctx_http.start()) {
        clean_up();
        SRV_ERR("%s", "exiting due to HTTP server error\n");
        return 1;
    }

    if (!ctx_server.load_model(params)) {
        clean_up();
        ctx_http.join();
        SRV_ERR("%s", "exiting due to model loading error\n");
        return 1;
    }

    routes.update_meta(ctx_server);
    ctx_http.is_ready.store(true);
    SRV_INF("%s", "model loaded\n");

    server_signal_handlers sig_handlers;
    sig_handlers.install();
    server_on_listening(ctx_http);

    try {
        ctx_server.start_loop();
    } catch (const std::exception & e) {
        SRV_ERR("server loop terminated with an error: %s\n", e.what());
    } catch (...) {
        SRV_ERR("%s", "server loop terminated with an unknown error\n");
    }

    clean_up();
    ctx_http.join();
    common_log_flush(common_log_main());
    return 0;
}
