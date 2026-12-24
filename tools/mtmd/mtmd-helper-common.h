#pragma once

#include "ggml.h"
#include "mtmd-helper.h"

#include <cstdarg>
#include <cstdio>
#include <cstdlib>

struct mtmd_helper_logger {
    ggml_log_callback default_callback = [](ggml_log_level level, const char * text, void * user_data) {
        (void) level;
        (void) user_data;
        fputs(text, stderr);
        fflush(stderr);
    };
    ggml_log_callback log_callback = default_callback;
    void * log_callback_user_data = nullptr;

    void log_v(enum ggml_log_level level, const char * format, va_list args) {
        if (!format) return;
        va_list copy;
        va_copy(copy, args);
        char buffer[128];
        const int len = vsnprintf(buffer, sizeof(buffer), format, args);
        if (len < (int) sizeof(buffer)) {
            log_callback(level, buffer, log_callback_user_data);
        } else {
            char * dynamic = (char *) calloc(len + 1, sizeof(char));
            vsnprintf(dynamic, len + 1, format, copy);
            dynamic[len] = 0;
            log_callback(level, dynamic, log_callback_user_data);
            free(dynamic);
        }
        va_end(copy);
    }

    void log(enum ggml_log_level level, const char * format, ...) {
        va_list args;
        va_start(args, format);
        log_v(level, format, args);
        va_end(args);
    }
};

inline mtmd_helper_logger g_logger;

#define LOG_DBG(...) g_logger.log(GGML_LOG_LEVEL_DEBUG, __VA_ARGS__)
#define LOG_INF(...) g_logger.log(GGML_LOG_LEVEL_INFO,  __VA_ARGS__)
#define LOG_WRN(...) g_logger.log(GGML_LOG_LEVEL_WARN,  __VA_ARGS__)
#define LOG_ERR(...) g_logger.log(GGML_LOG_LEVEL_ERROR, __VA_ARGS__)
