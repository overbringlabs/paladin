#pragma once

#include "server-task.h"

#include <condition_variable>
#include <deque>
#include <mutex>
#include <unordered_set>
#include <vector>

static constexpr size_t SERVER_QUEUE_MAX_PENDING = 128;

struct server_queue {
private:
    int id = 0;
    bool running = true;
    std::deque<server_task> queue_tasks;
    std::deque<server_task> queue_tasks_deferred;
    std::mutex mutex_tasks;
    std::condition_variable condition_tasks;
    std::function<void(server_task &&)> callback_new_task;

public:
    size_t pending_count();
    int post(server_task && task, bool front = false);
    void defer(server_task && task);
    int get_new_id();
    void pop_deferred_task(int id_slot);
    void terminate();
    void start_loop();
    void on_new_task(std::function<void(server_task &&)> callback) {
        callback_new_task = std::move(callback);
    }

private:
    bool process_new_tasks();
};

struct server_response {
private:
    bool running = true;
    std::unordered_set<int> waiting_task_ids;
    std::vector<server_task_result_ptr> queue_results;
    std::mutex mutex_results;
    std::condition_variable condition_results;

public:
    void add_waiting_task_id(int id_task);
    void remove_waiting_task_id(int id_task);
    server_task_result_ptr recv_with_timeout(int id_task, int timeout_seconds);
    void send(server_task_result_ptr && result);
    void terminate();
};

struct server_response_reader {
    int id_task = -1;
    server_queue & queue_tasks;
    server_response & queue_results;
    size_t received_count = 0;
    bool cancelled = false;
    int polling_interval_seconds;

    server_response_reader(server_queue & queue_tasks, server_response & queue_results, int polling_interval_seconds)
        : queue_tasks(queue_tasks), queue_results(queue_results), polling_interval_seconds(polling_interval_seconds) {}
    ~server_response_reader() { stop(); }

    int get_new_id() { return queue_tasks.get_new_id(); }
    void post_task(server_task && task, bool front = false);
    bool has_next() const { return !cancelled && received_count == 0; }

    struct batch_response {
        bool is_terminated = false;
        std::vector<server_task_result_ptr> results;
        server_task_result_ptr error;
    };

    batch_response wait_for_all(const std::function<bool()> & should_stop);
    void stop();
};
