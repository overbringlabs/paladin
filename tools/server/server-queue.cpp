#include "server-queue.h"

#include "log.h"

#include <algorithm>
#include <chrono>

#define QUE_DBG(fmt, ...) LOG_DBG("que  %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define RES_DBG(fmt, ...) LOG_DBG("res  %12.*s: " fmt, 12, __func__, __VA_ARGS__)

size_t server_queue::pending_count() {
    std::unique_lock<std::mutex> lock(mutex_tasks);
    return queue_tasks.size() + queue_tasks_deferred.size();
}

int server_queue::post(server_task && task, bool front) {
    std::unique_lock<std::mutex> lock(mutex_tasks);
    GGML_ASSERT(task.id != -1);
    if (front) {
        queue_tasks.push_front(std::move(task));
    } else {
        queue_tasks.push_back(std::move(task));
    }
    condition_tasks.notify_one();
    return task.id;
}

void server_queue::defer(server_task && task) {
    std::unique_lock<std::mutex> lock(mutex_tasks);
    queue_tasks_deferred.push_back(std::move(task));
}

int server_queue::get_new_id() {
    std::unique_lock<std::mutex> lock(mutex_tasks);
    return id++;
}

void server_queue::pop_deferred_task(int) {
    std::unique_lock<std::mutex> lock(mutex_tasks);
    if (!queue_tasks_deferred.empty()) {
        queue_tasks.push_front(std::move(queue_tasks_deferred.front()));
        queue_tasks_deferred.pop_front();
        condition_tasks.notify_one();
    }
}

void server_queue::terminate() {
    std::unique_lock<std::mutex> lock(mutex_tasks);
    running = false;
    condition_tasks.notify_all();
}

bool server_queue::process_new_tasks() {
    while (true) {
        server_task task;
        {
            std::unique_lock<std::mutex> lock(mutex_tasks);
            if (!running) {
                return true;
            }
            if (queue_tasks.empty()) {
                return false;
            }
            task = std::move(queue_tasks.front());
            queue_tasks.pop_front();
        }
        // D2 worker pool: N threads drain this queue, so an escaping
        // exception from one chain must not unwind through the worker
        // and terminate the process. This is the LAST RESORT only:
        // process_chain_task catches first and sends a per-request
        // 500 (it can reach queue_results; this queue cannot). An
        // exception reaching here has no result to send, so the
        // handler waits out its read timeout - log loudly.
        try {
            callback_new_task(std::move(task));
        } catch (const std::exception & e) {
            SRV_ERR("task id = %d, unhandled exception in task callback: %s\n", task.id, e.what());
        } catch (...) {
            SRV_ERR("task id = %d, unhandled unknown exception in task callback\n", task.id);
        }
    }
}

void server_queue::start_loop() {
    while (true) {
        if (process_new_tasks()) {
            break;
        }
        std::unique_lock<std::mutex> lock(mutex_tasks);
        condition_tasks.wait(lock, [&] {
            return !running || !queue_tasks.empty();
        });
    }
}

void server_response::add_waiting_task_id(int id_task) {
    std::unique_lock<std::mutex> lock(mutex_results);
    waiting_task_ids.insert(id_task);
}

void server_response::remove_waiting_task_id(int id_task) {
    std::unique_lock<std::mutex> lock(mutex_results);
    waiting_task_ids.erase(id_task);
    queue_results.erase(
        std::remove_if(queue_results.begin(), queue_results.end(), [id_task](const server_task_result_ptr & res) {
            return res->id == id_task;
        }),
        queue_results.end());
}

server_task_result_ptr server_response::recv_with_timeout(int id_task, int timeout_seconds) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(timeout_seconds);
    std::unique_lock<std::mutex> lock(mutex_results);
    while (true) {
        for (size_t i = 0; i < queue_results.size(); i++) {
            if (queue_results[i]->id == id_task) {
                server_task_result_ptr res = std::move(queue_results[i]);
                queue_results.erase(queue_results.begin() + i);
                return res;
            }
        }
        if (!running) {
            auto res = std::make_unique<server_task_result_error>();
            res->id = id_task;
            res->err_type = ERROR_TYPE_UNAVAILABLE;
            res->err_msg = "server is shutting down";
            return res;
        }
        if (condition_results.wait_until(lock, deadline) == std::cv_status::timeout) {
            return nullptr;
        }
    }
}

void server_response::send(server_task_result_ptr && result) {
    std::unique_lock<std::mutex> lock(mutex_results);
    if (waiting_task_ids.count(result->id) == 0) {
        return;
    }
    queue_results.emplace_back(std::move(result));
    condition_results.notify_all();
}

void server_response::terminate() {
    std::unique_lock<std::mutex> lock(mutex_results);
    running = false;
    condition_results.notify_all();
}

void server_response_reader::post_task(server_task && task, bool front) {
    GGML_ASSERT(id_task == -1);
    id_task = task.id;
    task.index = 0;
    queue_results.add_waiting_task_id(task.id);
    queue_tasks.post(std::move(task), front);
}

server_response_reader::batch_response server_response_reader::wait_for_all(const std::function<bool()> & should_stop) {
    batch_response batch_res;
    batch_res.results.resize(1);
    while (has_next()) {
        auto res = queue_results.recv_with_timeout(id_task, polling_interval_seconds);
        if (res == nullptr) {
            if (should_stop()) {
                batch_res.is_terminated = true;
                return batch_res;
            }
            continue;
        }
        if (res->is_error()) {
            stop();
            batch_res.error = std::move(res);
            return batch_res;
        }
        received_count++;
        batch_res.results[0] = std::move(res);
    }
    return batch_res;
}

void server_response_reader::stop() {
    if (id_task == -1) {
        return;
    }
    queue_results.remove_waiting_task_id(id_task);
    cancelled = true;
}
