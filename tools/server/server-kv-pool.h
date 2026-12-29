// D2 step 3: shared unified-KV pool reservation.
//
// The llama_context's KV cache is ONE pool of llama_n_ctx cells shared
// by every sequence (server-context.cpp:244-251). The decode paths
// budget against that pool per wave (generative_decode_batch) or per
// request (generative_decode), but with N worker threads running
// chains concurrently, per-chain budgets sum to N * llama_n_ctx -
// the pool overflows and llama_process reports find_slot failure.
// A semaphore over the pool's cells makes the budgets real: a chain
// reserves its wave/request footprint before its first forward and
// releases it when its KV is cleared (seq_rm), so the sum of live
// reservations never exceeds llama_n_ctx.
//
// Reservations are per-chain and hold for the whole lifetime of the
// wave/request's KV (prefill through decode), NOT across forward
// calls - the forward_mutex still serializes forwards themselves.
// A reservation larger than the pool clamps to the pool size, so
// acquire never waits forever: at worst it waits for the current
// holder. Note the admission gates in server-context.cpp check
// llama_n_ctx (the whole pool), not llama_n_ctx_seq, so a single
// field can still overcommit its sequence in non-unified configs -
// the reservation bounds accounting, not fit (see the
// kv_pool_reserve doc in server-generative-decode.h).

#pragma once

#include <condition_variable>
#include <cstdint>
#include <mutex>

class kv_pool {
public:
    explicit kv_pool(size_t capacity) : capacity_(capacity == 0 ? 1 : capacity) {}

    // RAII reservation: blocks until `cells` fit in the free pool,
    // releases on destruction. cells > capacity clamps to capacity.
    struct reservation {
        kv_pool * pool = nullptr;
        size_t cells = 0;
        reservation() = default;
        reservation(kv_pool * pool, size_t cells) : pool(pool), cells(cells) {
            if (pool != nullptr && cells > 0) {
                pool->acquire(cells);
            }
        }
        ~reservation() {
            if (pool != nullptr && cells > 0) {
                pool->release(cells);
            }
        }
        reservation(const reservation &) = delete;
        reservation & operator=(const reservation &) = delete;
        reservation(reservation && other) noexcept : pool(other.pool), cells(other.cells) {
            other.pool = nullptr;
            other.cells = 0;
        }
        reservation & operator=(reservation && other) noexcept {
            if (this != &other) {
                if (pool != nullptr && cells > 0) {
                    pool->release(cells);
                }
                pool = other.pool;
                cells = other.cells;
                other.pool = nullptr;
                other.cells = 0;
            }
            return *this;
        }
    };

    // Acquire `cells` (clamped to capacity). Caller must not hold
    // the forward lock while waiting - a holder of a reservation
    // takes the forward lock per forward, so waiting here only
    // delays the first forward, never deadlocks it.
    void acquire(size_t cells) {
        cells = std::min(cells, capacity_);
        std::unique_lock<std::mutex> lock(mutex_);
        cv_.wait(lock, [this, cells] { return free_ >= cells; });
        free_ -= cells;
    }

    void release(size_t cells) {
        std::lock_guard<std::mutex> lock(mutex_);
        free_ += std::min(cells, capacity_);
        cv_.notify_all();
    }

    size_t capacity() const { return capacity_; }

private:
    const size_t capacity_;
    size_t free_ = capacity_;
    mutable std::mutex mutex_;
    std::condition_variable cv_;
};
