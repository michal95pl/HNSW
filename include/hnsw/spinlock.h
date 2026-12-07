//
// Created by michal on 22.11.2026.
//

#pragma once

#include <atomic>
#include <new>
#include <immintrin.h>

struct alignas(64) PaddedSpinlock {
    std::atomic<uint8_t> flag{0};

    void lock() noexcept {
        while (true) {
            if (!flag.exchange(1, std::memory_order_acquire)) {
                return;
            }
            while (flag.load(std::memory_order_relaxed)) {
                _mm_pause();
            }
        }
    }

    void unlock() noexcept {
        flag.store(0, std::memory_order_release);
    }
};

struct SpinlockGuard {
    PaddedSpinlock& lock_;
    explicit SpinlockGuard(PaddedSpinlock& l) noexcept : lock_(l) { lock_.lock(); }
    ~SpinlockGuard() noexcept { lock_.unlock(); }
    SpinlockGuard(const SpinlockGuard&) = delete;
    SpinlockGuard& operator=(const SpinlockGuard&) = delete;
};