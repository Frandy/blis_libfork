#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace bench {

// High-resolution timer using std::chrono
struct Timer {
    using Clock = std::chrono::high_resolution_clock;
    using TimePoint = Clock::time_point;
    using Duration = Clock::duration;

    TimePoint start;

    Timer() : start(Clock::now()) {}

    // Return elapsed seconds since construction or last reset
    double elapsed_sec() const {
        auto now = Clock::now();
        return std::chrono::duration<double>(now - start).count();
    }

    // Return elapsed microseconds
    double elapsed_us() const {
        auto now = Clock::now();
        return std::chrono::duration<double, std::micro>(now - start).count();
    }

    void reset() { start = Clock::now(); }
};

// Benchmark result for a single configuration
struct BenchResult {
    std::string name;          // benchmark name
    size_t size;               // problem size (elements / matrix dimension)
    int num_threads;           // thread count
    int num_iterations;        // number of warmup+timed iterations
    double total_time_sec;     // total wall clock time
    double best_time_sec;      // best iteration time
    double ops_per_sec;        // operations/second (GFLOPS for GEMM)
    double bytes_per_sec;      // bytes/second (bandwidth for SAXPY)
    double overhead_sec;       // scheduling overhead for empty region
    double efficiency;         // parallel efficiency = T1 / (N * Tn)
};

// Run a benchmark function multiple times, report statistics
template <typename SetupFn, typename RunFn>
BenchResult run_benchmark(
    const std::string& name,
    size_t problem_size,
    int num_threads,
    int warmup_iters,
    int timed_iters,
    SetupFn&& setup,
    RunFn&& run)
{
    BenchResult result;
    result.name = name;
    result.size = problem_size;
    result.num_threads = num_threads;
    result.num_iterations = timed_iters;

    // Warmup
    for (int i = 0; i < warmup_iters; ++i) {
        setup();
        run();
    }

    // Timed runs
    double total_time = 0.0;
    double best_time = 1e100;
    for (int i = 0; i < timed_iters; ++i) {
        setup();
        Timer t;
        run();
        double elapsed = t.elapsed_sec();
        total_time += elapsed;
        if (elapsed < best_time) best_time = elapsed;
    }

    result.total_time_sec = total_time;
    result.best_time_sec = best_time;
    return result;
}

// Print results as a formatted table row
inline void print_header() {
    std::cout << std::left
              << std::setw(28) << "Benchmark"
              << std::setw(10) << "Size"
              << std::setw(8) << "Threads"
              << std::setw(14) << "Best(us)"
              << std::setw(14) << "Avg(us)"
              << std::setw(16) << "Ops(GFLOPS)"
              << std::setw(16) << "BW(GB/s)"
              << std::setw(14) << "Overhead(us)"
              << std::setw(10) << "Efficiency"
              << "\n"
              << std::string(130, '-')
              << std::endl;
}

inline void print_result(const BenchResult& r) {
    double avg_us = (r.total_time_sec / r.num_iterations) * 1e6;
    double best_us = r.best_time_sec * 1e6;
    double overhead_us = r.overhead_sec * 1e6;

    std::cout << std::left << std::fixed << std::setprecision(2)
              << std::setw(28) << r.name
              << std::setw(10) << r.size
              << std::setw(8) << r.num_threads
              << std::setw(14) << best_us
              << std::setw(14) << avg_us;

    if (r.ops_per_sec > 0) {
        std::cout << std::setw(16) << std::setprecision(3) << r.ops_per_sec;
    } else {
        std::cout << std::setw(16) << "N/A";
    }

    if (r.bytes_per_sec > 0) {
        std::cout << std::setw(16) << std::setprecision(3) << r.bytes_per_sec;
    } else {
        std::cout << std::setw(16) << "N/A";
    }

    std::cout << std::setprecision(2)
              << std::setw(14) << overhead_us
              << std::setw(10) << std::setprecision(4) << r.efficiency
              << std::endl;
}

} // namespace bench
