// Single-point GEMM benchmark: one dim, one thread count, one backend
// Usage: bench_gemm_point <dim> <threads> <openmp|libfork|single>
// Designed for clean per-process comparison without cross-run pollution.

#include "common.hpp"
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <blis.h>

struct BLISMatrix {
    size_t m, n, ld;
    float* data;
    BLISMatrix(size_t r, size_t c) : m(r), n(c), ld((r+7)&~7) {
        if (posix_memalign(reinterpret_cast<void**>(&data), 64, ld*n*sizeof(float)) != 0)
            data = nullptr;
        std::memset(data, 0, ld*n*sizeof(float));
    }
    ~BLISMatrix() { free(data); }
};

int main(int argc, char** argv) {
    size_t dim = (argc > 1) ? atoi(argv[1]) : 1024;
    int nt     = (argc > 2) ? atoi(argv[2]) : 6;
    const char* mode = (argc > 3) ? argv[3] : "openmp";

    timpl_t ti;
    const char* name;
    if (strcmp(mode, "libfork") == 0) {
        ti = static_cast<timpl_t>(4);
        name = "libfork";
    } else if (strcmp(mode, "single") == 0) {
        ti = BLIS_SINGLE;
        name = "single";
    } else {
        ti = BLIS_OPENMP;
        name = "openmp";
    }

    bli_init();
    bli_error_checking_level_set(BLIS_NO_ERROR_CHECKING);

    BLISMatrix A(dim, dim), B(dim, dim), C(dim, dim);
    for (size_t j=0; j<dim; ++j) for (size_t i=0; i<dim; ++i) {
        A.data[j*A.ld+i] = (float)rand()/RAND_MAX;
        B.data[j*B.ld+i] = (float)rand()/RAND_MAX;
    }
    float alpha=1.0f, beta=0.0f;

    rntm_t* rntm = bli_global_rntm();
    bli_rntm_set_thread_impl_only(ti, rntm);
    bli_rntm_set_num_threads_only(nt, rntm);
    bli_rntm_set_auto_factor_only(FALSE, rntm);
    bli_rntm_set_ways_only(1,1,1,nt,1, rntm);

    // Warmup
    for (int i = 0; i < 5; ++i) {
        std::memset(C.data, 0, C.ld*C.n*sizeof(float));
        bli_sgemm(BLIS_NO_TRANSPOSE, BLIS_NO_TRANSPOSE, dim, dim, dim,
                  &alpha, A.data,1,A.ld, B.data,1,B.ld, &beta, C.data,1,C.ld);
    }

    // Timed runs
    const int iters = 20;
    double best = 1e100, total = 0;
    for (int i = 0; i < iters; ++i) {
        std::memset(C.data, 0, C.ld*C.n*sizeof(float));
        bench::Timer t;
        bli_sgemm(BLIS_NO_TRANSPOSE, BLIS_NO_TRANSPOSE, dim, dim, dim,
                  &alpha, A.data,1,A.ld, B.data,1,B.ld, &beta, C.data,1,C.ld);
        double elapsed = t.elapsed_sec();
        total += elapsed;
        if (elapsed < best) best = elapsed;
    }

    double avg = total / iters;
    double gflops = (2.0*dim*dim*dim) / best / 1e9;

    std::cout << std::left << std::fixed << std::setprecision(3)
              << "dim=" << std::setw(5) << dim
              << "thr=" << std::setw(3) << nt
              << "backend=" << std::setw(8) << name
              << "best=" << std::setw(10) << best*1000 << "ms"
              << "avg=" << std::setw(10) << avg*1000 << "ms"
              << "GFLOPS=" << std::setprecision(1) << gflops
              << std::endl;

    bli_finalize();
    return 0;
}
