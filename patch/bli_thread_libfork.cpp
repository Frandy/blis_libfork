/*
   BLIS libfork thread backend — C++ implementation
   Bridges C BLIS to C++ libfork via a persistent busy_pool.

   The pool is created once and reused across GEMM calls, matching
   OpenMP's persistent thread pool model. Pool resize (when thread
   count changes) is handled with a mutex.
*/

#include <cstddef>
#include <mutex>
#include <libfork/core.hpp>
#include <libfork/schedule/busy_pool.hpp>

extern "C" {

// BLIS types
typedef unsigned long long dim_t;

typedef struct thrcomm_s {
    void*  sent_object;
    dim_t  n_threads;
    int    ti;
    char   padding1[64];
    int    barrier_sense;
    char   padding2[64];
    dim_t  barrier_threads_arrived;
    char   padding3[64];
} thrcomm_t;

typedef void (*thread_func_t)( thrcomm_t* gl_comm, dim_t tid, const void* params );

// BLIS C functions
extern thrcomm_t* bli_thrcomm_create( int ti, void* pool, dim_t n_threads );
extern void       bli_thrcomm_free( void* pool, thrcomm_t* comm );

} // extern "C"

// Per-worker context passed to each BLIS thread function
struct wk_ctx {
    thrcomm_t*    comm;
    thread_func_t func;
    const void*   params;
};

// ============================================================
// Persistent libfork busy_pool — avoids per-call creation cost
// ============================================================
struct persistent_pool {
    lf::busy_pool* pool     = nullptr;
    std::size_t    threads  = 0;
    std::mutex     mtx;

    // Get a pool with exactly `nt` workers. Creates or resizes as needed.
    lf::busy_pool& get(std::size_t nt) {
        std::lock_guard<std::mutex> lock(mtx);
        if (pool != nullptr && threads == nt) {
            return *pool;
        }
        // Resize: destroy old pool, create new one
        delete pool;
        pool    = new lf::busy_pool(nt);
        threads = nt;
        return *pool;
    }

    // Destructor cleans up worker threads at program exit
    ~persistent_pool() { delete pool; }
};

static persistent_pool g_pool;

// ============================================================
// Recursive divide-and-conquer: spawns N BLIS worker tasks
// ============================================================
auto lf_launch_root = [](auto self, dim_t lo, dim_t hi, wk_ctx* ctxs) -> lf::task<> {
    dim_t len = hi - lo;

    if (len == 1) {
        ctxs[lo].func(ctxs[lo].comm, lo, ctxs[lo].params);
        co_return;
    }

    dim_t mid = lo + len / 2;
    co_await lf::fork(self)(lo, mid, ctxs);
    co_await lf::call(self)(mid, hi, ctxs);
    co_await lf::join;
};

// ============================================================
// C-compatible entry point called by BLIS via thread_launch_fpa
// ============================================================
extern "C" {

void bli_thread_launch_libfork( dim_t n_threads, thread_func_t func, const void* params )
{
    void* sba_pool = nullptr;
    thrcomm_t* gl_comm = bli_thrcomm_create(4, sba_pool, n_threads);

    wk_ctx* ctxs = new wk_ctx[n_threads];
    for (dim_t i = 0; i < n_threads; ++i) {
        ctxs[i].comm   = gl_comm;
        ctxs[i].func   = func;
        ctxs[i].params = params;
    }

    // Use the persistent pool — zero creation overhead after first call
    lf::sync_wait(g_pool.get(static_cast<std::size_t>(n_threads)),
                  lf_launch_root, dim_t{0}, n_threads, ctxs);

    delete[] ctxs;
    bli_thrcomm_free(sba_pool, gl_comm);
}

} // extern "C"
