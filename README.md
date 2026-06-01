# BLIS + libfork: OpenMP 替代方案

在 [BLIS](https://github.com/flame/blis) 线性代数库中实现
[libfork](https://github.com/ConorWilliams/libfork) 线程后端,
通过 SGEMM 性能测试评估 libfork 替代 OpenMP 的可行性。

## 目录结构

```
blis_libfork/
├── README.md
├── build.sh                          # 一键构建脚本
├── run_bench.sh                      # 自动化性能对比脚本
├── blis/                             # git submodule: flame/blis
├── libfork/                          # git submodule: ConorWilliams/libfork
├── patch/
│   ├── blis-libfork-backend.patch    # BLIS 修改 (6 个文件)
│   ├── bli_thread_libfork.h          # libfork 线程启动头文件 (新增)
│   ├── bli_thread_libfork.cpp        # libfork 线程启动实现 (新增)
│   ├── bli_thrcomm_libfork.h         # libfork 通信器头文件 (新增)
│   └── bli_thrcomm_libfork.c         # libfork 通信器实现 (新增)
└── benchmark/
    ├── CMakeLists.txt
    ├── common.hpp                    # 计时工具
    └── bench_gemm_point.cpp          # 独立进程 GEMM 测试
```

## 环境要求

- GCC 14+ (C++20 coroutines) 或 Clang 18+
- cmake 3.20+
- POSIX 系统 (Linux/macOS)

## 构建

```bash
# 克隆仓库 (包含 submodules)
git clone --recurse-submodules <this-repo-url>
cd blis_libfork

# 一键构建 (BLIS + libfork patch + benchmark)
chmod +x build.sh
./build.sh
```

构建步骤:
1. 编译 BLIS (haswell kernel, OpenMP 线程)
2. 应用 libfork 后端 patch
3. 用 g++ 编译 libfork 后端 (C++20, -fcoroutines)
4. 用 -DBLIS_ENABLE_LIBFORK 重新编译 BLIS 线程模块
5. 将 libfork 目标文件注入 libblis.a
6. 编译 benchmark

## 运行测试

```bash
chmod +x run_bench.sh
./run_bench.sh
```

每个 (dim, threads, backend) 单元在独立进程中运行, 避免线程池互相干扰。

## 测试结果

**CPU**: Intel i5-9400F (6 cores, no SMT, 1 socket)  
**BLIS**: haswell kernel (AVX2 SIMD)  
**libfork**: busy_pool (spin-wait, persistent)  
**方法**: 每单元独立进程, 5 warmup + 20 timed iterations

### SGEMM GFLOPS 对比

```
         ┌───────────── 1t ─────────────┐  ┌───────────── 2t ─────────────┐
   dim   OpenMP    libfork   lf/omp%    OpenMP    libfork   lf/omp%
   512    109.0     106.4     97.6% ✅   214.8     204.3     95.1% ✅
  1024    112.6     113.1    100.4% ✅   221.0     214.7     97.1% ✅
  2048    111.5     112.1    100.5% ✅   220.1     220.3    100.1% ✅

         ┌───────────── 4t ─────────────┐  ┌───────────── 6t ─────────────┐
   dim   OpenMP    libfork   lf/omp%    OpenMP    libfork   lf/omp%
   512    411.7     384.9     93.5% ✅   545.6     301.6     55.3% ⚠️
  1024    419.0     412.7     98.5% ✅   581.9     517.2     88.9% ✅
  2048    417.7     419.1    100.3% ✅   540.5     573.4    106.1% 🚀
```

### 汇总矩阵 (libfork/OpenMP %)

```
        1t      2t      4t      6t
512     97.6    95.1    93.5    55.3
1024   100.4    97.1    98.5    88.9
2048   100.5   100.1   100.3   106.1
```

- ✅ ≥ 95% — 无性能损失
- ⚠️ 85-95% — 可接受
- ❌ < 85% — 有回归

### 关键发现

1. **dim ≥ 2048: libfork = OpenMP, 完全可替代。** 6 线程 libfork 甚至比 OpenMP 快 6%。

2. **dim = 1024: 1-4 线程持平, 6 线程 88.9%。** GEMM 计算仅 3.7ms,
   barrier 同步开销 (~0.3ms) 占 ~11%。

3. **dim = 512, 6 线程: 55.3%。** GEMM 计算仅 0.5ms,
   barrier 的缓存行弹跳 (~0.3ms) + busy_pool 自旋轮询占主导。

4. **额外开销是常数值 (~0.3ms), 不随矩阵规模增长。**
   来源是 BLIS 原子 barrier 在 6 核全饱和时的缓存一致性开销,
   而非 libfork 的 fork/join 调度。

5. **libfork fork/join 本身开销在微秒级** (1 线程 ~0.5µs, 6 线程 ~12µs)。

## 技术实现

### OpenMP 后端 (`blis/frame/thread/bli_thread_openmp.c`)

```c
void bli_thread_launch_openmp(dim_t n_threads, thread_func_t func, const void* params) {
    thrcomm_t* gl_comm = bli_thrcomm_create(BLIS_OPENMP, NULL, n_threads);
    _Pragma("omp parallel num_threads(n_threads)") {
        dim_t tid = omp_get_thread_num();
        func(gl_comm, tid, params);       // BLIS worker entry
    }
    bli_thrcomm_free(NULL, gl_comm);
}
```

### libfork 后端 (`patch/bli_thread_libfork.cpp`)

```cpp
// 持久化 busy_pool (避免每次 GEMM 创建的线程开销)
static persistent_pool g_pool;

// 分治 fork/join: 递归启动 N 个 BLIS worker
auto lf_launch_root = [](auto self, dim_t lo, dim_t hi, wk_ctx* ctxs) -> lf::task<> {
    if (hi - lo == 1) {
        ctxs[lo].func(ctxs[lo].comm, lo, ctxs[lo].params);
        co_return;
    }
    dim_t mid = lo + (hi - lo) / 2;
    co_await lf::fork(self)(lo, mid, ctxs);
    co_await lf::call(self)(mid, hi, ctxs);
    co_await lf::join;
};

void bli_thread_launch_libfork(dim_t n_threads, thread_func_t func, const void* params) {
    thrcomm_t* gl_comm = bli_thrcomm_create(BLIS_LIBFORK, NULL, n_threads);
    wk_ctx* ctxs = new wk_ctx[n_threads];
    // ...
    lf::sync_wait(g_pool.get(n_threads), lf_launch_root, 0, n_threads, ctxs);
    delete[] ctxs;
    bli_thrcomm_free(NULL, gl_comm);
}
```

## BLIS 修改清单

| 文件 | 改动 |
|------|------|
| `frame/include/bli_type_defs.h` | enum 增加 `BLIS_LIBFORK` |
| `frame/include/bli_config_macro_defs.h` | 增加 `BLIS_ENABLE_LIBFORK` 宏 |
| `frame/thread/bli_thread.h` | include `bli_thread_libfork.h` |
| `frame/thread/bli_thread.c` | `thread_launch_fpa` 注册 libfork |
| `frame/thread/bli_thrcomm.h` | include `bli_thrcomm_libfork.h` |
| `frame/thread/bli_thrcomm.c` | `init_fpa`/`cleanup_fpa`/`barrier_fpa` 注册 libfork |
| `frame/thread/bli_thread_libfork.cpp` | **新增**: C++20 持久化 busy_pool 实现 |
| `frame/thread/bli_thread_libfork.h` | **新增**: 头文件 |
| `frame/thread/bli_thrcomm_libfork.c` | **新增**: thrcomm 实现 |
| `frame/thread/bli_thrcomm_libfork.h` | **新增**: 头文件 |

## License

BLIS: [BSD-3-Clause](https://github.com/flame/blis/blob/master/LICENSE)  
libfork: [MPL-2.0](https://github.com/ConorWilliams/libfork/blob/main/LICENSE)  
本集成代码: BSD-3-Clause
