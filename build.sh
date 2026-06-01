#!/bin/bash
# Build script for BLIS + libfork backend
# Prerequisites: GCC 14+/Clang 18+, cmake 3.20+, C++20 coroutines

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
BLIS_DIR="$SCRIPT_DIR/blis"
LIBFORK_DIR="$SCRIPT_DIR/libfork"

echo "=== 1. Build BLIS with OpenMP threading ==="
cd "$BLIS_DIR"
./configure --enable-threading=openmp --prefix="$BLIS_DIR/install" auto
make -j$(nproc)

echo ""
echo "=== 2. Apply libfork backend patch ==="
cd "$BLIS_DIR"
# Revert previously modified files to ensure clean patch application
git checkout -- frame/include/bli_config_macro_defs.h frame/include/bli_type_defs.h \
                frame/thread/bli_thrcomm.h frame/thread/bli_thread.h \
                frame/thread/bli_thrcomm.c frame/thread/bli_thread.c 2>/dev/null || true
git apply "$SCRIPT_DIR/patch/blis-libfork-backend.patch" || {
    echo "Patch may already be applied, continuing..."
}

# Copy new libfork backend files
cp "$SCRIPT_DIR/patch/bli_thread_libfork.h"   frame/thread/
cp "$SCRIPT_DIR/patch/bli_thread_libfork.cpp" frame/thread/
cp "$SCRIPT_DIR/patch/bli_thrcomm_libfork.h"  frame/thread/
cp "$SCRIPT_DIR/patch/bli_thrcomm_libfork.c"  frame/thread/

echo ""
echo "=== 3. Compile libfork backend (C++) ==="
g++ -std=c++20 -fcoroutines -O2 -fPIC \
    -DBLIS_ENABLE_LIBFORK -DBLIS_IS_BUILDING_LIBRARY \
    -I "$BLIS_DIR/include/haswell" \
    -I "$BLIS_DIR/frame/include" \
    -I "$LIBFORK_DIR/include" \
    -c "$BLIS_DIR/frame/thread/bli_thread_libfork.cpp" \
    -o "$BLIS_DIR/obj/haswell/frame/thread/bli_thread_libfork.o"

echo ""
echo "=== 4. Recompile thrcomm/thread with -DBLIS_ENABLE_LIBFORK ==="
gcc -std=c99 -fPIC -O2 -DBLIS_ENABLE_LIBFORK -DBLIS_IS_BUILDING_LIBRARY \
    -fvisibility=hidden -fopenmp \
    -I "$BLIS_DIR/include/haswell" -I "$BLIS_DIR/frame/include" \
    -c "$BLIS_DIR/frame/thread/bli_thrcomm.c" \
    -o "$BLIS_DIR/obj/haswell/frame/thread/bli_thrcomm.o"

gcc -std=c99 -fPIC -O2 -DBLIS_ENABLE_LIBFORK -DBLIS_IS_BUILDING_LIBRARY \
    -fvisibility=hidden -fopenmp \
    -I "$BLIS_DIR/include/haswell" -I "$BLIS_DIR/frame/include" \
    -c "$BLIS_DIR/frame/thread/bli_thrcomm_libfork.c" \
    -o "$BLIS_DIR/obj/haswell/frame/thread/bli_thrcomm_libfork.o"

gcc -std=c99 -fPIC -O2 -DBLIS_ENABLE_LIBFORK -DBLIS_IS_BUILDING_LIBRARY \
    -fvisibility=hidden -fopenmp \
    -I "$BLIS_DIR/include/haswell" -I "$BLIS_DIR/frame/include" \
    -c "$BLIS_DIR/frame/thread/bli_thread.c" \
    -o "$BLIS_DIR/obj/haswell/frame/thread/bli_thread.o"

echo ""
echo "=== 5. Update libblis.a with libfork objects ==="
ar r "$BLIS_DIR/lib/haswell/libblis.a" \
    "$BLIS_DIR/obj/haswell/frame/thread/bli_thread_libfork.o" \
    "$BLIS_DIR/obj/haswell/frame/thread/bli_thrcomm_libfork.o" \
    "$BLIS_DIR/obj/haswell/frame/thread/bli_thrcomm.o" \
    "$BLIS_DIR/obj/haswell/frame/thread/bli_thread.o"

echo ""
echo "=== 6. Build benchmark ==="
mkdir -p "$SCRIPT_DIR/benchmark/build"
cd "$SCRIPT_DIR/benchmark/build"
cmake .. -DBLIS_DIR="$BLIS_DIR" -DLIBFORK_DIR="$LIBFORK_DIR"
make -j$(nproc)

echo ""
echo "=== Build complete ==="
echo "  BLIS library:  $BLIS_DIR/lib/haswell/libblis.a"
echo "  Benchmark bin: $SCRIPT_DIR/benchmark/build/bench_gemm_point"
