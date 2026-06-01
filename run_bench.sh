#!/bin/bash
# Run complete OpenMP vs libfork comparison (independent processes)
# Usage: ./run_bench.sh [bench_gemm_point_path]

set -e

BIN="${1:-./benchmark/build/bench_gemm_point}"
DIMS="512 1024 2048"
THREADS="1 2 4 6"

echo "========================================================================="
echo "  BLIS SGEMM: OpenMP vs libfork"
echo "  Platform: $(lscpu 2>/dev/null | grep 'Model name' | sed 's/.*: *//')"
echo "  Cores: $(nproc)"
echo "  Method: each cell is a separate process"
echo "========================================================================="
echo ""

# Header
printf "%-8s %-8s" "" ""
for nt in $THREADS; do printf "%10s  " "${nt}t"; done
echo ""
printf "%-8s %-8s" "dim" "backend"
for nt in $THREADS; do printf "%12s" "GFLOPS"; done
echo ""
echo "──────────────────────────────────────────────────────────────────────"

for dim in $DIMS; do
    # OpenMP row
    printf "%-8s %-8s" "$dim" "OpenMP"
    for nt in $THREADS; do
        out=$($BIN $dim $nt openmp 2>&1)
        gf=$(echo "$out" | grep -oP 'GFLOPS=\K[0-9.]+')
        printf " %11.1f" "$gf"
    done
    echo ""

    # libfork row
    printf "%-8s %-8s" "" "libfork"
    for nt in $THREADS; do
        out=$($BIN $dim $nt libfork 2>&1)
        gf=$(echo "$out" | grep -oP 'GFLOPS=\K[0-9.]+')
        printf " %11.1f" "$gf"
    done
    echo ""

    # Ratio row
    printf "%-8s %-8s" "" "lf/omp%"
    for nt in $THREADS; do
        omp_gf=$($BIN $dim $nt openmp 2>&1 | grep -oP 'GFLOPS=\K[0-9.]+')
        lf_gf=$($BIN $dim $nt libfork 2>&1 | grep -oP 'GFLOPS=\K[0-9.]+')
        ratio=$(awk "BEGIN {printf \"%.1f\", ($lf_gf/$omp_gf)*100}")
        printf " %10s%%" "$ratio"
    done
    echo ""
    echo "──────────────────────────────────────────────────────────────────────"
done

echo ""
echo "  ≥ 95% : ✅ no regression   85-95% : ⚠️ acceptable   < 85% : ❌"
echo "========================================================================="
