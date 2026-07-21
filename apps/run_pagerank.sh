#!/bin/bash

# High-performance PageRank test script based on SPIKeSpMV

set -e  # Exit on error

echo "========================================="
echo "  High-Performance PageRank Test Based on SPIKeSpMV   "
echo "========================================="
echo

# Check whether the PageRank executable has been built
if [ ! -f "./build/pagerank" ]; then
    echo "Error: pagerank executable not found"
    echo "Please build the project first with:"
    echo "  mkdir -p build"
    echo "  cd build"
    echo "  cmake .."
    echo "  make -j\$(nproc)"
    echo
    exit 1
fi

# Check whether a matrix file was provided
if [ $# -eq 0 ]; then
    echo "Usage: $0 <matrix_file.mtx> [options]"
    echo
    echo "Examples:"
    echo "  $0 data/matrix.mtx"
    echo "  $0 data/matrix.mtx -d 0.9 -t 1e-8"
    echo "  $0 data/matrix.mtx --verbose"
    echo
    echo "Options:"
    echo "  -d, --damping <value>     Damping factor (default: 0.85)"
    echo "  -t, --tolerance <value>   Convergence tolerance (default: 1e-6)"
    echo "  -i, --iterations <value>  Maximum iterations (default: 100)"
    echo "  -v, --verbose             Show detailed output"
    echo "  -q, --quiet               Quiet mode"
    echo "  --no-verify               Skip CPU verification"
    echo
    exit 1
fi

MATRIX_FILE="$1"
shift  # Remove the first argument and pass the rest to pagerank

# Check whether the matrix file exists
if [ ! -f "$MATRIX_FILE" ]; then
    echo "Error: matrix file '$MATRIX_FILE' does not exist"
    echo
    echo "Ensure the matrix path is correct, or obtain test matrices from:"
    echo "  - SuiteSparse Matrix Collection: https://sparse.tamu.edu"
    echo "  - SNAP Datasets: https://snap.stanford.edu/data/"
    echo
    exit 1
fi

echo "Matrix file: $MATRIX_FILE"
echo "File size: $(du -h "$MATRIX_FILE" | cut -f1)"
echo

# Show GPU information
echo "GPU information:"
if command -v nvidia-smi &> /dev/null; then
    nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader,nounits | head -1 | awk -F', ' '{printf "  Device: %s\n  Memory: %.1f GB (free: %.1f GB)\n", $1, $2/1024, $3/1024}'
else
    echo "  Unable to retrieve GPU information (nvidia-smi is unavailable)"
fi
echo

# Run PageRank
echo "Starting PageRank computation..."
echo "Command: ./build/pagerank \"$MATRIX_FILE\" $@"
echo

# Record the start time
start_time=$(date +%s.%N)

# Run the PageRank program
yhrun -G 1 -p h100x ./build/pagerank "$MATRIX_FILE" "$@"

# Record the end time
end_time=$(date +%s.%N)
total_time=$(echo "$end_time - $start_time" | bc -l)

echo
echo "========================================="
echo "            Test Completed                    "
echo "========================================="
printf "Total runtime: %.2f seconds\n" "$total_time"
echo

# Show memory usage
if command -v nvidia-smi &> /dev/null; then
    echo "Current GPU memory usage:"
    nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader,nounits | head -1 | awk -F', ' '{printf "  Used: %.1f GB, free: %.1f GB\n", $1/1024, $2/1024}'
fi

echo
echo "Test completed. For more options, run: ./build/pagerank --help"
