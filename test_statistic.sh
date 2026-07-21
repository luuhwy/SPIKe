#!/bin/bash

echo "=== SPIKe Statistics Tool Build Test ==="
echo

# Create the build directory
echo "1. Creating build directory..."
mkdir -p build
cd build

# Run cmake
echo "2. Running cmake configuration..."
cmake .. -DUSE_FP64=ON

if [ $? -ne 0 ]; then
    echo "Error: cmake configuration failed."
    exit 1
fi

# Build
echo "3. Building project..."
make -j$(nproc)

if [ $? -ne 0 ]; then
    echo "Error: build failed."
    exit 1
fi

# Check generated executables
echo "4. Checking generated executables..."
if [ -f "./statistic" ]; then
    echo "✓ statistic executable generated successfully"
    ls -la ./statistic
else
    echo "✗ statistic executable was not generated"
    exit 1
fi

if [ -f "./cuda_perftest" ]; then
    echo "✓ cuda_perftest executable generated successfully"
    ls -la ./cuda_perftest
else
    echo "✗ cuda_perftest executable was not generated"
fi

echo
echo "=== Build Test Completed ==="
echo "You can now run:"
echo "  ./statistic <matrix_file_path>"
echo "Example:"
echo "  ./build/statistic ../../rootdata/mtx/poisson3Db/poisson3Db.mtx"
