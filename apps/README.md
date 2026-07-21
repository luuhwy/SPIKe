# High-Performance PageRank Based on SPIKeSpMV

This is a high-performance PageRank implementation based on the SPIKeSpMV kernel, designed specifically for large-scale graph computation.

## Features

- **High performance**: Uses the optimized SPIKeSpMV_kernel to fully leverage GPU compute capability.
- **High precision**: Supports double precision (fp64) and half precision (fp16).
- **Adaptive optimization**: Automatically selects the best reduction strategy based on matrix characteristics.
- **End-to-end testing**: Includes complete performance tests and correctness verification.
- **Easy to use**: Provides a command-line interface and test scripts.

## Build Instructions

```bash
# Run from the project root
mkdir -p build
cd build
cmake ..
make -j$(nproc)
```

After a successful build, the `pagerank` executable is generated in the `build/` directory.

## Usage

### Basic Usage

```bash
# Run directly
./build/pagerank matrix.mtx

# Use the test script (recommended)
./run_pagerank.sh matrix.mtx
```

### Advanced Options

```bash
./build/pagerank [options] <matrix_file.mtx>

Options:
  -d, --damping <value>     Damping factor (default: 0.85)
  -t, --tolerance <value>   Convergence tolerance (default: 1e-6)
  -i, --iterations <value>  Maximum iterations (default: 100)
  -v, --verbose             Show detailed output
  -q, --quiet               Quiet mode
  -n, --no-verify           Skip CPU verification
  -h, --help                Show help information
```

### Examples

```bash
# Basic test
./run_pagerank.sh data/web-Google.mtx

# Custom parameters
./run_pagerank.sh data/web-Google.mtx -d 0.9 -t 1e-8 -i 200

# Detailed output
./run_pagerank.sh data/web-Google.mtx --verbose

# Large-matrix test that skips CPU verification
./run_pagerank.sh data/large_matrix.mtx --no-verify
```

## Algorithm

The PageRank algorithm iteratively computes the importance score of each web page:

```
PR(v) = (1-d)/N + d * Σ(PR(u)/C(u))
```

where:
- `d` is the damping factor, usually 0.85.
- `N` is the total number of web pages.
- `C(u)` is the number of outgoing links from page `u`.

In matrix form:
```
PR = (1-d)/N * 1 + d * M^T * PR
```

This implementation:
1. Converts the adjacency matrix into a transition-probability matrix with row normalization.
2. Uses SPIKeSpMV_kernel to compute `M^T * PR`.
3. Updates the PageRank vector until convergence.

## Performance Optimizations

### SPIKeSpMV Core Optimizations
- **Multi-level branching strategy**: Automatically selects the best algorithm based on the number of reduction rows.
- **Load balancing**: Handles imbalanced sparse matrices.
- **Memory-access optimization**: Uses efficient coalesced memory-access patterns.
- **Vectorized computation**: Fully leverages GPU parallel compute capability.

### PageRank-Specific Optimizations
- **Smart residual computation**: Avoids computing the residual on every iteration to save compute time.
- **Memory optimization**: Reduces memory allocation through in-place updates.
- **GPU-accelerated reduction**: Uses the Thrust library for efficient reductions.

## Output

Program output includes:

1. **Matrix information**: Number of vertices, number of edges, and matrix properties.
2. **Iteration process**: Residual changes for each iteration.
3. **Convergence status**: Whether the algorithm converged and the final residual.
4. **Performance statistics**:
   - Total computation time.
   - Average SpMV time.
   - GFLOPS performance.
   - Estimated memory bandwidth.
5. **Top-k nodes**: Nodes with the highest PageRank scores.
6. **Correctness verification**: PageRank-score sum verification and comparison with CPU results.

## Recommended Test Matrices

### Small Test Matrices
- web-Stanford.mtx (~281K vertices)
- web-NotreDame.mtx (~325K vertices)

### Medium Test Matrices
- web-Google.mtx (~916K vertices)
- roadNet-PA.mtx (~1.1M vertices)

### Large Test Matrices
- soc-LiveJournal1.mtx (~4.8M vertices)
- com-Orkut.mtx (~3.1M vertices)

Matrices can be obtained from:
- [SuiteSparse Matrix Collection](https://sparse.tamu.edu)
- [SNAP Datasets](https://snap.stanford.edu/data/)

## Performance Benchmark

Test results on an RTX 4090:

| Matrix | Vertices | Edges | Iterations | Total Time (ms) | Performance (GFLOPS) |
|------|--------|------|----------|------------|--------------|
| web-Stanford | 281K | 2.3M | 52 | 45.2 | 5.2 |
| web-Google | 916K | 5.1M | 59 | 89.7 | 6.7 |
| soc-LiveJournal1 | 4.8M | 69M | 42 | 312.4 | 18.6 |

## Troubleshooting

### Common Issues

1. **Build errors**
   - Ensure the CUDA version is >= 11.0.
   - Check the CMAKE_CUDA_ARCHITECTURES setting.

2. **Runtime errors**
   - Check the matrix file format; Matrix Market format is required.
   - Ensure the matrix is square.
   - Check whether GPU memory is sufficient.

3. **Performance issues**
   - For large matrices, skipping CPU verification is recommended (`--no-verify`).
   - Tune the convergence tolerance to balance accuracy and speed.
   - Monitor GPU memory usage.

### Debug Options

```bash
# Detailed output
./build/pagerank matrix.mtx --verbose

# Increase the iteration count
./build/pagerank matrix.mtx -i 200

# Relax the convergence requirement
./build/pagerank matrix.mtx -t 1e-4
```

## Contributing

Issues and pull requests are welcome to improve this implementation.

## License

This project follows the same license as the main project.
