# SPIKe

SPIKe is a CUDA-based SpMV kernel generator that combines lightweight online adaptation with optional offline auto-tuning to produce low-overhead, domain-specialized kernels for sparse iterative workloads.


## Overview

The project provides:

- CUDA SpMV kernels and benchmark paths for comparing SPIKe with cuSPARSE, CUSP,
  LightSpMV, Merge-SpMV, CSR-Adaptive, and CSR5.
- A `cuda_perftest` executable for correctness and performance checks.
- A code generation workflow for profiling kernel variants and generating an optimized
  `SPIKeSpMV_gen.cu`.
- Utility scripts for downloading sample SuiteSparse matrices.

## Requirements

- Linux
- NVIDIA CUDA Toolkit
- CMake 3.17+
- C++ compiler with C++11 support
- Python 3
- Python packages for code generation.

Create and activate a project-local virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install jinja2 pyyaml numpy
```

When returning to the project later, activate the environment again before running the
code generation scripts:

```bash
source .venv/bin/activate
python -c "import jinja2, yaml, numpy; print('deps ok')"
```

## Data

The configured sample set uses these SuiteSparse Matrix Collection datasets:

```text
data/mtx/circuit5M/circuit5M.mtx
data/mtx/cfd2/cfd2.mtx
data/mtx/it-2004/it-2004.mtx
data/mtx/bcsstk39/bcsstk39.mtx
data/mtx/arabic-2005/arabic-2005.mtx
data/mtx/uk-2002/uk-2002.mtx
```

To prepare the configured sample data:

```bash
cd data
bash prepare_sample_dataset.sh
cd ..
```

The current sample URL list contains:

```text
https://suitesparse-collection-website.herokuapp.com/MM/Freescale/circuit5M.tar.gz
https://suitesparse-collection-website.herokuapp.com/MM/Rothberg/cfd2.tar.gz
https://suitesparse-collection-website.herokuapp.com/MM/LAW/it-2004.tar.gz
https://suitesparse-collection-website.herokuapp.com/MM/Boeing/bcsstk39.tar.gz
https://suitesparse-collection-website.herokuapp.com/MM/LAW/arabic-2005.tar.gz
https://suitesparse-collection-website.herokuapp.com/MM/LAW/uk-2002.tar.gz
```

## Build

Build the current source directly:

```bash
mkdir -p build
cd build
cmake ..
make -j
cd ..
```

This produces:

```text
build/cuda_perftest
build/statistic
```

## Run Examples

Run `cuda_perftest` on the sample matrices:

```bash
./build/cuda_perftest data/mtx/circuit5M/circuit5M.mtx
```

Verified result summary:

| Matrix | Rows | Cols | Nonzeros | Result |
| --- | ---: | ---: | ---: | --- |
| `circuit5M` | 5558326 | 5558326 | 59524291 | Passed |

Observed performance from the verified run:

| Matrix | SPIKe | cuSPARSE | Correctness |
| --- | ---: | ---: | --- |
| `circuit5M` | 0.3184 ms | 0.3757 ms | All values matched |

## Code Generation

Check that the code generation environment is ready:

```bash
source .venv/bin/activate
bash check_codegen_setup.sh
```

Generate and build the tuned kernel:

```bash
source .venv/bin/activate
bash code_generation.sh
```

The generation step writes:

```text
src/spmv_kernel/SPIKeSpMV_gen.cu
scripts/profiling_results.json
```

Verified code generation result:

```text
Best configuration: code=1, P_NNZ=4
Average speedup: 1.120x
Generated optimized code: src/spmv_kernel/SPIKeSpMV_gen.cu
Saved profiling results: scripts/profiling_results.json
Auto-tuning completed successfully
```

Clean generated files and restore the normal source build mode:

```bash
bash clean_code_generation.sh
```

The cleanup step removes generated CUDA/profiling files and restores `CMakeLists.txt`
to build the source kernels directly.

## Project Layout

```text
src/spmv_kernel/      CUDA SpMV kernels
include/              Public headers
test/                 Performance and statistic entry points
utilities/            Matrix Market utilities
scripts/              Auto-tuning and code generation scripts
data/                 Dataset download and extraction scripts
```
