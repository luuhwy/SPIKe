#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

WAIT_SECONDS="${H100_WAIT_SECONDS:-3600}"
POLL_SECONDS="${H100_POLL_SECONDS:-300}"
LOG_DIR="$PROJECT_ROOT/h100_perf"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/validation_$(date +%Y%m%d_%H%M%S).log"

log() {
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"
}

run_logged() {
  log "RUN: $*"
  "$@"
}

setup_cuda_path() {
  if command -v nvcc >/dev/null 2>&1; then
    return
  fi

  for cuda_dir in /usr/local/cuda /usr/local/cuda-*; do
    if [ -x "$cuda_dir/bin/nvcc" ]; then
      export CUDA_HOME="$cuda_dir"
      export PATH="$cuda_dir/bin:$PATH"
      export LD_LIBRARY_PATH="$cuda_dir/lib64:${LD_LIBRARY_PATH:-}"
      return
    fi
  done
}

ensure_python_deps() {
  if python3 - <<'PY'
for module in ("jinja2", "yaml", "numpy"):
    __import__(module)
PY
  then
    log "Python dependencies already available"
    return
  fi

  log "Preparing local virtualenv at $PROJECT_ROOT/.venv"
  python3 -m venv "$PROJECT_ROOT/.venv"
  # shellcheck disable=SC1091
  source "$PROJECT_ROOT/.venv/bin/activate"
  python -m pip install --upgrade pip
  python -m pip install jinja2 pyyaml numpy
}

pick_idle_gpu() {
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    if command -v hy-smi >/dev/null 2>&1; then
      hy-smi >&2
    fi
    log "nvidia-smi is required for automatic CUDA_VISIBLE_DEVICES selection" >&2
    return 1
  fi

  local deadline
  deadline=$((SECONDS + WAIT_SECONDS))

  while [ "$SECONDS" -le "$deadline" ]; do
    nvidia-smi >&2
    local gpu
    gpu="$(
      nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits \
        | awk -F, '
            {
              idx=$1; mem=$2; util=$3
              gsub(/ /, "", idx); gsub(/ /, "", mem); gsub(/ /, "", util)
              if (mem <= 1024 && util <= 10) {
                print idx
                exit
              }
            }'
    )"

    if [ -n "$gpu" ]; then
      echo "$gpu"
      return
    fi

    log "No idle GPU found; retrying in ${POLL_SECONDS}s" >&2
    sleep "$POLL_SECONDS"
  done

  log "No idle GPU found within ${WAIT_SECONDS}s" >&2
  return 1
}

check_datasets() {
  for matrix in \
    data/mtx/circuit5M/circuit5M.mtx \
    data/mtx/cfd2/cfd2.mtx \
    data/mtx/it-2004/it-2004.mtx \
    data/mtx/bcsstk39/bcsstk39.mtx \
    data/mtx/arabic-2005/arabic-2005.mtx \
    data/mtx/uk-2002/uk-2002.mtx
  do
    test -f "$matrix"
    log "Dataset: $matrix"
    grep -m1 -v '^%' "$matrix"
  done
}

build_current_source() {
  rm -rf build
  mkdir -p build
  (
    cd build
    run_logged cmake ..
    run_logged make -j"$(nproc)"
  )
}

run_examples() {
  run_logged ./build/cuda_perftest data/mtx/circuit5M/circuit5M.mtx
  run_logged ./build/cuda_perftest data/mtx/cfd2/cfd2.mtx
  run_logged ./build/cuda_perftest data/mtx/it-2004/it-2004.mtx
  run_logged ./build/cuda_perftest data/mtx/bcsstk39/bcsstk39.mtx
  run_logged ./build/cuda_perftest data/mtx/arabic-2005/arabic-2005.mtx
  run_logged ./build/cuda_perftest data/mtx/uk-2002/uk-2002.mtx
}

verify_codegen() {
  run_logged bash check_codegen_setup.sh
  run_logged bash code_generation.sh

  test -f src/spmv_kernel/SPIKeSpMV_gen.cu
  test -f scripts/profiling_results.json
  log "Code generation outputs exist"

  run_logged bash clean_code_generation.sh

  test ! -f src/spmv_kernel/SPIKeSpMV_gen.cu
  test ! -f scripts/profiling_results.json
  if find src/spmv_kernel -maxdepth 1 -name 'SPIKeSpMV_test_*.cu' | grep -q .; then
    log "Temporary generated test files still exist"
    return 1
  fi
  log "Code generation outputs cleaned"
}

main() {
  exec > >(tee "$LOG_FILE") 2>&1
  log "Validation log: $LOG_FILE"
  log "Project root: $PROJECT_ROOT"

  setup_cuda_path
  command -v nvcc
  nvcc --version | head -n 4

  ensure_python_deps
  check_datasets
  run_logged bash clean_code_generation.sh

  local gpu
  gpu="$(pick_idle_gpu)"
  export CUDA_VISIBLE_DEVICES="$gpu"
  log "Using CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"

  build_current_source
  run_examples
  verify_codegen

  log "VALIDATION PASSED"
}

main "$@"
