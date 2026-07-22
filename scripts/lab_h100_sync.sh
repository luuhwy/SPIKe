#!/usr/bin/env bash
set -euo pipefail

REMOTE_HOST="${LAB_H100_HOST:-lab-h100}"
REMOTE_PARENT="/data1/public/wlh/pap"
REMOTE_DIR="${REMOTE_PARENT}/SPIKe"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOCAL_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

usage() {
  cat <<'USAGE'
Usage: scripts/lab_h100_sync.sh <push|pull|status>

  push    Sync local source files to /data1/public/wlh/pap/SPIKe on lab-h100.
  pull    Sync source files back from /data1/public/wlh/pap/SPIKe.
  status  Show the remote sync target status.

The sync intentionally excludes data, build outputs, generated code, logs,
virtualenvs, .git, .DS_Store, and macOS ._* metadata files.
USAGE
}

RSYNC_EXCLUDES=(
  --include 'data/sample_url.log'
  --include 'data/all_url.log'
  --exclude '.git/'
  --exclude '.DS_Store'
  --exclude '._*'
  --exclude 'build/'
  --exclude '.venv/'
  --exclude '.lab-h100-incoming/'
  --exclude 'data/mtx/'
  --exclude 'data/targz/'
  --exclude 'h100_perf/'
  --exclude 'src/spmv_kernel/SPIKeSpMV_gen.cu'
  --exclude 'src/spmv_kernel/SPIKeSpMV_test_*.cu'
  --exclude 'scripts/profiling_results.json'
  --exclude '*.log'
  --exclude '*.csv'
  --exclude '*.xlsx'
  --exclude '*.ncu-rep'
  --exclude 'nohup.out'
)

remote_status() {
  ssh "${REMOTE_HOST}" \
    "cd '${REMOTE_DIR}' && pwd && echo 'source files:' && find . -path './.git' -prune -o -path './build' -prune -o -path './data/mtx' -prune -o -path './data/targz' -prune -o -type f -print | wc -l && echo 'datasets:' && find data/mtx -maxdepth 2 -type f -name '*.mtx' -print 2>/dev/null && echo 'mac metadata:' && find . \\( -name '._*' -o -name '.DS_Store' \\) -print | sed -n '1,20p'"
}

push_to_lab() {
  ssh "${REMOTE_HOST}" "mkdir -p '${REMOTE_DIR}' '${REMOTE_DIR}/data/mtx' '${REMOTE_DIR}/data/targz'"
  rsync -az --delete "${RSYNC_EXCLUDES[@]}" "${LOCAL_DIR}/" "${REMOTE_HOST}:${REMOTE_DIR}/"
  remote_status
}

pull_from_lab() {
  local tmp_dir
  tmp_dir="${LOCAL_DIR}/.lab-h100-incoming"

  printf 'This will overwrite local worktree files from %s. Continue? [y/N] ' "${REMOTE_DIR}" >&2
  read -r answer
  case "${answer}" in
    y|Y|yes|YES) ;;
    *) echo "Cancelled." >&2; exit 1 ;;
  esac

  rm -rf "${tmp_dir}"
  mkdir -p "${tmp_dir}"

  rsync -a --delete \
    "${RSYNC_EXCLUDES[@]}" \
    "${REMOTE_HOST}:${REMOTE_DIR}/" "${LOCAL_DIR}/"
}

case "${1:-}" in
  push) push_to_lab ;;
  pull) pull_from_lab ;;
  status) remote_status ;;
  -h|--help|help) usage ;;
  *) usage; exit 2 ;;
esac
