#!/bin/bash

# 基于preFreeSpMV的高性能PageRank测试脚本

set -e  # 出错时退出

echo "========================================="
echo "  基于preFreeSpMV的高性能PageRank测试   "
echo "========================================="
echo

# 检查是否编译了PageRank可执行文件
if [ ! -f "./build/pagerank" ]; then
    echo "错误: 未找到pagerank可执行文件"
    echo "请先运行以下命令编译项目:"
    echo "  mkdir -p build"
    echo "  cd build"
    echo "  cmake .."
    echo "  make -j\$(nproc)"
    echo
    exit 1
fi

# 检查是否提供了矩阵文件
if [ $# -eq 0 ]; then
    echo "使用方法: $0 <矩阵文件.mtx> [选项]"
    echo
    echo "示例:"
    echo "  $0 data/matrix.mtx"
    echo "  $0 data/matrix.mtx -d 0.9 -t 1e-8"
    echo "  $0 data/matrix.mtx --verbose"
    echo
    echo "选项:"
    echo "  -d, --damping <value>     阻尼因子 (默认: 0.85)"
    echo "  -t, --tolerance <value>   收敛容差 (默认: 1e-6)"
    echo "  -i, --iterations <value>  最大迭代次数 (默认: 100)"
    echo "  -v, --verbose            显示详细输出"
    echo "  -q, --quiet              安静模式"
    echo "  --no-verify              跳过CPU验证"
    echo
    exit 1
fi

MATRIX_FILE="$1"
shift  # 移除第一个参数，剩下的传给pagerank程序

# 检查矩阵文件是否存在
if [ ! -f "$MATRIX_FILE" ]; then
    echo "错误: 矩阵文件 '$MATRIX_FILE' 不存在"
    echo
    echo "请确保矩阵文件路径正确，或者从以下位置获取测试矩阵:"
    echo "  - SuiteSparse Matrix Collection: https://sparse.tamu.edu"
    echo "  - SNAP数据集: https://snap.stanford.edu/data/"
    echo
    exit 1
fi

echo "矩阵文件: $MATRIX_FILE"
echo "文件大小: $(du -h "$MATRIX_FILE" | cut -f1)"
echo

# 显示GPU信息
echo "GPU信息:"
if command -v nvidia-smi &> /dev/null; then
    nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader,nounits | head -1 | awk -F', ' '{printf "  设备: %s\n  显存: %.1f GB (空闲: %.1f GB)\n", $1, $2/1024, $3/1024}'
else
    echo "  无法获取GPU信息 (nvidia-smi不可用)"
fi
echo

# 运行PageRank
echo "开始PageRank计算..."
echo "命令: ./build/pagerank \"$MATRIX_FILE\" $@"
echo

# 记录开始时间
start_time=$(date +%s.%N)

# 运行PageRank程序
yhrun -G 1 -p h100x ./build/pagerank "$MATRIX_FILE" "$@"

# 记录结束时间
end_time=$(date +%s.%N)
total_time=$(echo "$end_time - $start_time" | bc -l)

echo
echo "========================================="
echo "            测试完成                    "
echo "========================================="
printf "总运行时间: %.2f 秒\n" "$total_time"
echo

# 显示内存使用情况
if command -v nvidia-smi &> /dev/null; then
    echo "当前GPU内存使用:"
    nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader,nounits | head -1 | awk -F', ' '{printf "  已用: %.1f GB, 空闲: %.1f GB\n", $1/1024, $2/1024}'
fi

echo
echo "测试完成！如需更多选项，请运行: ./build/pagerank --help" 