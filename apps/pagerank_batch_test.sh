#!/bin/bash

# 基于preFreeSpMV的PageRank批量测试脚本
# 测试32个稀疏矩阵并将结果保存为CSV

# 设置基本路径
BASE_PATH="../../../preFree/data/mtx"
BENCHMARK_CMD="./build/pagerank"
OUTPUT_CSV="pagerank_prefreemv_results.csv"

# 32个稀疏矩阵列表
MATRICES=(
    "europe_osm"
    "road_central" 
    "road_usa"
    "roadNet-CA"
    "italy_osm"
    "asia_osm"
    "web-Google"
    "web-Stanford"
    "webbase-2001"
    "uk-2002"
    "indochina-2004"
    "arabic-2005"
    "in-2004"
    "web-BerkStan"
    "Stanford"
    "sk-2005"
    "it-2004"
    "uk-2005"
    "wb-edu"
    "web-NotreDame"
    "hollywood-2009"
    "soc-sign-epinions"
    "wiki-Talk"
    "amazon-2008"
    "amazon0505"
    "coAuthorsDBLP"
    "cit-Patents"
    "patents"
    "dblp-2010"
    "rgg_n_2_24_s0"
    "delaunay_n23"
    "as-Skitter"
)

# 创建CSV文件头
echo "矩阵名称,总计算时间(ms),迭代次数" > $OUTPUT_CSV

# 创建临时文件用于存储输出
TEMP_OUTPUT="temp_pagerank_output.txt"

echo "========================================"
echo "    基于preFreeSpMV的PageRank批量测试    "
echo "========================================"
echo "总共需要测试 ${#MATRICES[@]} 个矩阵"
echo "结果将保存到: $OUTPUT_CSV"
echo "----------------------------------------"

# 循环测试每个矩阵
for i in "${!MATRICES[@]}"; do
    matrix_name="${MATRICES[$i]}"
    matrix_path="$BASE_PATH/$matrix_name/$matrix_name.mtx"
    
    echo "[$((i+1))/${#MATRICES[@]}] 正在测试: $matrix_name"
    
    # 检查矩阵文件是否存在
    if [ ! -f "$matrix_path" ]; then
        echo "  警告: 矩阵文件不存在: $matrix_path"
        echo "$matrix_name,文件不存在,N/A" >> $OUTPUT_CSV
        continue
    fi
    
    # 运行基准测试
    echo "  执行命令: yhrun -G 1 -p h100x $BENCHMARK_CMD $matrix_path"
    
    # 运行测试并捕获输出
    yhrun -G 1 -p h100x $BENCHMARK_CMD $matrix_path > $TEMP_OUTPUT 2>&1
    
    # 检查命令是否成功执行
    if [ $? -ne 0 ]; then
        echo "  错误: 测试失败"
        echo "$matrix_name,测试失败,N/A" >> $OUTPUT_CSV
        continue
    fi
    
    # 从输出中提取总计算时间和迭代次数
    # 查找 "总计算时间: XX.XX ms" 行
    total_time_line=$(grep "总计算时间:" $TEMP_OUTPUT)
    # 查找 "迭代次数: XX" 行  
    iterations_line=$(grep "迭代次数:" $TEMP_OUTPUT)
    
    if [ -z "$total_time_line" ] || [ -z "$iterations_line" ]; then
        echo "  错误: 无法解析输出结果"
        echo "  调试信息:"
        echo "  总时间行: $total_time_line"
        echo "  迭代行: $iterations_line"
        echo "$matrix_name,解析失败,N/A" >> $OUTPUT_CSV
        continue
    fi
    
    # 提取总计算时间 (例如: "总计算时间: 65.3011 ms")
    total_time=$(echo "$total_time_line" | sed -n 's/.*总计算时间: *\([0-9.]*\) ms.*/\1/p')
    
    # 提取迭代次数 (例如: "迭代次数: 41")
    iterations=$(echo "$iterations_line" | sed -n 's/.*迭代次数: *\([0-9]*\).*/\1/p')
    
    # 验证提取的数据
    if [ -z "$total_time" ] || [ -z "$iterations" ]; then
        echo "  错误: 无法提取时间或迭代次数"
        echo "  调试信息:"
        echo "  提取的时间: '$total_time'"
        echo "  提取的迭代: '$iterations'"
        echo "  原始时间行: $total_time_line"
        echo "  原始迭代行: $iterations_line"
        echo "$matrix_name,数据提取失败,N/A" >> $OUTPUT_CSV
        continue
    fi
    
    # 将结果写入CSV
    echo "$matrix_name,$total_time,$iterations" >> $OUTPUT_CSV
    
    echo "  ✓ 完成: 总时间=${total_time}ms, 迭代次数=${iterations}"
    
    # 显示额外性能信息（可选）
    gflops_line=$(grep "性能:" $TEMP_OUTPUT)
    if [ ! -z "$gflops_line" ]; then
        gflops=$(echo "$gflops_line" | sed -n 's/.*性能: *\([0-9.]*\) GFLOPS.*/\1/p')
        if [ ! -z "$gflops" ]; then
            echo "    性能: ${gflops} GFLOPS"
        fi
    fi
    
    echo ""
done

# 清理临时文件
rm -f $TEMP_OUTPUT

echo "========================================"
echo "批量测试完成！"
echo "结果已保存到: $OUTPUT_CSV"
echo ""
echo "CSV文件内容预览:"
echo "----------------------------------------"
head -10 $OUTPUT_CSV
echo "----------------------------------------"

# 统计测试结果
total_tests=${#MATRICES[@]}
successful_tests=$(grep -v "文件不存在\|测试失败\|解析失败\|数据提取失败" $OUTPUT_CSV | wc -l)
successful_tests=$((successful_tests - 1)) # 减去表头

echo "测试统计:"
echo "  总计: $total_tests 个矩阵"
echo "  成功: $successful_tests 个"
echo "  失败: $((total_tests - successful_tests)) 个"
echo ""
echo "详细结果请查看: $OUTPUT_CSV"
echo "========================================"