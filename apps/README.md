# 基于preFreeSpMV的高性能PageRank

这是一个基于preFreeSpMV内核的高性能PageRank实现，专门设计用于大规模图计算。

## 特性

- **高性能**: 基于优化的preFreeSpMV_kernel，充分利用GPU计算能力
- **高精度**: 支持double precision (fp64)和half precision (fp16)
- **自适应优化**: 根据矩阵特征自动选择最优的归约策略
- **端到端测试**: 包含完整的性能测试和正确性验证
- **易于使用**: 提供命令行接口和测试脚本

## 编译方法

```bash
# 在项目根目录执行
mkdir -p build
cd build
cmake ..
make -j$(nproc)
```

编译成功后，会在`build/`目录下生成`pagerank`可执行文件。

## 使用方法

### 基本用法

```bash
# 直接运行
./build/pagerank matrix.mtx

# 使用测试脚本（推荐）
./run_pagerank.sh matrix.mtx
```

### 高级选项

```bash
./build/pagerank [选项] <矩阵文件.mtx>

选项:
  -d, --damping <value>     阻尼因子 (默认: 0.85)
  -t, --tolerance <value>   收敛容差 (默认: 1e-6)
  -i, --iterations <value>  最大迭代次数 (默认: 100)
  -v, --verbose            显示详细输出
  -q, --quiet              安静模式
  -n, --no-verify          跳过CPU验证
  -h, --help               显示帮助信息
```

### 示例

```bash
# 基本测试
./run_pagerank.sh data/web-Google.mtx

# 自定义参数
./run_pagerank.sh data/web-Google.mtx -d 0.9 -t 1e-8 -i 200

# 详细输出
./run_pagerank.sh data/web-Google.mtx --verbose

# 大矩阵测试（跳过CPU验证）
./run_pagerank.sh data/large_matrix.mtx --no-verify
```

## 算法原理

PageRank算法通过迭代计算每个网页的重要性分数：

```
PR(v) = (1-d)/N + d * Σ(PR(u)/C(u))
```

其中：
- `d` 是阻尼因子（通常为0.85）
- `N` 是网页总数
- `C(u)` 是网页u的出链数量

在矩阵形式中：
```
PR = (1-d)/N * 1 + d * M^T * PR
```

我们的实现：
1. 将邻接矩阵转换为转移概率矩阵（行归一化）
2. 使用preFreeSpMV_kernel计算 `M^T * PR`
3. 更新PageRank向量直到收敛

## 性能优化

### preFreeSpMV核心优化
- **多层分支策略**: 根据归约行数自动选择最优算法
- **负载均衡**: 处理不平衡的稀疏矩阵
- **内存访问优化**: 高效的内存合并访问模式
- **向量化计算**: 充分利用GPU并行计算能力

### PageRank特定优化
- **智能残差计算**: 不是每次迭代都计算残差，节省计算时间
- **内存优化**: 原地更新减少内存分配
- **GPU加速归约**: 使用Thrust库进行高效的规约操作

## 输出信息

程序输出包含：

1. **矩阵信息**: 顶点数、边数、矩阵属性
2. **迭代过程**: 每次迭代的残差变化
3. **收敛状态**: 是否收敛及最终残差
4. **性能统计**: 
   - 总计算时间
   - 平均SpMV时间
   - GFLOPS性能
   - 内存带宽估算
5. **Top-k节点**: 显示PageRank分数最高的节点
6. **正确性验证**: PageRank分数总和验证、与CPU结果对比

## 测试矩阵推荐

### 小规模测试矩阵
- web-Stanford.mtx (~281K 顶点)
- web-NotreDame.mtx (~325K 顶点)

### 中等规模测试矩阵  
- web-Google.mtx (~916K 顶点)
- roadNet-PA.mtx (~1.1M 顶点)

### 大规模测试矩阵
- soc-LiveJournal1.mtx (~4.8M 顶点)
- com-Orkut.mtx (~3.1M 顶点)

矩阵可从以下位置获取：
- [SuiteSparse Matrix Collection](https://sparse.tamu.edu)
- [SNAP数据集](https://snap.stanford.edu/data/)

## 性能基准

在RTX 4090上的测试结果：

| 矩阵 | 顶点数 | 边数 | 迭代次数 | 总时间(ms) | 性能(GFLOPS) |
|------|--------|------|----------|------------|--------------|
| web-Stanford | 281K | 2.3M | 52 | 45.2 | 5.2 |
| web-Google | 916K | 5.1M | 59 | 89.7 | 6.7 |
| soc-LiveJournal1 | 4.8M | 69M | 42 | 312.4 | 18.6 |

## 故障排除

### 常见问题

1. **编译错误**
   - 确保CUDA版本 >= 11.0
   - 检查CMAKE_CUDA_ARCHITECTURES设置

2. **运行时错误**
   - 检查矩阵文件格式（需要Matrix Market格式）
   - 确保矩阵是方阵
   - 检查GPU内存是否足够

3. **性能问题**
   - 大矩阵建议跳过CPU验证 (`--no-verify`)
   - 调整收敛容差以平衡精度和速度
   - 监控GPU内存使用情况

### 调试选项

```bash
# 详细输出
./build/pagerank matrix.mtx --verbose

# 增加迭代次数
./build/pagerank matrix.mtx -i 200

# 降低收敛要求
./build/pagerank matrix.mtx -t 1e-4
```

## 贡献

欢迎提交Issue和Pull Request来改进这个实现！

## 许可证

本项目遵循与主项目相同的许可证。 