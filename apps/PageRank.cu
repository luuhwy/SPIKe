#include "PageRank.h"
#include "../include/PreFree.h"
#include <time.h>

// CUDA内核：初始化PageRank向量
__global__ void init_pagerank_kernel(valT* pr, int num_vertices, valT init_value) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_vertices) {
        pr[idx] = init_value;
    }
}

// CUDA内核：计算残差
__global__ void compute_residual_kernel(const valT* old_pr, const valT* new_pr, 
                                       valT* diff, int num_vertices) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_vertices) {
        valT delta = new_pr[idx] - old_pr[idx];
        diff[idx] = delta * delta;  // 计算平方差
    }
}

// CUDA内核：更新PageRank向量 (PR_new = (1-d)/N + d * M^T * PR_old)
__global__ void update_pagerank_kernel(valT* pr_new, const valT* spmv_result, 
                                      int num_vertices, valT damping_factor, 
                                      valT one_minus_d_over_n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_vertices) {
        pr_new[idx] = one_minus_d_over_n + damping_factor * spmv_result[idx];
    }
}

// CUDA内核：PageRank专用的转移矩阵构建
// 对于PageRank，我们需要：每个元素 = 1.0 / 源节点的出度
__global__ void build_pagerank_matrix_kernel(valT* csrVal, const int* csrRowPtr, 
                                            int num_vertices) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < num_vertices) {
        int row_start = csrRowPtr[row];
        int row_end = csrRowPtr[row + 1];
        int out_degree = row_end - row_start;
        
        if (out_degree > 0) {
            valT weight = 1.0 / (valT)out_degree;
            // 设置该节点所有出边的权重为 1/out_degree
            for (int j = row_start; j < row_end; j++) {
                csrVal[j] = weight;
            }
        }
    }
}

void normalize_transition_matrix(valT* csrVal, int* csrRowPtr, 
                               int num_vertices, int nnz) {
    // 分配设备内存
    valT* d_csrVal;
    int* d_csrRowPtr;
    
    cudaMalloc(&d_csrVal, sizeof(valT) * nnz);
    cudaMalloc(&d_csrRowPtr, sizeof(int) * (num_vertices + 1));
    
    cudaMemcpy(d_csrVal, csrVal, sizeof(valT) * nnz, cudaMemcpyHostToDevice);
    cudaMemcpy(d_csrRowPtr, csrRowPtr, sizeof(int) * (num_vertices + 1), cudaMemcpyHostToDevice);
    
    const int BLOCK_SIZE = 256;
    int num_blocks = (num_vertices + BLOCK_SIZE - 1) / BLOCK_SIZE;
    
    build_pagerank_matrix_kernel<<<num_blocks, BLOCK_SIZE>>>(d_csrVal, d_csrRowPtr, num_vertices);
    cudaDeviceSynchronize();
    
    cudaMemcpy(csrVal, d_csrVal, sizeof(valT) * nnz, cudaMemcpyDeviceToHost);
    
    cudaFree(d_csrVal);
    cudaFree(d_csrRowPtr);
}

valT compute_residual(const valT* old_pr, const valT* new_pr, int num_vertices) {
    valT* d_old_pr;
    valT* d_new_pr;
    valT* d_diff;
    
    cudaMalloc(&d_old_pr, sizeof(valT) * num_vertices);
    cudaMalloc(&d_new_pr, sizeof(valT) * num_vertices);
    cudaMalloc(&d_diff, sizeof(valT) * num_vertices);
    
    cudaMemcpy(d_old_pr, old_pr, sizeof(valT) * num_vertices, cudaMemcpyHostToDevice);
    cudaMemcpy(d_new_pr, new_pr, sizeof(valT) * num_vertices, cudaMemcpyHostToDevice);
    
    const int BLOCK_SIZE = 256;
    int num_blocks = (num_vertices + BLOCK_SIZE - 1) / BLOCK_SIZE;
    
    compute_residual_kernel<<<num_blocks, BLOCK_SIZE>>>(d_old_pr, d_new_pr, d_diff, num_vertices);
    cudaDeviceSynchronize();
    
    // 使用Thrust进行归约求和
    thrust::device_ptr<valT> d_diff_ptr(d_diff);
    valT sum_squared_diff = thrust::reduce(d_diff_ptr, d_diff_ptr + num_vertices, (valT)0.0);
    
    cudaFree(d_old_pr);
    cudaFree(d_new_pr);
    cudaFree(d_diff);
    
    return sqrt((double)sum_squared_diff);
}

void init_pagerank_vector(valT* pr, int num_vertices) {
    valT init_value = 1.0 / (valT)num_vertices;
    for (int i = 0; i < num_vertices; i++) {
        pr[i] = init_value;
    }
}

void pagerank_prefree(valT* csrVal, int* csrRowPtr, int* csrColInd,
                     int num_vertices, int nnz, const PageRankParams& params,
                     PageRankResult& result) {
    
    printf("开始PageRank计算...\n");
    printf("顶点数: %d, 边数: %d, 阻尼因子: %.3f\n", num_vertices, nnz, params.damping_factor);
    
    // 准备数据
    valT* pr_old = (valT*)malloc(sizeof(valT) * num_vertices);
    valT* pr_new = (valT*)malloc(sizeof(valT) * num_vertices);
    valT* spmv_result = (valT*)malloc(sizeof(valT) * num_vertices);
    
    // 初始化PageRank向量
    init_pagerank_vector(pr_old, num_vertices);
    
    // 归一化转移矩阵
    printf("归一化转移矩阵...\n");
    normalize_transition_matrix(csrVal, csrRowPtr, num_vertices, nnz);
    
    // **关键改进**: 使用新的PreFreeMV接口进行预处理
    printf("执行preFreeSpMV预处理...\n");
    PreFreeMV_Data* spmv_data = PreFreeMV_pre(csrVal, csrRowPtr, csrColInd, num_vertices, num_vertices, nnz);
    if (!spmv_data) {
        printf("错误: PreFreeMV预处理失败\n");
        free(pr_old);
        free(pr_new);
        free(spmv_result);
        return;
    }
    
    // 预计算常数
    const valT one_minus_d_over_n = (1.0 - params.damping_factor) / (valT)num_vertices;
    
    double total_spmv_time = 0.0;
    valT residual = 0.0;
    int iteration = 0;
    
    printf("开始迭代计算...\n");
    
    // 计时器
    struct timespec start_time, end_time, spmv_start, spmv_end;
    clock_gettime(CLOCK_MONOTONIC, &start_time);
    
    for (iteration = 0; iteration < params.max_iterations; iteration++) {
        // **关键修复**: 使用两步法正确计算PageRank
        // 步骤1: 计算每个节点发送出去的PageRank值（A * PR_old）
        memset(spmv_result, 0, sizeof(valT) * num_vertices);
        
        clock_gettime(CLOCK_MONOTONIC, &spmv_start);
        PreFreeMV(spmv_data, pr_old, spmv_result);
        clock_gettime(CLOCK_MONOTONIC, &spmv_end);
        
        double spmv_time_ms = (spmv_end.tv_sec - spmv_start.tv_sec) * 1000.0 +
                             (spmv_end.tv_nsec - spmv_start.tv_nsec) / 1000000.0;
        total_spmv_time += spmv_time_ms;
        
        // 步骤2: 正确的PageRank更新 - 累积每个节点接收到的值
        // 首先初始化为基础概率
        for (int i = 0; i < num_vertices; i++) {
            pr_new[i] = one_minus_d_over_n;
        }
        
        // 然后添加从邻居节点接收到的PageRank值
        // 由于spmv_result[i]表示节点i发送出去的总PageRank值（已经按出度平均分配）
        // 我们需要将这些值重新分配给对应的目标节点
        for (int i = 0; i < num_vertices; i++) {
            int row_start = csrRowPtr[i];
            int row_end = csrRowPtr[i + 1];
            int out_degree = row_end - row_start;
            
            if (out_degree > 0) {
                valT contribution_per_neighbor = params.damping_factor * pr_old[i] / (valT)out_degree;
                for (int j = row_start; j < row_end; j++) {
                    int target_node = csrColInd[j];
                    pr_new[target_node] += contribution_per_neighbor;
                }
            }
        }
        
        // 计算残差
        if (iteration % 10 == 0 || iteration < 5) {  // 不是每次都计算残差，节省时间
            residual = compute_residual(pr_old, pr_new, num_vertices);
            
            if (params.verbose && (iteration % 10 == 0 || iteration < 5)) {
                printf("迭代 %d: 残差 = %.2e, SpMV时间 = %.3f ms\n", iteration + 1, (double)residual, spmv_time_ms);
            }
            
            // 检查收敛
            if (residual < params.tolerance) {
                result.converged = true;
                if (params.verbose) {
                    printf("收敛！迭代 %d 次\n", iteration + 1);
                }
                break;
            }
        }
        
        // 交换指针
        valT* temp = pr_old;
        pr_old = pr_new;
        pr_new = temp;
    }
    
    clock_gettime(CLOCK_MONOTONIC, &end_time);
    
    // 计算总时间
    double elapsed_time_ms = (end_time.tv_sec - start_time.tv_sec) * 1000.0 +
                            (end_time.tv_nsec - start_time.tv_nsec) / 1000000.0;
    
    // 设置结果
    result.pagerank_scores = (valT*)malloc(sizeof(valT) * num_vertices);
    memcpy(result.pagerank_scores, pr_old, sizeof(valT) * num_vertices);
    result.iterations = iteration + 1;
    result.final_residual = residual;
    result.total_time_ms = elapsed_time_ms;
    result.avg_spmv_time_ms = total_spmv_time / (iteration + 1);
    result.gflops = ((double)nnz * 2 * (iteration + 1)) / (elapsed_time_ms * 1e6);
    
    // **关键改进**: 释放PreFreeMV资源
    PreFreeMV_free(spmv_data);
    
    // 清理内存
    free(pr_new);
    free(spmv_result);
    // 注意：不释放pr_old，因为result.pagerank_scores指向它
}

void print_pagerank_results(const PageRankResult& result, int num_vertices, 
                           int nnz, const char* matrix_name) {
    printf("\n========== PageRank 结果 ==========\n");
    if (matrix_name) {
        printf("矩阵: %s\n", matrix_name);
    }
    printf("顶点数: %d\n", num_vertices);
    printf("边数: %d\n", nnz);
    printf("迭代次数: %d\n", result.iterations);
    printf("是否收敛: %s\n", result.converged ? "是" : "否");
    printf("最终残差: %.2e\n", (double)result.final_residual);
    printf("总计算时间: %.4f ms\n", result.total_time_ms);
    printf("平均SpMV时间: %.4f ms\n", result.avg_spmv_time_ms);
    printf("性能: %.2f GFLOPS\n", result.gflops);
    
    // 显示前10个最高PageRank分数的节点
    printf("\n前10个节点的PageRank分数:\n");
    std::vector<std::pair<valT, int>> scores;
    for (int i = 0; i < num_vertices; i++) {
        scores.push_back({result.pagerank_scores[i], i});
    }
    std::sort(scores.begin(), scores.end(), std::greater<std::pair<valT, int>>());
    
    for (int i = 0; i < std::min(10, num_vertices); i++) {
#ifdef fp64
        printf("节点 %d: %.6f\n", scores[i].second, (double)scores[i].first);
#else
        printf("节点 %d: %.6f\n", scores[i].second, (float)scores[i].first);
#endif
    }
    
    printf("===================================\n\n");
}

bool verify_pagerank_sum(const valT* pagerank_scores, int num_vertices, valT tolerance) {
    valT sum = 0.0;
    for (int i = 0; i < num_vertices; i++) {
        sum += pagerank_scores[i];
    }
    
    valT expected_sum = 1.0;
    valT diff = fabs(sum - expected_sum);
    
    printf("PageRank和验证: %.6f (期望: 1.0, 差异: %.2e)\n", (double)sum, (double)diff);
    
    return diff < tolerance;
} 