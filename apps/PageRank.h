#pragma once
#include "../include/common.h"

// PageRank参数结构体
struct PageRankParams {
    valT damping_factor;      // 阻尼因子，通常为0.85
    valT tolerance;           // 收敛容差
    int max_iterations;       // 最大迭代次数
    bool verbose;            // 是否输出详细信息
    
    PageRankParams() : 
        damping_factor(0.85), 
        tolerance(1e-6), 
        max_iterations(100), 
        verbose(true) {}
};

// PageRank结果结构体
struct PageRankResult {
    valT* pagerank_scores;    // PageRank分数
    int iterations;           // 实际迭代次数
    valT final_residual;      // 最终残差
    double total_time_ms;     // 总时间（毫秒）
    double avg_spmv_time_ms;  // 平均SpMV时间（毫秒）
    double gflops;           // GFLOPS
    bool converged;          // 是否收敛
    
    PageRankResult() : 
        pagerank_scores(nullptr), 
        iterations(0), 
        final_residual(0.0), 
        total_time_ms(0.0), 
        avg_spmv_time_ms(0.0),
        gflops(0.0),
        converged(false) {}
};

// 主要的PageRank函数接口
void pagerank_prefree(
    valT* csrVal,           // CSR值数组
    int* csrRowPtr,         // CSR行指针
    int* csrColInd,         // CSR列索引
    int num_vertices,       // 顶点数量
    int nnz,               // 非零元素数量
    const PageRankParams& params,  // 算法参数
    PageRankResult& result  // 输出结果
);

// 辅助函数
void normalize_transition_matrix(
    valT* csrVal, 
    int* csrRowPtr, 
    int num_vertices, 
    int nnz
);

valT compute_residual(
    const valT* old_pr, 
    const valT* new_pr, 
    int num_vertices
);

void init_pagerank_vector(
    valT* pr, 
    int num_vertices
);

void print_pagerank_results(
    const PageRankResult& result, 
    int num_vertices, 
    int nnz,
    const char* matrix_name = nullptr
);

// 验证PageRank结果的正确性
bool verify_pagerank_sum(
    const valT* pagerank_scores, 
    int num_vertices, 
    valT tolerance = 1e-6
); 