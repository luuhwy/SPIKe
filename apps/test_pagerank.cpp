#include "PageRank.h"
#include "../include/mmio.h"
#include <string.h>
#include <getopt.h>

// 打印使用说明
void print_usage(const char* program_name) {
    printf("使用方法: %s [选项] <矩阵文件.mtx>\n", program_name);
    printf("选项:\n");
    printf("  -d, --damping <value>     阻尼因子 (默认: 0.85)\n");
    printf("  -t, --tolerance <value>   收敛容差 (默认: 1e-6)\n");
    printf("  -i, --iterations <value>  最大迭代次数 (默认: 100)\n");
    printf("  -v, --verbose             显示详细输出\n");
    printf("  -q, --quiet              安静模式，减少输出\n");
    printf("  -h, --help               显示此帮助信息\n");
    printf("\n示例:\n");
    printf("  %s matrix.mtx\n", program_name);
    printf("  %s -d 0.9 -t 1e-8 -i 200 matrix.mtx\n", program_name);
}

// PageRank CPU实现（用于验证）
void pagerank_cpu_reference(valT* csrVal, int* csrRowPtr, int* csrColInd,
                           int num_vertices, int nnz, const PageRankParams& params,
                           valT* result_pr) {
    printf("计算CPU参考结果...\n");
    
    valT* pr_old = (valT*)malloc(sizeof(valT) * num_vertices);
    valT* pr_new = (valT*)malloc(sizeof(valT) * num_vertices);
    
    // 初始化
    init_pagerank_vector(pr_old, num_vertices);
    
    // 归一化矩阵（注意：这会修改原始矩阵）
    for (int i = 0; i < num_vertices; i++) {
        int row_start = csrRowPtr[i];
        int row_end = csrRowPtr[i + 1];
        int row_nnz = row_end - row_start;
        
        if (row_nnz > 0) {
            valT row_sum = 0;
            for (int j = row_start; j < row_end; j++) {
                row_sum += csrVal[j];
            }
            if (row_sum > 0) {
                for (int j = row_start; j < row_end; j++) {
                    csrVal[j] /= row_sum;
                }
            }
        }
    }
    
    const valT one_minus_d_over_n = (1.0 - params.damping_factor) / (valT)num_vertices;
    
    // 迭代计算
    for (int iter = 0; iter < params.max_iterations; iter++) {
        // 计算 M^T * PR_old (即每个节点接收到的PageRank值)
        for (int i = 0; i < num_vertices; i++) {
            pr_new[i] = one_minus_d_over_n;
        }
        
        // 对于每行（源节点）
        for (int i = 0; i < num_vertices; i++) {
            int row_start = csrRowPtr[i];
            int row_end = csrRowPtr[i + 1];
            valT contribution = params.damping_factor * pr_old[i];
            
            // 对于这一行的每个非零元素（目标节点）
            for (int j = row_start; j < row_end; j++) {
                int target = csrColInd[j];
                valT weight = csrVal[j];
                pr_new[target] += contribution * weight;
            }
        }
        
        // 检查收敛（每10次迭代检查一次）
        if (iter % 10 == 0) {
            valT residual = 0;
            for (int i = 0; i < num_vertices; i++) {
                valT diff = pr_new[i] - pr_old[i];
                residual += diff * diff;
            }
            residual = sqrt(residual);
            
            if (residual < params.tolerance) {
#ifdef fp64
                printf("CPU参考实现收敛于迭代 %d，残差: %.2e\n", iter + 1, (double)residual);
#else
                printf("CPU参考实现收敛于迭代 %d，残差: %.2e\n", iter + 1, (float)residual);
#endif
                break;
            }
        }
        
        // 交换
        valT* temp = pr_old;
        pr_old = pr_new;
        pr_new = temp;
    }
    
    // 复制结果
    memcpy(result_pr, pr_old, sizeof(valT) * num_vertices);
    
    free(pr_new);
    // 注意：不释放pr_old，它的内容已经被复制到result_pr
}

// 验证GPU和CPU结果的一致性
bool verify_pagerank_accuracy(const valT* gpu_result, const valT* cpu_result, 
                             int num_vertices, valT tolerance = 1e-4) {
    printf("验证GPU和CPU结果一致性...\n");
    
    valT max_diff = 0;
    valT avg_diff = 0;
    int error_count = 0;
    
    for (int i = 0; i < num_vertices; i++) {
        valT diff = fabs(gpu_result[i] - cpu_result[i]);
        avg_diff += diff;
        
        if (diff > max_diff) {
            max_diff = diff;
        }
        
        if (diff > tolerance) {
            if (error_count < 5) {  // 只显示前5个错误
#ifdef fp64
                printf("节点 %d: GPU=%.6f, CPU=%.6f, 差异=%.2e\n", 
                       i, (double)gpu_result[i], (double)cpu_result[i], (double)diff);
#else
                printf("节点 %d: GPU=%.6f, CPU=%.6f, 差异=%.2e\n", 
                       i, (float)gpu_result[i], (float)cpu_result[i], (float)diff);
#endif
            }
            error_count++;
        }
    }
    
    avg_diff /= num_vertices;
    
    printf("验证结果:\n");
#ifdef fp64
    printf("  最大差异: %.2e\n", (double)max_diff);
    printf("  平均差异: %.2e\n", (double)avg_diff);
#else
    printf("  最大差异: %.2e\n", (float)max_diff);
    printf("  平均差异: %.2e\n", (float)avg_diff);
#endif
    printf("  超过容差的节点数: %d / %d\n", error_count, num_vertices);
    
    bool passed = (error_count == 0 || (double)error_count / num_vertices < 0.01);
    printf("  验证状态: %s\n", passed ? "通过" : "失败");
    
    return passed;
}

int main(int argc, char** argv) {
    printf("========================================\n");
    printf("   基于preFreeSpMV的高性能PageRank    \n");
    printf("========================================\n\n");
    
    // 默认参数
    PageRankParams params;
    bool verify_with_cpu = true;
    
    // 解析命令行参数
    static struct option long_options[] = {
        {"damping", required_argument, 0, 'd'},
        {"tolerance", required_argument, 0, 't'},
        {"iterations", required_argument, 0, 'i'},
        {"verbose", no_argument, 0, 'v'},
        {"quiet", no_argument, 0, 'q'},
        {"no-verify", no_argument, 0, 'n'},
        {"help", no_argument, 0, 'h'},
        {0, 0, 0, 0}
    };
    
    int opt;
    int option_index = 0;
    while ((opt = getopt_long(argc, argv, "d:t:i:vqnh", long_options, &option_index)) != -1) {
        switch (opt) {
            case 'd':
                params.damping_factor = atof(optarg);
                break;
            case 't':
                params.tolerance = atof(optarg);
                break;
            case 'i':
                params.max_iterations = atoi(optarg);
                break;
            case 'v':
                params.verbose = true;
                break;
            case 'q':
                params.verbose = false;
                break;
            case 'n':
                verify_with_cpu = false;
                break;
            case 'h':
                print_usage(argv[0]);
                return 0;
            default:
                print_usage(argv[0]);
                return 1;
        }
    }
    
    if (optind >= argc) {
        printf("错误: 请提供矩阵文件\n\n");
        print_usage(argv[0]);
        return 1;
    }
    
    char* filename = argv[optind];
    printf("矩阵文件: %s\n", filename);
    printf("参数设置: 阻尼因子=%.3f, 容差=%.2e, 最大迭代=%d\n\n", 
           params.damping_factor, params.tolerance, params.max_iterations);
    
    // 读取矩阵
    int rowA, colA, nnzA, isSymmetricA;
    valT* csrVal;
    int* csrColInd;
    int* csrRowPtr;
    
    printf("读取矩阵文件...\n");
    mmio_allinone(&rowA, &colA, &nnzA, &isSymmetricA, &csrRowPtr, &csrColInd, &csrVal, filename);
    
    if (rowA != colA) {
        printf("错误: PageRank要求方阵，但矩阵维度为 %dx%d\n", rowA, colA);
        return 1;
    }
    
    printf("矩阵信息: %dx%d, NNZ=%d, 对称=%s\n", 
           rowA, colA, nnzA, isSymmetricA ? "是" : "否");
    
    // 备份原始矩阵（如果需要验证）
    valT* csrVal_backup = nullptr;
    if (verify_with_cpu) {
        csrVal_backup = (valT*)malloc(sizeof(valT) * nnzA);
        memcpy(csrVal_backup, csrVal, sizeof(valT) * nnzA);
    }
    
    // 运行GPU版本PageRank
    printf("\n开始GPU PageRank计算...\n");
    PageRankResult gpu_result;
    pagerank_prefree(csrVal, csrRowPtr, csrColInd, rowA, nnzA, params, gpu_result);
    
    // 打印结果
    print_pagerank_results(gpu_result, rowA, nnzA, filename);
    
    // 验证PageRank和为1
    printf("验证PageRank分数...\n");
    bool sum_valid = verify_pagerank_sum(gpu_result.pagerank_scores, rowA, 1e-3);
    
    // 与CPU版本对比验证（可选）
    if (verify_with_cpu && rowA <= 10000) {  // 只对小矩阵进行CPU验证
        printf("\n运行CPU参考实现进行验证...\n");
        valT* cpu_result = (valT*)malloc(sizeof(valT) * rowA);
        pagerank_cpu_reference(csrVal_backup, csrRowPtr, csrColInd, rowA, nnzA, params, cpu_result);
        
        bool accuracy_valid = verify_pagerank_accuracy(gpu_result.pagerank_scores, cpu_result, rowA);
        
        free(cpu_result);
        printf("\n验证总结:\n");
        printf("  PageRank和检查: %s\n", sum_valid ? "通过" : "失败");
        printf("  准确性检查: %s\n", accuracy_valid ? "通过" : "失败");
    } else if (verify_with_cpu) {
        printf("矩阵太大(%d顶点)，跳过CPU验证\n", rowA);
        printf("\n验证总结:\n");
        printf("  PageRank和检查: %s\n", sum_valid ? "通过" : "失败");
    }
    
    // 性能总结
    printf("\n========================================\n");
    printf("             性能总结                   \n");
    printf("========================================\n");
    printf("矩阵: %s\n", filename);
    printf("规模: %d 顶点, %d 边\n", rowA, nnzA);
    printf("迭代次数: %d\n", gpu_result.iterations);
    printf("总时间: %.2f ms\n", gpu_result.total_time_ms);
    printf("平均SpMV时间: %.2f ms\n", gpu_result.avg_spmv_time_ms);
    printf("性能: %.2f GFLOPS\n", gpu_result.gflops);
    printf("内存带宽估算: %.2f GB/s\n", 
           ((double)(nnzA * (sizeof(valT) + sizeof(int)) + rowA * sizeof(valT) * 2) * gpu_result.iterations) / 
           (gpu_result.total_time_ms * 1e6));
    printf("收敛状态: %s (残差: %.2e)\n", 
           gpu_result.converged ? "收敛" : "未收敛", 
#ifdef fp64
           (double)gpu_result.final_residual
#else
           (float)gpu_result.final_residual
#endif
           );
    printf("========================================\n");
    
    // 清理内存
    free(csrVal);
    free(csrColInd);
    free(csrRowPtr);
    if (csrVal_backup) free(csrVal_backup);
    if (gpu_result.pagerank_scores) free(gpu_result.pagerank_scores);
    
    return 0;
} 