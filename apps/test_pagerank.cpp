#include "PageRank.h"
#include "../include/mmio.h"
#include <string.h>
#include <getopt.h>

// Print usage instructions
void print_usage(const char* program_name) {
    printf("Usage: %s [options] <matrix_file.mtx>\n", program_name);
    printf("Options:\n");
    printf("  -d, --damping <value>     Damping factor (default: 0.85)\n");
    printf("  -t, --tolerance <value>   Convergence tolerance (default: 1e-6)\n");
    printf("  -i, --iterations <value>  Maximum iterations (default: 100)\n");
    printf("  -v, --verbose             Show detailed output\n");
    printf("  -q, --quiet               Quiet mode with reduced output\n");
    printf("  -h, --help                Show this help message\n");
    printf("\nExamples:\n");
    printf("  %s matrix.mtx\n", program_name);
    printf("  %s -d 0.9 -t 1e-8 -i 200 matrix.mtx\n", program_name);
}

// PageRank CPU implementation for verification
void pagerank_cpu_reference(valT* csrVal, int* csrRowPtr, int* csrColInd,
                           int num_vertices, int nnz, const PageRankParams& params,
                           valT* result_pr) {
    printf("Computing CPU reference result...\n");
    
    valT* pr_old = (valT*)malloc(sizeof(valT) * num_vertices);
    valT* pr_new = (valT*)malloc(sizeof(valT) * num_vertices);
    
    // Initialize
    init_pagerank_vector(pr_old, num_vertices);
    
    // Normalize the matrix. Note that this modifies the original matrix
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
    
    // Iterative computation
    for (int iter = 0; iter < params.max_iterations; iter++) {
        // Compute M^T * PR_old, which is the PageRank value received by each node
        for (int i = 0; i < num_vertices; i++) {
            pr_new[i] = one_minus_d_over_n;
        }
        
        // For each row, which represents a source node
        for (int i = 0; i < num_vertices; i++) {
            int row_start = csrRowPtr[i];
            int row_end = csrRowPtr[i + 1];
            valT contribution = params.damping_factor * pr_old[i];
            
            // For each nonzero in this row, which represents a target node
            for (int j = row_start; j < row_end; j++) {
                int target = csrColInd[j];
                valT weight = csrVal[j];
                pr_new[target] += contribution * weight;
            }
        }
        
        // Check convergence every 10 iterations
        if (iter % 10 == 0) {
            valT residual = 0;
            for (int i = 0; i < num_vertices; i++) {
                valT diff = pr_new[i] - pr_old[i];
                residual += diff * diff;
            }
            residual = sqrt(residual);
            
            if (residual < params.tolerance) {
#ifdef fp64
                printf("CPU reference converged at iteration %d, residual: %.2e\n", iter + 1, (double)residual);
#else
                printf("CPU reference converged at iteration %d, residual: %.2e\n", iter + 1, (float)residual);
#endif
                break;
            }
        }
        
        // Swap
        valT* temp = pr_old;
        pr_old = pr_new;
        pr_new = temp;
    }
    
    // Copy the result
    memcpy(result_pr, pr_old, sizeof(valT) * num_vertices);
    
    free(pr_new);
    // Note: do not free pr_old because its contents have already been copied to result_pr
}

// Verify consistency between GPU and CPU results
bool verify_pagerank_accuracy(const valT* gpu_result, const valT* cpu_result, 
                             int num_vertices, valT tolerance = 1e-4) {
    printf("Verifying consistency between GPU and CPU results...\n");
    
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
            if (error_count < 5) {  // Show only the first five errors
#ifdef fp64
                printf("Node %d: GPU=%.6f, CPU=%.6f, diff=%.2e\n",
                       i, (double)gpu_result[i], (double)cpu_result[i], (double)diff);
#else
                printf("Node %d: GPU=%.6f, CPU=%.6f, diff=%.2e\n",
                       i, (float)gpu_result[i], (float)cpu_result[i], (float)diff);
#endif
            }
            error_count++;
        }
    }
    
    avg_diff /= num_vertices;
    
    printf("Verification results:\n");
#ifdef fp64
    printf("  Maximum difference: %.2e\n", (double)max_diff);
    printf("  Average difference: %.2e\n", (double)avg_diff);
#else
    printf("  Maximum difference: %.2e\n", (float)max_diff);
    printf("  Average difference: %.2e\n", (float)avg_diff);
#endif
    printf("  Nodes above tolerance: %d / %d\n", error_count, num_vertices);
    
    bool passed = (error_count == 0 || (double)error_count / num_vertices < 0.01);
    printf("  Verification status: %s\n", passed ? "passed" : "failed");
    
    return passed;
}

int main(int argc, char** argv) {
    printf("========================================\n");
    printf("   High-Performance PageRank Based on SPIKeSpMV    \n");
    printf("========================================\n\n");
    
    // Default parameters
    PageRankParams params;
    bool verify_with_cpu = true;
    
    // Parse command-line arguments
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
        printf("Error: please provide a matrix file\n\n");
        print_usage(argv[0]);
        return 1;
    }
    
    char* filename = argv[optind];
    printf("Matrix file: %s\n", filename);
    printf("Parameters: damping factor=%.3f, tolerance=%.2e, max iterations=%d\n\n",
           params.damping_factor, params.tolerance, params.max_iterations);
    
    // Read the matrix
    int rowA, colA, nnzA, isSymmetricA;
    valT* csrVal;
    int* csrColInd;
    int* csrRowPtr;
    
    printf("Reading matrix file...\n");
    mmio_allinone(&rowA, &colA, &nnzA, &isSymmetricA, &csrRowPtr, &csrColInd, &csrVal, filename);
    
    if (rowA != colA) {
        printf("Error: PageRank requires a square matrix, but the matrix dimensions are %dx%d\n", rowA, colA);
        return 1;
    }
    
    printf("Matrix information: %dx%d, NNZ=%d, symmetric=%s\n",
           rowA, colA, nnzA, isSymmetricA ? "yes" : "no");
    
    // Back up the original matrix if verification is needed
    valT* csrVal_backup = nullptr;
    if (verify_with_cpu) {
        csrVal_backup = (valT*)malloc(sizeof(valT) * nnzA);
        memcpy(csrVal_backup, csrVal, sizeof(valT) * nnzA);
    }
    
    // Run the GPU PageRank implementation
    printf("\nStarting GPU PageRank computation...\n");
    PageRankResult gpu_result;
    pagerank_SPIKe(csrVal, csrRowPtr, csrColInd, rowA, nnzA, params, gpu_result);
    
    // Print results
    print_pagerank_results(gpu_result, rowA, nnzA, filename);
    
    // Verify that the PageRank sum is 1
    printf("Verifying PageRank scores...\n");
    bool sum_valid = verify_pagerank_sum(gpu_result.pagerank_scores, rowA, 1e-3);
    
    // Compare with the CPU implementation, optionally
    if (verify_with_cpu && rowA <= 10000) {  // Verify on CPU only for small matrices
        printf("\nRunning CPU reference implementation for verification...\n");
        valT* cpu_result = (valT*)malloc(sizeof(valT) * rowA);
        pagerank_cpu_reference(csrVal_backup, csrRowPtr, csrColInd, rowA, nnzA, params, cpu_result);
        
        bool accuracy_valid = verify_pagerank_accuracy(gpu_result.pagerank_scores, cpu_result, rowA);
        
        free(cpu_result);
        printf("\nVerification summary:\n");
        printf("  PageRank sum check: %s\n", sum_valid ? "passed" : "failed");
        printf("  Accuracy check: %s\n", accuracy_valid ? "passed" : "failed");
    } else if (verify_with_cpu) {
        printf("Matrix is too large (%d vertices); skipping CPU verification\n", rowA);
        printf("\nVerification summary:\n");
        printf("  PageRank sum check: %s\n", sum_valid ? "passed" : "failed");
    }
    
    // Performance summary
    printf("\n========================================\n");
    printf("             Performance Summary                   \n");
    printf("========================================\n");
    printf("Matrix: %s\n", filename);
    printf("Scale: %d vertices, %d edges\n", rowA, nnzA);
    printf("Iterations: %d\n", gpu_result.iterations);
    printf("Total time: %.2f ms\n", gpu_result.total_time_ms);
    printf("Average SpMV time: %.2f ms\n", gpu_result.avg_spmv_time_ms);
    printf("Performance: %.2f GFLOPS\n", gpu_result.gflops);
    printf("Estimated memory bandwidth: %.2f GB/s\n",
           ((double)(nnzA * (sizeof(valT) + sizeof(int)) + rowA * sizeof(valT) * 2) * gpu_result.iterations) / 
           (gpu_result.total_time_ms * 1e6));
    printf("Convergence status: %s (residual: %.2e)\n",
           gpu_result.converged ? "converged" : "not converged",
#ifdef fp64
           (double)gpu_result.final_residual
#else
           (float)gpu_result.final_residual
#endif
           );
    printf("========================================\n");
    
    // Free memory
    free(csrVal);
    free(csrColInd);
    free(csrRowPtr);
    if (csrVal_backup) free(csrVal_backup);
    if (gpu_result.pagerank_scores) free(gpu_result.pagerank_scores);
    
    return 0;
}
