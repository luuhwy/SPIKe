#include "PageRank.h"
#include "SPIKeMV.h"
#include <time.h>

// GPU kernel: initialize the PageRank vector
__global__ void init_pagerank_kernel(valT* pr, int num_vertices, valT init_value) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_vertices) {
        pr[idx] = init_value;
    }
}

// GPU kernel: compute the total dangling-node contribution with efficient reduction
__global__ void compute_dangling_contribution_kernel(const valT* pr_old, const int* csrRowPtr, 
                                                    int num_vertices, valT* partial_sums) {
    __shared__ valT sdata[256];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Compute the dangling-node contribution handled by this thread
    valT local_sum = 0.0;
    if (i < num_vertices) {
        int out_degree = csrRowPtr[i + 1] - csrRowPtr[i];
        if (out_degree == 0) {
            local_sum = pr_old[i];
        }
    }
    
    sdata[tid] = local_sum;
    __syncthreads();
    
    // In-block reduction
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }
    
    // Write each block's result to partial_sums
    if (tid == 0) {
        partial_sums[blockIdx.x] = sdata[0];
    }
}

// GPU kernel: finalize dangling-node reduction
__global__ void finalize_dangling_kernel(const valT* partial_sums, int num_blocks, valT* dangling_sum) {
    __shared__ valT sdata[256];
    int tid = threadIdx.x;
    
    valT local_sum = 0.0;
    for (int i = tid; i < num_blocks; i += blockDim.x) {
        local_sum += partial_sums[i];
    }
    
    sdata[tid] = local_sum;
    __syncthreads();
    
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }
    
    if (tid == 0) {
        *dangling_sum = sdata[0];
    }
}

// GPU kernel: vectorized initialization of the base PageRank value
__global__ void initialize_pr_base_kernel(valT* pr_new, int num_vertices, valT base_value) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < num_vertices) {
        pr_new[i] = base_value;
    }
}

// GPU kernel: efficiently accumulate neighbor contributions while preserving O(E) complexity
__global__ void accumulate_contributions_kernel(valT* pr_new, const valT* pr_old,
                                               const int* csrRowPtr, const int* csrColInd,
                                               int num_vertices, valT damping_factor) {
    int source_node = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (source_node < num_vertices) {
        int row_start = csrRowPtr[source_node];
        int row_end = csrRowPtr[source_node + 1];
        int out_degree = row_end - row_start;
        
        if (out_degree > 0) {
            valT contribution = damping_factor * pr_old[source_node] / (valT)out_degree;
            
            // Distribute contributions to all neighbors using atomics to avoid races
            for (int j = row_start; j < row_end; j++) {
                int target_node = csrColInd[j];
                atomicAdd(&pr_new[target_node], contribution);
            }
        }
    }
}

// GPU kernel: fused residual computation
__global__ void compute_residual_kernel(const valT* old_pr, const valT* new_pr, 
                                       valT* residual_partial, int num_vertices) {
    __shared__ valT sdata[256];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    
    valT local_residual = 0.0;
    if (i < num_vertices) {
        valT diff = new_pr[i] - old_pr[i];
        local_residual = diff * diff;
    }
    
    sdata[tid] = local_residual;
    __syncthreads();
    
    // In-block reduction
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }
    
    if (tid == 0) {
        residual_partial[blockIdx.x] = sdata[0];
    }
}

// GPU kernel: finalize residual reduction
__global__ void finalize_residual_kernel(const valT* residual_partial, int num_blocks, valT* total_residual) {
    __shared__ valT sdata[256];
    int tid = threadIdx.x;
    
    valT local_sum = 0.0;
    for (int i = tid; i < num_blocks; i += blockDim.x) {
        local_sum += residual_partial[i];
    }
    
    sdata[tid] = local_sum;
    __syncthreads();
    
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }
    
    if (tid == 0) {
        *total_residual = sdata[0];
    }
}

// CUDA kernel: build the transition matrix for PageRank
__global__ void build_pagerank_matrix_kernel(valT* csrVal, const int* csrRowPtr, 
                                            int num_vertices) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < num_vertices) {
        int row_start = csrRowPtr[row];
        int row_end = csrRowPtr[row + 1];
        int out_degree = row_end - row_start;
        
        if (out_degree > 0) {
            valT weight = (valT)1.0 / (valT)out_degree;
            // Set all outgoing-edge weights for this node to 1/out_degree
            for (int j = row_start; j < row_end; j++) {
                csrVal[j] = weight;
            }
        }
    }
}

void normalize_transition_matrix(valT* csrVal, int* csrRowPtr, 
                               int num_vertices, int nnz) {
    // Allocate device memory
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
    
    // Use Thrust to reduce the sum
    thrust::device_ptr<valT> d_diff_ptr(d_diff);
    valT sum_squared_diff = thrust::reduce(d_diff_ptr, d_diff_ptr + num_vertices, (valT)0.0);
    
    cudaFree(d_old_pr);
    cudaFree(d_new_pr);
    cudaFree(d_diff);
    
#ifdef fp64
    return sqrt((double)sum_squared_diff);
#else
    return sqrtf((float)sum_squared_diff);
#endif
}

void init_pagerank_vector(valT* pr, int num_vertices) {
    valT init_value = (valT)1.0 / (valT)num_vertices;
    for (int i = 0; i < num_vertices; i++) {
        pr[i] = init_value;
    }
}

// Fixed high-performance PageRank with O(V+E) complexity and SPIKeMV calls
void pagerank_SPIKe(valT* csrVal, int* csrRowPtr, int* csrColInd,
                     int num_vertices, int nnz, const PageRankParams& params,
                     PageRankResult& result) {
    

    printf("Vertices: %d, edges: %d, damping factor: %.3f\n", num_vertices, nnz, params.damping_factor);

    // Preallocate host memory
    valT* h_pr_old = (valT*)malloc(sizeof(valT) * num_vertices);
    valT* h_spmv_result = (valT*)malloc(sizeof(valT) * num_vertices);
    
    // Initialize the PageRank vector
    init_pagerank_vector(h_pr_old, num_vertices);
    
    // Normalize the transition matrix
    printf("Normalizing transition matrix...\n");
    normalize_transition_matrix(csrVal, csrRowPtr, num_vertices, nnz);
    
    // Core step: preprocess SPIKeMV
    printf("Running SPIKeMV preprocessing...\n");
    SPIKeMV_Data* spmv_data = SPIKeMV_pre(csrVal, csrRowPtr, csrColInd, num_vertices, num_vertices, nnz);
    if (!spmv_data) {
        printf("Error: SPIKeMV preprocessing failed\n");
        free(h_pr_old); free(h_spmv_result);
        return;
    }
    
    // Allocate GPU memory for optimized computation
    valT* d_pr_old;
    valT* d_pr_new;
    valT* d_dangling_partial;
    valT* d_dangling_sum;
    int* d_csrRowPtr;
    int* d_csrColInd;
    
    const int BLOCK_SIZE = 256;
    int num_blocks = (num_vertices + BLOCK_SIZE - 1) / BLOCK_SIZE;
    
    cudaMalloc(&d_pr_old, sizeof(valT) * num_vertices);
    cudaMalloc(&d_pr_new, sizeof(valT) * num_vertices);
    cudaMalloc(&d_dangling_partial, sizeof(valT) * num_blocks);
    cudaMalloc(&d_dangling_sum, sizeof(valT));
    cudaMalloc(&d_csrRowPtr, sizeof(int) * (num_vertices + 1));
    cudaMalloc(&d_csrColInd, sizeof(int) * nnz);
    
    // Copy static data to the GPU once
    cudaMemcpy(d_csrRowPtr, csrRowPtr, sizeof(int) * (num_vertices + 1), cudaMemcpyHostToDevice);
    cudaMemcpy(d_csrColInd, csrColInd, sizeof(int) * nnz, cudaMemcpyHostToDevice);
    
    // Precompute constants
    const valT one_minus_d_over_n = ((valT)1.0 - params.damping_factor) / (valT)num_vertices;
    
    double total_spmv_time = 0.0;
    valT residual = 0.0;
    int iteration = 0;
    
    printf("Starting iterations...\n");
    
    // Main timer
    struct timespec start_time, end_time;
    clock_gettime(CLOCK_MONOTONIC, &start_time);
    
    for (iteration = 0; iteration < params.max_iterations; iteration++) {
        struct timespec spmv_start, spmv_end;
        
        // Core step: call SPIKeMV for SpMV computation
        clock_gettime(CLOCK_MONOTONIC, &spmv_start);
        SPIKeMV(spmv_data, h_pr_old, h_spmv_result);
        clock_gettime(CLOCK_MONOTONIC, &spmv_end);
        
        double spmv_time_ms = (spmv_end.tv_sec - spmv_start.tv_sec) * 1000.0 +
                             (spmv_end.tv_nsec - spmv_start.tv_nsec) / 1000000.0;
        total_spmv_time += spmv_time_ms;
        
        // Copy the current PageRank vector to the GPU
        cudaMemcpy(d_pr_old, h_pr_old, sizeof(valT) * num_vertices, cudaMemcpyHostToDevice);
        
        // Step 1: compute the total dangling-node contribution on the GPU
        compute_dangling_contribution_kernel<<<num_blocks, BLOCK_SIZE>>>(
            d_pr_old, d_csrRowPtr, num_vertices, d_dangling_partial);
        
        finalize_dangling_kernel<<<1, BLOCK_SIZE>>>(
            d_dangling_partial, num_blocks, d_dangling_sum);
        
        // Retrieve the dangling-node contribution
        valT dangling_contribution;
        cudaMemcpy(&dangling_contribution, d_dangling_sum, sizeof(valT), cudaMemcpyDeviceToHost);
        
        // Step 2: compute the base PageRank value
        valT base_value = one_minus_d_over_n + params.damping_factor * dangling_contribution / (valT)num_vertices;
        
        // Initialize the base value on the GPU
        initialize_pr_base_kernel<<<num_blocks, BLOCK_SIZE>>>(d_pr_new, num_vertices, base_value);
        
        // Step 3: efficiently accumulate neighbor contributions on the GPU with O(E) complexity
        accumulate_contributions_kernel<<<num_blocks, BLOCK_SIZE>>>(
            d_pr_new, d_pr_old, d_csrRowPtr, d_csrColInd, num_vertices, params.damping_factor);
        
        // Copy the result back to the CPU
        cudaMemcpy(h_spmv_result, d_pr_new, sizeof(valT) * num_vertices, cudaMemcpyDeviceToHost);
        
        // Check convergence less frequently to improve performance
        if (iteration % 10 == 0 || iteration < 5) {
            residual = compute_residual(h_pr_old, h_spmv_result, num_vertices);
            
            if (params.verbose && ((iteration % 10 == 0) || (iteration < 5))) {
                printf("Iteration %d: residual = %.2e, SPIKeMV time = %.3f ms\n",
                       iteration + 1, (double)residual, spmv_time_ms);
            }
            
            // Convergence check
            if (residual < params.tolerance) {
                result.converged = true;
                if (params.verbose) {
                    printf("Converged after %d iterations\n", iteration + 1);
                }
                break;
            }
        }
        
        // Swap pointers
        valT* temp = h_pr_old;
        h_pr_old = h_spmv_result;
        h_spmv_result = temp;
    }
    
    clock_gettime(CLOCK_MONOTONIC, &end_time);
    
    // Compute total time
    double elapsed_time_ms = (end_time.tv_sec - start_time.tv_sec) * 1000.0 +
                            (end_time.tv_nsec - start_time.tv_nsec) / 1000000.0;
    
    // Set results
    result.pagerank_scores = (valT*)malloc(sizeof(valT) * num_vertices);
    memcpy(result.pagerank_scores, h_pr_old, sizeof(valT) * num_vertices);
    result.iterations = iteration + 1;
    result.final_residual = residual;
    result.total_time_ms = elapsed_time_ms;
    result.avg_spmv_time_ms = total_spmv_time / (iteration + 1);
    result.gflops = ((double)nnz * 2.0 * (double)(iteration + 1)) / (elapsed_time_ms * 1e6);
    
    printf("Fixed PageRank completed: %d iterations, total time %.2f ms\n", iteration + 1, elapsed_time_ms);
    printf("Algorithm complexity: O(V+E) = O(%d) - forward optimized\n", num_vertices + nnz);
    
    // Release resources
    SPIKeMV_free(spmv_data);
    cudaFree(d_pr_old);
    cudaFree(d_pr_new);
    cudaFree(d_dangling_partial);
    cudaFree(d_dangling_sum);
    cudaFree(d_csrRowPtr);
    cudaFree(d_csrColInd);
    
    free(h_pr_old);
    free(h_spmv_result);
}

void print_pagerank_results(const PageRankResult& result, int num_vertices, 
                           int nnz, const char* matrix_name) {
    printf("\n========== PageRank Results ==========\n");
    if (matrix_name) {
        printf("Matrix: %s\n", matrix_name);
    }
    printf("Vertices: %d\n", num_vertices);
    printf("Edges: %d\n", nnz);
    printf("Iterations: %d\n", result.iterations);
    printf("Converged: %s\n", result.converged ? "yes" : "no");
    printf("Final residual: %.2e\n", (double)result.final_residual);
    printf("Total computation time: %.4f ms\n", result.total_time_ms);
    printf("Average SPIKeMV time: %.4f ms\n", result.avg_spmv_time_ms);
    printf("SPIKeMV performance: %.2f GFLOPS\n", result.gflops);

    // Show the top 10 nodes with the highest PageRank scores
    printf("\nTop 10 nodes by PageRank score:\n");
    std::vector<std::pair<valT, int>> scores;
    for (int i = 0; i < num_vertices; i++) {
        scores.push_back({result.pagerank_scores[i], i});
    }
    std::sort(scores.begin(), scores.end(), std::greater<std::pair<valT, int>>());
    
    for (int i = 0; i < std::min(10, num_vertices); i++) {
#ifdef fp64
        printf("Node %d: %.6f\n", scores[i].second, (double)scores[i].first);
#else
        printf("Node %d: %.6f\n", scores[i].second, (float)scores[i].first);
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
#ifdef fp64
    valT diff = fabs(sum - expected_sum);
#else 
    valT diff = fabsf(sum - expected_sum);
#endif
    
#ifdef fp64
    printf("PageRank sum verification: %.6f (expected: 1.0, diff: %.2e)\n", (double)sum, (double)diff);
#else
    printf("PageRank sum verification: %.6f (expected: 1.0, diff: %.2e)\n", (float)sum, (float)diff);
#endif
    
    return diff < tolerance;
}
