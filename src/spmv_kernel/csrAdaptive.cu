#include "common.h"

#define ADAPTIVE_BLOCK_DIM 256

// Core CSR-adaptive kernel
template <int THREADS_PER_BLOCK>
__global__ void csrAdaptiveSpMV_kernel_bench(valT *__restrict__ d_val,
                                              valT *__restrict__ d_x,
                                              int *__restrict__ d_cols,
                                              int *__restrict__ d_ptr,
                                              int N,
                                              int *__restrict__ d_rowBlocks,
                                              valT *__restrict__ d_y)
{
    int startRow = d_rowBlocks[blockIdx.x];
    int nextStartRow = d_rowBlocks[blockIdx.x + 1];
    int num_rows = nextStartRow - startRow;
    int i = threadIdx.x;
    
    extern __shared__ valT LDS[];
    
    // If the block contains multiple rows, run CSR Stream mode
    if (num_rows > 1) {
        int nnz = d_ptr[nextStartRow] - d_ptr[startRow];
        int first_col = d_ptr[startRow];

        // Each thread writes to shared memory
        if (i < nnz) {
            LDS[i] = d_val[first_col + i] * __ldg(&d_x[d_cols[first_col + i]]);
        }
        __syncthreads();

        // Threads in range sum the partial results
        for (int k = startRow + i; k < nextStartRow; k += THREADS_PER_BLOCK) {
            valT temp = 0;
            for (int j = (d_ptr[k] - first_col); j < (d_ptr[k + 1] - first_col); j++) {
                temp = temp + LDS[j];
            }
            d_y[k] = temp;
        }
    }
    // If the block contains only one row, run CSR Vector mode
    else {
        int rowStart = d_ptr[startRow];
        int rowEnd = d_ptr[nextStartRow];

        valT sum = 0;

        // Use all threads in the block to accumulate products
        for (int j = rowStart + i; j < rowEnd; j += THREADS_PER_BLOCK) {
            int col = d_cols[j];
            sum += d_val[j] * __ldg(&d_x[col]);
        }

        LDS[i] = sum;
        __syncthreads();

        // Reduce partial sums
        for (int stride = THREADS_PER_BLOCK >> 1; stride > 0; stride >>= 1) {
            __syncthreads();
            if (i < stride)
                LDS[i] += LDS[i + stride];
        }
        
        // Write the result
        if (i == 0)
            d_y[startRow] = LDS[i];
    }
}

// Compute row-block assignments for a CSR matrix
int csrAdaptive_rowBlocks(int *ptr, int totalRows, int *rowBlocks, int blockDim)
{
    rowBlocks[0] = 0;
    int sum = 0;
    int last_i = 0;
    int ctr = 1;
    
    for (int i = 1; i < totalRows; i++) {
        // Compute the number of nonzeros in the current row
        sum += ptr[i] - ptr[i - 1];
        
        if (sum == blockDim) {
            // The current row exactly fills blockDim
            last_i = i;
            rowBlocks[ctr++] = i;
            sum = 0;
        }
        else if (sum > blockDim) {
            if (i - last_i > 1) {
                // This extra row does not fit
                rowBlocks[ctr++] = i - 1;
                i--;
            }
            else if (i - last_i == 1) {
                // This row is too large
                rowBlocks[ctr++] = i;
            }
            last_i = i;
            sum = 0;
        }
    }
    rowBlocks[ctr++] = totalRows;
    return ctr;
}

// Preprocessing function: compute row-block assignments
void csrAdaptive_preprocess(int *csrRowPtr, int rowA, int **h_rowBlocks, int **d_rowBlocks, int *countRowBlocks)
{
    // Allocate host memory
    *h_rowBlocks = (int *)malloc(rowA * sizeof(int));
    
    // Compute row-block assignments
    *countRowBlocks = csrAdaptive_rowBlocks(csrRowPtr, rowA, *h_rowBlocks, ADAPTIVE_BLOCK_DIM);
    
    // Allocate device memory and copy data
    cudaMalloc((void**)d_rowBlocks, (*countRowBlocks) * sizeof(int));
    cudaMemcpy(*d_rowBlocks, *h_rowBlocks, (*countRowBlocks) * sizeof(int), cudaMemcpyHostToDevice);
}

// Main function using the framework's interface style
void csrAdaptiveSpMV(valT *csrVal, int *csrRowPtr, int *csrColInd,
                     valT *X_val, valT *Y_val, int rowA, int colA, int nnzA,
                     double *cdTime, double *cdPre)
{
    CudaTimer timer;
    valT *d_vecY_accu, *d_vecY_perf, *d_vecX, *d_val;
    int *d_indices, *d_ptr;
    int *h_rowBlocks, *d_rowBlocks;
    int countRowBlocks;

    // Allocate memory
    cudaMalloc(&d_vecY_accu, sizeof(valT) * rowA);
    cudaMalloc(&d_vecY_perf, sizeof(valT) * rowA);
    cudaMalloc(&d_vecX, sizeof(valT) * colA);
    cudaMalloc(&d_val, sizeof(valT) * nnzA);
    cudaMalloc(&d_indices, sizeof(int) * nnzA);
    cudaMalloc(&d_ptr, sizeof(int) * (rowA + 1));

    // Copy data
    cudaMemcpy(d_val, csrVal, sizeof(valT) * nnzA, cudaMemcpyHostToDevice);
    cudaMemcpy(d_indices, csrColInd, sizeof(int) * nnzA, cudaMemcpyHostToDevice);
    cudaMemcpy(d_ptr, csrRowPtr, sizeof(int) * (rowA + 1), cudaMemcpyHostToDevice);
    cudaMemcpy(d_vecX, X_val, sizeof(valT) * colA, cudaMemcpyHostToDevice);

    // Preprocessing: compute row-block assignments
    int warm_iter = 200;
    int test_iter = 4000;
    
    timer.start();
    for (int i = 0; i < test_iter; ++i) {
        csrAdaptive_preprocess(csrRowPtr, rowA, &h_rowBlocks, &d_rowBlocks, &countRowBlocks);
        // Release immediately to simulate preprocessing overhead
        free(h_rowBlocks);
        cudaFree(d_rowBlocks);
    }
    float pre_total_time_ms = timer.stop();
    *cdPre = (double)pre_total_time_ms / test_iter;

    // Final preprocessing for the actual computation
    csrAdaptive_preprocess(csrRowPtr, rowA, &h_rowBlocks, &d_rowBlocks, &countRowBlocks);

    // Configure parameters
    const int THREADS_PER_BLOCK = ADAPTIVE_BLOCK_DIM;
    const int WORK_BLOCKS = countRowBlocks - 1;
    const int shared_mem_size = ADAPTIVE_BLOCK_DIM * sizeof(valT);

    // Clear the result vector
    cudaMemset(d_vecY_perf, 0.0, sizeof(valT) * rowA);

    // Warm up
    for (int i = 0; i < warm_iter; ++i) {
        csrAdaptiveSpMV_kernel_bench<ADAPTIVE_BLOCK_DIM>
            <<<WORK_BLOCKS, THREADS_PER_BLOCK, shared_mem_size>>>
            (d_val, d_vecX, d_indices, d_ptr, rowA, d_rowBlocks, d_vecY_perf);
    }
    cudaDeviceSynchronize();

    // Timed test
    timer.start();
    for (int i = 0; i < test_iter; ++i) {
        csrAdaptiveSpMV_kernel_bench<ADAPTIVE_BLOCK_DIM>
            <<<WORK_BLOCKS, THREADS_PER_BLOCK, shared_mem_size>>>
            (d_val, d_vecX, d_indices, d_ptr, rowA, d_rowBlocks, d_vecY_perf);
    }
    float total_loop_time_ms = timer.stop();

    // Compute the accurate result
    cudaMemset(d_vecY_accu, 0.0, sizeof(valT) * rowA);
    csrAdaptiveSpMV_kernel_bench<ADAPTIVE_BLOCK_DIM>
        <<<WORK_BLOCKS, THREADS_PER_BLOCK, shared_mem_size>>>
        (d_val, d_vecX, d_indices, d_ptr, rowA, d_rowBlocks, d_vecY_accu);

    cudaDeviceSynchronize();
    CUDA_CHECK_ERROR(cudaGetLastError());

    // Compute performance metrics
    *cdTime = (double)total_loop_time_ms / test_iter;
    double cd_gflops = (double)((long)nnzA * 2) / (total_loop_time_ms * 1e6);

    // Print performance information
    printf("CSR-Adaptive SpMV Performance: %.2f GFLOPS\n", cd_gflops);
    printf("CSR-Adaptive Average Time: %.4f ms\n", *cdTime);
    printf("CSR-Adaptive Preprocess Time: %.4f ms\n", *cdPre);
    printf("CSR-Adaptive Row Blocks: %d\n", countRowBlocks - 1);

    // Copy the result
    CUDA_CHECK_ERROR(cudaMemcpy(Y_val, d_vecY_accu, sizeof(valT) * rowA, cudaMemcpyDeviceToHost));

    // Release memory
    free(h_rowBlocks);
    cudaFree(d_rowBlocks);
    cudaFree(d_vecY_perf);
    cudaFree(d_vecY_accu);
    cudaFree(d_vecX);
    cudaFree(d_val);
    cudaFree(d_indices);
    cudaFree(d_ptr);
}
