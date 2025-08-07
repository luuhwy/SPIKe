#include "common.h"

#define MAX_NUM_THREADS_PER_BLOCK 512

template <typename T, int THREADS_PER_VECTOR, int MAX_NUM_VECTORS_PER_BLOCK>
__global__ void spmv_light_kernel(int *cudaRowCounter, int *d_ptr, int *d_cols, T *d_val, T *d_vector, T *d_out, int N)
{
    int i;
    T sum;
    int row;
    int rowStart, rowEnd;
    int vectorLaneId = threadIdx.x % THREADS_PER_VECTOR; // lane index in the vector
    int vectorId = threadIdx.x / THREADS_PER_VECTOR;     // vector index in the thread block

    int warpLaneId = threadIdx.x & 31;            // lane index in the warp
    int warpId = warpLaneId / THREADS_PER_VECTOR; // vector index in the warp

    __shared__ volatile int space[MAX_NUM_VECTORS_PER_BLOCK][2];

    // Get the row index
    if (warpLaneId == 0)
    {
        row = atomicAdd(cudaRowCounter, 32 / THREADS_PER_VECTOR);
    }
    // Broadcast the value to other threads in the same warp and compute the row index of each vector
    row = __shfl_sync(0xffffffff, row, 0) + warpId;

    while (row < N)
    {
        // Use two threads to fetch the row offset
        if (vectorLaneId < 2)
        {
            space[vectorId][vectorLaneId] = d_ptr[row + vectorLaneId];
        }
        rowStart = space[vectorId][0];
        rowEnd = space[vectorId][1];

        sum = 0;
        // Compute dot product
        if (THREADS_PER_VECTOR == 32)
        {

            // Ensure aligned memory access
            i = rowStart - (rowStart & (THREADS_PER_VECTOR - 1)) + vectorLaneId;

            // Process the unaligned part
            if (i >= rowStart && i < rowEnd)
            {
                sum += d_val[i] * d_vector[d_cols[i]];
            }

            // Process the aligned part
            for (i += THREADS_PER_VECTOR; i < rowEnd; i += THREADS_PER_VECTOR)
            {
                sum += d_val[i] * d_vector[d_cols[i]];
            }
        }
        else
        {
            for (i = rowStart + vectorLaneId; i < rowEnd; i += THREADS_PER_VECTOR)
            {
                sum += d_val[i] * d_vector[d_cols[i]];
            }
        }
        // Intra-vector reduction
        for (i = THREADS_PER_VECTOR >> 1; i > 0; i >>= 1)
        {
            sum += __shfl_down_sync(0xffffffff, sum, i);
        }

        // Save the results
        if (vectorLaneId == 0)
        {
            d_out[row] = sum;
        }

        // Get a new row index
        if (warpLaneId == 0)
        {
            row = atomicAdd(cudaRowCounter, 32 / THREADS_PER_VECTOR);
        }
        // Broadcast the row index to the other threads in the same warp and compute the row index of each vector
        row = __shfl_sync(0xffffffff, row, 0) + warpId;
    }
}

void lightSpMV(valT *csrVal, int *csrRowPtr, int *csrColInd,
               valT *X_val, valT *Y_val, int rowA, int colA, int nnzA,
               double *cdTime, double *cdPre)
{
    CudaTimer timer;
    valT *d_vecY_accu, *d_vecY_perf, *d_vecX, *d_val;
    int *d_indices, *d_ptr;

    cudaMalloc(&d_vecY_accu, sizeof(valT) * rowA);
    cudaMalloc(&d_vecY_perf, sizeof(valT) * rowA);
    cudaMalloc(&d_vecX, sizeof(valT) * colA);
    cudaMalloc(&d_val, sizeof(valT) * nnzA);
    cudaMalloc(&d_indices, sizeof(int) * nnzA);
    cudaMalloc(&d_ptr, sizeof(int) * (rowA + 1));

    cudaMemcpy(d_val, csrVal, sizeof(valT) * nnzA, cudaMemcpyHostToDevice);
    cudaMemcpy(d_indices, csrColInd, sizeof(int) * nnzA, cudaMemcpyHostToDevice);
    cudaMemcpy(d_ptr, csrRowPtr, sizeof(int) * (rowA + 1), cudaMemcpyHostToDevice);
    cudaMemcpy(d_vecX, X_val, sizeof(valT) * colA, cudaMemcpyHostToDevice);

    const int BlockDim = 512;
    int meanElementsPerRow = nnzA / rowA;
    int *cudaRowCounter;
    cudaMalloc((void **)&cudaRowCounter, sizeof(int));

    // Pre-processing (no pre-processing in original algorithm)
    *cdPre = 0.0;

    int warm_iter = 200;
    int test_iter = 4000;

    // Warm-up iterations
    for (int i = 0; i < warm_iter; ++i)
    {
        cudaMemset(cudaRowCounter, 0, sizeof(int));
        if (meanElementsPerRow <= 2)
        {
            spmv_light_kernel<valT, 2, MAX_NUM_THREADS_PER_BLOCK / 2><<<ceil(rowA / (float)BlockDim), BlockDim>>>(
                cudaRowCounter, d_ptr, d_indices, d_val, d_vecX, d_vecY_perf, rowA);
        }
        else if (meanElementsPerRow <= 4)
        {
            spmv_light_kernel<valT, 4, MAX_NUM_THREADS_PER_BLOCK / 4><<<ceil(rowA / (float)BlockDim), BlockDim>>>(
                cudaRowCounter, d_ptr, d_indices, d_val, d_vecX, d_vecY_perf, rowA);
        }
        else if (meanElementsPerRow <= 64)
        {
            spmv_light_kernel<valT, 8, MAX_NUM_THREADS_PER_BLOCK / 8><<<ceil(rowA / (float)BlockDim), BlockDim>>>(
                cudaRowCounter, d_ptr, d_indices, d_val, d_vecX, d_vecY_perf, rowA);
        }
        else
        {
            spmv_light_kernel<valT, 32, MAX_NUM_THREADS_PER_BLOCK / 32><<<ceil(rowA / (float)BlockDim), BlockDim>>>(
                cudaRowCounter, d_ptr, d_indices, d_val, d_vecX, d_vecY_perf, rowA);
        }
    }
    cudaDeviceSynchronize();

    timer.start();
    for (int i = 0; i < test_iter; ++i)
    {
        cudaMemset(cudaRowCounter, 0, sizeof(int));
        if (meanElementsPerRow <= 2)
        {
            spmv_light_kernel<valT, 2, MAX_NUM_THREADS_PER_BLOCK / 2><<<ceil(rowA / (float)BlockDim), BlockDim>>>(
                cudaRowCounter, d_ptr, d_indices, d_val, d_vecX, d_vecY_perf, rowA);
        }
        else if (meanElementsPerRow <= 4)
        {
            spmv_light_kernel<valT, 4, MAX_NUM_THREADS_PER_BLOCK / 4><<<ceil(rowA / (float)BlockDim), BlockDim>>>(
                cudaRowCounter, d_ptr, d_indices, d_val, d_vecX, d_vecY_perf, rowA);
        }
        else if (meanElementsPerRow <= 64)
        {
            spmv_light_kernel<valT, 8, MAX_NUM_THREADS_PER_BLOCK / 8><<<ceil(rowA / (float)BlockDim), BlockDim>>>(
                cudaRowCounter, d_ptr, d_indices, d_val, d_vecX, d_vecY_perf, rowA);
        }
        else
        {
            spmv_light_kernel<valT, 32, MAX_NUM_THREADS_PER_BLOCK / 32><<<ceil(rowA / (float)BlockDim), BlockDim>>>(
                cudaRowCounter, d_ptr, d_indices, d_val, d_vecX, d_vecY_perf, rowA);
        }
    }
    float total_loop_time_ms = timer.stop();

    cudaMemset(d_vecY_accu, 0.0, sizeof(valT) * rowA);
    cudaMemset(cudaRowCounter, 0, sizeof(int));
    if (meanElementsPerRow <= 2)
    {
        spmv_light_kernel<valT, 2, MAX_NUM_THREADS_PER_BLOCK / 2><<<ceil(rowA / (float)BlockDim), BlockDim>>>(
            cudaRowCounter, d_ptr, d_indices, d_val, d_vecX, d_vecY_accu, rowA);
    }
    else if (meanElementsPerRow <= 4)
    {
        spmv_light_kernel<valT, 4, MAX_NUM_THREADS_PER_BLOCK / 4><<<ceil(rowA / (float)BlockDim), BlockDim>>>(
            cudaRowCounter, d_ptr, d_indices, d_val, d_vecX, d_vecY_accu, rowA);
    }
    else if (meanElementsPerRow <= 64)
    {
        spmv_light_kernel<valT, 8, MAX_NUM_THREADS_PER_BLOCK / 8><<<ceil(rowA / (float)BlockDim), BlockDim>>>(
            cudaRowCounter, d_ptr, d_indices, d_val, d_vecX, d_vecY_accu, rowA);
    }
    else
    {
        spmv_light_kernel<valT, 32, MAX_NUM_THREADS_PER_BLOCK / 32><<<ceil(rowA / (float)BlockDim), BlockDim>>>(
            cudaRowCounter, d_ptr, d_indices, d_val, d_vecX, d_vecY_accu, rowA);
    }

    cudaDeviceSynchronize();
    CUDA_CHECK_ERROR(cudaGetLastError());

    *cdTime = (double)total_loop_time_ms / test_iter;
    double cd_gflops = (double)((long)nnzA * 2) / (total_loop_time_ms * 1e6);

    CUDA_CHECK_ERROR(cudaMemcpy(Y_val, d_vecY_accu, sizeof(valT) * rowA, cudaMemcpyDeviceToHost));
    
    cudaFree(d_vecY_perf);
    cudaFree(d_vecY_accu);
    cudaFree(d_vecX);
    cudaFree(d_val);
    cudaFree(d_indices);
    cudaFree(d_ptr);
    cudaFree(cudaRowCounter);
}