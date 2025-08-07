#include "common.h"

template <unsigned int threads_per_row>
__device__ __forceinline__ valT warpReduceSum(valT sum)
{
    if (threads_per_row >= 32)
        sum += __shfl_down_sync(0xffffffff, sum, 16); // 0-16, 1-17, 2-18, etc.
    if (threads_per_row >= 16)
        sum += __shfl_down_sync(0xffffffff, sum, 8); // 0-8, 1-9, 2-10, etc.
    if (threads_per_row >= 8)
        sum += __shfl_down_sync(0xffffffff, sum, 4); // 0-4, 1-5, 2-6, etc.
    if (threads_per_row >= 4)
        sum += __shfl_down_sync(0xffffffff, sum, 2); // 0-2, 1-3, 4-6, 5-7, etc.
    if (threads_per_row >= 2)
        sum += __shfl_down_sync(0xffffffff, sum, 1); // 0-1, 2-3, 4-5, etc.
    return sum;
}

template <typename ValueType, unsigned int VECTORS_PER_BLOCK, unsigned int THREADS_PER_VECTOR>
__global__ void spmv_cusp_kernel(ValueType *__restrict__ y,
                                 const ValueType *__restrict__ A_value,
                                 const int *__restrict__ A_col_index,
                                 const int *__restrict__ A_row_offset,
                                 const ValueType *__restrict__ x,
                                 int row_num)
{
    const int thread_id = blockDim.x * blockIdx.x + threadIdx.x;    // global thread index
    const int thread_lane = threadIdx.x & (THREADS_PER_VECTOR - 1); // thread index within the vector/row
    const int row_id = thread_id / THREADS_PER_VECTOR;              // global vector index
    if (row_id < row_num)
    {
        const int row_start = A_row_offset[row_id]; // same as: row_start = Ap[row];
        const int row_end = A_row_offset[row_id + 1];

        // initialize local sum
        ValueType sum = 0;

        // accumulate local sums
        for (int jj = row_start + thread_lane; jj < row_end; jj += THREADS_PER_VECTOR)
            sum += A_value[jj] * x[A_col_index[jj]];

        sum = warpReduceSum<THREADS_PER_VECTOR>(sum);
        if (thread_lane == 0)
        {
            y[row_id] = sum;
        }
    }
}

template <typename ValueType, unsigned int VECTORS_PER_BLOCK, unsigned int THREADS_PER_VECTOR>
__global__ void spmv_cusp_kernel_L(ValueType *__restrict__ y,
                                   const ValueType *__restrict__ A_value,
                                   const int *__restrict__ A_col_index,
                                   const int *__restrict__ A_row_offset,
                                   const ValueType *__restrict__ x,
                                   int row_num)
{
    const int thread_id = blockDim.x * blockIdx.x + threadIdx.x;    // global thread index
    const int thread_lane = threadIdx.x & (THREADS_PER_VECTOR - 1); // thread index within the vector/row
    const int row_id = thread_id / THREADS_PER_VECTOR;              // global vector index
    const int lane_id = threadIdx.x % 32;                           // global vector index

    // if(row_id < row_num && threadIdx.x == 0)
    // {
    //     if (y[row_id] != 0) printf("\ny[%ld] = %f\n", row_id,y[row_id]);
    // }

    if (row_id < row_num)
    {
        const int row_start = A_row_offset[row_id]; // same as: row_start = Ap[row];
        const int row_end = A_row_offset[row_id + 1];

        // initialize local sum
        ValueType sum = 0;

        // accumulate local sums
        for (int jj = row_start + thread_lane; jj < row_end; jj += THREADS_PER_VECTOR)
            sum += A_value[jj] * x[A_col_index[jj]];

        for (int offset = 16; offset > 0; offset >>= 1)
        {
            sum += __shfl_down_sync(0xffffffff, sum, offset);
        }

        if (lane_id == 0)
        {
            atomicAdd(&y[row_id], sum);
            // y[row_id] = sum;
            // y[row_id] = s_tmp[0] + s_tmp[1] + s_tmp[2] + s_tmp[3];
        }
    }
}

void cuspSpMV(valT *csrVal, int *csrRowPtr, int *csrColInd,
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
    // cudaMemcpy(d_vecY_csr, ((float *)vecY_csr->values), sizeof(float) * vecY->n, cudaMemcpyHostToDevice);
    // cudaMemset(d_vecY_csr, 0.0, sizeof(float) * (vecY->n));

    // spmv_cusp_kernel<<<blocks, threads>>>(d_vecY_csr, d_val, d_indices, d_ptr, d_vecX_csr, vecY->n, matA_csr->nnz);
    double mean_col_num = ((double)nnzA + (double)(rowA - 1)) / (double)rowA;
    double accum = 0.0, max = 0.0;
    for (int row_id = 1; row_id < rowA; row_id++)
    {
        double row_nnz_tmp = (double)csrRowPtr[row_id + 1] - (double)csrRowPtr[row_id];
        max = (max < row_nnz_tmp) ? row_nnz_tmp : max;
        accum += abs(row_nnz_tmp - mean_col_num);
    }
    // printf("\n  The average col num is: %lf\n", mean_col_num);
    // // printf("\n  The variance is: %lf\n", (accum / matA->row));
    // printf("\n  The max nnz per row is: %lf\n", (max));
    // printf("\n  lat_time: %lf\n", (max / mean_col_num));

    // Pre-processing (no pre-processing in original algorithm)
    *cdPre = 0.0;

    int warm_iter = 200;
    int test_iter = 4000;

    // Warm-up iterations
    for (int i = 0; i < warm_iter; ++i)
    {
        // cudaMemset(d_vecY_csr, 0.0, sizeof(float) * (vecY->n)); //TODO: Accuracy test

        if (mean_col_num <= 2)
        {
            const int THREADS_PER_VECTOR = 2;
            const unsigned int VECTORS_PER_BLOCK = 128;
            const unsigned int NUM_BLOCKS = static_cast<unsigned int>((rowA + (VECTORS_PER_BLOCK - 1)) / VECTORS_PER_BLOCK);
            spmv_cusp_kernel<valT, VECTORS_PER_BLOCK, THREADS_PER_VECTOR><<<NUM_BLOCKS, 256>>>(d_vecY_perf, d_val, d_indices, d_ptr, d_vecX, rowA);
        }
        else if (mean_col_num > 2 && mean_col_num <= 4)
        {
            const int THREADS_PER_VECTOR = 4;
            const unsigned int VECTORS_PER_BLOCK = 64;
            const unsigned int NUM_BLOCKS = static_cast<unsigned int>((rowA + (VECTORS_PER_BLOCK - 1)) / VECTORS_PER_BLOCK);
            spmv_cusp_kernel<valT, VECTORS_PER_BLOCK, THREADS_PER_VECTOR><<<NUM_BLOCKS, 256>>>(d_vecY_perf, d_val, d_indices, d_ptr, d_vecX, rowA);
        }
        else if (mean_col_num > 4 && mean_col_num <= 8)
        {
            const int THREADS_PER_VECTOR = 8;
            const unsigned int VECTORS_PER_BLOCK = 32;
            const unsigned int NUM_BLOCKS = static_cast<unsigned int>((rowA + (VECTORS_PER_BLOCK - 1)) / VECTORS_PER_BLOCK);
            spmv_cusp_kernel<valT, VECTORS_PER_BLOCK, THREADS_PER_VECTOR><<<NUM_BLOCKS, 256>>>(d_vecY_perf, d_val, d_indices, d_ptr, d_vecX, rowA);
        }
        else if (mean_col_num > 8 && mean_col_num <= 16)
        {
            const int THREADS_PER_VECTOR = 16;
            const unsigned int VECTORS_PER_BLOCK = 16;
            const unsigned int NUM_BLOCKS = static_cast<unsigned int>((rowA + (VECTORS_PER_BLOCK - 1)) / VECTORS_PER_BLOCK);
            spmv_cusp_kernel<valT, VECTORS_PER_BLOCK, THREADS_PER_VECTOR><<<NUM_BLOCKS, 256>>>(d_vecY_perf, d_val, d_indices, d_ptr, d_vecX, rowA);
        }
        else if (mean_col_num > 16)
        {
            const int THREADS_PER_VECTOR = 32;
            const unsigned int VECTORS_PER_BLOCK = 8;
            const unsigned int NUM_BLOCKS = static_cast<unsigned int>((rowA + (VECTORS_PER_BLOCK - 1)) / VECTORS_PER_BLOCK);
            spmv_cusp_kernel<valT, VECTORS_PER_BLOCK, THREADS_PER_VECTOR><<<NUM_BLOCKS, 256>>>(d_vecY_perf, d_val, d_indices, d_ptr, d_vecX, rowA);
        }
        // else if (mean_col_num > 32 && mean_col_num <= 64)
        // {
        //     const int THREADS_PER_VECTOR = 64;
        //     const unsigned int VECTORS_PER_BLOCK = 4;
        //     const unsigned int NUM_BLOCKS = static_cast<unsigned int>((vecY->n + (VECTORS_PER_BLOCK - 1)) / VECTORS_PER_BLOCK);
        //     spmv_cusp_kernel_L<float, VECTORS_PER_BLOCK, THREADS_PER_VECTOR><<<NUM_BLOCKS, 256>>>(d_vecY_csr, d_val, d_indices, d_ptr, d_vecX_csr, vecY->n);
        // }
        // else if (mean_col_num > 64)
        // {
        //     const int THREADS_PER_VECTOR = 256;
        //     const unsigned int VECTORS_PER_BLOCK = 1;
        //     const unsigned int NUM_BLOCKS = static_cast<unsigned int>((vecY->n + (VECTORS_PER_BLOCK - 1)) / VECTORS_PER_BLOCK);
        //     spmv_cusp_kernel_L<float, VECTORS_PER_BLOCK, THREADS_PER_VECTOR><<<NUM_BLOCKS, 256>>>(d_vecY_csr, d_val, d_indices, d_ptr, d_vecX_csr, vecY->n);
        // }
    }
    cudaDeviceSynchronize();

    timer.start();
    for (int i = 0; i < test_iter; i++)
    {
        // cudaMemset(d_vecY_csr, 0.0, sizeof(float) * (vecY->n)); //TODO: Accuracy test

        if (mean_col_num <= 2)
        {
            const int THREADS_PER_VECTOR = 2;
            const unsigned int VECTORS_PER_BLOCK = 128;
            const unsigned int NUM_BLOCKS = static_cast<unsigned int>((rowA + (VECTORS_PER_BLOCK - 1)) / VECTORS_PER_BLOCK);
            spmv_cusp_kernel<valT, VECTORS_PER_BLOCK, THREADS_PER_VECTOR><<<NUM_BLOCKS, 256>>>(d_vecY_perf, d_val, d_indices, d_ptr, d_vecX, rowA);
        }
        else if (mean_col_num > 2 && mean_col_num <= 4)
        {
            const int THREADS_PER_VECTOR = 4;
            const unsigned int VECTORS_PER_BLOCK = 64;
            const unsigned int NUM_BLOCKS = static_cast<unsigned int>((rowA + (VECTORS_PER_BLOCK - 1)) / VECTORS_PER_BLOCK);
            spmv_cusp_kernel<valT, VECTORS_PER_BLOCK, THREADS_PER_VECTOR><<<NUM_BLOCKS, 256>>>(d_vecY_perf, d_val, d_indices, d_ptr, d_vecX, rowA);
        }
        else if (mean_col_num > 4 && mean_col_num <= 8)
        {
            const int THREADS_PER_VECTOR = 8;
            const unsigned int VECTORS_PER_BLOCK = 32;
            const unsigned int NUM_BLOCKS = static_cast<unsigned int>((rowA + (VECTORS_PER_BLOCK - 1)) / VECTORS_PER_BLOCK);
            spmv_cusp_kernel<valT, VECTORS_PER_BLOCK, THREADS_PER_VECTOR><<<NUM_BLOCKS, 256>>>(d_vecY_perf, d_val, d_indices, d_ptr, d_vecX, rowA);
        }
        else if (mean_col_num > 8 && mean_col_num <= 16)
        {
            const int THREADS_PER_VECTOR = 16;
            const unsigned int VECTORS_PER_BLOCK = 16;
            const unsigned int NUM_BLOCKS = static_cast<unsigned int>((rowA + (VECTORS_PER_BLOCK - 1)) / VECTORS_PER_BLOCK);
            spmv_cusp_kernel<valT, VECTORS_PER_BLOCK, THREADS_PER_VECTOR><<<NUM_BLOCKS, 256>>>(d_vecY_perf, d_val, d_indices, d_ptr, d_vecX, rowA);
        }
        else if (mean_col_num > 16)
        {
            const int THREADS_PER_VECTOR = 32;
            const unsigned int VECTORS_PER_BLOCK = 8;
            const unsigned int NUM_BLOCKS = static_cast<unsigned int>((rowA + (VECTORS_PER_BLOCK - 1)) / VECTORS_PER_BLOCK);
            spmv_cusp_kernel<valT, VECTORS_PER_BLOCK, THREADS_PER_VECTOR><<<NUM_BLOCKS, 256>>>(d_vecY_perf, d_val, d_indices, d_ptr, d_vecX, rowA);
        }
        // else if (mean_col_num > 32 && mean_col_num <= 64)
        // {
        //     const int THREADS_PER_VECTOR = 64;
        //     const unsigned int VECTORS_PER_BLOCK = 4;
        //     const unsigned int NUM_BLOCKS = static_cast<unsigned int>((vecY->n + (VECTORS_PER_BLOCK - 1)) / VECTORS_PER_BLOCK);
        //     spmv_cusp_kernel_L<float, VECTORS_PER_BLOCK, THREADS_PER_VECTOR><<<NUM_BLOCKS, 256>>>(d_vecY_csr, d_val, d_indices, d_ptr, d_vecX_csr, vecY->n);
        // }
        // else if (mean_col_num > 64)
        // {
        //     const int THREADS_PER_VECTOR = 256;
        //     const unsigned int VECTORS_PER_BLOCK = 1;
        //     const unsigned int NUM_BLOCKS = static_cast<unsigned int>((vecY->n + (VECTORS_PER_BLOCK - 1)) / VECTORS_PER_BLOCK);
        //     spmv_cusp_kernel_L<float, VECTORS_PER_BLOCK, THREADS_PER_VECTOR><<<NUM_BLOCKS, 256>>>(d_vecY_csr, d_val, d_indices, d_ptr, d_vecX_csr, vecY->n);
        // }
    }
    float total_loop_time_ms = timer.stop();

    cudaMemset(d_vecY_accu, 0.0, sizeof(valT) * rowA);
    if (mean_col_num <= 2)
    {
        const int THREADS_PER_VECTOR = 2;
        const unsigned int VECTORS_PER_BLOCK = 128;
        const unsigned int NUM_BLOCKS = static_cast<unsigned int>((rowA + (VECTORS_PER_BLOCK - 1)) / VECTORS_PER_BLOCK);
        spmv_cusp_kernel<valT, VECTORS_PER_BLOCK, THREADS_PER_VECTOR><<<NUM_BLOCKS, 256>>>(d_vecY_accu, d_val, d_indices, d_ptr, d_vecX, rowA);
    }
    else if (mean_col_num > 2 && mean_col_num <= 4)
    {
        const int THREADS_PER_VECTOR = 4;
        const unsigned int VECTORS_PER_BLOCK = 64;
        const unsigned int NUM_BLOCKS = static_cast<unsigned int>((rowA + (VECTORS_PER_BLOCK - 1)) / VECTORS_PER_BLOCK);
        spmv_cusp_kernel<valT, VECTORS_PER_BLOCK, THREADS_PER_VECTOR><<<NUM_BLOCKS, 256>>>(d_vecY_accu, d_val, d_indices, d_ptr, d_vecX, rowA);
    }
    else if (mean_col_num > 4 && mean_col_num <= 8)
    {
        const int THREADS_PER_VECTOR = 8;
        const unsigned int VECTORS_PER_BLOCK = 32;
        const unsigned int NUM_BLOCKS = static_cast<unsigned int>((rowA + (VECTORS_PER_BLOCK - 1)) / VECTORS_PER_BLOCK);
        spmv_cusp_kernel<valT, VECTORS_PER_BLOCK, THREADS_PER_VECTOR><<<NUM_BLOCKS, 256>>>(d_vecY_accu, d_val, d_indices, d_ptr, d_vecX, rowA);
    }
    else if (mean_col_num > 8 && mean_col_num <= 16)
    {
        const int THREADS_PER_VECTOR = 16;
        const unsigned int VECTORS_PER_BLOCK = 16;
        const unsigned int NUM_BLOCKS = static_cast<unsigned int>((rowA + (VECTORS_PER_BLOCK - 1)) / VECTORS_PER_BLOCK);
        spmv_cusp_kernel<valT, VECTORS_PER_BLOCK, THREADS_PER_VECTOR><<<NUM_BLOCKS, 256>>>(d_vecY_accu, d_val, d_indices, d_ptr, d_vecX, rowA);
    }
    else if (mean_col_num > 16)
    {
        const int THREADS_PER_VECTOR = 32;
        const unsigned int VECTORS_PER_BLOCK = 8;
        const unsigned int NUM_BLOCKS = static_cast<unsigned int>((rowA + (VECTORS_PER_BLOCK - 1)) / VECTORS_PER_BLOCK);
        spmv_cusp_kernel<valT, VECTORS_PER_BLOCK, THREADS_PER_VECTOR><<<NUM_BLOCKS, 256>>>(d_vecY_accu, d_val, d_indices, d_ptr, d_vecX, rowA);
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
}