#pragma once

#include <map>
#include <algorithm>
#include <cstring>
#include <cstdio>
#include <omp.h>
#include <cstdlib>
#include <iostream>
#include <vector>
#include <cstdint>
#include <fstream>
#include <filesystem>
#include <array>
#include <cstddef>

#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_fp16.hpp>
#include <mma.h>
#include <thrust/sort.h>
#include <thrust/device_vector.h>
#include <thrust/unique.h>
#include <thrust/copy.h>
#include <parallel/algorithm>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <sys/time.h>
#include <math.h>

#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <cusparse.h>
#include <cublas_v2.h>

#ifdef fp64
#define valT double
#define VAL_CUDA_R_TYPE CUDA_R_64F
#define BUF_CUDA_R_TYPE CUDA_R_64F
#else
#define valT float
#define BUF_CUDA_R_TYPE CUDA_R_32F
#define VAL_CUDA_R_TYPE CUDA_R_32F
#endif

#define CUDA_CHECK_ERROR(call)                                            \
    {                                                                     \
        cudaError_t err = call;                                           \
        if (err != cudaSuccess)                                           \
        {                                                                 \
            fprintf(stderr, "CUDA Error: %s (error code: %d) at %s:%d\n", \
                    cudaGetErrorString(err), err, __FILE__, __LINE__);    \
            exit(EXIT_FAILURE);                                           \
        }                                                                 \
    }

template <typename T>
__host__ __device__ __forceinline__ T divup(T a, T b)
{
    return (a + b - 1) / b;
}

class CudaTimer
{
public:
    /**
     * @brief Constructor that creates two CUDA events for timing
     */
    CudaTimer()
    {
        // It is good practice to check whether CUDA API calls succeed
        cudaError_t err_start = cudaEventCreate(&start_event);
        cudaError_t err_stop = cudaEventCreate(&stop_event);
        if (err_start != cudaSuccess || err_stop != cudaSuccess)
        {
            std::cerr << "Failed to create CUDA events!" << std::endl;
        }
    }

    /**
     * @brief Destructor that destroys the created CUDA events to prevent resource leaks
     */
    ~CudaTimer()
    {
        cudaEventDestroy(start_event);
        cudaEventDestroy(stop_event);
    }

    // --- Disable copy and assignment ---
    // Delete the copy constructor and copy-assignment operator to prevent users from
    // accidentally copying timer objects, which could destroy the same CUDA events
    // multiple times and cause runtime errors
    CudaTimer(const CudaTimer &) = delete;
    CudaTimer &operator=(const CudaTimer &) = delete;

    /**
     * @brief Start timing by recording a start point on the GPU stream
     */
    void start()
    {
        cudaEventRecord(start_event, 0); // Record the event on the default stream
    }

    /**
     * @brief Stop timing and return the elapsed time
     * @return float GPU execution time between start() and stop(), in milliseconds
     *
     * This function records a stop event and synchronizes on it to ensure accurate timing
     */
    float stop()
    {
        float elapsed_ms = 0.0f;
        cudaEventRecord(stop_event, 0);                             // Record the stop event on the default stream
        cudaEventSynchronize(stop_event);                           // Block the CPU until the stop event completes on the GPU
        cudaEventElapsedTime(&elapsed_ms, start_event, stop_event); // Compute the elapsed time between the two events
        return elapsed_ms;
    }

private:
    cudaEvent_t start_event; // Start-event handle
    cudaEvent_t stop_event;  // Stop-event handle
};

inline void initVec(valT *vec, int length)
{

    for (int i = 0; i < length; ++i)
    {
        vec[i] = static_cast<valT>(static_cast<float>(i % 15));
    }
}

#define CHECK_CUDA(func)                                                                                                                                             \
    {                                                                                                                                                                \
        cudaError_t status = (func);                                                                                                                                 \
        if (status != cudaSuccess)                                                                                                                                   \
        {                                                                                                                                                            \
            throw std::runtime_error("CUDA API failed at " + std::string(__FILE__) + ":" + std::to_string(__LINE__) + " with error: " + cudaGetErrorString(status)); \
        }                                                                                                                                                            \
    }


#define CHECK_CUSPARSE(func)                                                                                                                                                 \
    {                                                                                                                                                                        \
        cusparseStatus_t status = (func);                                                                                                                                    \
        if (status != CUSPARSE_STATUS_SUCCESS)                                                                                                                               \
        {                                                                                                                                                                    \
            throw std::runtime_error("CUSPARSE API failed at " + std::string(__FILE__) + ":" + std::to_string(__LINE__) + " with error: " + cusparseGetErrorString(status)); \
        }                                                                                                                                                                    \
    }
    

__global__ void pre_start_rowPerTile(const int *__restrict__ row_ptr,
                                     const int m,
                                     int *__restrict__ start_row,
                                     int tileSize);
