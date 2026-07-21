#include "../include/common.h"
#include "SPIKeMV.h"


// External declaration of SPIKeSpMV_kernel, defined in SPIKeSpMV.cu
template <int P_NNZ, int BLOCK_SIZE>
__global__ void SPIKeSpMV_kernel(valT *__restrict__ d_val,
                                   int *__restrict__ d_ptr,
                                   int *__restrict__ d_cols,
                                   int rowA,
                                   valT *__restrict__ d_x,
                                   valT *__restrict__ d_y,
                                   int *__restrict__ start_row);

// External declaration of pre_start_rowPerTile, defined in SPIKeSpMV.cu
__global__ void pre_start_rowPerTile(const int *__restrict__ row_ptr,
                                     const int m,
                                     int *__restrict__ start_row,
                                     int tileSize);

// =====================================================================
// SPIKeMV interface implementation for external callers
// =====================================================================
//TODO: code generation for interface

SPIKeMV_Data* SPIKeMV_pre(valT *csrVal, int *csrRowPtr, int *csrColInd,
                              int rowA, int colA, int nnzA)
{
  // Allocate the SPIKeMV_Data structure
  SPIKeMV_Data* data = (SPIKeMV_Data*)malloc(sizeof(SPIKeMV_Data));
  if (!data) {
    printf("Error: Failed to allocate SPIKeMV_Data structure\n");
    return nullptr;
  }
  
  // Set parameters
  data->rowA = rowA;
  data->colA = colA;
  data->nnzA = nnzA;
  
  const int BLOCK_SIZE = 128;
  const int P_NNZ = 4;
  data->work_blocks = nnzA / (P_NNZ * BLOCK_SIZE) + ((nnzA % (P_NNZ * BLOCK_SIZE) == 0) ? 0 : 1);
  data->shared_mem_size = BLOCK_SIZE * P_NNZ * sizeof(valT);
  
  // Allocate GPU memory
  CUDA_CHECK_ERROR(cudaMalloc(&data->d_val, sizeof(valT) * nnzA));
  CUDA_CHECK_ERROR(cudaMalloc(&data->d_indices, sizeof(int) * nnzA));
  CUDA_CHECK_ERROR(cudaMalloc(&data->d_ptr, sizeof(int) * (rowA + 2)));
  CUDA_CHECK_ERROR(cudaMalloc(&data->d_vecX, sizeof(valT) * colA));
  CUDA_CHECK_ERROR(cudaMalloc(&data->d_vecY, sizeof(valT) * rowA));
  
  const int start_row_len = data->work_blocks + 1;
  CUDA_CHECK_ERROR(cudaMalloc(&data->d_start_row, sizeof(int) * start_row_len));
  
  // copy CSR data
  CUDA_CHECK_ERROR(cudaMemcpy(data->d_val, csrVal, sizeof(valT) * nnzA, cudaMemcpyHostToDevice));
  CUDA_CHECK_ERROR(cudaMemcpy(data->d_indices, csrColInd, sizeof(int) * nnzA, cudaMemcpyHostToDevice));
  CUDA_CHECK_ERROR(cudaMemcpy(data->d_ptr, csrRowPtr, sizeof(int) * (rowA + 2), cudaMemcpyHostToDevice));
  
  // prepare start_row
  CUDA_CHECK_ERROR(cudaMemset(data->d_start_row, 0, sizeof(int) * start_row_len));
  
  // Preprocessing: pre_start_rowPerTile
  int tileNnz = BLOCK_SIZE * P_NNZ;
  pre_start_rowPerTile<<<divup<uint32_t>(rowA + 1, 128), 128>>>(data->d_ptr, rowA,
                                                                data->d_start_row,
                                                                tileNnz);
  CUDA_CHECK_ERROR(cudaDeviceSynchronize());
  CUDA_CHECK_ERROR(cudaGetLastError());
  
  printf("SPIKeMV done: Matrix %dx%d, NNZ=%d\n", rowA, colA, nnzA);
  
  return data;
}

void SPIKeMV(SPIKeMV_Data *data, valT *X_val, valT *Y_val)
{
  if (!data) {
    printf("Error: SPIKeMV_Data is null\n");
    return;
  }
  
  // prepare vector
  CUDA_CHECK_ERROR(cudaMemcpy(data->d_vecX, X_val, sizeof(valT) * data->colA, cudaMemcpyHostToDevice));
  CUDA_CHECK_ERROR(cudaMemset(data->d_vecY, 0, sizeof(valT) * data->rowA));
  
  // Invoke SPIKeSpMV_kernel once
  const int BLOCK_SIZE = 128;
  const int P_NNZ = 4;
  
  SPIKeSpMV_kernel<P_NNZ, BLOCK_SIZE><<<data->work_blocks, BLOCK_SIZE, data->shared_mem_size>>>(
    data->d_val, data->d_ptr, data->d_indices, data->rowA, data->d_vecX, data->d_vecY, data->d_start_row);
  
  CUDA_CHECK_ERROR(cudaDeviceSynchronize());
  CUDA_CHECK_ERROR(cudaGetLastError());
  
  // Copy the result vector back to the CPU
  CUDA_CHECK_ERROR(cudaMemcpy(Y_val, data->d_vecY, sizeof(valT) * data->rowA, cudaMemcpyDeviceToHost));
}

void SPIKeMV_free(SPIKeMV_Data *data)
{
  if (!data) return;
  
  // Release GPU memory
  if (data->d_val) cudaFree(data->d_val);
  if (data->d_indices) cudaFree(data->d_indices);
  if (data->d_ptr) cudaFree(data->d_ptr);
  if (data->d_start_row) cudaFree(data->d_start_row);
  if (data->d_vecX) cudaFree(data->d_vecX);
  if (data->d_vecY) cudaFree(data->d_vecY);
  
  // Release the structure
  free(data);
  
  printf("SPIKeMV resources released\n");
}
