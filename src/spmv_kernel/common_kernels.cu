#include "common.h"

__global__ void pre_start_rowPerTile(const int *__restrict__ row_ptr,
                                     const int m,
                                     int *__restrict__ start_row,
                                     int tileSize)
{
  const int row_id = blockIdx.x * blockDim.x + threadIdx.x;
  if (row_id >= m) return;
  
  const int a = row_ptr[row_id];
  const int b = row_ptr[row_id + 1];
  if (a == b) return;
  
  const int start_block = divup<int>(a, tileSize);
  const int end_block = (b - 1) / tileSize;
  for (int i = start_block; i <= end_block; ++i) {
    if (i >= start_block) {
      start_row[i] = row_id;
    }
  }
}