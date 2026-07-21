#include "common.h"



template <int TILE_NNZ, int BLOCK_SIZE>
__device__ __forceinline__ void
red_row_block(const int tid_in_block, const int block_id,
              const int tileStartRow,
              const int *__restrict__ row_ptr,
              const valT *__restrict__ smem, valT *__restrict__ y)
{
  constexpr int num_warps = BLOCK_SIZE >> 5;
  __shared__ valT warp_results[num_warps];
  const int reduce_start_idx = max((int)0, row_ptr[tileStartRow] - block_id * TILE_NNZ);
  const int reduce_end_idx = min(TILE_NNZ, row_ptr[tileStartRow + 1] - block_id * TILE_NNZ);

  valT thread_sum = 0;
  for (int j = reduce_start_idx + tid_in_block; j < reduce_end_idx; j += BLOCK_SIZE)
  {
    thread_sum += smem[j];
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1)
  {
    thread_sum += __shfl_down_sync(0xffffffff, thread_sum, offset);
  }
  const int warp_id = tid_in_block >> 5;
  const int lane_id = tid_in_block & 31;
  if (lane_id == 0)
  {
    warp_results[warp_id] = thread_sum;
  }
  __syncthreads();

  if (tid_in_block == 0)
  {
    valT final_sum = 0;
    for (int i = 0; i < num_warps; i++)
    {
      final_sum += warp_results[i];
    }
    atomicAdd(y + tileStartRow, final_sum);
  }
}

template <int TILE_NNZ, int BLOCK_SIZE>
__device__ __forceinline__ void red_row_thread(const int tid_in_block, const int block_id,
                                               const int tileStartRow, const int tileEndRow,
                                               const int *__restrict__ row_ptr,
                                               const valT *__restrict__ smem, valT *__restrict__ y)
{
  int reduce_row_id = tileStartRow + tid_in_block;
  int nnz_id_before = block_id * TILE_NNZ;
  for (; reduce_row_id < tileEndRow; reduce_row_id += BLOCK_SIZE)
  {
    valT sum = 0;
    const int reduce_start_idx = max((int)0, row_ptr[reduce_row_id] - nnz_id_before);
    const int reduce_end_idx = min(TILE_NNZ, row_ptr[reduce_row_id + 1] - nnz_id_before);
    for (int i = reduce_start_idx; i < reduce_end_idx; i++)
    {
      sum += smem[i];
    }
    // atomicAdd(y + reduce_row_id, sum);
    if (reduce_row_id == tileStartRow || reduce_row_id == tileEndRow - 1)
    {
      atomicAdd(y + reduce_row_id, sum);
    }
    else
    {
      y[reduce_row_id] = sum;
    }
  }
}

template <int VEC_SIZE>
__device__ __forceinline__ valT warpReduceSum(valT sum)
{
  if (VEC_SIZE >= 32)
    sum += __shfl_down_sync(0xffffffff, sum, 16); // 0-16, 1-17, 2-18, etc.
  if (VEC_SIZE >= 16)
    sum += __shfl_down_sync(0xffffffff, sum, 8); // 0-8, 1-9, 2-10, etc.
  if (VEC_SIZE >= 8)
    sum += __shfl_down_sync(0xffffffff, sum, 4); // 0-4, 1-5, 2-6, etc.
  if (VEC_SIZE >= 4)
    sum += __shfl_down_sync(0xffffffff, sum, 2); // 0-2, 1-3, 4-6, 5-7, etc.
  if (VEC_SIZE >= 2)
    sum += __shfl_down_sync(0xffffffff, sum, 1); // 0-1, 2-3, 4-5, etc.
  return sum;
}

template <int TILE_NNZ, int BLOCK_SIZE, int VECTOR_SIZE>
__device__ __forceinline__ void
red_row_vector(const int tid_in_block, const int block_id,
               const int tileStartRow, const int tileEndRow,
               const int *__restrict__ row_ptr, const valT *__restrict__ smem, valT *__restrict__ y)
{
  const int vec_num = BLOCK_SIZE / VECTOR_SIZE;
  const int vec_id = tid_in_block / VECTOR_SIZE;
  const int tid_in_vec = tid_in_block & (VECTOR_SIZE - 1);

  int reduce_row_id = tileStartRow + vec_id;

  for (; reduce_row_id < tileEndRow; reduce_row_id += vec_num)
  {
    const int reduce_start_idx = max((int)0, row_ptr[reduce_row_id] - block_id * TILE_NNZ);
    const int reduce_end_idx = min((int)TILE_NNZ, row_ptr[reduce_row_id + 1] - block_id * TILE_NNZ);
    valT sum = 0;
    for (int i = reduce_start_idx + tid_in_vec; i < reduce_end_idx; i += VECTOR_SIZE)
    {
      sum += smem[i];
    }
    sum = warpReduceSum<VECTOR_SIZE>(sum);
    if (tid_in_vec == 0)
    {
      if (reduce_row_id == tileStartRow || reduce_row_id == tileEndRow - 1)
      {
        atomicAdd(y + reduce_row_id, sum);
      }
      else
      {
        y[reduce_row_id] = sum;
      }
    }
  }
}

// Modified function: accept precomputed longest-row information to avoid repeated work
template <int TILE_NNZ, int BLOCK_SIZE>
__device__ __forceinline__ void
red_row_long_short_specialized(
    const int n_reduce_rows_num, const int tid_in_block, const int block_id,
    const int tileStartRow, const int tileEndRow, const int tile_start_nnz,
    const int long_row_local_idx, const int long_row_len, const int LONG_ROW_THREADS,
    const int *__restrict__ row_ptr, const valT *__restrict__ smem, valT *__restrict__ y)
{
  // const int tile_end_nnz = tile_start_nnz + TILE_NNZ;
  // ====================================================================================
  // Stage 0: shared-memory declarations
  // ====================================================================================
  // s_final_sums stores the final results for all rows
  __shared__ valT s_final_sums[32];
  // s_warp_sums stores each warp's reduction result when processing long rows
  __shared__ valT s_warp_sums[BLOCK_SIZE / 32];

  // Initialize shared memory
  if (tid_in_block < 32)
  {
    s_final_sums[tid_in_block] = 0.0f;
  }

  __syncthreads(); // Synchronization point 1: ensure initialization is complete

  // ====================================================================================
  // Stage 2: asymmetric team-parallel execution using the supplied information directly
  // ====================================================================================

  // ------------------------------------
  //  Team A: Long Row Assault Team
  // ------------------------------------
  if (tid_in_block < LONG_ROW_THREADS)
  {
    if (long_row_local_idx != -1)
    {
      const int reduce_row_id = tileStartRow + long_row_local_idx;
      const int row_start_ptr = row_ptr[reduce_row_id];
      const int row_end_ptr = row_ptr[reduce_row_id + 1];

      const int reduce_start_idx = max((int)0, row_start_ptr - block_id * TILE_NNZ);
      const int reduce_end_idx = min((int)TILE_NNZ, row_end_ptr - block_id * TILE_NNZ);

      valT thread_sum = 0;
      for (int i = reduce_start_idx + tid_in_block; i < reduce_end_idx; i += LONG_ROW_THREADS)
      {
        thread_sum += smem[i];
      }

      // --- Optimization 2: efficient warp + shared-memory reduction ---
      // Step 1: intra-warp reduction
      for (int offset = 16; offset > 0; offset >>= 1)
      {
        thread_sum += __shfl_down_sync(0xFFFFFFFF, thread_sum, offset);
      }

      // Step 2: lane 0 of each warp writes the result to shared memory
      const int warp_id = tid_in_block >> 5;
      const int lane_id = tid_in_block & 31;
      if (lane_id == 0)
      {
        s_warp_sums[warp_id] = thread_sum;
      }
    }
  }
  // ------------------------------------
  //  Team B: Short Row Cleanup Crew
  // ------------------------------------
  else
  {
    const int team_tid = tid_in_block - LONG_ROW_THREADS;
    const int team_size = BLOCK_SIZE - LONG_ROW_THREADS;

    for (int i = team_tid; i < n_reduce_rows_num; i += team_size)
    {
      if (i == long_row_local_idx)
        continue;

      const int reduce_row_id = tileStartRow + i;
      const int reduce_start_idx = max((int)0, row_ptr[reduce_row_id] - block_id * TILE_NNZ);
      const int reduce_end_idx = min((int)TILE_NNZ, row_ptr[reduce_row_id + 1] - block_id * TILE_NNZ);

      const int len = reduce_end_idx - reduce_start_idx;
      valT sum = 0;

      // --- Optimization 1: fully unroll ultra-short rows ---
      // Handle the most common cases directly to avoid loop overhead
      switch (len)
      {
      case 1:
        sum = smem[reduce_start_idx];
        break;
      case 2:
        sum = smem[reduce_start_idx] + smem[reduce_start_idx + 1];
        break;
      case 3:
        sum = smem[reduce_start_idx] + smem[reduce_start_idx + 1] + smem[reduce_start_idx + 2];
        break;
      case 4:
        sum = smem[reduce_start_idx] + smem[reduce_start_idx + 1] + smem[reduce_start_idx + 2] + smem[reduce_start_idx + 3];
        break;
      case 0:
        break; // Length is 0, so sum remains 0
      default: // Keep the loop as a fallback for unexpectedly longer "short rows"
        for (int k = reduce_start_idx; k < reduce_end_idx; k++)
        {
          sum += smem[k];
        }
        break;
      }
      s_final_sums[i] = sum;
    }
  }

  __syncthreads(); // Synchronization point 2: ensure long-row warp reductions and short-row computations are complete

  // ====================================================================================
  // Stage 3: final aggregation and write-back
  // ====================================================================================
  // --- Optimization 2 (continued): final long-row reduction ---
  // The first warp aggregates the results from all warps
  if (tid_in_block < 32 && long_row_local_idx != -1)
  {
    const int num_warps = LONG_ROW_THREADS >> 5;
    valT final_long_row_sum = (tid_in_block < num_warps) ? s_warp_sums[tid_in_block] : 0.0;

    for (int offset = 16; offset > 0; offset >>= 1)
    {
      final_long_row_sum += __shfl_down_sync(0xFFFFFFFF, final_long_row_sum, offset);
    }

    if (tid_in_block == 0)
    {
      s_final_sums[long_row_local_idx] = final_long_row_sum;
    }
  }

  __syncthreads(); // Synchronization point 3: ensure the long-row result has been written to s_final_sums

  // Use the first n_reduce_rows_num threads to write all results back in parallel (logic unchanged)
  if (tid_in_block < n_reduce_rows_num)
  {
    const valT final_sum = s_final_sums[tid_in_block];
    if (final_sum == 0.0)
      return;

    const int final_row_id = tileStartRow + tid_in_block;
    // Use atomic adds for boundary rows and direct writes for interior rows
    if (final_row_id == tileStartRow || final_row_id == tileEndRow - 1)
    {
      atomicAdd(y + final_row_id, final_sum);
    }
    else
    {
      y[final_row_id] = final_sum;
    }
  }
}

// Modified function: reduce redundant computation while returning the decision and longest-row information
template <int TILE_NNZ>
__device__ __forceinline__ void
is_imbalanced_warp(const int tileStartRow, const int n_reduce_rows_num,
                   const int *__restrict__ d_ptr,
                   const int tid_in_block, const int tile_start_nnz,
                   bool &decision, int &max_len, int &max_idx)
{
  const int tile_end_nnz = tile_start_nnz + TILE_NNZ;
  const int lane_id = tid_in_block & 31;
  int my_len = 0;
  if (lane_id < n_reduce_rows_num)
  {
    const int my_row_idx = tileStartRow + lane_id;
    const int row_start = d_ptr[my_row_idx];
    const int row_end = d_ptr[my_row_idx + 1];
    const int tile_row_start = max(row_start, tile_start_nnz);
    const int tile_row_end = min(row_end, tile_end_nnz);
    my_len = max(0, tile_row_end - tile_row_start);
  }
  max_len = my_len;
  max_idx = lane_id;

#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1)
  {
    int remote_len = __shfl_down_sync(0xFFFFFFFF, max_len, offset);
    int remote_idx = __shfl_down_sync(0xFFFFFFFF, max_idx, offset);
    if (remote_len > max_len)
    {
      max_len = remote_len;
      max_idx = remote_idx;
    }
  }
  decision = false;
  if (lane_id == 0)
  {
    const float DOMINANCE_FACTOR = 0.9f;
    decision = (max_len > TILE_NNZ * DOMINANCE_FACTOR);
  }
  // decision = __shfl_sync(0xFFFFFFFF, decision, 0);
  // max_len = __shfl_sync(0xFFFFFFFF, max_len, 0);
  // max_idx = __shfl_sync(0xFFFFFFFF, max_idx, 0);
}


template <int TILE_NNZ, int BLOCK_SIZE, int VECTOR_SIZE>
__device__ __forceinline__ void
dispatch_reduction_strategy(
    bool use_uneven, int n_reduce_rows_num,
    int tid_in_block, int block_id, int tileStartRow, int tileEndRow, const int tile_start_nnz,
    int max_len, int max_idx, // New: receive precomputed long-row information
    const int *__restrict__ d_ptr, const valT *__restrict__ smem, valT *__restrict__ y)
{
  if (use_uneven)
  {
    /*
    float dominance_ratio = (float)max_len / (float)TILE_NNZ;
    int dynamic_long_threads = (int)(dominance_ratio * BLOCK_SIZE);
    // Round up to the nearest multiple of 32, but cap at BLOCK_SIZE - 32 to leave some threads for short rows
    dynamic_long_threads = ((dynamic_long_threads + 31) / 32) * 32;
    dynamic_long_threads = min(dynamic_long_threads, BLOCK_SIZE - 32);
    // dynamic_long_threads = max(dynamic_long_threads, 32);
    */
    const int dynamic_long_threads = 96;
    red_row_long_short_specialized<TILE_NNZ, BLOCK_SIZE>(
        n_reduce_rows_num, tid_in_block, block_id,
        tileStartRow, tileEndRow, tile_start_nnz, max_idx, max_len, dynamic_long_threads,
        d_ptr, smem, y);
  }
  else
  {
    red_row_vector<TILE_NNZ, BLOCK_SIZE, 4>(tid_in_block, block_id,
                                           tileStartRow, tileEndRow, d_ptr, smem, y);
  }
}
template <int BLOCK_SIZE>
__device__ __forceinline__ unsigned int
calculate_vector_size(int n_reduce_rows_num)
{
  if (n_reduce_rows_num >= BLOCK_SIZE)
  {
    return 2;
  }
  unsigned int avg_threads_per_row = BLOCK_SIZE / n_reduce_rows_num;
  unsigned int highest_power_of_2 = 1 << (31 - __clz(avg_threads_per_row));
  return min(32, max(2, highest_power_of_2));
}

template <int P_NNZ, int BLOCK_SIZE>
__global__ void SPIKeSpMV_kernel(valT *__restrict__ d_val,
                                   int *__restrict__ d_ptr,
                                   int *__restrict__ d_cols,
                                   int rowA,
                                   valT *__restrict__ d_x,
                                   valT *__restrict__ d_y,
                                   int *__restrict__ start_row)
{
  extern __shared__ valT middle_s[];
  const int last = d_ptr[rowA] - 1;
  constexpr int tileNnz = BLOCK_SIZE * P_NNZ;
  const int blockNnzStart = tileNnz * blockIdx.x;


#pragma unroll
  for (int round = 0; round < P_NNZ; round++)
  {
    const int sIdx = threadIdx.x + round * BLOCK_SIZE;
    const int gIdx = min(blockNnzStart + sIdx, last);
    const int col_idx = __ldg(&d_cols[gIdx]);
    const valT val = __ldg(&d_val[gIdx]);
    const valT x_val = __ldg(&d_x[col_idx]);
    middle_s[sIdx] = val * x_val;
    // middle_s[sIdx] = d_val[gIdx] * __ldg(&d_x[d_cols[gIdx]]);
  }
  __syncthreads();
  const int tileStartRow = min(start_row[blockIdx.x], rowA);
  int tileEndRow = min(start_row[blockIdx.x + 1], rowA);
  tileEndRow = (tileEndRow == 0) ? rowA : tileEndRow;
  if (d_ptr[tileEndRow] % tileNnz != 0 || tileEndRow == tileStartRow)
  {
    tileEndRow = min(tileEndRow + 1, rowA);
  }

  // === AUTO-TUNING REDUCTION STAGE START ===
  const int n_reduce_rows_num = tileEndRow - tileStartRow;

  // code 1: No Branch code
  ////////////////////////////////////////////////////////////////////

  // red_row_thread<tileNnz, BLOCK_SIZE>(threadIdx.x, blockIdx.x,
  //                                       tileStartRow, tileEndRow,
  //                                       d_ptr, middle_s, d_y);

  // code 2: Dual Branch code
  ////////////////////////////////////////////////////////////////////

  // if (n_reduce_rows_num == 1)
  // {
  //   red_row_block<tileNnz, BLOCK_SIZE>(threadIdx.x, blockIdx.x,
  //                                                        tileStartRow,
  //                                                        d_ptr, middle_s, d_y);
  // }
  // else
  // {
  //   red_row_thread<tileNnz, BLOCK_SIZE>(threadIdx.x, blockIdx.x,
  //                                                         tileStartRow, tileEndRow,
  //                                                         d_ptr, middle_s, d_y);
  // }

  // code 3: Three-level Balanced Branch code
  ////////////////////////////////////////////////////////////////////
  // fast
  if (n_reduce_rows_num > 32)
  {
    red_row_thread<tileNnz, BLOCK_SIZE>(threadIdx.x, blockIdx.x,
                                        tileStartRow, tileEndRow,
                                        d_ptr, middle_s, d_y);
  }
  else if (n_reduce_rows_num == 1)
  {
    red_row_block<tileNnz, BLOCK_SIZE>(threadIdx.x, blockIdx.x,
                                       tileStartRow,
                                       d_ptr, middle_s, d_y);
  }
  else
  {
    red_row_vector<tileNnz, BLOCK_SIZE, 4>(
        threadIdx.x, blockIdx.x,
        tileStartRow, tileEndRow, d_ptr, middle_s, d_y);
  }
  ////////////////////////////////////////////////////////////////////
  // code 4: Three-level imbalanced Branch code
//   if (n_reduce_rows_num > 32)
//   {
//     red_row_thread<tileNnz, BLOCK_SIZE>(threadIdx.x, blockIdx.x,
//                                       tileStartRow, tileEndRow,
//                                       d_ptr, middle_s, d_y);
//   }
//   else if (n_reduce_rows_num == 1)
//   {
//     red_row_block<tileNnz, BLOCK_SIZE>(threadIdx.x, blockIdx.x,
//                                      tileStartRow,
//                                      d_ptr, middle_s, d_y);
//   }
// else
//   {
//     // __shared__ bool use_uneven_path;
//     __shared__ int s_imbalance_info[3];
//     if ((threadIdx.x >> 5) == 0)
//     {
//       bool decision;
//       int max_len, max_idx;
//       is_imbalanced_warp<tileNnz>(tileStartRow, n_reduce_rows_num, d_ptr, threadIdx.x, blockNnzStart,
//                                    decision, max_len, max_idx);
//       if (threadIdx.x == 0)
//       {
//         s_imbalance_info[0] = decision ? 1 : 0;
//         s_imbalance_info[1] = max_len;
//         s_imbalance_info[2] = max_idx;
//       }
//     }
//     __syncthreads();
//     const bool use_uneven_path = (s_imbalance_info[0] == 1);
//     const int max_len = s_imbalance_info[1];
//     const int max_idx = s_imbalance_info[2];
    
//     dispatch_reduction_strategy<tileNnz, BLOCK_SIZE, 4>(
//         use_uneven_path, n_reduce_rows_num, threadIdx.x, blockIdx.x,
//         tileStartRow, tileEndRow, blockNnzStart, max_len, max_idx,
//         d_ptr, middle_s, d_y);
//   }
  ////////////////////////////////////////////////////////////////////
  // code 5: Fine-grained parallel branching
  // if (n_reduce_rows_num > BLOCK_SIZE)
  // {
  //   red_row_thread<tileNnz, BLOCK_SIZE>(threadIdx.x, blockIdx.x,
  //                                     tileStartRow, tileEndRow,
  //                                     d_ptr, middle_s, d_y);
  // }
  // else if (n_reduce_rows_num == 1)
  // {
  //   red_row_block<tileNnz, BLOCK_SIZE>(threadIdx.x, blockIdx.x,
  //                                    tileStartRow,
  //                                    d_ptr, middle_s, d_y);
  // }
  // else
  // {
  //   const unsigned int vector_size = calculate_vector_size<BLOCK_SIZE>(n_reduce_rows_num);
  //   switch (vector_size)
  //   {
  //   case 32:// 2-8
  //     red_row_vector<tileNnz, BLOCK_SIZE, 32>(
  //         threadIdx.x, blockIdx.x,
  //         tileStartRow, tileEndRow, d_ptr, middle_s, d_y);
  //     break;
  //   case 16://9-16
  //     red_row_vector<tileNnz, BLOCK_SIZE, 16>(
  //         threadIdx.x, blockIdx.x,
  //         tileStartRow, tileEndRow, d_ptr, middle_s, d_y);
  //     break;
  //   case 8://17-32
  //     red_row_vector<tileNnz, BLOCK_SIZE, 8>(
  //         threadIdx.x, blockIdx.x,
  //         tileStartRow, tileEndRow, d_ptr, middle_s, d_y);
  //     break;
  //   case 4://33-64
  //     red_row_vector<tileNnz, BLOCK_SIZE, 4>(
  //         threadIdx.x, blockIdx.x,
  //         tileStartRow, tileEndRow, d_ptr, middle_s, d_y);
  //     break;
  //   case 2://65-128
  //     red_row_vector<tileNnz, BLOCK_SIZE, 2>(
  //         threadIdx.x, blockIdx.x,
  //         tileStartRow, tileEndRow, d_ptr, middle_s, d_y);
  //     break;
  //   }
  // }
  // === AUTO-TUNING REDUCTION STAGE END ===
}

void SPIKeSpMV(valT *csrVal, int *csrRowPtr, int *csrColInd,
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
  cudaMalloc(&d_ptr, sizeof(int) * (rowA + 2));

  cudaMemcpy(d_val, csrVal, sizeof(valT) * nnzA, cudaMemcpyHostToDevice);
  cudaMemcpy(d_indices, csrColInd, sizeof(int) * nnzA, cudaMemcpyHostToDevice);
  cudaMemcpy(d_ptr, csrRowPtr, sizeof(int) * (rowA + 2), cudaMemcpyHostToDevice);
  cudaMemcpy(d_vecX, X_val, sizeof(valT) * colA, cudaMemcpyHostToDevice);

  const int BLOCK_SIZE = 128;
  // int P_NNZ = ((nnzA > 16518948) && (((float)nnzA / ((float)rowA) < 500))) ? 8 : 4;
  // int P_NNZ = ((nnzA > 200000000) && (((float)nnzA / ((float)rowA) < 500))) ? 8 : 4;
  const int P_NNZ = 4;
  const int WORK_BLOCKS = nnzA / (P_NNZ * BLOCK_SIZE) + ((nnzA % (P_NNZ * BLOCK_SIZE) == 0) ? 0 : 1);

  const int start_row_len = WORK_BLOCKS + 1;

  int *start_row_accu, *start_row_perf;
  cudaMalloc(&start_row_accu, sizeof(int) * start_row_len);
  cudaMalloc(&start_row_perf, sizeof(int) * start_row_len);
  cudaMemset(start_row_accu, 0, sizeof(int) * start_row_len);
  cudaMemset(start_row_perf, 0, sizeof(int) * start_row_len);

  int tileNnz = BLOCK_SIZE * P_NNZ;

  pre_start_rowPerTile<<<divup<uint32_t>(rowA + 1, 128), 128>>>(d_ptr, rowA,
                                                                start_row_accu,
                                                                tileNnz);
  cudaDeviceSynchronize();

  int warm_iter = 200;
  int test_iter = 4000;
  for (int i = 0; i < warm_iter; ++i)
  {
    pre_start_rowPerTile<<<divup<uint32_t>(rowA + 1, 128), 128>>>(d_ptr, rowA,
                                                                  start_row_perf,
                                                                  tileNnz);
  }
  cudaDeviceSynchronize();

  timer.start();
  for (int i = 0; i < test_iter; ++i)
  {
    pre_start_rowPerTile<<<divup<uint32_t>(rowA + 1, 128), 128>>>(d_ptr, rowA,
                                                                  start_row_perf,
                                                                  tileNnz);
  }
  float pre_total_time_ms = timer.stop();
  *cdPre = (double)pre_total_time_ms / test_iter;

  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess)
  {
    printf("pre_start_rowPerTile kernel launch failed: %s\n", cudaGetErrorString(err));
  }
  const int sharedMemSize = tileNnz * sizeof(valT);
  cudaMemset(d_vecY_perf, 0.0, sizeof(valT) * rowA);

  for (int i = 0; i < warm_iter; ++i)
  {
    SPIKeSpMV_kernel<P_NNZ, BLOCK_SIZE><<<(WORK_BLOCKS), (BLOCK_SIZE), sharedMemSize>>>(d_val, d_ptr, d_indices, rowA, d_vecX, d_vecY_perf, start_row_accu);
  }
  cudaDeviceSynchronize();
  timer.start();
  for (int i = 0; i < test_iter; ++i)
  {
    SPIKeSpMV_kernel<P_NNZ, BLOCK_SIZE><<<(WORK_BLOCKS), (BLOCK_SIZE), sharedMemSize>>>(d_val, d_ptr, d_indices, rowA, d_vecX, d_vecY_perf, start_row_accu);
  }
  float total_loop_time_ms = timer.stop();

  cudaMemset(d_vecY_accu, 0.0, sizeof(valT) * rowA);
  SPIKeSpMV_kernel<P_NNZ, BLOCK_SIZE><<<(WORK_BLOCKS), (BLOCK_SIZE), sharedMemSize>>>(d_val, d_ptr, d_indices, rowA, d_vecX, d_vecY_accu, start_row_accu);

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
  cudaFree(start_row_accu);
  cudaFree(start_row_perf);
}
