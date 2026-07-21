#ifndef SPIKe_MV_H
#define SPIKe_MV_H

#include "../include/common.h"

// Preprocessing data structure that stores GPU-side data pointers
typedef struct {
    // GPU data pointers
    valT* d_val;          // CSR value array
    int* d_indices;       // CSR column-index array
    int* d_ptr;           // CSR row-pointer array
    int* d_start_row;     // Preprocessed start-row array
    
    // Work vectors
    valT* d_vecX;         // Input vector
    valT* d_vecY;         // Output vector
    
    // Matrix parameters
    int rowA;             // Number of matrix rows
    int colA;             // Number of matrix columns
    int nnzA;             // Number of nonzeros
    int work_blocks;      // Number of GPU work blocks
    int shared_mem_size;  // Shared-memory size
} SPIKeMV_Data;

// New SPIKeSpMV interface suitable for iterative methods
// Preprocessing function: allocate GPU memory, copy matrix data, and run preprocessing
SPIKeMV_Data* SPIKeMV_pre(valT *csrVal, int *csrRowPtr, int *csrColInd,
                              int rowA, int colA, int nnzA);

// SpMV compute function: run one matrix-vector multiplication
void SPIKeMV(SPIKeMV_Data *data, valT *X_val, valT *Y_val);

// Cleanup function: release GPU memory
void SPIKeMV_free(SPIKeMV_Data *data);

#endif // SPIKe_MV_H
