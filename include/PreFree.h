#include "common.h"

// 预处理数据结构，存储GPU端的数据指针
typedef struct {
    // GPU数据指针
    valT* d_val;          // CSR值数组
    int* d_indices;       // CSR列索引数组
    int* d_ptr;           // CSR行指针数组
    int* d_start_row;     // 预处理的起始行数组
    
    // 工作向量
    valT* d_vecX;         // 输入向量
    valT* d_vecY;         // 输出向量
    
    // 矩阵参数
    int rowA;             // 矩阵行数
    int colA;             // 矩阵列数
    int nnzA;             // 非零元素数量
    int work_blocks;      // GPU工作块数
    int shared_mem_size;  // 共享内存大小
} PreFreeMV_Data;

void cdspmv(valT *csrVal, int *csrRowPtr, int *csrColInd,
            valT *X_val, valT *Y_val, int rowA, int colA, int nnzA,
            double *cdTime, double *cdPre);

void preFreeSpMV(valT *csrVal, int *csrRowPtr, int *csrColInd,
            valT *X_val, valT *Y_val, int rowA, int colA, int nnzA,
            double *cdTime, double *cdPre);


void csrAdaptiveSpMV(valT *csrVal, int *csrRowPtr, int *csrColInd,
            valT *X_val, valT *Y_val, int rowA, int colA, int nnzA,
            double *cdTime, double *cdPre);

void flatSpMV(valT *csrVal, int *csrRowPtr, int *csrColInd,
            valT *X_val, valT *Y_val, int rowA, int colA, int nnzA,
            double *cdTime, double *cdPre);

// 新的迭代方法友好的preFreeSpMV接口
// 预处理函数：分配GPU内存，拷贝矩阵数据，执行预处理
PreFreeMV_Data* PreFreeMV_pre(valT *csrVal, int *csrRowPtr, int *csrColInd,
                              int rowA, int colA, int nnzA);

// SpMV计算函数：执行一次矩阵向量乘法
void PreFreeMV(PreFreeMV_Data *data, valT *X_val, valT *Y_val);

// 清理函数：释放GPU内存
void PreFreeMV_free(PreFreeMV_Data *data);