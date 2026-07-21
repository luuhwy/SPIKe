#include "SPIKe.h"
#include "mmio.h"
#include <fstream>
#include <cmath>
#include <string>
#include <vector>
#include <algorithm>
#include <iomanip>

struct TileStatistics {
    int tile_id;
    int n_reduce_rows_num;
    int max_row_length;
    int min_row_length;
    double row_length_ratio;  // max_row_length / min_row_length
    double avg_row_length;
    double variance;
    int start_row;
    int end_row;
};

// Extract the matrix name from a file path without the path or extension
std::string extractMatrixName(const std::string& filepath) {
    // Find the position of the last '/' or '\'
    size_t last_slash = filepath.find_last_of("/\\");
    std::string filename = (last_slash == std::string::npos) ? filepath : filepath.substr(last_slash + 1);
    
    // Remove the extension
    size_t last_dot = filename.find_last_of(".");
    if (last_dot != std::string::npos) {
        filename = filename.substr(0, last_dot);
    }
    
    return filename;
}

// Compute tile statistics
TileStatistics calculateTileStatistics(int tile_id, int start_row, int end_row, 
                                     const int* csrRowPtr, int productNnzPerBlock) {
    TileStatistics stats;
    stats.tile_id = tile_id;
    stats.start_row = start_row;
    stats.end_row = end_row;
    stats.n_reduce_rows_num = end_row - start_row;
    
    if (stats.n_reduce_rows_num <= 0) {
        stats.max_row_length = 0;
        stats.min_row_length = 0;
        stats.avg_row_length = 0.0;
        stats.variance = 0.0;
        return stats;
    }
    
    // Compute the nonzero range of the tile
    int tile_nnz_start = tile_id * productNnzPerBlock;
    int tile_nnz_end = (tile_id + 1) * productNnzPerBlock;
    
    // Compute the length of each row inside the tile
    std::vector<int> row_lengths_in_tile(stats.n_reduce_rows_num);
    int total_length = 0;
    
    for (int i = 0; i < stats.n_reduce_rows_num; i++) {
        int row_idx = start_row + i;
        int row_global_start = csrRowPtr[row_idx];
        int row_global_end = csrRowPtr[row_idx + 1];
        
        // Compute the number of nonzeros for this row within the current tile range
        int row_start_in_tile = std::max(row_global_start, tile_nnz_start);
        int row_end_in_tile = std::min(row_global_end, tile_nnz_end);
        
        int row_length_in_tile = std::max(0, row_end_in_tile - row_start_in_tile);
        row_lengths_in_tile[i] = row_length_in_tile;
        total_length += row_length_in_tile;
    }
    
    // Compute the maximum, minimum, and average lengths
    stats.max_row_length = *std::max_element(row_lengths_in_tile.begin(), row_lengths_in_tile.end());
    stats.min_row_length = *std::min_element(row_lengths_in_tile.begin(), row_lengths_in_tile.end());
    
    // Compute the row-length ratio while avoiding division by zero
    if (stats.min_row_length > 0) {
        stats.row_length_ratio = static_cast<double>(stats.max_row_length) / stats.min_row_length;
    } else {
        stats.row_length_ratio = 0.0;  // If min_row_length is 0, set the ratio to 0
    }
    
    stats.avg_row_length = static_cast<double>(total_length) / stats.n_reduce_rows_num;
    
    // Compute variance
    double variance_sum = 0.0;
    for (int length : row_lengths_in_tile) {
        double diff = length - stats.avg_row_length;
        variance_sum += diff * diff;
    }
    stats.variance = variance_sum / stats.n_reduce_rows_num;
    
    return stats;
}

// GPU kernel for computing startRowPerBlock, matching the original algorithm
__global__ void pre_startRowPerTile_statistic(const int *__restrict__ row_ptr,
                                             const int m,
                                             int *__restrict__ startRowPerBlock,
                                             int tileSize,
                                             int long_row_threshold)
{
    const int row_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (row_id >= m) {
        return;
    }
    
    const int a = row_ptr[row_id];
    const int b = row_ptr[row_id + 1];
    if (a == b) {
        return;
    }
    
    const int start_block = (a + tileSize - 1) / tileSize;  // divup
    const int end_block = (b - 1) / tileSize;
    
    for (int i = start_block; i <= end_block; ++i) {
        if (i >= start_block) {
            startRowPerBlock[i] = row_id;
        }
    }
}

void analyzeMatrixTiles(const char* filename) {
    printf("Analyzing sparse matrix file: %s\n", filename);
    
    // Read the matrix file
    int m, n, nnz, isSymmetric;
    int *csrRowPtr, *csrColInd;
    valT *csrVal;
    
    int ret = mmio_allinone(&m, &n, &nnz, &isSymmetric, 
                           &csrRowPtr, &csrColInd, &csrVal, 
                           const_cast<char*>(filename));
    
    if (ret != 0) {
        printf("Error: unable to read matrix file %s\n", filename);
        return;
    }
    
    printf("Matrix information: %d x %d, nnz = %d, symmetry = %d\n", m, n, nnz, isSymmetric);
    
    // Set algorithm parameters, matching the original algorithm
    const int THREADS_PER_BLOCK = 128;
    // int productNnzPerThread = 4;
    int productNnzPerThread = ((nnz > 16518948) && (((float) nnz / ((float) m) < 500))) ? 8 : 4;

    int productNnzPerBlock = THREADS_PER_BLOCK * productNnzPerThread;
    const int WORK_BLOCKS = nnz / productNnzPerBlock + 
                           ((nnz % productNnzPerBlock == 0) ? 0 : 1);
    const int startRowPerBlock_len = WORK_BLOCKS + 1;
    const int LONG_ROW_THRESHOLD = 2048;
    
    printf("Algorithm parameters: productNnzPerBlock = %d, WORK_BLOCKS = %d\n",
           productNnzPerBlock, WORK_BLOCKS);
    
    // Allocate GPU memory
    int *d_ptr, *startRowPerBlock, *h_startRowPerBlock;
    
    CUDA_CHECK_ERROR(cudaMalloc(&d_ptr, sizeof(int) * (m + 2)));
    CUDA_CHECK_ERROR(cudaMalloc(&startRowPerBlock, sizeof(int) * startRowPerBlock_len));
    CUDA_CHECK_ERROR(cudaMemcpy(d_ptr, csrRowPtr, sizeof(int) * (m + 2), cudaMemcpyHostToDevice));
    CUDA_CHECK_ERROR(cudaMemset(startRowPerBlock, 0, sizeof(int) * startRowPerBlock_len));
    
    // Execute the tile-partitioning kernel
    pre_startRowPerTile_statistic<<<(m + 127) / 128, 128>>>(
        d_ptr, m, startRowPerBlock, productNnzPerBlock, LONG_ROW_THRESHOLD);
    
    CUDA_CHECK_ERROR(cudaGetLastError());
    CUDA_CHECK_ERROR(cudaDeviceSynchronize());
    
    // Copy startRowPerBlock back to the CPU
    h_startRowPerBlock = new int[startRowPerBlock_len];
    CUDA_CHECK_ERROR(cudaMemcpy(h_startRowPerBlock, startRowPerBlock, 
                                sizeof(int) * startRowPerBlock_len, cudaMemcpyDeviceToHost));
    
    // Compute statistics for each tile
    std::vector<TileStatistics> tileStats;
    
    for (int tile_id = 0; tile_id < WORK_BLOCKS; tile_id++) {
        int reduceStartRowId = std::min(h_startRowPerBlock[tile_id], m);
        int reduceEndRowId = std::min(h_startRowPerBlock[tile_id + 1], m);
        
        if (reduceEndRowId == 0) {
            reduceEndRowId = m;
        }
        
        // Apply the same logic as the original algorithm to adjust reduceEndRowId
        if (csrRowPtr[reduceEndRowId] % productNnzPerBlock != 0 || 
            reduceEndRowId == reduceStartRowId) {
            reduceEndRowId = std::min(reduceEndRowId + 1, m);
        }
        
        if (reduceStartRowId < m && reduceEndRowId > reduceStartRowId) {
            TileStatistics stats = calculateTileStatistics(
                tile_id, reduceStartRowId, reduceEndRowId, csrRowPtr, productNnzPerBlock);
            tileStats.push_back(stats);
        }
    }
    
    // Create the stat directory if it does not exist
    system("mkdir -p stat");
    
    // Write the CSV file
    std::string matrixName = extractMatrixName(filename);
    std::string csvFilename = std::string("stat/") + matrixName + ".csv";
    
    std::ofstream csvFile(csvFilename);
    if (!csvFile.is_open()) {
        printf("Error: unable to create CSV file %s\n", csvFilename.c_str());
        goto cleanup;
    }
    
    // Write the CSV header
    csvFile << "tile_id,n_reduce_rows_num,row_length_ratio,max_row_length,min_row_length,avg_row_length,variance,start_row,end_row\n";
    
    // Write statistics for each tile
    for (const auto& stats : tileStats) {
        csvFile << stats.tile_id << ","
                << stats.n_reduce_rows_num << ","
                << std::fixed << std::setprecision(2) << stats.row_length_ratio << ","
                << stats.max_row_length << ","
                << stats.min_row_length << ","
                << std::fixed << std::setprecision(2) << stats.avg_row_length << ","
                << std::fixed << std::setprecision(2) << stats.variance << ","
                << stats.start_row << ","
                << stats.end_row << "\n";
    }
    
    csvFile.close();
    
    printf("Analysis completed. Statistics saved to: %s\n", csvFilename.c_str());
    printf("Analyzed %zu tiles in total\n", tileStats.size());
    
    // Print summary information
    if (!tileStats.empty()) {
        int total_tiles = tileStats.size();
        double avg_n_reduce_rows = 0, avg_max_length = 0, avg_variance = 0;
        
        for (const auto& stats : tileStats) {
            avg_n_reduce_rows += stats.n_reduce_rows_num;
            avg_max_length += stats.max_row_length;
            avg_variance += stats.variance;
        }
        
        avg_n_reduce_rows /= total_tiles;
        avg_max_length /= total_tiles;
        avg_variance /= total_tiles;
        
        printf("\n===== Summary Statistics =====\n");
        printf("Average row span: %.2f\n", avg_n_reduce_rows);
        printf("Average maximum row length: %.2f\n", avg_max_length);
        printf("Average variance: %.2f\n", avg_variance);
    }
    
cleanup:
    // Clean up resources
    CUDA_CHECK_ERROR(cudaFree(d_ptr));
    CUDA_CHECK_ERROR(cudaFree(startRowPerBlock));
    delete[] h_startRowPerBlock;
    free(csrRowPtr);
    free(csrColInd);
    free(csrVal);
}

int main(int argc, char** argv) {
    if (argc != 2) {
        printf("Usage: %s <matrix_file_path>\n", argv[0]);
        printf("Example: %s ../../../rootdata/mtx/poisson3Db/poisson3Db.mtx\n", argv[0]);
        return 1;
    }
    
    // Initialize the CUDA device
    int deviceCount;
    CUDA_CHECK_ERROR(cudaGetDeviceCount(&deviceCount));
    if (deviceCount == 0) {
        printf("Error: no CUDA device found\n");
        return 1;
    }
    
    CUDA_CHECK_ERROR(cudaSetDevice(0));
    
    printf("SPIKe SpMV Tile Structure Analysis Tool\n");
    printf("================================\n");
    
    analyzeMatrixTiles(argv[1]);
    
    return 0;
}
