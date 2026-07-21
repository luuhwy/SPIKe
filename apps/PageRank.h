#pragma once
#include "../include/common.h"

// PageRank parameter structure
struct PageRankParams {
    valT damping_factor;      // Damping factor, usually 0.85
    valT tolerance;           // Convergence tolerance
    int max_iterations;       // Maximum number of iterations
    bool verbose;             // Whether to print detailed information
    
    PageRankParams() : 
        damping_factor(0.85), 
        tolerance(1e-6), 
        max_iterations(100), 
        verbose(true) {}
};

// PageRank result structure
struct PageRankResult {
    valT* pagerank_scores;    // PageRank scores
    int iterations;           // Actual number of iterations
    valT final_residual;      // Final residual
    double total_time_ms;     // Total time in milliseconds
    double avg_spmv_time_ms;  // Average SpMV time in milliseconds
    double gflops;           // GFLOPS
    bool converged;           // Whether the algorithm converged
    
    PageRankResult() : 
        pagerank_scores(nullptr), 
        iterations(0), 
        final_residual(0.0), 
        total_time_ms(0.0), 
        avg_spmv_time_ms(0.0),
        gflops(0.0),
        converged(false) {}
};

// Main PageRank function interface
void pagerank_SPIKe(
    valT* csrVal,           // CSR value array
    int* csrRowPtr,         // CSR row pointer
    int* csrColInd,         // CSR column indices
    int num_vertices,       // Number of vertices
    int nnz,                // Number of nonzeros
    const PageRankParams& params,  // Algorithm parameters
    PageRankResult& result  // Output result
);

// Helper functions
void normalize_transition_matrix(
    valT* csrVal, 
    int* csrRowPtr, 
    int num_vertices, 
    int nnz
);

valT compute_residual(
    const valT* old_pr, 
    const valT* new_pr, 
    int num_vertices
);

void init_pagerank_vector(
    valT* pr, 
    int num_vertices
);

void print_pagerank_results(
    const PageRankResult& result, 
    int num_vertices, 
    int nnz,
    const char* matrix_name = nullptr
);

// Verify the correctness of the PageRank result
bool verify_pagerank_sum(
    const valT* pagerank_scores, 
    int num_vertices, 
    valT tolerance = 1e-6
);
