#!/bin/bash

# PageRank batch test script based on SPIKeSpMV
# Tests 32 sparse matrices and saves the results as CSV

# Set base paths
BASE_PATH="../../../SPIKe/data/mtx"
BENCHMARK_CMD="./build/pagerank"
OUTPUT_CSV="pagerank_SPIKeMV_results.csv"

# List of 32 sparse matrices
MATRICES=(
    "europe_osm"
    "road_central" 
    "road_usa"
    "roadNet-CA"
    "italy_osm"
    "asia_osm"
    "web-Google"
    "web-Stanford"
    "webbase-2001"
    "uk-2002"
    "indochina-2004"
    "arabic-2005"
    "in-2004"
    "web-BerkStan"
    "Stanford"
    "sk-2005"
    "it-2004"
    "uk-2005"
    "wb-edu"
    "web-NotreDame"
    "hollywood-2009"
    "soc-sign-epinions"
    "wiki-Talk"
    "amazon-2008"
    "amazon0505"
    "coAuthorsDBLP"
    "cit-Patents"
    "patents"
    "dblp-2010"
    "rgg_n_2_24_s0"
    "delaunay_n23"
    "as-Skitter"
)

# Create the CSV header
echo "Matrix Name,Total Computation Time (ms),Iterations" > $OUTPUT_CSV

# Create a temporary file for captured output
TEMP_OUTPUT="temp_pagerank_output.txt"

echo "========================================"
echo "    PageRank Batch Test Based on SPIKeSpMV    "
echo "========================================"
echo "Total matrices to test: ${#MATRICES[@]}"
echo "Results will be saved to: $OUTPUT_CSV"
echo "----------------------------------------"

# Test each matrix
for i in "${!MATRICES[@]}"; do
    matrix_name="${MATRICES[$i]}"
    matrix_path="$BASE_PATH/$matrix_name/$matrix_name.mtx"
    
    echo "[$((i+1))/${#MATRICES[@]}] Testing: $matrix_name"
    
    # Check whether the matrix file exists
    if [ ! -f "$matrix_path" ]; then
        echo "  Warning: matrix file does not exist: $matrix_path"
        echo "$matrix_name,FILE_NOT_FOUND,N/A" >> $OUTPUT_CSV
        continue
    fi
    
    # Run the benchmark
    echo "  Command: yhrun -G 1 -p h100x $BENCHMARK_CMD $matrix_path"
    
    # Run the test and capture output
    yhrun -G 1 -p h100x $BENCHMARK_CMD $matrix_path > $TEMP_OUTPUT 2>&1
    
    # Check whether the command succeeded
    if [ $? -ne 0 ]; then
        echo "  Error: test failed"
        echo "$matrix_name,TEST_FAILED,N/A" >> $OUTPUT_CSV
        continue
    fi
    
    # Extract total computation time and iteration count from the output
    # Find the "Total computation time: XX.XX ms" line
    total_time_line=$(grep "Total computation time:" $TEMP_OUTPUT)
    # Find the "Iterations: XX" line
    iterations_line=$(grep "Iterations:" $TEMP_OUTPUT)
    
    if [ -z "$total_time_line" ] || [ -z "$iterations_line" ]; then
        echo "  Error: unable to parse output"
        echo "  Debug information:"
        echo "  Total time line: $total_time_line"
        echo "  Iteration line: $iterations_line"
        echo "$matrix_name,PARSE_FAILED,N/A" >> $OUTPUT_CSV
        continue
    fi
    
    # Extract total computation time, for example: "Total computation time: 65.3011 ms"
    total_time=$(echo "$total_time_line" | sed -n 's/.*Total computation time: *\([0-9.]*\) ms.*/\1/p')
    
    # Extract the iteration count, for example: "Iterations: 41"
    iterations=$(echo "$iterations_line" | sed -n 's/.*Iterations: *\([0-9]*\).*/\1/p')
    
    # Validate the extracted data
    if [ -z "$total_time" ] || [ -z "$iterations" ]; then
        echo "  Error: unable to extract time or iteration count"
        echo "  Debug information:"
        echo "  Extracted time: '$total_time'"
        echo "  Extracted iterations: '$iterations'"
        echo "  Raw time line: $total_time_line"
        echo "  Raw iteration line: $iterations_line"
        echo "$matrix_name,DATA_EXTRACTION_FAILED,N/A" >> $OUTPUT_CSV
        continue
    fi
    
    # Write the result to CSV
    echo "$matrix_name,$total_time,$iterations" >> $OUTPUT_CSV
    
    echo "  ✓ Done: total time=${total_time}ms, iterations=${iterations}"
    
    # Show additional performance information, if available
    gflops_line=$(grep "Performance:" $TEMP_OUTPUT)
    if [ ! -z "$gflops_line" ]; then
        gflops=$(echo "$gflops_line" | sed -n 's/.*Performance: *\([0-9.]*\) GFLOPS.*/\1/p')
        if [ ! -z "$gflops" ]; then
            echo "    Performance: ${gflops} GFLOPS"
        fi
    fi
    
    echo ""
done

# Clean up the temporary file
rm -f $TEMP_OUTPUT

echo "========================================"
echo "Batch test completed."
echo "Results saved to: $OUTPUT_CSV"
echo ""
echo "CSV file preview:"
echo "----------------------------------------"
head -10 $OUTPUT_CSV
echo "----------------------------------------"

# Summarize test results
total_tests=${#MATRICES[@]}
successful_tests=$(grep -v "FILE_NOT_FOUND\|TEST_FAILED\|PARSE_FAILED\|DATA_EXTRACTION_FAILED" $OUTPUT_CSV | wc -l)
successful_tests=$((successful_tests - 1)) # Subtract the header

echo "Test statistics:"
echo "  Total: $total_tests matrices"
echo "  Successful: $successful_tests"
echo "  Failed: $((total_tests - successful_tests))"
echo ""
echo "See detailed results in: $OUTPUT_CSV"
echo "========================================"
