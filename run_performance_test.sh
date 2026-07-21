#!/bin/bash

source ../../../h100_env.sh 

cd build
make -j

CSV_FILE="../perf/light_h100.csv"
echo "Matrix,nnzs,our_perf,cusparse_perf,our_pre,cusparse_pre" > "$CSV_FILE"

MTX_FILES=""
for dir in ../../../SPIKe/data/mtx/*/; do
    if [ -d "$dir" ]; then
        folder_name=$(basename "$dir")
        mtx_file="$dir$folder_name.mtx"
        if [ -f "$mtx_file" ]; then
            MTX_FILES="$MTX_FILES$mtx_file"$'\n'
        fi
    fi
done
MTX_FILES=$(echo "$MTX_FILES" | sort)

echo "Found $(echo "$MTX_FILES" | wc -l) matrix files"

for mtx_file in $MTX_FILES; do
    matrix_name=$(basename "$mtx_file" .mtx)
    
    echo "Testing: $matrix_name"
    
    output=$(yhrun -G 1 -p h100x ./cuda_perftest "$mtx_file" 2>&1)
    
    # Parse the nnzs value regardless of whether the run succeeds
    nnzs=$(echo "$output" | grep "nnzs:" | sed 's/.*nnzs: *\([0-9]*\).*/\1/')
    
    if [ $? -eq 0 ]; then
        # Run succeeded; try to parse performance data
        our_perf=$(echo "$output" | grep "our_perf:" | sed 's/.*our_perf: *\([0-9.]*\) *ms.*/\1/')
        our_pre=$(echo "$output" | grep "our_perf:" | sed 's/.*our_pre: *\([0-9.]*\) *ms.*/\1/')
        cusparse_perf=$(echo "$output" | grep "cusparse_perf:" | sed 's/.*cusparse_perf: *\([0-9.]*\) *ms.*/\1/')
        cusparse_pre=$(echo "$output" | grep "cusparse_perf:" | sed 's/.*cusparse_pre: *\([0-9.]*\) *ms.*/\1/')
        
        if [[ -n "$our_perf" && -n "$cusparse_perf" && -n "$our_pre" && -n "$cusparse_pre" ]]; then
            # All data was parsed successfully
            echo "$matrix_name,$nnzs,$our_perf,$cusparse_perf,$our_pre,$cusparse_pre" >> "$CSV_FILE"
            sync
            echo "  Done"
        else
            # Parsing failed; mark the entry as OOM
            echo "$matrix_name,$nnzs,OOM,OOM,OOM,OOM" >> "$CSV_FILE"
            sync
            echo "  Parse failed - recorded as OOM"
        fi
    else
        # Run failed; mark the entry as OOM
        echo "$matrix_name,$nnzs,OOM,OOM,OOM,OOM" >> "$CSV_FILE"
        sync
        echo "  Run failed - recorded as OOM"
    fi
done

echo "Test completed. Results saved to: $CSV_FILE"
echo "Total tested: $(tail -n +2 "$CSV_FILE" | wc -l) matrices"
