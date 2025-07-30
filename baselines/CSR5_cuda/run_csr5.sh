#!/bin/bash

# output csv file
output_file="results_csr5.csv"
echo "Matrix,CSR5 SpMV Time (ms),CSR_to_CSR5 Convert Time (ms)" > "$output_file"

# Iterate through all subfolders in the ../../../data/mtx/ directory
for dir in ../../data/mtx/*/; do
    if [ -d "$dir" ]; then
        matrix_name=$(basename "$dir")
        mtx_file="$dir/$matrix_name.mtx"
        
        if [ -f "$mtx_file" ]; then
            echo "Processing $mtx_file..."
            
            # Run . /spmv and extract the CSR5-based SpMV time and CSR to CSR5 conversion time
            output=$(yhrun -G 1 -p h100x spmv "$mtx_file" 2>&1)
            spmv_time=$(echo "$output" | grep -oP "CSR5-based SpMV time = \K[0-9.]+(?= ms)")
            csr_to_csr5_time=$(echo "$output" | grep -oP "CSR->CSR5 time = \K[0-9.]+(?= ms)")

            # Ensure that the extracted values are not null
            if [[ -n "$spmv_time" && -n "$csr_to_csr5_time" ]]; then
                echo "$matrix_name,$spmv_time,$csr_to_csr5_time" >> "$output_file"
                echo "Recorded: $matrix_name -> CSR5 SpMV: $spmv_time ms, CSR->CSR5 Convert: $csr_to_csr5_time ms"
            elif [[ -n "$spmv_time" ]]; then
                echo "$matrix_name,$spmv_time,N/A" >> "$output_file"
                echo "Warning: Failed to extract CSR->CSR5 time for $matrix_name, marked as N/A. CSR5 SpMV: $spmv_time ms"
            elif [[ -n "$csr_to_csr5_time" ]]; then
                echo "$matrix_name,N/A,$csr_to_csr5_time" >> "$output_file"
                echo "Warning: Failed to extract CSR5 SpMV time for $matrix_name, marked as N/A. CSR->CSR5 Convert: $csr_to_csr5_time ms"
            else
                echo "$matrix_name,OOM,OOM" >> "$output_file"
                echo "Warning: Failed to extract both CSR5-based SpMV time and CSR->CSR5 time for $matrix_name, marked as OOM"
            fi
        else
            echo "Warning: No matching .mtx file found for $matrix_name"
        fi
    fi
done

echo "Results saved to $output_file"