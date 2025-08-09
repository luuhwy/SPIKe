#!/bin/bash

# Matrix list to process in order
MATRIX_LIST=(
    # Graph Analytics - Road
    "europe_osm"
    "road_central"
    "road_usa"
    "roadNet-CA"
    "italy_osm"
    "asia_osm"
    # Graph Analytics - Web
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
    # Graph Analytics - Social
    "hollywood-2009"
    "soc-sign-epinions"
    "wiki-Talk"
    "amazon-2008"
    "amazon0505"
    # Graph Analytics - Citation
    "coAuthorsDBLP"
    "cit-Patents"
    "patents"
    "dblp-2010"
    # Graph Analytics - Graph
    "rgg_n_2_24_s0"
    # Graph Analytics - Geometry
    "delaunay_n23"
    # Graph Analytics - Network
    "as-Skitter"
    #-------------------------------
    # Scientific Computing - CFD
    "channel-500x100x100-b050"
    "atmosmodm"
    "cfd2"
    # Scientific Computing - Circuit
    "circuit5M"
    "memchip"
    "HV15R"
    "G3_circuit"
    "FullChip"
    "Freescale1"
    "circuit5M_dc"
    "dielFilterV2real"
    # Scientific Computing - FEM
    "poisson3Db"
    "helm2d03"
    "parabolic_fem"
    "rajat31"
    "adaptive"
    # Scientific Computing - Mechanical
    "crankseg_1"
    "gearbox"
    "gyro_k"
    "sme3Dc"
    # Scientific Computing - Automotive
    "bmw3_2"
    "oilpan"
    "audikw_1"
    # Scientific Computing - Chemistry
    "Ga41As41H72"
    "Si41Ge41H72"
    "SiO2"
    # Scientific Computing - Structural
    "bcsstk39"
    "af_shell10"
    # Scientific Computing - Thermal
    "thermal2"
    "FEM_3D_thermal2"
    # Scientific Computing - Biology
    "mouse_gene"
    "human_gene1"
    "cage15"
    # Scientific Computing - Power
    "TSOPF_RS_b2383"
    "kkt_power"
    # Scientific Computing - Physics
    "pwtk"
)

# Base directory containing matrix files
base_dir="/HOME/acict_hpjia/acict_hpjia_1/HDD_POOL/wangluhan/code/preFree/data/mtx"

# Output CSV file
output_file="../../h100_perf/core_merge_h100.csv"
echo "Matrix,merge (ms)" > "$output_file"

echo "Processing ${#MATRIX_LIST[@]} matrices for GPU SpMV benchmarking..."
echo ""

# Iterate through the matrix list in order
for matrix_name in "${MATRIX_LIST[@]}"; do
    # Skip comment lines
    if [[ "$matrix_name" =~ ^#.* ]]; then
        continue
    fi
    
    matrix_dir="$base_dir/$matrix_name"
    mtx_file="$matrix_dir/$matrix_name.mtx"
    
    if [ -d "$matrix_dir" ] && [ -f "$mtx_file" ]; then
        echo "Processing $matrix_name..."
        
        # Run gpu_spmv and extract the avg ms time
        output=$(yhrun -G 1 -p h100x gpu_spmv --mtx="$mtx_file" 2>&1)
        
        # Look for "fp64: ... setup ms, ... avg ms" pattern and extract avg ms
        spmv_time=$(echo "$output" | grep -oP "fp64: [0-9.]+ setup ms, \K[0-9.]+(?= avg ms)")
        
        # Ensure that the extracted value is not null
        if [[ -n "$spmv_time" ]]; then
            echo "$matrix_name,$spmv_time" >> "$output_file"
            echo "✓ Recorded: $matrix_name -> $spmv_time ms"
        else
            echo "$matrix_name,OOM" >> "$output_file"
            echo "✗ Warning: Failed to extract GPU SpMV time for $matrix_name, marked as OOM"
        fi
    else
        if [ ! -d "$matrix_dir" ]; then
            echo "✗ Error: Directory not found for matrix $matrix_name: $matrix_dir"
        elif [ ! -f "$mtx_file" ]; then
            echo "✗ Error: MTX file not found for matrix $matrix_name: $mtx_file"
        fi
        echo "$matrix_name,ERROR" >> "$output_file"
    fi
    echo ""
done

echo "GPU SpMV benchmarking completed!"
echo "Results saved to $output_file"