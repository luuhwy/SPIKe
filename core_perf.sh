#!/bin/bash

source ../../h100_env.sh 

cd build
make -j

CSV_FILE="../h100_perf/core_SPIKe3_h100.csv"
echo "Matrix,rows,cols,nnzs,our_perf,cusparse_perf,our_pre,cusparse_pre" > "$CSV_FILE"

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

echo "Will test ${#MATRIX_LIST[@]} specified matrices"

# Counters
count=0
total=${#MATRIX_LIST[@]}

for matrix_name in "${MATRIX_LIST[@]}"; do
    count=$((count + 1))
    
    # Build the mtx file path
    mtx_file="../../../SPIKe/data/mtx/$matrix_name/$matrix_name.mtx"
    
    echo "Testing [$count/$total]: $matrix_name"
    
    # Check whether the file exists
    if [ ! -f "$mtx_file" ]; then
        echo "  File not found: $mtx_file - recorded as MISSING"
        echo "$matrix_name,,,MISSING,MISSING,MISSING,MISSING,MISSING" >> "$CSV_FILE"
        sync
        continue
    fi
    
    output=$(yhrun -G 1 -p h100x ./cuda_perftest "$mtx_file" 2>&1)
    
    # Parse matrix dimensions regardless of whether the run succeeds
    rows=$(echo "$output" | grep "rows:" | sed 's/.*rows: *\([0-9]*\).*/\1/')
    cols=$(echo "$output" | grep "cols:" | sed 's/.*cols: *\([0-9]*\).*/\1/')
    nnzs=$(echo "$output" | grep "nnzs:" | sed 's/.*nnzs: *\([0-9]*\).*/\1/')
    
    if [ $? -eq 0 ]; then
        # Run succeeded; try to parse performance data
        our_perf=$(echo "$output" | grep "our_perf:" | sed 's/.*our_perf: *\([0-9.]*\) *ms.*/\1/')
        our_pre=$(echo "$output" | grep "our_perf:" | sed 's/.*our_pre: *\([0-9.]*\) *ms.*/\1/')
        cusparse_perf=$(echo "$output" | grep "cusparse_perf:" | sed 's/.*cusparse_perf: *\([0-9.]*\) *ms.*/\1/')
        cusparse_pre=$(echo "$output" | grep "cusparse_perf:" | sed 's/.*cusparse_pre: *\([0-9.]*\) *ms.*/\1/')
        
        if [[ -n "$our_perf" && -n "$cusparse_perf" && -n "$our_pre" && -n "$cusparse_pre" ]]; then
            # All data was parsed successfully
            echo "$matrix_name,$rows,$cols,$nnzs,$our_perf,$cusparse_perf,$our_pre,$cusparse_pre" >> "$CSV_FILE"
            sync
            echo "  Done - ${rows}x${cols}, nnzs:${nnzs}, our: ${our_perf}ms, cusparse: ${cusparse_perf}ms"
        else
            # Parsing failed; mark the entry as OOM
            echo "$matrix_name,$rows,$cols,$nnzs,OOM,OOM,OOM,OOM" >> "$CSV_FILE"
            sync
            echo "  Parse failed - recorded as OOM"
        fi
    else
        # Run failed; mark the entry as OOM
        echo "$matrix_name,$rows,$cols,$nnzs,OOM,OOM,OOM,OOM" >> "$CSV_FILE"
        sync
        echo "  Run failed - recorded as OOM"
    fi
done

echo ""
echo "Test completed. Results saved to: $CSV_FILE"
echo "Total tested: $(tail -n +2 "$CSV_FILE" | wc -l) matrices"
echo "Expected: $total matrices"
