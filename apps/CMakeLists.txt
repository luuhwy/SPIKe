cmake_minimum_required(VERSION 3.17)

# Include required modules
include(CheckLanguage)

project(PreFreeApps LANGUAGES CXX C CUDA)

set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CUDA_STANDARD 11)

if(POLICY CMP0077)
    cmake_policy(SET CMP0077 NEW)
endif()

# Set policy for CUDA module removal
if(POLICY CMP0146)
    cmake_policy(SET CMP0146 NEW)
endif()

# CUDA settings
set(CMAKE_CUDA_SEPARABLE_COMPILATION ON)
# 75: Turing (RTX 20)
# 80: Ampere (A100) 
# 86: Ampere (RTX 30)
# 89: Ada Lovelace (RTX 40)
# 90: Hopper (H100)
set(CMAKE_CUDA_ARCHITECTURES "75;80;86;89;90")

option(USE_FP64 "Enable fp64 support" ON)

if(USE_FP64)
    message(STATUS "FP64 is enabled")
    add_definitions(-Dfp64)
else()
    message(STATUS "FP64 is disabled")
endif()

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Include directories
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/../include)
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/../src)
include_directories(${CMAKE_CURRENT_SOURCE_DIR})

# Check if CUDA is available
check_language(CUDA)
if(CMAKE_CUDA_COMPILER)
    enable_language(CUDA)
    message(STATUS "CUDA compiler found: ${CMAKE_CUDA_COMPILER}")
    message(STATUS "CUDA version: ${CMAKE_CUDA_COMPILER_VERSION}")
    message(STATUS "CUDA toolkit root: ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}")
else()
    message(FATAL_ERROR "CUDA compiler not found! Please install CUDA toolkit.")
endif()

find_package(CUDAToolkit REQUIRED COMPONENTS cusparse)

# Create a library for PreFreeMV interface and kernel dependencies
file(GLOB KERNEL_SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/../src/kernel/*.cu")
set(APPS_SOURCES 
    "${CMAKE_CURRENT_SOURCE_DIR}/PreFreeMV_interface.cu"
    ${KERNEL_SOURCES}
)

add_library(PreFreeAppsLib ${APPS_SOURCES})
set_property(TARGET PreFreeAppsLib PROPERTY CUDA_SEPARABLE_COMPILATION ON)
target_include_directories(PreFreeAppsLib PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})

# Create utilities library for this project
file(GLOB UTILITIES_SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/../utilities/*.cpp")
if(UTILITIES_SOURCES)
    add_library(PreFreeAppsUtilitiesLib STATIC ${UTILITIES_SOURCES})
    target_link_libraries(PreFreeAppsUtilitiesLib PRIVATE CUDA::cusparse)
else()
    message(WARNING "No utilities found")
endif()

# Add PageRank executable
file(GLOB PAGERANK_FILES "test_pagerank.cpp" "PageRank.cu")
if(PAGERANK_FILES)
    add_executable(pagerank ${PAGERANK_FILES})
    set_property(TARGET pagerank PROPERTY CUDA_SEPARABLE_COMPILATION ON)
    target_include_directories(pagerank PRIVATE 
        ${CMAKE_CURRENT_SOURCE_DIR}/../include
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}
    )

    set(LINK_LIBRARIES PreFreeAppsLib CUDA::cusparse CUDA::cudart)
    if(TARGET PreFreeAppsUtilitiesLib)
        list(APPEND LINK_LIBRARIES PreFreeAppsUtilitiesLib)
    endif()

    target_link_libraries(pagerank PRIVATE ${LINK_LIBRARIES})
    
    message(STATUS "Added PageRank executable for apps")
else()
    message(WARNING "No PageRank files found in apps!")
endif() 