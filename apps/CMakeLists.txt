cmake_minimum_required(VERSION 3.17)
project(SPIKeApps LANGUAGES CXX C CUDA)

set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CUDA_STANDARD 11)

# CUDA settings
set(CMAKE_CUDA_SEPARABLE_COMPILATION ON)
set(CMAKE_CUDA_ARCHITECTURES "75;80;86;89;90")

# Options
option(USE_FP64 "Enable fp64 support" OFF)
if(USE_FP64)
    message(STATUS "FP64 is enabled in apps")
    add_definitions(-Dfp64)
else()
    message(STATUS "FP64 is disabled in apps")
endif()

# Include directories
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/../include)
include_directories(${CMAKE_CURRENT_SOURCE_DIR})

# Find CUDA
find_package(CUDAToolkit REQUIRED COMPONENTS cusparse)

# Find the main project's library
find_library(MAIN_SPIKeLIB
    NAMES SPIKelib libSPIKelib.a
    PATHS ${CMAKE_CURRENT_SOURCE_DIR}/../build
    NO_DEFAULT_PATH
)

if(NOT MAIN_SPIKeLIB)
    message(FATAL_ERROR "SPIKelib not found! Please build the main project first.")
endif()

# Create the interface library, containing only app-specific code
add_library(SPIKeAppsLib "${CMAKE_CURRENT_SOURCE_DIR}/SPIKeMV_interface.cu")
set_property(TARGET SPIKeAppsLib PROPERTY CUDA_SEPARABLE_COMPILATION ON)

# Utility library
file(GLOB UTILITIES_SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/../utilities/*.cpp")
if(UTILITIES_SOURCES)
    add_library(SPIKeAppsUtilitiesLib STATIC ${UTILITIES_SOURCES})
    target_link_libraries(SPIKeAppsUtilitiesLib PRIVATE CUDA::cusparse)
endif()

# PageRank executable
file(GLOB PAGERANK_FILES "test_pagerank.cpp" "PageRank.cu")
if(PAGERANK_FILES)
    add_executable(pagerank ${PAGERANK_FILES})
    set_property(TARGET pagerank PROPERTY CUDA_SEPARABLE_COMPILATION ON)
    
    target_include_directories(pagerank PRIVATE 
        ${CMAKE_CURRENT_SOURCE_DIR}/../include
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}
    )

    target_link_libraries(pagerank PRIVATE 
        SPIKeAppsLib
        ${MAIN_SPIKeLIB}  # Link the main project's library
        CUDA::cusparse 
        CUDA::cudart
        $<$<TARGET_EXISTS:SPIKeAppsUtilitiesLib>:SPIKeAppsUtilitiesLib>
    )
    
    message(STATUS "Added PageRank executable")
endif()
