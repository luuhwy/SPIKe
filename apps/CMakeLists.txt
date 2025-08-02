cmake_minimum_required(VERSION 3.17)
project(PreFreeApps LANGUAGES CXX C CUDA)

set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CUDA_STANDARD 11)

# CUDA设置
set(CMAKE_CUDA_SEPARABLE_COMPILATION ON)
set(CMAKE_CUDA_ARCHITECTURES "75;80;86;89;90")

# 选项
option(USE_FP64 "Enable fp64 support" OFF)
if(USE_FP64)
    message(STATUS "FP64 is enabled in apps")
    add_definitions(-Dfp64)
else()
    message(STATUS "FP64 is disabled in apps")
endif()

# 包含目录
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/../include)
include_directories(${CMAKE_CURRENT_SOURCE_DIR})

# 找到CUDA
find_package(CUDAToolkit REQUIRED COMPONENTS cusparse)

# 查找主项目的库
find_library(MAIN_PREFREELIB 
    NAMES PreFreelib libPreFreelib.a
    PATHS ${CMAKE_CURRENT_SOURCE_DIR}/../build
    NO_DEFAULT_PATH
)

if(NOT MAIN_PREFREELIB)
    message(FATAL_ERROR "PreFreelib not found! Please build the main project first.")
endif()

# 创建接口库（只包含apps特有的代码）
add_library(PreFreeAppsLib "${CMAKE_CURRENT_SOURCE_DIR}/PreFreeMV_interface.cu")
set_property(TARGET PreFreeAppsLib PROPERTY CUDA_SEPARABLE_COMPILATION ON)

# 工具库
file(GLOB UTILITIES_SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/../utilities/*.cpp")
if(UTILITIES_SOURCES)
    add_library(PreFreeAppsUtilitiesLib STATIC ${UTILITIES_SOURCES})
    target_link_libraries(PreFreeAppsUtilitiesLib PRIVATE CUDA::cusparse)
endif()

# PageRank可执行文件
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
        PreFreeAppsLib
        ${MAIN_PREFREELIB}  # 链接主项目的库
        CUDA::cusparse 
        CUDA::cudart
        $<$<TARGET_EXISTS:PreFreeAppsUtilitiesLib>:PreFreeAppsUtilitiesLib>
    )
    
    message(STATUS "Added PageRank executable")
endif()