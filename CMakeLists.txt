cmake_minimum_required(VERSION 3.10)

# Project name
project(ImagePairProcessor LANGUAGES C CXX CUDA)

# Add the HighFive install directory to the search path
list(APPEND CMAKE_PREFIX_PATH "/home/hmy/pose_estimation/para_proj/Thirdparty/HighFive/build/install/")

# Set C++ standard to 17 for std::filesystem support
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Set CUDA compile flags
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_ARCHITECTURES 89)

# Find OpenCV package
find_package(OpenCV REQUIRED)
find_package(HighFive REQUIRED)

# Add the include directory to the search path
# This allows using #include "filename.h" instead of relative paths
include_directories(include)
include_directories(${OpenCV_INCLUDE_DIRS})

# Automatically collect all source files in the src directory
file(GLOB SOURCES "src/*.cpp" "src/*.cu")

# Create the executable
add_executable(${PROJECT_NAME} ${SOURCES})

# Link the OpenCV libraries
target_link_libraries(${PROJECT_NAME} 
    ${OpenCV_LIBS} 
    HighFive
    cuda
    cudart
)

# Print diagnostic information for debugging
message(STATUS "OpenCV version: ${OpenCV_VERSION}")
message(STATUS "CUDA architectures: ${CMAKE_CUDA_ARCHITECTURES}")
message(STATUS "Include directory: include")