cmake_minimum_required(VERSION 3.18)
project(salmon_uci LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(SALMON_ENABLE_ORT "Enable ONNX Runtime C++ backend (CUDA / TensorRT EP / CPU)" ON)
option(SALMON_ENABLE_TRT "Enable native TensorRT C++ backend (.engine FP16/INT8)" OFF)

set(ORT_ROOT "" CACHE PATH "Path to ONNX Runtime C++ SDK root (containing include/ and lib/)")
set(TENSORRT_ROOT "" CACHE PATH "Path to TensorRT root (containing include/ and lib/)")

find_package(Threads REQUIRED)

function(configure_salmon_target tgt)
    target_include_directories(${tgt} PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party
    )
    target_link_libraries(${tgt} PRIVATE Threads::Threads)

    if(MSVC)
        target_compile_options(${tgt} PRIVATE /O2 /W3)
    else()
        target_compile_options(${tgt} PRIVATE -O3 -march=native -Wall -Wextra -Wno-unused-parameter)
    endif()

    if(SALMON_ENABLE_ORT)
        target_compile_definitions(${tgt} PRIVATE SALMON_ENABLE_ORT)
        if(ORT_ROOT)
            target_include_directories(${tgt} PRIVATE "${ORT_ROOT}/include")
            find_library(ORT_LIB NAMES onnxruntime PATHS "${ORT_ROOT}/lib" "${ORT_ROOT}/lib64" NO_DEFAULT_PATH REQUIRED)
            target_link_libraries(${tgt} PRIVATE ${ORT_LIB})
            if(UNIX AND NOT APPLE)
                set_target_properties(${tgt} PROPERTIES BUILD_RPATH "${ORT_ROOT}/lib")
            endif()
        else()
            find_library(ORT_LIB NAMES onnxruntime REQUIRED)
            target_link_libraries(${tgt} PRIVATE ${ORT_LIB})
        endif()
    endif()

    if(SALMON_ENABLE_TRT)
        find_package(CUDAToolkit REQUIRED)
        target_compile_definitions(${tgt} PRIVATE SALMON_ENABLE_TRT)
        if(TENSORRT_ROOT)
            target_include_directories(${tgt} PRIVATE "${TENSORRT_ROOT}/include")
            find_library(NVINFER_LIB NAMES nvinfer PATHS "${TENSORRT_ROOT}/lib" "${TENSORRT_ROOT}/lib64" NO_DEFAULT_PATH REQUIRED)
        else()
            find_library(NVINFER_LIB NAMES nvinfer REQUIRED)
        endif()
        target_link_libraries(${tgt} PRIVATE ${NVINFER_LIB} CUDA::cudart)
    endif()
endfunction()

add_executable(salmon-uci src/main.cpp)
configure_salmon_target(salmon-uci)

add_executable(test_cpp_parity tests/test_cpp_parity.cpp)
configure_salmon_target(test_cpp_parity)
