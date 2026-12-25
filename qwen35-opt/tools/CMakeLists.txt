cmake_minimum_required(VERSION 3.16)
project(qwen35_opt_tools CXX)

set(CMAKE_CXX_STANDARD 17)
if (NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# -DLLAMA_DIR=/path/to/llama.cpp (source tree already built into ${LLAMA_DIR}/build)
if (NOT LLAMA_DIR)
    message(FATAL_ERROR "set -DLLAMA_DIR=/path/to/llama.cpp")
endif()

find_library(LLAMA_LIB llama PATHS ${LLAMA_DIR}/build/bin REQUIRED NO_DEFAULT_PATH)
find_library(GGML_LIB ggml PATHS ${LLAMA_DIR}/build/bin REQUIRED NO_DEFAULT_PATH)
find_library(GGML_BASE_LIB ggml-base PATHS ${LLAMA_DIR}/build/bin REQUIRED NO_DEFAULT_PATH)

foreach(tool qeval ggufmix tmse)
    add_executable(${tool} ${tool}.cpp)
    target_include_directories(${tool} PRIVATE ${LLAMA_DIR}/include ${LLAMA_DIR}/ggml/include ${LLAMA_DIR}/vendor)
    target_link_libraries(${tool} ${LLAMA_LIB} ${GGML_LIB} ${GGML_BASE_LIB} pthread)
endforeach()
