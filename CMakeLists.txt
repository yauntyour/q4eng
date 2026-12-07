cmake_minimum_required(VERSION 3.20)
project(qwen4_inference LANGUAGES CXX)

# Visual Studio's CUDA build customizations need an explicit toolkit dir when CUDA
# is installed outside the default location (override with -DQSERV_CUDA_DIR=...).
if(MSVC)
  set(QSERV_CUDA_DIR "D:/x64/CUDA Kit/CUDA134" CACHE PATH "CUDA toolkit root for VS integration")
  if(EXISTS "${QSERV_CUDA_DIR}")
    set(CMAKE_VS_GLOBALS "CudaToolkitDir=${QSERV_CUDA_DIR}/")
  endif()
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(MSVC)
  add_compile_options(
    $<$<COMPILE_LANGUAGE:CXX>:/utf-8>
    $<$<COMPILE_LANGUAGE:CXX>:/EHsc>
    $<$<COMPILE_LANGUAGE:CXX>:/W3>
    $<$<COMPILE_LANGUAGE:CXX>:/permissive->
    $<$<COMPILE_LANGUAGE:CXX>:/wd4244>
    $<$<COMPILE_LANGUAGE:CXX>:/wd4267>)
endif()

add_library(q4core INTERFACE)
target_include_directories(q4core INTERFACE
  ${CMAKE_SOURCE_DIR}/src
  ${CMAKE_SOURCE_DIR}/third_party)

add_executable(q4info src/tools/engine_info.cpp)
target_link_libraries(q4info PRIVATE q4core)

find_package(CUDAToolkit QUIET)
if(CUDAToolkit_FOUND AND MSVC)
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 17)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  set(CMAKE_CUDA_ARCHITECTURES 120a CACHE STRING "CUDA GPU architectures to build for")
  if(CMAKE_CUDA_ARCHITECTURES MATCHES "120a")
    add_compile_definitions(Q4_ENGINE_NVFP4_MMA=1)
  endif()
  set(Q4_ENGINE_SRC src/engine/engine.cu)

  add_executable(q4chat src/cli/q4chat.cpp ${Q4_ENGINE_SRC})
  target_link_libraries(q4chat PRIVATE q4core CUDA::cublas CUDA::cudart)
  target_compile_options(q4chat PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:/openmp>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/openmp>)

  # Teacher-forced BPB / perplexity evaluation (engine-native, int4 vs fp8 experts).
  add_executable(q4eval src/tools/q4eval.cpp ${Q4_ENGINE_SRC})
  target_link_libraries(q4eval PRIVATE q4core CUDA::cublas CUDA::cudart)
  target_compile_options(q4eval PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:/openmp>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/openmp>
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)

  # OpenAI-compatible server (servic.cpp + standalone Asio)
  set(SERVIC_DIR "D:/Developments/CXX/servic.cpp" CACHE PATH "servic.cpp checkout")
  if(NOT EXISTS "${SERVIC_DIR}/servic.hpp")
    include(FetchContent)
    FetchContent_Declare(servic_cpp
      GIT_REPOSITORY https://github.com/yauntyour/servic.cpp
      GIT_TAG main)
    FetchContent_GetProperties(servic_cpp)
    if(NOT servic_cpp_POPULATED)
      FetchContent_Populate(servic_cpp)
    endif()
    set(SERVIC_DIR "${servic_cpp_SOURCE_DIR}")
  endif()
  if(EXISTS "${SERVIC_DIR}/servic.hpp")
    add_executable(q4serve src/server/q4serve.cpp ${Q4_ENGINE_SRC})
    target_link_libraries(q4serve PRIVATE q4core CUDA::cublas CUDA::cudart ws2_32 mswsock)
    target_include_directories(q4serve PRIVATE
      ${CMAKE_SOURCE_DIR}/third_party/boost_compat
      ${CMAKE_SOURCE_DIR}/third_party/asio/include
      ${SERVIC_DIR})
    target_compile_definitions(q4serve PRIVATE ASIO_STANDALONE _WIN32_WINNT=0x0A00)
    target_compile_options(q4serve PRIVATE
      $<$<COMPILE_LANGUAGE:CXX>:/std:c++20 /Zc:__cplusplus /utf-8 /EHsc /O2>
      $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/openmp>)
    set_target_properties(q4serve PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON)
    message(STATUS "q4serve enabled (servic.cpp)")
  else()
    message(WARNING "servic.cpp not found at ${SERVIC_DIR}; q4serve not built")
  endif()
  target_compile_options(q4chat PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)
  message(STATUS "CUDA enabled: q4chat target")
else()
  message(WARNING "CUDA/MSVC not found; q4chat not built")
endif()
