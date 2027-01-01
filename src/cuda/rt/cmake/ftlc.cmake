# FTLC as the C, C++ and CUDA compiler of a CMake project: cmake -DCMAKE_TOOLCHAIN_FILE=this file ...
set(FTLC "@FTLC@" CACHE FILEPATH "the ftlc program")
foreach(lang C CXX CUDA)
  set(CMAKE_${lang}_COMPILER "${FTLC}")
endforeach()
list(APPEND CMAKE_TRY_COMPILE_PLATFORM_VARIABLES FTLC FTLC_NVIDIA_LIBS)
# -DFTLC_NVIDIA_LIBS=<dir>: the program uses the libraries of NVIDIA's toolkit in <dir>.
if(FTLC_NVIDIA_LIBS)
  add_compile_options("--nvidia-libs=${FTLC_NVIDIA_LIBS}")
  add_link_options("--nvidia-libs=${FTLC_NVIDIA_LIBS}")
endif()
# FTLC's modules answer find_package: from a folder that CMake 3.24 and later asks before the project's own
# CMAKE_MODULE_PATH.
list(PREPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_LIST_DIR}")
if(CMAKE_FIND_PACKAGE_REDIRECTS_DIR)
  foreach(module CUDAToolkit CUDA)
    string(TOLOWER ${module} name)
    file(WRITE "${CMAKE_FIND_PACKAGE_REDIRECTS_DIR}/${name}-config.cmake" "include(\"${CMAKE_CURRENT_LIST_DIR}/Find${module}.cmake\")\n")
    file(WRITE "${CMAKE_FIND_PACKAGE_REDIRECTS_DIR}/${name}-config-version.cmake" "set(PACKAGE_VERSION 13.0)\nset(PACKAGE_VERSION_COMPATIBLE TRUE)\n")
  endforeach()
endif()
set(CMAKE_CUDA_COMPILER_FORCED TRUE)
set(CMAKE_CUDA_COMPILER_ID_RUN TRUE)
set(CMAKE_CUDA_COMPILER_ID FTLC)   # rules.cmake makes it NVIDIA after CMake's search for the compiler, which asks nvcc about its parts
set(CMAKE_CUDA_COMPILER_VERSION 13.0)
set(CMAKE_CUDA_COMPILER_TOOLKIT_VERSION 13.0)
set(CMAKE_CUDA_PLATFORM_ID Linux)
set(CMAKE_CUDA_ABI_COMPILED TRUE)
set(CMAKE_CUDA_SIZEOF_DATA_PTR 8)
set(CMAKE_CUDA_BYTE_ORDER LITTLE_ENDIAN)
set(CMAKE_CUDA_HOST_LINK_LAUNCHER "${FTLC}")
set(CMAKE_CUDA_LINKER_WRAPPER_FLAG "-Wl,")
set(CMAKE_CUDA_LINKER_WRAPPER_FLAG_SEP ",")
set(CMAKE_CUDA_LINKER_PREFERENCE 50)
set(CMAKE_CUDA_LINKER_PREFERENCE_PROPAGATES 1)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT "$ENV{CUDAARCHS}" STREQUAL "")
  set(CMAKE_CUDA_ARCHITECTURES "$ENV{CUDAARCHS}" CACHE STRING "CUDA architectures")
endif()
set(_ftlc_default_gpu 100)
function(_ftlc_detect_gpus result)
  get_property(_detected GLOBAL PROPERTY _FTLC_VISIBLE_GPUS SET)
  if(_detected)
    get_property(_archs GLOBAL PROPERTY _FTLC_VISIBLE_GPUS)
    set(${result} "${_archs}" PARENT_SCOPE)
    return()
  endif()

  # The forced compiler configuration skips CMake's CUDA ABI probe.
  set(_ftlc_probe "${CMAKE_BINARY_DIR}/CMakeFiles/ftlc-native-arch")
  file(WRITE "${_ftlc_probe}.cu" [=[
#include <cstdio>
#include <cuda_runtime.h>

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) return 1;
    const char* separator = "";
    for (int device = 0; device < count; ++device) {
        int major, minor;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess
            || cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) != cudaSuccess)
            continue;
        std::printf("%s%d%d", separator, major, minor);
        separator = ";";
    }
}
]=])
  execute_process(COMMAND "${FTLC}" -arch=sm_70 "${_ftlc_probe}.cu" -o "${_ftlc_probe}"
    RESULT_VARIABLE _ftlc_probe_status ERROR_VARIABLE _ftlc_probe_error)
  if(NOT _ftlc_probe_status STREQUAL "0")
    message(FATAL_ERROR "FTLC could not build the CUDA architecture probe: ${_ftlc_probe_error}")
  endif()
  execute_process(COMMAND "${_ftlc_probe}" RESULT_VARIABLE _ftlc_probe_status
    OUTPUT_VARIABLE _ftlc_native_archs OUTPUT_STRIP_TRAILING_WHITESPACE)
  set(_archs)
  if(_ftlc_probe_status STREQUAL "0" AND _ftlc_native_archs)
    execute_process(COMMAND "${FTLC}" --list-gpu-code OUTPUT_VARIABLE _codes
      RESULT_VARIABLE _status)
    if(NOT _status STREQUAL "0")
      message(FATAL_ERROR "FTLC could not list supported CUDA architectures")
    endif()
    string(REGEX MATCHALL "sm_[0-9]+" _supported "${_codes}")
    foreach(_sm IN LISTS _ftlc_native_archs)
      if("sm_${_sm}" IN_LIST _supported)
        list(APPEND _archs "${_sm}")
      else()
        message(STATUS "FTLC skipped unsupported CUDA architecture sm_${_sm}")
      endif()
    endforeach()
    list(REMOVE_DUPLICATES _archs)
  endif()
  set_property(GLOBAL PROPERTY _FTLC_VISIBLE_GPUS "${_archs}")
  set(${result} "${_archs}" PARENT_SCOPE)
endfunction()

if(CMAKE_CUDA_ARCHITECTURES STREQUAL "native")
  _ftlc_detect_gpus(CMAKE_CUDA_ARCHITECTURES_NATIVE)
  if(NOT CMAKE_CUDA_ARCHITECTURES_NATIVE)
    message(FATAL_ERROR "CUDA_ARCHITECTURES is native, but FTLC found no supported GPU. Set CMAKE_CUDA_ARCHITECTURES explicitly.")
  endif()
  set(CMAKE_CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES_NATIVE}")
elseif(NOT DEFINED CMAKE_CUDA_ARCHITECTURES_NATIVE)
  set(CMAKE_CUDA_ARCHITECTURES_NATIVE ${_ftlc_default_gpu})
endif()
# C++ files need the GPU too: the kernels of the libraries are in their headers. The oldest of several, as in CUDA
# files. Options of the project that name a GPU, such as those of cuda_select_nvcc_arch_flags, count more.
foreach(a ${CMAKE_CUDA_ARCHITECTURES})
  if(a MATCHES "^([0-9]+)[af]?" AND CMAKE_MATCH_1 GREATER_EQUAL 70)
    if(NOT _ftlc_sm OR CMAKE_MATCH_1 LESS _ftlc_sm)
      set(_ftlc_sm ${CMAKE_MATCH_1})
      set(_ftlc_default_arch "--default-arch=sm_${CMAKE_MATCH_0}")
    endif()
  elseif(a MATCHES "^all(-major)?$")
    set(_ftlc_default_arch "--default-arch=${a}")
  endif()
endforeach()
unset(_ftlc_sm)
if(_ftlc_default_arch)
  add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:${_ftlc_default_arch}>")
  add_link_options("${_ftlc_default_arch}")
endif()
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES ${_ftlc_default_gpu} CACHE STRING "CUDA architectures")
endif()
set(CMAKE_CUDA_STANDARD_COMPUTED_DEFAULT 17)
set(CMAKE_CUDA_EXTENSIONS_COMPUTED_DEFAULT ON)
set(CMAKE_CUDA_STANDARD_DEFAULT 17)
set(CMAKE_CUDA_COMPILE_FEATURES cuda_std_03)
foreach(v 03 11 14 17 20 23)
  list(APPEND CMAKE_CUDA_COMPILE_FEATURES cuda_std_${v})
  set(CMAKE_CUDA${v}_STANDARD__HAS_FULL_SUPPORT ON)
  set(CMAKE_CUDA${v}_COMPILE_FEATURES cuda_std_${v})
endforeach()
set(CMAKE_USER_MAKE_RULES_OVERRIDE_CUDA "${CMAKE_CURRENT_LIST_DIR}/rules.cmake")
# Everything is linked into one static program.
set(CMAKE_CUDA_RUNTIME_LIBRARY_DEFAULT Static)
set(CMAKE_TRY_COMPILE_TARGET_TYPE EXECUTABLE)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "FTLC writes static programs")
set(CMAKE_SKIP_RPATH ON CACHE BOOL "A static program has no rpath, and `cmake --install` cannot change it")
set(CMAKE_SHARED_LIBRARY_LINK_CXX_FLAGS "")
set(CMAKE_SHARED_LIBRARY_LINK_C_FLAGS "")
