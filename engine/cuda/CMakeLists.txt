cmake_minimum_required(VERSION 3.18.2)
project(jungle_teacher_cuda LANGUAGES CXX CUDA)
set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CUDA_STANDARD 14)
find_package(CUDAToolkit REQUIRED)
find_package(ZLIB REQUIRED)
find_package(Threads REQUIRED)
find_path(CUDNN_INCLUDE_DIR cudnn.h HINTS ${CUDNN_ROOT} PATH_SUFFIXES include REQUIRED)
find_library(CUDNN_LIBRARY NAMES cudnn libcudnn.so.8 libcudnn.so.9
  HINTS ${CUDNN_ROOT} PATH_SUFFIXES lib lib64 REQUIRED)
get_filename_component(PROJECT_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
set(SNAPSHOT "${PROJECT_ROOT}/reference-sources/katago-animalchess/cpp")
# Match the translation units of the frozen Mac bridge, replacing only the backend.
file(STRINGS "${SNAPSHOT}/CMakeLists.txt" SOURCE_ROWS REGEX "^  [a-z0-9_/]+\.cpp *$")
set(COMMON_SOURCES)
foreach(ROW IN LISTS SOURCE_ROWS)
  string(STRIP "${ROW}" ROW)
  if(ROW MATCHES "^(core|game|dataio|neuralnet|search)/")
    list(APPEND COMMON_SOURCES "${SNAPSHOT}/${ROW}")
  endif()
endforeach()
list(REMOVE_DUPLICATES COMMON_SOURCES)
add_executable(teacher-bridge-v2
  ${COMMON_SOURCES}
  "${SNAPSHOT}/neuralnet/cudabackend.cpp"
  "${SNAPSHOT}/neuralnet/cudautils.cpp"
  "${SNAPSHOT}/neuralnet/cudahelpers.cu"
  "${SNAPSHOT}/program/playutils.cpp"
  "${PROJECT_ROOT}/engine/teacher_bridge_v2.cpp")
target_compile_definitions(teacher-bridge-v2 PRIVATE
  USE_CUDA_BACKEND NO_GIT_REVISION NO_LIBZIP
  CUDA_TARGET_VERSION=${CMAKE_CUDA_COMPILER_VERSION})
target_include_directories(teacher-bridge-v2 PRIVATE
  "${SNAPSHOT}" "${SNAPSHOT}/external"
  "${SNAPSHOT}/external/tclap-1.2.2/include")
target_include_directories(teacher-bridge-v2 SYSTEM PRIVATE
  "${SNAPSHOT}/external/filesystem-1.5.8/include"
  ${CUDAToolkit_INCLUDE_DIRS} ${CUDNN_INCLUDE_DIR})
target_compile_options(teacher-bridge-v2 PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-O2> $<$<COMPILE_LANGUAGE:CUDA>:-O2>)
target_link_libraries(teacher-bridge-v2 PRIVATE
  CUDA::cudart CUDA::cublas ${CUDNN_LIBRARY} ZLIB::ZLIB Threads::Threads)
