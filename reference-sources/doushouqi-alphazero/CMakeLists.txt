cmake_minimum_required(VERSION 3.18)
project(doushouqi_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(pybind11 REQUIRED)
find_package(Threads REQUIRED)

# --- Core game engine ---
add_library(doushouqi_core STATIC cpp/core/position.cc)
target_include_directories(doushouqi_core PUBLIC cpp/core cpp)

# --- pybind11 Python extension module ---
pybind11_add_module(doushouqi_cpp
    cpp/pybind_module.cc
    cpp/mcts/search.cc
    cpp/selfplay/selfplay.cc
)
target_include_directories(doushouqi_cpp PRIVATE cpp)
target_link_libraries(doushouqi_cpp PRIVATE doushouqi_core Threads::Threads)

# --- Original play binary (no Python / pybind11 dependency) ---
add_executable(play play.cc cpp/core/position.cc)
target_include_directories(play PRIVATE cpp)
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    target_compile_options(play PRIVATE -Wno-bitwise-instead-of-logical)
endif()
