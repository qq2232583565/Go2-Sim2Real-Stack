cmake_minimum_required(VERSION 3.16)
project(stage1_inference_core LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_executable(single_joint_pd
  pd_intuition/single_joint_pd.cpp
)

target_compile_options(single_joint_pd PRIVATE -Wall -Wextra -Wpedantic -O2)
