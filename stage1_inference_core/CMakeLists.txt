cmake_minimum_required(VERSION 3.16)
project(stage1_inference_core LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# 1. L1 单关节 PD 直觉实验
add_executable(single_joint_pd
  pd_intuition/single_joint_pd.cpp
)
target_compile_options(single_joint_pd PRIVATE -Wall -Wextra -Wpedantic -O2)

# 2. C++17 ONNX Runtime 50Hz 推理引擎与延迟压测
set(ORT_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../third_party/onnxruntime")

add_library(go2_policy_runner STATIC
  cpp_ort_engine/policy_runner.cpp
)
target_include_directories(go2_policy_runner PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}/cpp_ort_engine"
  "${ORT_ROOT}/include"
)
target_link_libraries(go2_policy_runner PUBLIC
  "${ORT_ROOT}/lib/libonnxruntime.so"
)
target_compile_options(go2_policy_runner PRIVATE -Wall -Wextra -Wpedantic -O2)

add_executable(rt_policy_bench
  cpp_ort_engine/rt_policy_bench.cpp
)
target_link_libraries(rt_policy_bench PRIVATE
  go2_policy_runner
  pthread
)
target_compile_options(rt_policy_bench PRIVATE -Wall -Wextra -Wpedantic -O2)
set_target_properties(rt_policy_bench PROPERTIES
  BUILD_RPATH "${ORT_ROOT}/lib"
)
