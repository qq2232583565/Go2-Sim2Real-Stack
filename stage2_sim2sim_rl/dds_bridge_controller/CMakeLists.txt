cmake_minimum_required(VERSION 3.16)
project(stage2_dds_controller LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../..")
set(ORT_ROOT "${REPO_ROOT}/third_party/onnxruntime")
set(UNITREE_SDK2_DIR "${REPO_ROOT}/third_party/unitree_sdk2_install")

list(APPEND CMAKE_PREFIX_PATH "${UNITREE_SDK2_DIR}/lib/cmake")
find_package(unitree_sdk2 REQUIRED)
find_package(yaml-cpp REQUIRED)

# 直接复用阶段 1 (v0.1) 的 PolicyRunner 源码，构建同口径推理库
add_library(go2_policy_runner STATIC
  "${REPO_ROOT}/stage1_inference_core/cpp_ort_engine/policy_runner.cpp"
)
target_include_directories(go2_policy_runner PUBLIC
  "${REPO_ROOT}/stage1_inference_core/cpp_ort_engine"
  "${ORT_ROOT}/include"
)
target_link_libraries(go2_policy_runner PUBLIC
  "${ORT_ROOT}/lib/libonnxruntime.so"
)
target_compile_options(go2_policy_runner PRIVATE -Wall -Wextra -O2)

add_executable(go2_dds_controller
  go2_dds_controller.cpp
)
target_include_directories(go2_dds_controller PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}"
)
target_link_libraries(go2_dds_controller PRIVATE
  go2_policy_runner
  unitree_sdk2
  yaml-cpp
  pthread
)
target_compile_options(go2_dds_controller PRIVATE -Wall -Wextra -O2)
set_target_properties(go2_dds_controller PROPERTIES
  BUILD_RPATH "${ORT_ROOT}/lib;${UNITREE_SDK2_DIR}/lib"
)
