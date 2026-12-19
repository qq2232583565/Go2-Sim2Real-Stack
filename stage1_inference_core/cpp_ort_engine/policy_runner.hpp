#pragma once

#include <array>
#include <string>

#include "onnxruntime_cxx_api.h"

namespace go2 {

constexpr int kObsDim = 45;
constexpr int kActionDim = 12;

// 面向端侧实时控制循环的可复用 ONNX 推理器（阶段 2 将直接复用到 CycloneDDS 控制器中）
class PolicyRunner {
 public:
  explicit PolicyRunner(const std::string& model_path, int intra_op_threads = 1);

  // 热路径纯前向推理：直接读写调用方固定数组，避免堆内存分配引起的延迟抖动
  void Infer(const std::array<float, kObsDim>& obs, std::array<float, kActionDim>& action);

  const std::string& input_name() const { return input_name_; }
  const std::string& output_name() const { return output_name_; }

 private:
  Ort::Env env_;
  Ort::SessionOptions session_options_;
  Ort::Session session_;
  Ort::MemoryInfo memory_info_;

  std::string input_name_;
  std::string output_name_;
  std::array<int64_t, 2> input_shape_{1, kObsDim};
  std::array<int64_t, 2> output_shape_{1, kActionDim};
};

}  // namespace go2
