#include "policy_runner.hpp"

#include <stdexcept>
#include <vector>

namespace go2 {

PolicyRunner::PolicyRunner(const std::string& model_path, int intra_op_threads)
    : env_(ORT_LOGGING_LEVEL_WARNING, "go2_policy_runner"),
      session_options_(),
      session_(nullptr),
      memory_info_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)) {
  if (intra_op_threads < 1) {
    throw std::invalid_argument("intra_op_threads must be >= 1");
  }

  session_options_.SetIntraOpNumThreads(intra_op_threads);
  session_options_.SetInterOpNumThreads(1);
  session_options_.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

  session_ = Ort::Session(env_, model_path.c_str(), session_options_);

  Ort::AllocatorWithDefaultOptions allocator;
  if (session_.GetInputCount() != 1 || session_.GetOutputCount() != 1) {
    throw std::runtime_error("Expected single-input, single-output ONNX policy model.");
  }

  input_name_ = session_.GetInputNameAllocated(0, allocator).get();
  output_name_ = session_.GetOutputNameAllocated(0, allocator).get();

  const auto in_shape =
      session_.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
  const auto out_shape =
      session_.GetOutputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();

  if (in_shape.size() != 2 || in_shape[1] != kObsDim) {
    throw std::runtime_error("Unexpected ONNX input shape; expected [1, 45].");
  }
  if (out_shape.size() != 2 || out_shape[1] != kActionDim) {
    throw std::runtime_error("Unexpected ONNX output shape; expected [1, 12].");
  }
}

void PolicyRunner::Infer(const std::array<float, kObsDim>& obs,
                         std::array<float, kActionDim>& action) {
  // ORT C API 接受非 const 指针，但推理过程不会修改输入缓冲区
  auto* obs_ptr = const_cast<float*>(obs.data());

  Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
      memory_info_, obs_ptr, obs.size(), input_shape_.data(), input_shape_.size());
  Ort::Value output_tensor = Ort::Value::CreateTensor<float>(
      memory_info_, action.data(), action.size(), output_shape_.data(), output_shape_.size());

  const char* input_names[] = {input_name_.c_str()};
  const char* output_names[] = {output_name_.c_str()};

  session_.Run(Ort::RunOptions{nullptr}, input_names, &input_tensor, 1, output_names,
               &output_tensor, 1);
}

}  // namespace go2
