// Copyright (c) 2026 Robotics and AI Institute LLC dba RAI Institute. All rights reserved.
#include "exploy/onnx_runtime.hpp"
#include "exploy/logging_utils.hpp"

#include <onnxruntime/core/session/onnxruntime_session_options_config_keys.h>

#include <algorithm>
#include <filesystem>
#include <memory>
#include <ranges>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace exploy::control {

namespace {

enum class TensorKind { Input, Output, Initializer };

std::size_t getTensorCount(const Ort::Session& session, TensorKind kind) {
  switch (kind) {
    case TensorKind::Input:
      return session.GetInputCount();
    case TensorKind::Output:
      return session.GetOutputCount();
    case TensorKind::Initializer:
      return session.GetOverridableInitializerCount();
  }
  return 0;
}

Ort::AllocatedStringPtr getTensorNameAllocated(Ort::Session& session,
                                               Ort::AllocatorWithDefaultOptions& allocator,
                                               TensorKind kind, std::size_t index) {
  switch (kind) {
    case TensorKind::Input:
      return session.GetInputNameAllocated(index, allocator);
    case TensorKind::Output:
      return session.GetOutputNameAllocated(index, allocator);
    case TensorKind::Initializer:
      return session.GetOverridableInitializerNameAllocated(index, allocator);
  }
  return Ort::AllocatedStringPtr{nullptr, Ort::detail::AllocatedFree{allocator}};
}

Ort::TypeInfo getTensorTypeInfo(Ort::Session& session, TensorKind kind, std::size_t index) {
  switch (kind) {
    case TensorKind::Input:
      return session.GetInputTypeInfo(index);
    case TensorKind::Output:
      return session.GetOutputTypeInfo(index);
    case TensorKind::Initializer:
      return session.GetOverridableInitializerTypeInfo(index);
  }
  return Ort::TypeInfo{nullptr};
}

void resetTensorBuffer(Ort::Value& tensor, ONNXTensorElementDataType data_type) {
  const auto count = tensor.GetTensorTypeAndShapeInfo().GetElementCount();
  switch (data_type) {
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT: {
      std::fill_n(tensor.GetTensorMutableData<float>(), count, 0.0f);
      break;
    }
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32: {
      std::fill_n(tensor.GetTensorMutableData<int32_t>(), count, 0);
      break;
    }
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64: {
      std::fill_n(tensor.GetTensorMutableData<int64_t>(), count, 0);
      break;
    }
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL: {
      std::fill_n(tensor.GetTensorMutableData<bool>(), count, false);
      break;
    }
    default:
      LOG_STREAM(ERROR, "Unsupported tensor type for reset: " << data_type);
      break;
  }
}

template <typename TensorDataType>
void appendTensorData(TensorDataType& tensor_data, std::unique_ptr<Ort::Session>& session,
                      Ort::AllocatorWithDefaultOptions& allocator,
                      std::unordered_map<std::string, int>& names_to_index, TensorKind kind) {
  const std::size_t count = getTensorCount(*session, kind);

  const std::size_t new_size = tensor_data.size + count;
  tensor_data.names.reserve(new_size);
  tensor_data.shapes.reserve(new_size);
  tensor_data.data_types.reserve(new_size);
  tensor_data.tensors.reserve(new_size);
  tensor_data.allocated_names.reserve(new_size);

  for (std::size_t n = 0; n < count; n++) {
    tensor_data.allocated_names.push_back(getTensorNameAllocated(*session, allocator, kind, n));
    tensor_data.names.push_back(tensor_data.allocated_names.back().get());

    auto type_info = getTensorTypeInfo(*session, kind, n);
    auto tensor_info = type_info.GetTensorTypeAndShapeInfo();
    tensor_data.shapes.push_back(tensor_info.GetShape());
    tensor_data.data_types.push_back(tensor_info.GetElementType());

    tensor_data.tensors.push_back(
        Ort::Value::CreateTensor(allocator, tensor_data.shapes.back().data(),
                                 tensor_data.shapes.back().size(), tensor_data.data_types.back()));

    resetTensorBuffer(tensor_data.tensors.back(), tensor_data.data_types.back());

    names_to_index[std::string(tensor_data.names.back())] = static_cast<int>(tensor_data.size);
    tensor_data.size++;
  }
}

const char* flag(bool value) {
  return value ? "1" : "0";
}

OrtCUDAProviderOptions createCudaProviderOptions(const OnnxRuntimeOptions::CudaOptions& options) {
  // Value-initialized so fields that this struct does not expose keep their ONNX Runtime defaults.
  OrtCUDAProviderOptions cuda_options{};
  cuda_options.device_id = options.device_id;
  cuda_options.arena_extend_strategy = options.arena_extend_strategy;
  cuda_options.gpu_mem_limit = options.gpu_mem_limit;
  cuda_options.cudnn_conv_algo_search = options.cudnn_conv_algo_search;
  cuda_options.do_copy_in_default_stream = options.do_copy_in_default_stream ? 1 : 0;
  return cuda_options;
}

Ort::TensorRTProviderOptions createTensorRtProviderOptions(const OnnxRuntimeOptions& options) {
  const auto& trt = options.tensorrt;
  std::unordered_map<std::string, std::string> provider_options{
      {"device_id", std::to_string(options.cuda.device_id)},
      {"trt_max_workspace_size", std::to_string(trt.max_workspace_size)},
      {"trt_fp16_enable", flag(trt.fp16_enable)},
      {"trt_builder_optimization_level", std::to_string(trt.builder_optimization_level)},
      {"trt_engine_cache_enable", flag(trt.engine_cache_enable)},
      {"trt_timing_cache_enable", flag(trt.timing_cache_enable)},
      {"trt_cuda_graph_enable", flag(trt.cuda_graph_enable)},
      {"trt_op_types_to_exclude", trt.op_types_to_exclude},
  };
  if (not trt.engine_cache_path.empty())
    provider_options["trt_engine_cache_path"] = trt.engine_cache_path;
  if (not trt.timing_cache_path.empty())
    provider_options["trt_timing_cache_path"] = trt.timing_cache_path;

  Ort::TensorRTProviderOptions trt_options;
  trt_options.Update(provider_options);
  return trt_options;
}

Ort::SessionOptions createSessionOptions(const OnnxRuntimeOptions& options) {
  Ort::SessionOptions session_options;
  session_options.SetIntraOpNumThreads(options.intra_op_num_threads);
  session_options.SetInterOpNumThreads(options.inter_op_num_threads);
  session_options.SetExecutionMode(options.execution_mode);
  session_options.SetGraphOptimizationLevel(options.graph_optimization_level);
  if (not options.enable_mem_pattern) session_options.DisableMemPattern();
  session_options.AddConfigEntry(kOrtSessionOptionsConfigSetDenormalAsZero,
                                 flag(options.denormal_as_zero));
  session_options.AddConfigEntry(kOrtSessionOptionsConfigAllowIntraOpSpinning,
                                 flag(options.allow_spinning));
  session_options.AddConfigEntry(kOrtSessionOptionsConfigAllowInterOpSpinning,
                                 flag(options.allow_spinning));
  if (options.profiling_path.has_value())
    session_options.EnableProfiling(options.profiling_path.value().c_str());
  // Registration order sets priority, so TensorRT must be appended before CUDA.
  if (options.provider == OnnxRuntimeOptions::ExecutionProvider::TensorRT)
    session_options.AppendExecutionProvider_TensorRT_V2(*createTensorRtProviderOptions(options));
  if (options.provider == OnnxRuntimeOptions::ExecutionProvider::CUDA or
      options.provider == OnnxRuntimeOptions::ExecutionProvider::TensorRT)
    session_options.AppendExecutionProvider_CUDA(createCudaProviderOptions(options.cuda));
  return session_options;
}

}  // namespace

bool OnnxRuntime::initialize(const std::string& model_path, const OnnxRuntimeOptions& options) {
  if (not std::filesystem::exists(model_path)) {
    LOG_STREAM(WARN, "model file not found " << model_path)
    return false;
  }

  env_ = std::make_unique<Ort::Env>(ORT_LOGGING_LEVEL_ERROR, "OnnxRuntime");

  try {
    session_ =
        std::make_unique<Ort::Session>(*env_, model_path.c_str(), createSessionOptions(options));
  } catch (const Ort::Exception& e) {
    if (options.provider == OnnxRuntimeOptions::ExecutionProvider::CPU) {
      LOG_STREAM(ERROR, "Failed to create ONNX Runtime session: " << e.what());
      return false;
    }
    const bool is_tensorrt = options.provider == OnnxRuntimeOptions::ExecutionProvider::TensorRT;
    LOG_STREAM(WARN, "Failed to enable "
                         << (is_tensorrt ? "TensorRT" : "CUDA") << " execution provider: "
                         << e.what() << ". Falling back to " << (is_tensorrt ? "CUDA." : "CPU."));
    OnnxRuntimeOptions fallback_options = options;
    fallback_options.provider = is_tensorrt ? OnnxRuntimeOptions::ExecutionProvider::CUDA
                                            : OnnxRuntimeOptions::ExecutionProvider::CPU;
    return initialize(model_path, fallback_options);
  }

  input_ = TensorData{};
  output_ = TensorData{};
  input_names_to_index_.clear();
  output_names_to_index_.clear();
  non_initializer_input_count_ = 0;

  // Append initializer-backed inputs after regular inputs so that we can optionally let ONNX
  // Runtime use the model's default values for them after a reset.
  appendTensorData(input_, session_, allocator_, input_names_to_index_, TensorKind::Input);
  appendTensorData(input_, session_, allocator_, input_names_to_index_, TensorKind::Initializer);
  appendTensorData(output_, session_, allocator_, output_names_to_index_, TensorKind::Output);
  non_initializer_input_count_ = getTensorCount(*session_, TensorKind::Input);
  use_initializers_ = true;
  metadata_ = session_->GetModelMetadata();

  return true;
}

bool OnnxRuntime::evaluate() {
  // If use_initializers_ is true, we pass only the leading non-initializer inputs to let ONNX
  // Runtime use the model's default values for the rest. After the first run, we always pass all
  // inputs and ignore the model defaults.
  const std::size_t input_count = use_initializers_ ? non_initializer_input_count_ : input_.size;
  try {
    session_->Run(run_options_, input_.names.data(), input_.tensors.data(), input_count,
                  output_.names.data(), output_.tensors.data(), output_.size);
  } catch (const Ort::Exception& e) {
    LOG_STREAM(ERROR, "ONNX Runtime evaluation failed: " << e.what());
    return false;
  }
  use_initializers_ = false;
  return true;
}

std::optional<std::string> OnnxRuntime::getCustomMetadata(const std::string& key) const {
  auto string_ptr = metadata_.LookupCustomMetadataMapAllocated(key.c_str(), allocator_);
  return string_ptr == nullptr ? std::nullopt : std::make_optional<std::string>(string_ptr.get());
}

void OnnxRuntime::resetBuffers() {
  for (std::size_t n = 0; n < input_.size; n++) {
    resetTensorBuffer(input_.tensors[n], input_.data_types[n]);
  }
  for (std::size_t n = 0; n < output_.size; n++) {
    resetTensorBuffer(output_.tensors[n], output_.data_types[n]);
  }
  use_initializers_ = true;
}

std::unordered_set<std::string> OnnxRuntime::inputNames() const {
  auto keys = input_names_to_index_ | std::views::keys;
  return {keys.begin(), keys.end()};
}

std::unordered_set<std::string> OnnxRuntime::outputNames() const {
  auto keys = output_names_to_index_ | std::views::keys;
  return {keys.begin(), keys.end()};
}

bool OnnxRuntime::copyOutputToInput(const std::string& output_name, const std::string& input_name) {
  if (!output_names_to_index_.contains(output_name)) {
    LOG_STREAM(ERROR, "Output name not found in model: " + output_name);
    return false;
  }
  if (!input_names_to_index_.contains(input_name)) {
    LOG_STREAM(ERROR, "Input name not found in model: " + input_name);
    return false;
  }

  auto output_index = output_names_to_index_[output_name];
  auto input_index = input_names_to_index_[input_name];
  if (output_.data_types[output_index] != input_.data_types[input_index]) {
    LOG_STREAM(ERROR,
               "Data type mismatch for output " << output_name << " and input " << input_name);
    return false;
  }

  auto copyTensorData = [&]<typename T>() {
    const T* src = output_.tensors[output_index].GetTensorData<T>();
    T* dst = input_.tensors[input_index].GetTensorMutableData<T>();
    const auto count = output_.tensors[output_index].GetTensorTypeAndShapeInfo().GetElementCount();
    std::copy_n(src, count, dst);
  };

  const auto data_type = output_.data_types[output_index];
  switch (data_type) {
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT:
      copyTensorData.template operator()<float>();
      break;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32:
      copyTensorData.template operator()<int32_t>();
      break;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64:
      copyTensorData.template operator()<int64_t>();
      break;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL:
      copyTensorData.template operator()<bool>();
      break;
    default:
      LOG_STREAM(ERROR, "Unsupported tensor type for copy: " << data_type);
      return false;
  }

  return true;
}

}  // namespace exploy::control
