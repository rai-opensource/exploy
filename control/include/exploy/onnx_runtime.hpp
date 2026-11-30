// Copyright (c) 2026 Robotics and AI Institute LLC dba RAI Institute. All rights reserved.

#pragma once

#include <onnxruntime/core/session/onnxruntime_cxx_api.h>

#include <memory>
#include <optional>
#include <span>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace exploy::control {

template <typename T>
struct onnx_type {
  static constexpr ONNXTensorElementDataType value = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
};

template <>
struct onnx_type<float> {
  static constexpr ONNXTensorElementDataType value = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
};

template <>
struct onnx_type<int32_t> {
  static constexpr ONNXTensorElementDataType value = ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32;
};

template <>
struct onnx_type<int64_t> {
  static constexpr ONNXTensorElementDataType value = ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;
};

template <>
struct onnx_type<bool> {
  static constexpr ONNXTensorElementDataType value = ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL;
};

/**
 * @brief Configuration options for initializing the ONNX Runtime.
 *
 * This struct encapsulates all configuration parameters needed to initialize an ONNX model.
 */
struct OnnxRuntimeOptions {
  enum class ExecutionProvider {
    CPU,
    CUDA,
    TensorRT,
  };

  /// Options forwarded to the CUDA execution provider, ignored for other providers.
  struct CudaOptions {
    // Index of the GPU to run on.
    int device_id = 0;
    // How cuDNN picks convolution algorithms: exhaustive benchmarking, heuristics or defaults.
    OrtCudnnConvAlgoSearch cudnn_conv_algo_search = OrtCudnnConvAlgoSearchExhaustive;
    // Copy inputs and outputs in the compute stream instead of a separate one.
    bool do_copy_in_default_stream = true;
    // Arena growth: 0 extends by the next power of two, 1 by the requested size.
    int arena_extend_strategy = 0;
    // Upper bound for the GPU memory arena in bytes.
    size_t gpu_mem_limit = SIZE_MAX;
  };

  /// Options forwarded to the TensorRT execution provider, ignored for other providers.
  /// TensorRT runs on `cuda.device_id`, nodes it cannot handle fall back to the CUDA provider.
  struct TensorRtOptions {
    // Maximum workspace size in bytes TensorRT may use when building engines.
    size_t max_workspace_size = size_t{1} << 30;
    // Allow FP16 kernels, faster on most GPUs at reduced precision.
    bool fp16_enable = false;
    // Builder optimization level in [0, 5], lower builds faster but may yield slower engines.
    int builder_optimization_level = 3;
    // Serialize built engines to disk to skip the engine build on later runs.
    bool engine_cache_enable = false;
    // Directory for cached engines, empty uses the working directory.
    std::string engine_cache_path;
    // Reuse kernel timings across engine builds on GPUs with the same compute capability.
    bool timing_cache_enable = false;
    // Directory for the timing cache, empty uses the working directory.
    std::string timing_cache_path;
    // Capture a CUDA graph to reduce kernel launch overhead for models with many small layers.
    bool cuda_graph_enable = false;
    // Comma-separated op types kept off TensorRT, `If` avoids parsing the decimation wrapper.
    std::string op_types_to_exclude = "If";
  };

  // Execution provider to use (default: CPU).
  ExecutionProvider provider = ExecutionProvider::CPU;
  // Optional path to save profiling data. If not set, profiling is disabled.
  std::optional<std::string> profiling_path = std::nullopt;
  // Threads used to parallelize the execution of a single operator.
  int intra_op_num_threads = 1;
  // Threads used to run operators in parallel, only relevant for ORT_PARALLEL execution.
  int inter_op_num_threads = 1;
  // Whether operators of the graph run sequentially or in parallel.
  ExecutionMode execution_mode = ORT_SEQUENTIAL;
  // Graph level transformations applied when loading the model.
  GraphOptimizationLevel graph_optimization_level = GraphOptimizationLevel::ORT_ENABLE_ALL;
  // Reuse a precomputed memory layout across runs, requires static input shapes.
  bool enable_mem_pattern = true;
  // Flush denormal floating point values to zero to avoid slow denormal arithmetic.
  bool denormal_as_zero = false;
  // Let the thread pools busy-wait between runs, trading CPU load for lower wake-up latency.
  bool allow_spinning = true;
  // Configuration of the CUDA execution provider.
  CudaOptions cuda = {};
  // Configuration of the TensorRT execution provider.
  TensorRtOptions tensorrt = {};
};

/**
 * @brief A class for evaluating ONNX models using ONNX Runtime.
 *
 * The `OnnxRuntime` class manages the initialization, configuration, and inference execution of an
 * ONNX model.
 *
 */
class OnnxRuntime {
 public:
  /**
   * @brief Initializes the ONNX model and configures input/output tensors.
   *
   * Loads the ONNX model from the specified file path, sets up session options, and prepares memory
   * information. If the model file does not exist, the initialization will fail.
   *
   * @param model_path The file path to the ONNX model.
   * @param options The runtime options.
   * @return True if initialization is successful, false otherwise.
   */
  bool initialize(const std::string& model_path, const OnnxRuntimeOptions& options = {});

  /**
   * @brief Runs inference on the ONNX model with the buffered input data.
   *
   * This method runs inference and updates the output buffers.
   *
   * @return True evaluation succeeds, false if validation fails.
   *
   */
  bool evaluate();

  /**
   * @brief Getter for custom metadata from ONNX model
   *
   * @param key The key of the custom metadata stored in the ONNX model.
   * @return A string with the corresponding custom metadata, if the key exists, nullopt otherwise.
   *
   */
  std::optional<std::string> getCustomMetadata(const std::string& key) const;

  /**
   * @brief Retrieves a mutable span to the input tensor buffer of the specified name.
   *
   * @tparam T The data type of the tensor elements (e.g., float, int32_t, bool).
   * @param name The name of the input tensor.
   * @return An optional span to the tensor buffer if it exists and matches the requested type,
   * nullopt otherwise.
   *
   */
  template <typename T>
  inline std::optional<std::span<T>> inputBuffer(const std::string& name) {
    if (!input_names_to_index_.contains(name)) return std::nullopt;
    auto index = input_names_to_index_.at(name);
    return getBuffer<T>(input_.tensors[index], input_.data_types[index]);
  }

  /**
   * @brief Retrieves a read-only span to the input tensor buffer of the specified name.
   *
   * @tparam T The data type of the tensor elements (e.g., float, int32_t, bool).
   * @param name The name of the input tensor.
   * @return An optional span of const elements to the tensor buffer if it exists and matches the
   * requested type, nullopt otherwise.
   *
   */
  template <typename T>
  inline std::optional<std::span<const T>> inputBuffer(const std::string& name) const {
    if (!input_names_to_index_.contains(name)) return std::nullopt;
    auto index = input_names_to_index_.at(name);
    return getBuffer<T>(input_.tensors[index], input_.data_types[index]);
  }

  /**
   * @brief Retrieves a mutable span to the output tensor buffer of the specified name.
   *
   * @tparam T The data type of the tensor elements (e.g., float, int32_t, bool).
   * @param name The name of the output tensor.
   * @return An optional span to the tensor buffer if it exists and matches the requested type,
   * nullopt otherwise.
   *
   */
  template <typename T>
  inline std::optional<std::span<T>> outputBuffer(const std::string& name) {
    if (!output_names_to_index_.contains(name)) return std::nullopt;
    auto index = output_names_to_index_.at(name);
    return getBuffer<T>(output_.tensors[index], output_.data_types[index]);
  }

  /**
   * @brief Retrieves a read-only span to the output tensor buffer of the specified name.
   *
   * @tparam T The data type of the tensor elements (e.g., float, int32_t, bool).
   * @param name The name of the output tensor.
   * @return An optional span of const elements to the tensor buffer if it exists and matches the
   * requested type, nullopt otherwise.
   *
   */
  template <typename T>
  inline std::optional<std::span<const T>> outputBuffer(const std::string& name) const {
    if (!output_names_to_index_.contains(name)) return std::nullopt;
    auto index = output_names_to_index_.at(name);
    return getBuffer<T>(output_.tensors[index], output_.data_types[index]);
  }

  /**
   * @brief Resets all input and output buffers to zero.
   */
  void resetBuffers();

  /**
   * @brief Retrieves the set of input tensor names.
   *
   * @return An unordered set containing the names of all input tensors.
   */
  std::unordered_set<std::string> inputNames() const;
  /**
   * @brief Retrieves the set of output tensor names.
   *
   * @return An unordered set containing the names of all output tensors.
   */
  std::unordered_set<std::string> outputNames() const;

  /**
   * @brief Checks if the ONNX runtime is properly initialized.
   *
   * @return True if the runtime has been initialized with a valid model, false otherwise.
   */
  bool isInitialized() const { return session_ != nullptr; }

  /**
   * @brief Copies the output tensor data to the input tensor.
   *
   * @param output_name The name of the output tensor.
   * @param input_name The name of the input tensor.
   * @return True if the copy was successful, false otherwise.
   *
   */
  bool copyOutputToInput(const std::string& output_name, const std::string& input_name);

 private:
  template <typename T>
  inline std::optional<std::span<T>> getBuffer(Ort::Value& tensor,
                                               ONNXTensorElementDataType data_type) {
    if (data_type != onnx_type<T>::value) return std::nullopt;
    T* data_ptr = tensor.GetTensorMutableData<T>();
    return std::span<T>(data_ptr, tensor.GetTensorTypeAndShapeInfo().GetElementCount());
  }

  template <typename T>
  inline std::optional<std::span<const T>> getBuffer(const Ort::Value& tensor,
                                                     ONNXTensorElementDataType data_type) const {
    if (data_type != onnx_type<T>::value) return std::nullopt;
    const T* data_ptr = tensor.GetTensorData<T>();
    return std::span<const T>(data_ptr, tensor.GetTensorTypeAndShapeInfo().GetElementCount());
  }

  std::unique_ptr<Ort::Env> env_{nullptr};
  std::unique_ptr<Ort::Session> session_{nullptr};
  Ort::AllocatorWithDefaultOptions allocator_{};
  Ort::ModelMetadata metadata_{nullptr};
  Ort::RunOptions run_options_{nullptr};

  struct TensorData {
    std::size_t size{0};
    std::vector<std::vector<int64_t>> shapes;
    std::vector<const char*> names;
    std::vector<Ort::Value> tensors;
    std::vector<ONNXTensorElementDataType> data_types;
    std::vector<Ort::AllocatedStringPtr> allocated_names;
  };

  TensorData input_;
  TensorData output_;

  // Number of inputs without an overridable initializer.
  std::size_t non_initializer_input_count_{0};
  bool use_initializers_{true};

  std::unordered_map<std::string, int> input_names_to_index_{};
  std::unordered_map<std::string, int> output_names_to_index_{};
};

}  // namespace exploy::control
