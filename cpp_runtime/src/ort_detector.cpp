#include "b2/engine/ort_detector.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "b2/util/image_io.hpp"

#ifdef B2_HAS_ONNXRUNTIME
#if defined(_WIN32) && defined(__MINGW32__)
#ifndef _stdcall
#define _stdcall __stdcall
#endif
#ifndef _In_
#define _In_
#endif
#ifndef _In_z_
#define _In_z_
#endif
#ifndef _In_opt_
#define _In_opt_
#endif
#ifndef _In_opt_z_
#define _In_opt_z_
#endif
#ifndef _Out_
#define _Out_
#endif
#ifndef _Out_opt_
#define _Out_opt_
#endif
#ifndef _Outptr_
#define _Outptr_
#endif
#ifndef _Outptr_opt_
#define _Outptr_opt_
#endif
#ifndef _Inout_
#define _Inout_
#endif
#ifndef _Inout_opt_
#define _Inout_opt_
#endif
#ifndef _Frees_ptr_opt_
#define _Frees_ptr_opt_
#endif
#ifndef _Ret_notnull_
#define _Ret_notnull_
#endif
#ifndef _Ret_maybenull_
#define _Ret_maybenull_
#endif
#ifndef _In_reads_
#define _In_reads_(x)
#endif
#ifndef _In_reads_opt_
#define _In_reads_opt_(x)
#endif
#ifndef _Out_writes_
#define _Out_writes_(x)
#endif
#ifndef _Out_writes_bytes_all_
#define _Out_writes_bytes_all_(x)
#endif
#ifndef _In_reads_bytes_
#define _In_reads_bytes_(x)
#endif
#endif
#include <onnxruntime_cxx_api.h>
#endif

namespace b2 {

#ifdef B2_HAS_ONNXRUNTIME
struct OrtDetector::OrtImpl {
    Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "b2_detector"};
    Ort::SessionOptions session_options;
    Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    std::unique_ptr<Ort::Session> session;
    std::string input_name;
    std::string output_name;
    std::array<std::int64_t, 4> input_shape{1, 3, 640, 640};
};
#else
struct OrtDetector::OrtImpl {};
#endif

OrtDetector::OrtDetector(
    const std::filesystem::path& onnx_path,
    const std::filesystem::path& meta_json_path,
    RuntimeConfig config
)
    : meta_(b2::io::load_model_meta_json(meta_json_path)),
      config_(std::move(config)) {
    constexpr std::int64_t kMaxInputDim = 8192;
    if (meta_.input_shape[0] != 1 || meta_.input_shape[1] != 3 ||
        meta_.input_shape[2] <= 0 || meta_.input_shape[2] > kMaxInputDim ||
        meta_.input_shape[3] <= 0 || meta_.input_shape[3] > kMaxInputDim) {
        throw std::invalid_argument("OrtDetector: expected input_shape [1, 3, 1..8192, 1..8192] in model_meta.json");
    }
    if (!std::filesystem::is_regular_file(onnx_path)) {
        throw std::runtime_error("OrtDetector: ONNX model file not found: " + onnx_path.string());
    }

#ifdef B2_HAS_ONNXRUNTIME
    auto impl = std::make_unique<OrtImpl>();
    impl->input_shape = meta_.input_shape;
    impl->session_options.SetIntraOpNumThreads(std::max(1, config_.intra_op_threads));
    impl->session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    if (config_.memory_arena_limit_mb > 0) {
        impl->session_options.EnableCpuMemArena();
    } else {
        impl->session_options.DisableCpuMemArena();
    }

    // Attempt Execution Providers in configured priority order, safely falling back to CPU.
    active_ep_ = "cpu";
    for (const auto& ep : config_.execution_provider_priority) {
        if (ep == "cpu") {
            break;
        }
#ifdef B2_WITH_TENSORRT
        if (ep == "tensorrt") {
            try {
                OrtTensorRTProviderOptions trt_opts{};
                impl->session_options.AppendExecutionProvider_TensorRT(trt_opts);
                active_ep_ = "tensorrt";
                break;
            } catch (...) {
            }
        }
#endif
#ifdef B2_WITH_CUDA
        if (ep == "cuda") {
            try {
                OrtCUDAProviderOptions cuda_opts{};
                impl->session_options.AppendExecutionProvider_CUDA(cuda_opts);
                active_ep_ = "cuda";
                break;
            } catch (...) {
            }
        }
#endif
    }

#ifdef _WIN32
    const std::wstring model_wpath = onnx_path.wstring();
    impl->session = std::make_unique<Ort::Session>(impl->env, model_wpath.c_str(), impl->session_options);
#else
    const std::string model_spath = onnx_path.string();
    impl->session = std::make_unique<Ort::Session>(impl->env, model_spath.c_str(), impl->session_options);
#endif

    if (impl->session->GetInputCount() < 1U || impl->session->GetOutputCount() < 1U) {
        throw std::runtime_error("OrtDetector: model must have at least 1 input and 1 output");
    }
    Ort::AllocatorWithDefaultOptions allocator;
    auto in_name = impl->session->GetInputNameAllocated(0, allocator);
    auto out_name = impl->session->GetOutputNameAllocated(0, allocator);
    if (!in_name || !out_name) {
        throw std::runtime_error("OrtDetector: failed to read ONNX input/output tensor names");
    }
    impl->input_name = in_name.get();
    impl->output_name = out_name.get();

    // Reserve output buffer up front for zero-realloc steady-state inference.
    const auto out_info = impl->session->GetOutputTypeInfo(0).GetTensorTypeAndShapeInfo();
    const auto out_shape = out_info.GetShape();
    std::size_t expected = 1U;
    bool all_pos = !out_shape.empty();
    for (std::int64_t dim : out_shape) {
        if (dim <= 0) {
            all_pos = false;
            break;
        }
        const auto d = static_cast<std::size_t>(dim);
        if (expected > (64U * 1024U * 1024U) / d) {
            all_pos = false;
            break;
        }
        expected *= d;
    }
    if (all_pos) {
        output_buffer_.reserve(expected);
    }

    ort_impl_ = std::move(impl);
    using_ort_ = true;
#else
    throw std::runtime_error(
        "OrtDetector: built without B2_HAS_ONNXRUNTIME SDK; pass -DONNXRUNTIME_ROOT=<sdk_path> to CMake"
    );
#endif
}

OrtDetector::OrtDetector(
    ModelMeta meta,
    CustomInferCallback callback,
    RuntimeConfig config
)
    : meta_(std::move(meta)),
      config_(std::move(config)),
      custom_callback_(std::move(callback)),
      active_ep_("callback"),
      using_ort_(false) {
    if (!custom_callback_) {
        throw std::invalid_argument("OrtDetector: custom callback must not be empty");
    }
    output_buffer_.reserve(16384);
}

OrtDetector::~OrtDetector() = default;
OrtDetector::OrtDetector(OrtDetector&&) noexcept = default;
OrtDetector& OrtDetector::operator=(OrtDetector&&) noexcept = default;

RawInferenceOutput OrtDetector::infer(std::span<float> input_nchw) {
    const bool is_xywh_transposed = (meta_.output_format == "xywh_scores_transposed");
    const bool is_xyxy_scores = (meta_.output_format == "xyxy_scores");
    if (!is_xywh_transposed && !is_xyxy_scores) {
        throw std::invalid_argument(
            "OrtDetector::infer: unsupported output_format '" + meta_.output_format + "'"
        );
    }

    if (!using_ort_) {
        std::size_t ch4 = 0;
        std::size_t n_anc = 0;
        custom_callback_(input_nchw, output_buffer_, ch4, n_anc);
        return RawInferenceOutput{std::span<const float>(output_buffer_), ch4, n_anc};
    }

#ifdef B2_HAS_ONNXRUNTIME
    const std::size_t expected_elems = static_cast<std::size_t>(ort_impl_->input_shape[0]) *
                                       static_cast<std::size_t>(ort_impl_->input_shape[1]) *
                                       static_cast<std::size_t>(ort_impl_->input_shape[2]) *
                                       static_cast<std::size_t>(ort_impl_->input_shape[3]);
    if (input_nchw.size() != expected_elems) {
        throw std::invalid_argument("OrtDetector::infer: input tensor size mismatch");
    }

    // Zero-copy view into TensorPool buffer; input_nchw outlives Run().
    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
        ort_impl_->memory_info,
        input_nchw.data(),
        input_nchw.size(),
        ort_impl_->input_shape.data(),
        ort_impl_->input_shape.size()
    );

    const char* input_names[] = {ort_impl_->input_name.c_str()};
    const char* output_names[] = {ort_impl_->output_name.c_str()};

    auto outputs = ort_impl_->session->Run(
        Ort::RunOptions{nullptr},
        input_names,
        &input_tensor,
        1U,
        output_names,
        1U
    );

    if (outputs.empty() || !outputs[0].IsTensor()) {
        throw std::runtime_error("OrtDetector::infer: model produced no valid output tensor");
    }

    const auto tensor_info = outputs[0].GetTensorTypeAndShapeInfo();
    if (tensor_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
        throw std::runtime_error("OrtDetector::infer: expected float32 output tensor");
    }
    const auto shape = tensor_info.GetShape();
    if (shape.size() != 3 || shape[0] != 1 || shape[1] <= 0 || shape[2] <= 0) {
        throw std::runtime_error("OrtDetector::infer: expected 3D output tensor [1, d1, d2]");
    }
    const std::size_t ch4 = is_xywh_transposed
        ? static_cast<std::size_t>(shape[1])
        : static_cast<std::size_t>(shape[2]);
    const std::size_t n_anc = is_xywh_transposed
        ? static_cast<std::size_t>(shape[2])
        : static_cast<std::size_t>(shape[1]);
    if (ch4 <= 4U) {
        throw std::runtime_error("OrtDetector::infer: expected channels_plus_4 > 4");
    }
    if (n_anc > (64U * 1024U * 1024U) / ch4) {
        throw std::overflow_error("OrtDetector::infer: output tensor exceeds safety limit");
    }
    const std::size_t count = ch4 * n_anc;

    const float* out_ptr = outputs[0].GetTensorData<float>();
    if (!out_ptr) {
        throw std::runtime_error("OrtDetector::infer: output tensor data pointer is null");
    }
    if (count > output_buffer_.capacity()) {
        output_buffer_.reserve(count);
    }
    output_buffer_.assign(out_ptr, out_ptr + count);
    return RawInferenceOutput{std::span<const float>(output_buffer_), ch4, n_anc};
#else
    (void)input_nchw;
    throw std::runtime_error("OrtDetector::infer: ONNX Runtime backend unavailable");
#endif
}

B2DetectionPipeline::B2DetectionPipeline(std::unique_ptr<OrtDetector> detector)
    : detector_(std::move(detector)),
      preprocessor_(detector_ ? detector_->input_width() : 640,
                    detector_ ? detector_->input_height() : 640),
      nms_filter_(detector_ ? detector_->config() : RuntimeConfig{}),
      tracker_(detector_ ? detector_->model_meta().temporal_filter : TemporalFilterConfig{}) {
    if (!detector_) {
        throw std::invalid_argument("B2DetectionPipeline: detector must not be null");
    }
    nms_scratch_.reserve(128);
}

void B2DetectionPipeline::process_frame(
    const FramePacket& packet,
    bool is_stream,
    DetectionResult& out_result
) {
    const auto t0 = std::chrono::steady_clock::now();

    out_result.frame_id = packet.frame_id;
    out_result.timestamp_ms = packet.timestamp_ms;
    out_result.source_type = packet.source_type;
    out_result.image_width = packet.color_bgr.width();
    out_result.image_height = packet.color_bgr.height();
    out_result.detections.clear();

    if (packet.color_bgr.empty()) {
        out_result.inference_time_ms = 0.0;
        return;
    }

    LetterboxTransform transform{};
    std::span<float> input_tensor = preprocessor_.process(packet.color_bgr, transform);
    RawInferenceOutput raw = detector_->infer(input_tensor);

    const DepthBuffer* depth_ptr = packet.has_depth() ? &packet.depth_mm : nullptr;
    nms_filter_.filter(
        raw.data,
        raw.channels_plus_4,
        raw.num_anchors,
        transform,
        detector_->model_meta(),
        !is_stream,
        depth_ptr,
        nms_scratch_
    );

    tracker_.update(nms_scratch_, is_stream, out_result.detections);

    const auto t1 = std::chrono::steady_clock::now();
    out_result.inference_time_ms =
        std::chrono::duration<double, std::milli>(t1 - t0).count();
}

}  // namespace b2
