#include <cstddef>
#include <cstdint>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "b2/engine/ort_detector.hpp"
#include "b2/output/json_serializer.hpp"
#include "b2/output/visualizer.hpp"
#include "b2/types.hpp"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <psapi.h>
#endif

namespace {

std::size_t current_rss_bytes() {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS pmc{};
    if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) {
        return static_cast<std::size_t>(pmc.WorkingSetSize);
    }
#endif
    return 0;
}

}  // namespace

int main() {
    b2::ModelMeta meta;
    meta.model_name = "bench_b2net_n";
    meta.input_shape = {1, 3, 160, 160};
    meta.classes = {b2::ClassMeta{0, "red_cube", 0.55f, 0.0005f, 0.90f}};
    meta.temporal_filter = b2::TemporalFilterConfig{true, 5, 3, 5, 0.65f};

    constexpr std::size_t kAnchors = 525;
    auto callback = [](std::span<const float> /*in*/,
                       std::vector<float>& out,
                       std::size_t& ch4,
                       std::size_t& n_anc) {
        ch4 = 5;
        n_anc = kAnchors;
        out.assign(ch4 * n_anc, 0.0f);
        out[0 * n_anc] = 80.0f;
        out[1 * n_anc] = 80.0f;
        out[2 * n_anc] = 40.0f;
        out[3 * n_anc] = 40.0f;
        out[4 * n_anc] = 0.91f;
    };

    b2::RuntimeConfig cfg;
    auto detector = std::make_unique<b2::OrtDetector>(meta, callback, cfg);
    b2::B2DetectionPipeline pipeline(std::move(detector));

    b2::FramePacket packet;
    packet.color_bgr.resize(320, 240, 3);
    packet.source_type = b2::SourceType::Webcam;

    b2::DetectionResult result;
    std::string json_buf;
    json_buf.reserve(512);

    std::size_t rss_after_warmup = 0;
    constexpr int kWarmup = 500;
    constexpr int kTotal = 5000;

    for (int i = 0; i < kTotal; ++i) {
        packet.frame_id = static_cast<std::uint64_t>(i);
        packet.timestamp_ms = static_cast<std::int64_t>(1735384764000LL + i * 33);
        pipeline.process_frame(packet, true, result);
        b2::JsonSerializer::serialize_into(result, json_buf);
        b2::Visualizer::draw_detections(packet.color_bgr, result);
        if (i == kWarmup) {
            rss_after_warmup = current_rss_bytes();
        }
    }

    const std::size_t rss_end = current_rss_bytes();
    const std::ptrdiff_t delta_bytes =
        static_cast<std::ptrdiff_t>(rss_end) - static_cast<std::ptrdiff_t>(rss_after_warmup);

    std::cout << "Benchmark 5000 iterations:\n"
              << "  TensorPool alloc count : " << pipeline.preprocessor().pool().allocation_count() << "\n"
              << "  Active tracks          : " << pipeline.tracker().active_track_count() << "\n"
              << "  RSS after warmup (B)   : " << rss_after_warmup << "\n"
              << "  RSS at end (B)         : " << rss_end << "\n"
              << "  RSS delta (B)          : " << delta_bytes << "\n";

    if (pipeline.preprocessor().pool().allocation_count() != 1U) {
        std::cerr << "FAIL: TensorPool reallocated during loop\n";
        return 1;
    }
    if (pipeline.tracker().active_track_count() > 1U) {
        std::cerr << "FAIL: TemporalTracker leaked tracks\n";
        return 1;
    }
    // Allow tiny OS allocator page slack (<= 256 KB across 4,500 loops; real leaks are MBs).
    if (delta_bytes > 256 * 1024) {
        std::cerr << "FAIL: Memory grew excessively: " << delta_bytes << " bytes\n";
        return 1;
    }
    return 0;
}
