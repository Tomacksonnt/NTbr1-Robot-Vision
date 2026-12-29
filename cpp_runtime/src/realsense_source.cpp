#include "b2/sources/rgbd_sources.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>

#ifdef B2_WITH_REALSENSE
#include <librealsense2/rs.hpp>
#endif

namespace b2 {

#ifdef B2_WITH_REALSENSE
struct RealSenseSource::Impl {
    rs2::pipeline pipe;
    rs2::align align_to_color{RS2_STREAM_COLOR};
    CameraIntrinsics intrinsics;
    float depth_scale_mm{1.0f};
};
#endif

RealSenseSource::RealSenseSource(std::string serial_or_empty) {
#ifdef B2_WITH_REALSENSE
    try {
        auto impl = std::make_unique<Impl>();
        rs2::config cfg;
        if (!serial_or_empty.empty()) {
            cfg.enable_device(serial_or_empty);
        }
        cfg.enable_stream(RS2_STREAM_COLOR, 640, 480, RS2_FORMAT_BGR8, 30);
        cfg.enable_stream(RS2_STREAM_DEPTH, 640, 480, RS2_FORMAT_Z16, 30);
        rs2::pipeline_profile profile = impl->pipe.start(cfg);
        const auto depth_sensor = profile.get_device().first<rs2::depth_sensor>();
        impl->depth_scale_mm = depth_sensor.get_depth_scale() * 1000.0f;
        const auto stream_profile = profile.get_stream(RS2_STREAM_COLOR).as<rs2::video_stream_profile>();
        const rs2_intrinsics intr = stream_profile.get_intrinsics();
        impl->intrinsics = CameraIntrinsics{
            intr.fx, intr.fy, intr.ppx, intr.ppy, intr.width, intr.height,
        };
        impl_ = std::move(impl);
        available_ = true;
    } catch (...) {
        available_ = false;
        impl_.reset();
    }
#else
    (void)serial_or_empty;
    available_ = false;
#endif
}

RealSenseSource::~RealSenseSource() {
    close();
}

bool RealSenseSource::read(FramePacket& out_packet) {
#ifdef B2_WITH_REALSENSE
    if (!available_ || !impl_) {
        return false;
    }
    try {
        rs2::frameset frames = impl_->pipe.wait_for_frames(2000);
        frames = impl_->align_to_color.process(frames);
        rs2::video_frame color = frames.get_color_frame();
        rs2::depth_frame depth = frames.get_depth_frame();
        if (!color || !depth) {
            return false;
        }
        const int w = color.get_width();
        const int h = color.get_height();
        if (w <= 0 || h <= 0 || depth.get_width() != w || depth.get_height() != h) {
            return false;
        }
        const auto* cptr = static_cast<const std::uint8_t*>(color.get_data());
        const auto* dptr = static_cast<const std::uint16_t*>(depth.get_data());
        if (!cptr || !dptr) {
            return false;
        }
        const std::size_t n = static_cast<std::size_t>(w) * static_cast<std::size_t>(h);
        if (color.get_data_size() < static_cast<int>(n * 3U) ||
            depth.get_data_size() < static_cast<int>(n * sizeof(std::uint16_t))) {
            return false;
        }
        out_packet.color_bgr.resize(w, h, 3);
        std::copy_n(cptr, out_packet.color_bgr.size_bytes(), out_packet.color_bgr.data());

        out_packet.depth_mm.resize(w, h);
        for (std::size_t i = 0; i < n; ++i) {
            const float mm = static_cast<float>(dptr[i]) * impl_->depth_scale_mm;
            out_packet.depth_mm.data()[i] =
                std::isfinite(mm) ? static_cast<std::uint16_t>(std::clamp(mm, 0.0f, 65535.0f)) : 0U;
        }
        out_packet.frame_id = next_frame_id_++;
        out_packet.timestamp_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
        out_packet.source_type = SourceType::Rgbd;
        out_packet.intrinsics = impl_->intrinsics;
        return true;
    } catch (...) {
        return false;
    }
#else
    (void)out_packet;
    return false;
#endif
}

void RealSenseSource::close() noexcept {
#ifdef B2_WITH_REALSENSE
    if (impl_) {
        try {
            impl_->pipe.stop();
        } catch (...) {
        }
        impl_.reset();
    }
#endif
    available_ = false;
}

OrbbecSource::OrbbecSource(std::string device_id_or_empty) {
    (void)device_id_or_empty;
#ifdef B2_WITH_ORBBEC
    available_ = false;
#else
    available_ = false;
#endif
}

OrbbecSource::~OrbbecSource() {
    close();
}

bool OrbbecSource::read(FramePacket& out_packet) {
    (void)out_packet;
    return false;
}

void OrbbecSource::close() noexcept {
    available_ = false;
}

std::unique_ptr<IFrameSource> create_rgbd_source(const std::filesystem::path& target_or_device) {
    std::error_code ec;
    if (!target_or_device.empty() && std::filesystem::is_directory(target_or_device, ec)) {
        return std::make_unique<MockRgbdSource>(target_or_device);
    }
    const std::string spec = target_or_device.string();
    if (spec == "orbbec") {
        return std::make_unique<OrbbecSource>();
    }
    return std::make_unique<RealSenseSource>(spec == "realsense" ? std::string{} : spec);
}

}  // namespace b2
