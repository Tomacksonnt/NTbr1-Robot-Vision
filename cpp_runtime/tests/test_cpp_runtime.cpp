#include <cmath>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "b2/engine/ort_detector.hpp"
#include "b2/engine/preprocessor.hpp"
#include "b2/output/json_serializer.hpp"
#include "b2/output/visualizer.hpp"
#include "b2/postprocess/nms_filter.hpp"
#include "b2/postprocess/temporal_tracker.hpp"
#include "b2/sources/opencv_sources.hpp"
#include "b2/sources/rgbd_sources.hpp"
#include "b2/types.hpp"
#include "b2/util/image_io.hpp"
#include "b2/util/json_lite.hpp"
#include "b2_test_harness.hpp"

namespace {

std::filesystem::path make_temp_dir(const std::string& tag) {
    const auto p = std::filesystem::temp_directory_path() / ("b2_cpp_test_" + tag);
    std::error_code ec;
    std::filesystem::remove_all(p, ec);
    std::filesystem::create_directories(p, ec);
    return p;
}

b2::ImageBuffer make_solid_bgr(int w, int h, std::uint8_t b, std::uint8_t g, std::uint8_t r) {
    b2::ImageBuffer img;
    img.resize(w, h, 3);
    for (int y = 0; y < h; ++y) {
        std::uint8_t* row = img.ptr_row(y);
        for (int x = 0; x < w; ++x) {
            row[x * 3] = b;
            row[x * 3 + 1] = g;
            row[x * 3 + 2] = r;
        }
    }
    return img;
}

}  // namespace

TEST(Sources, ImageVideoWebcamAndMockRgbd) {
    const auto dir = make_temp_dir("sources");
    const auto img_path = dir / "sample.bmp";
    auto img = make_solid_bgr(160, 120, 10, 20, 230);
    EXPECT_TRUE(b2::io::save_color_image(img_path, img));

    // ImageSource: reads exactly once, is_stream == false
    b2::ImageSource img_src(img_path);
    EXPECT_FALSE(img_src.is_stream());
    b2::FramePacket pkt;
    EXPECT_TRUE(img_src.read(pkt));
    EXPECT_EQ(pkt.color_bgr.width(), 160);
    EXPECT_EQ(pkt.color_bgr.height(), 120);
    EXPECT_FALSE(img_src.read(pkt));

    // VideoSource over frame sequence directory
    const auto vid_dir = dir / "frames";
    for (int i = 0; i < 3; ++i) {
        EXPECT_TRUE(b2::io::save_color_image(vid_dir / ("frame_000" + std::to_string(i) + ".bmp"), img));
    }
    b2::VideoSource vid_src(vid_dir);
    EXPECT_TRUE(vid_src.is_stream());
    int count = 0;
    while (vid_src.read(pkt)) {
        ++count;
    }
    EXPECT_EQ(count, 3);

    // WebcamSource fallback stream
    b2::WebcamSource cam_src(99, 2, vid_dir);
    EXPECT_TRUE(cam_src.is_stream());
    int cam_count = 0;
    while (cam_src.read(pkt)) {
        ++cam_count;
    }
    EXPECT_EQ(cam_count, 2);

    // MockRgbdSource with 16-bit depth PGM and intrinsics.json
    const auto rgbd_dir = dir / "rgbd";
    EXPECT_TRUE(b2::io::save_color_image(rgbd_dir / "rgb_0000.bmp", img));
    b2::DepthBuffer depth;
    depth.resize(160, 120);
    for (int y = 0; y < 120; ++y) {
        for (int x = 0; x < 160; ++x) {
            depth.set_mm(y, x, 645U);
        }
    }
    EXPECT_TRUE(b2::io::save_depth_mm_image(rgbd_dir / "depth_0000.pgm", depth));
    {
        std::ofstream ofs(rgbd_dir / "intrinsics.json");
        ofs << R"({"fx":610.5,"fy":611.0,"cx":80.0,"cy":60.0,"width":160,"height":120})";
    }
    b2::MockRgbdSource rgbd_src(rgbd_dir);
    EXPECT_TRUE(rgbd_src.is_stream());
    EXPECT_TRUE(rgbd_src.read(pkt));
    EXPECT_TRUE(pkt.has_depth());
    EXPECT_EQ(pkt.depth_mm.at_mm(60, 80), 645U);
    EXPECT_TRUE(pkt.intrinsics.has_value());
    EXPECT_NEAR(pkt.intrinsics->fx, 610.5f, 1e-3);

    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
}

TEST(Preprocessor, LetterboxRoundTripAndZeroRealloc) {
    b2::Preprocessor prep(640, 640);
    const std::vector<std::pair<int, int>> sizes = {{1280, 720}, {720, 1280}, {640, 640}};

    for (const auto& [w, h] : sizes) {
        auto img = make_solid_bgr(w, h, 30, 120, 220);
        b2::LetterboxTransform tf{};
        for (int i = 0; i < 10; ++i) {
            auto tensor = prep.process(img, tf);
            EXPECT_EQ(tensor.size(), static_cast<std::size_t>(3 * 640 * 640));
            // Check RGB channel swap (R=220/255, B=30/255) at center pixel.
            const std::size_t plane = 640U * 640U;
            const std::size_t c_idx = 320U * 640U + 320U;
            EXPECT_NEAR(tensor[0U * plane + c_idx], 220.0f / 255.0f, 1e-3);
            EXPECT_NEAR(tensor[1U * plane + c_idx], 120.0f / 255.0f, 1e-3);
            EXPECT_NEAR(tensor[2U * plane + c_idx], 30.0f / 255.0f, 1e-3);
        }

        // Forward -> inverse bbox round-trip error <= 1 pixel
        const float orig_cx = 0.5f * static_cast<float>(w);
        const float orig_cy = 0.5f * static_cast<float>(h);
        const float orig_bw = 0.25f * static_cast<float>(w);
        const float orig_bh = 0.30f * static_cast<float>(h);

        const float lb_cx = orig_cx * tf.scale + static_cast<float>(tf.pad_x);
        const float lb_cy = orig_cy * tf.scale + static_cast<float>(tf.pad_y);
        const float lb_w = orig_bw * tf.scale;
        const float lb_h = orig_bh * tf.scale;

        const b2::BBox back = b2::Preprocessor::unletterbox_xywh_to_xyxy(lb_cx, lb_cy, lb_w, lb_h, tf);
        EXPECT_LE(std::fabs(back.x1 - (orig_cx - 0.5f * orig_bw)), 1.0f);
        EXPECT_LE(std::fabs(back.y1 - (orig_cy - 0.5f * orig_bh)), 1.0f);
        EXPECT_LE(std::fabs(back.x2 - (orig_cx + 0.5f * orig_bw)), 1.0f);
        EXPECT_LE(std::fabs(back.y2 - (orig_cy + 0.5f * orig_bh)), 1.0f);
    }

    EXPECT_EQ(prep.pool().allocation_count(), static_cast<std::size_t>(1));
}

TEST(NmsFilter, DynamicThresholdDoubleNmsGeometricAndDepth) {
    b2::ModelMeta meta;
    meta.classes = {
        b2::ClassMeta{0, "red_cube", 0.60f, 0.0005f, 0.90f},
        b2::ClassMeta{1, "blue_box", 0.55f, 0.0005f, 0.90f},
    };
    meta.nms_iou_threshold = 0.45f;
    meta.agnostic_nms_iou_threshold = 0.80f;

    b2::RuntimeConfig cfg;
    b2::NmsFilter filter(cfg);
    b2::LetterboxTransform tf{1.0f, 0, 0, 320, 320, 320, 320};

    // 4 anchors x (4 + 2 classes)
    constexpr std::size_t N = 4;
    std::vector<float> raw(6 * N, 0.0f);
    auto set_anc = [&](std::size_t a, float cx, float cy, float w, float h, float s0, float s1) {
        raw[0 * N + a] = cx; raw[1 * N + a] = cy; raw[2 * N + a] = w; raw[3 * N + a] = h;
        raw[4 * N + a] = s0; raw[5 * N + a] = s1;
    };
    set_anc(0, 100.0f, 100.0f, 60.0f, 60.0f, 0.92f, 0.05f);  // valid cls 0
    set_anc(1, 102.0f, 100.0f, 60.0f, 60.0f, 0.72f, 0.02f);  // dup cls 0 (suppressed)
    set_anc(2, 100.0f, 100.0f, 60.0f, 60.0f, 0.03f, 0.68f);  // agnostic dup cls 1 (suppressed)
    set_anc(3, 250.0f, 250.0f, 200.0f, 8.0f, 0.95f, 0.01f);  // aspect ratio 25 > 12 (rejected)

    b2::DepthBuffer depth;
    depth.resize(320, 320);
    for (int y = 0; y < 320; ++y) {
        for (int x = 0; x < 320; ++x) {
            depth.set_mm(y, x, 720U);
        }
    }

    std::vector<b2::Detection> dets;
    filter.filter(raw, 6, N, tf, meta, false, &depth, dets);
    EXPECT_EQ(dets.size(), static_cast<std::size_t>(1));
    EXPECT_EQ(dets[0].class_id, 0);
    EXPECT_NEAR(dets[0].center_x, 100.0f, 1e-2);
    EXPECT_NEAR(dets[0].center_y, 100.0f, 1e-2);
    EXPECT_TRUE(dets[0].depth_mm.has_value());
    EXPECT_NEAR(*dets[0].depth_mm, 720.0f, 1e-1);

    // Static image applies +0.05 confidence boost -> 0.62 < 0.65 is rejected
    set_anc(0, 100.0f, 100.0f, 60.0f, 60.0f, 0.62f, 0.0f);
    set_anc(1, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f);
    set_anc(2, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f);
    set_anc(3, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f);
    filter.filter(raw, 6, N, tf, meta, true, nullptr, dets);
    EXPECT_EQ(dets.size(), static_cast<std::size_t>(0));
}

TEST(NmsFilter, NmsFreeRtdetrAndXyxyScores) {
    b2::RuntimeConfig cfg;
    b2::NmsFilter filter(cfg);

    // 1. NMS-free RT-DETR path (nms_enabled = false, xywh_scores_transposed)
    // Heavily overlapping boxes should NOT be suppressed.
    b2::ModelMeta rtdetr_meta;
    rtdetr_meta.nms_enabled = false;
    rtdetr_meta.output_format = "xywh_scores_transposed";
    rtdetr_meta.classes = {
        b2::ClassMeta{0, "red_cube", 0.30f, 0.0001f, 0.95f},
        b2::ClassMeta{1, "blue_box", 0.30f, 0.0001f, 0.95f},
    };

    b2::LetterboxTransform tf_id{1.0f, 0, 0, 640, 640, 640, 640};
    constexpr std::size_t N = 2;
    std::vector<float> raw_rtdetr(6 * N, 0.0f);
    // Box 0 and Box 1 nearly identical -> would be suppressed if NMS were enabled.
    raw_rtdetr[0 * N + 0] = 200.0f; raw_rtdetr[1 * N + 0] = 200.0f;
    raw_rtdetr[2 * N + 0] = 80.0f;  raw_rtdetr[3 * N + 0] = 80.0f;
    raw_rtdetr[4 * N + 0] = 0.85f;  raw_rtdetr[5 * N + 0] = 0.05f;

    raw_rtdetr[0 * N + 1] = 202.0f; raw_rtdetr[1 * N + 1] = 201.0f;
    raw_rtdetr[2 * N + 1] = 80.0f;  raw_rtdetr[3 * N + 1] = 80.0f;
    raw_rtdetr[4 * N + 1] = 0.05f;  raw_rtdetr[5 * N + 1] = 0.78f;

    std::vector<b2::Detection> dets;
    filter.filter(raw_rtdetr, 6, N, tf_id, rtdetr_meta, true, nullptr, dets);
    EXPECT_EQ(dets.size(), static_cast<std::size_t>(2));
    EXPECT_EQ(dets[0].class_id, 0);
    EXPECT_EQ(dets[1].class_id, 1);

    // 2. Row-major "xyxy_scores" decoding with non-trivial letterbox transform
    // Original 1280x720 -> letterboxed to 640x640 (scale=0.5, pad_x=0, pad_y=80).
    // Original box [200, 100, 600, 460] -> letterbox [100, 130, 300, 310].
    b2::ModelMeta xyxy_meta;
    xyxy_meta.nms_enabled = true;
    xyxy_meta.output_format = "xyxy_scores";
    xyxy_meta.classes = {
        b2::ClassMeta{0, "red_cube", 0.30f, 0.0001f, 0.95f},
        b2::ClassMeta{1, "blue_box", 0.30f, 0.0001f, 0.95f},
    };
    b2::LetterboxTransform tf_lb{0.5f, 0, 80, 1280, 720, 640, 640};
    std::vector<float> raw_xyxy = {
        100.0f, 130.0f, 300.0f, 310.0f, 0.91f, 0.04f,
        101.0f, 131.0f, 300.0f, 310.0f, 0.65f, 0.02f,  // duplicate suppressed by NMS
    };
    filter.filter(raw_xyxy, 6, 2, tf_lb, xyxy_meta, false, nullptr, dets);
    EXPECT_EQ(dets.size(), static_cast<std::size_t>(1));
    EXPECT_EQ(dets[0].class_id, 0);
    EXPECT_NEAR(dets[0].bbox.x1, 200.0f, 1e-2);
    EXPECT_NEAR(dets[0].bbox.y1, 100.0f, 1e-2);
    EXPECT_NEAR(dets[0].bbox.x2, 600.0f, 1e-2);
    EXPECT_NEAR(dets[0].bbox.y2, 460.0f, 1e-2);

    // 3. Unknown output_format throws std::invalid_argument in NmsFilter and OrtDetector
    b2::ModelMeta bad_meta = rtdetr_meta;
    bad_meta.output_format = "unsupported_layout";
    bool nms_threw = false;
    try {
        filter.filter(raw_rtdetr, 6, N, tf_id, bad_meta, true, nullptr, dets);
    } catch (const std::invalid_argument&) {
        nms_threw = true;
    }
    EXPECT_TRUE(nms_threw);

    b2::OrtDetector bad_detector(
        bad_meta,
        [](std::span<const float>, std::vector<float>& out, std::size_t& ch4, std::size_t& n_anc) {
            out.assign(6, 0.0f);
            ch4 = 6;
            n_anc = 1;
        }
    );
    std::vector<float> dummy_in(3U * 640U * 640U, 0.0f);
    bool ort_threw = false;
    try {
        (void)bad_detector.infer(dummy_in);
    } catch (const std::invalid_argument&) {
        ort_threw = true;
    }
    EXPECT_TRUE(ort_threw);
}

TEST(TemporalTracker, SuppressesFlickerAnd300NoisyFrames) {
    b2::TemporalFilterConfig tf_cfg;
    tf_cfg.enabled = true;
    tf_cfg.window_size_m = 5;
    tf_cfg.min_hits_k = 3;
    tf_cfg.max_age = 4;
    tf_cfg.ema_alpha = 0.65f;

    b2::TemporalTracker tracker(tf_cfg);
    std::vector<b2::Detection> in_dets;
    std::vector<b2::Detection> out_dets;

    b2::Detection real_obj{"red_cube", 0, 0.92f, {50, 50, 110, 110}, 80, 80, std::nullopt, std::nullopt};
    b2::Detection glitch{"red_cube", 0, 0.88f, {200, 200, 240, 240}, 220, 220, std::nullopt, std::nullopt};

    // 20 frames with 2 isolated single-frame hallucination glitches
    int glitch_emitted = 0;
    int real_emitted = 0;
    for (int f = 0; f < 20; ++f) {
        in_dets.clear();
        if (f < 10) {
            in_dets.push_back(real_obj);
        }
        if (f == 3 || f == 12) {
            in_dets.push_back(glitch);
        }
        tracker.update(in_dets, true, out_dets);
        for (const auto& d : out_dets) {
            if (d.center_x > 180.0f) ++glitch_emitted;
            if (d.center_x < 120.0f) ++real_emitted;
        }
    }
    EXPECT_EQ(glitch_emitted, 0);
    EXPECT_GE(real_emitted, 7);
    // After 10 empty frames (> max_age=4), all tracks must be cleaned up.
    EXPECT_EQ(tracker.active_track_count(), static_cast<std::size_t>(0));

    // 300-frame random sparse flicker noise test -> 0 false positives emitted
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> pos_dist(0.0f, 500.0f);
    std::uniform_int_distribution<int> spawn_dist(0, 4);
    int noise_fp = 0;
    for (int f = 0; f < 300; ++f) {
        in_dets.clear();
        if (spawn_dist(rng) == 0) {
            const float x = pos_dist(rng);
            const float y = pos_dist(rng);
            in_dets.push_back(b2::Detection{"noise", 0, 0.70f, {x, y, x + 30.0f, y + 30.0f}, x + 15.0f, y + 15.0f, std::nullopt, std::nullopt});
        }
        tracker.update(in_dets, true, out_dets);
        noise_fp += static_cast<int>(out_dets.size());
    }
    EXPECT_EQ(noise_fp, 0);
}

TEST(Output, VisualizerAndJsonSerializerRoundTrip) {
    auto img = make_solid_bgr(200, 150, 20, 20, 20);
    b2::DetectionResult res;
    res.frame_id = 7;
    res.timestamp_ms = 1735384764120;
    res.source_type = b2::SourceType::Rgbd;
    res.image_width = 200;
    res.image_height = 150;
    res.inference_time_ms = 4.25;
    res.detections.push_back(b2::Detection{"red_cube", 0, 0.946f, {40, 30, 100, 90}, 70, 60, 2, 650.0f});

    b2::Visualizer::draw_detections(img, res);
    // Verify border pixel at (40, 30) was drawn (no longer pure 20,20,20)
    const auto* row = img.ptr_row(30);
    EXPECT_TRUE(row[40 * 3] != 20 || row[40 * 3 + 1] != 20 || row[40 * 3 + 2] != 20);

    const std::string json_str = b2::JsonSerializer::serialize(res);
    const auto parsed = b2::json::parse(json_str);
    EXPECT_TRUE(parsed.is_object());
    EXPECT_EQ(parsed.find("schema_version")->as_string(), "1.0");
    EXPECT_EQ(parsed.find("source_type")->as_string(), "rgbd");
    const auto& dets = parsed.find("detections")->as_array();
    EXPECT_EQ(dets.size(), static_cast<std::size_t>(1));
    EXPECT_EQ(dets[0].find("label")->as_string(), "red_cube");
    EXPECT_EQ(dets[0].find("bbox")->as_array().size(), static_cast<std::size_t>(4));
    EXPECT_EQ(dets[0].find("center")->as_array().size(), static_cast<std::size_t>(2));
}

int main() {
    return b2test::run_all();
}
