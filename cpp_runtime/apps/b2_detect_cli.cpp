#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>

#include "b2/engine/ort_detector.hpp"
#include "b2/output/json_serializer.hpp"
#include "b2/output/udp_publisher.hpp"
#include "b2/output/visualizer.hpp"
#include "b2/sources/opencv_sources.hpp"
#include "b2/sources/rgbd_sources.hpp"
#include "b2/util/image_io.hpp"

namespace {

struct CliArgs {
    std::string model_path;
    std::string meta_path;
    std::string source_type{"image"};
    std::string input_spec;
    std::string output_dir;
    std::string output_jsonl;
    std::string udp_host;
    std::uint16_t udp_port{0};
    int max_frames{-1};
    int save_every{1};
    bool quiet{false};
};

void print_usage() {
    std::cerr
        << "Usage: b2_detect_cli --model <model.onnx> --meta <model_meta.json> "
        << "--source <image|video|webcam|rgbd> --input <path_or_cam_id> "
        << "[--output-dir <dir>] [--output-jsonl <file.jsonl>] "
        << "[--udp-host <ip> --udp-port <port>] [--max-frames <N>] "
        << "[--save-every <K>] [--quiet]\n";
}

bool parse_int_arg(const char* text, int& out) noexcept {
    if (!text || *text == '\0') return false;
    const std::string_view sv(text);
    const auto res = std::from_chars(sv.data(), sv.data() + sv.size(), out);
    return res.ec == std::errc{} && res.ptr == sv.data() + sv.size();
}

bool parse_args(int argc, char* argv[], CliArgs& args) {
    for (int i = 1; i < argc; ++i) {
        const std::string opt = argv[i];
        auto need_val = [&](const char* name) -> const char* {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << name << "\n";
                return nullptr;
            }
            return argv[++i];
        };

        if (opt == "--model") {
            const char* v = need_val("--model"); if (!v) return false; args.model_path = v;
        } else if (opt == "--meta") {
            const char* v = need_val("--meta"); if (!v) return false; args.meta_path = v;
        } else if (opt == "--source") {
            const char* v = need_val("--source"); if (!v) return false; args.source_type = v;
        } else if (opt == "--input") {
            const char* v = need_val("--input"); if (!v) return false; args.input_spec = v;
        } else if (opt == "--output-dir") {
            const char* v = need_val("--output-dir"); if (!v) return false; args.output_dir = v;
        } else if (opt == "--output-jsonl") {
            const char* v = need_val("--output-jsonl"); if (!v) return false; args.output_jsonl = v;
        } else if (opt == "--udp-host") {
            const char* v = need_val("--udp-host"); if (!v) return false; args.udp_host = v;
        } else if (opt == "--udp-port") {
            const char* v = need_val("--udp-port"); if (!v) return false;
            int port = 0;
            if (!parse_int_arg(v, port) || port <= 0 || port > 65535) {
                std::cerr << "Invalid --udp-port value: " << v << "\n";
                return false;
            }
            args.udp_port = static_cast<std::uint16_t>(port);
        } else if (opt == "--max-frames") {
            const char* v = need_val("--max-frames"); if (!v) return false;
            if (!parse_int_arg(v, args.max_frames)) {
                std::cerr << "Invalid --max-frames value: " << v << "\n";
                return false;
            }
        } else if (opt == "--save-every") {
            const char* v = need_val("--save-every"); if (!v) return false;
            int se = 1;
            if (!parse_int_arg(v, se) || se < 1) {
                std::cerr << "Invalid --save-every value: " << v << "\n";
                return false;
            }
            args.save_every = se;
        } else if (opt == "--quiet") {
            args.quiet = true;
        } else if (opt == "--help" || opt == "-h") {
            print_usage();
            return false;
        } else {
            std::cerr << "Unknown option: " << opt << "\n";
            return false;
        }
    }
    if (args.model_path.empty() || args.meta_path.empty() || args.input_spec.empty()) {
        print_usage();
        return false;
    }
    return true;
}

std::unique_ptr<b2::IFrameSource> make_source(const CliArgs& args) {
    if (args.source_type == "image") {
        return std::make_unique<b2::ImageSource>(args.input_spec);
    }
    if (args.source_type == "video") {
        return std::make_unique<b2::VideoSource>(args.input_spec);
    }
    if (args.source_type == "webcam") {
        std::error_code ec;
        if (std::filesystem::is_directory(args.input_spec, ec)) {
            return std::make_unique<b2::WebcamSource>(0, args.max_frames, args.input_spec);
        }
        return std::make_unique<b2::WebcamSource>(std::atoi(args.input_spec.c_str()), args.max_frames);
    }
    if (args.source_type == "rgbd") {
        return b2::create_rgbd_source(args.input_spec);
    }
    throw std::invalid_argument("Unsupported --source value: " + args.source_type);
}

}  // namespace

int main(int argc, char* argv[]) {
    CliArgs args;
    if (!parse_args(argc, argv, args)) {
        return 1;
    }

    try {
        b2::RuntimeConfig cfg;
        auto detector = std::make_unique<b2::OrtDetector>(args.model_path, args.meta_path, cfg);
        b2::B2DetectionPipeline pipeline(std::move(detector));
        auto source = make_source(args);

        std::ofstream jsonl_file;
        if (!args.output_jsonl.empty()) {
            const std::filesystem::path jp(args.output_jsonl);
            if (jp.has_parent_path()) {
                std::error_code ec;
                std::filesystem::create_directories(jp.parent_path(), ec);
            }
            jsonl_file.open(jp, std::ios::out | std::ios::trunc);
            if (!jsonl_file) {
                std::cerr << "Failed to open --output-jsonl: " << args.output_jsonl << "\n";
                return 1;
            }
        }

        std::unique_ptr<b2::UdpJsonPublisher> udp;
        if (!args.udp_host.empty() && args.udp_port > 0) {
            udp = std::make_unique<b2::UdpJsonPublisher>(args.udp_host, args.udp_port);
        }

        b2::FramePacket packet;
        b2::DetectionResult result;
        std::string json_line;
        std::uint64_t processed = 0;

        while (source->read(packet)) {
            pipeline.process_frame(packet, source->is_stream(), result);
            b2::JsonSerializer::serialize_into(result, json_line);

            if (jsonl_file.is_open()) {
                jsonl_file << json_line << '\n';
            }
            if (!args.quiet) {
                std::cout << json_line << '\n';
            }
            if (udp && udp->is_open()) {
                (void)udp->publish(json_line);
            }

            if (!args.output_dir.empty() && (processed % static_cast<std::uint64_t>(args.save_every) == 0U)) {
                b2::Visualizer::draw_detections(packet.color_bgr, result);
                std::ostringstream fname;
                fname << "frame_" << std::setw(5) << std::setfill('0') << result.frame_id << ".bmp";
                const auto out_img = std::filesystem::path(args.output_dir) / fname.str();
                std::string err;
                if (!b2::io::save_color_image(out_img, packet.color_bgr, &err)) {
                    std::cerr << "Warning: failed to save annotated image: " << err << "\n";
                }
            }

            ++processed;
            if (args.max_frames > 0 && processed >= static_cast<std::uint64_t>(args.max_frames)) {
                break;
            }
        }

        return 0;
    } catch (const std::exception& exc) {
        std::cerr << "Fatal error: " << exc.what() << "\n";
        return 1;
    }
}
