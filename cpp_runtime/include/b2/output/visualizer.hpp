#pragma once

#include "b2/types.hpp"

namespace b2 {

class Visualizer {
public:
    static void draw_detections(ImageBuffer& bgr, const DetectionResult& result) noexcept;
};

}  // namespace b2
