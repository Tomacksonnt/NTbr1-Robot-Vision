#pragma once

#include <string>

#include "b2/types.hpp"

namespace b2 {

class JsonSerializer {
public:
    static void serialize_into(const DetectionResult& result, std::string& out_json);
    [[nodiscard]] static std::string serialize(const DetectionResult& result);
};

}  // namespace b2
