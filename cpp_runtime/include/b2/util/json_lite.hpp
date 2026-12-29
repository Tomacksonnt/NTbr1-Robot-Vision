#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace b2::json {

struct JsonValue;
using JsonArray = std::vector<JsonValue>;
using JsonObject = std::map<std::string, JsonValue, std::less<>>;

struct JsonValue {
    using Storage = std::variant<std::nullptr_t, bool, double, std::string, JsonArray, JsonObject>;
    Storage value{nullptr};

    JsonValue() = default;
    JsonValue(std::nullptr_t) noexcept : value(nullptr) {}
    JsonValue(bool b) noexcept : value(b) {}
    JsonValue(double d) noexcept : value(d) {}
    JsonValue(std::string s) noexcept : value(std::move(s)) {}
    JsonValue(JsonArray a) noexcept : value(std::move(a)) {}
    JsonValue(JsonObject o) noexcept : value(std::move(o)) {}

    [[nodiscard]] bool is_null() const noexcept { return std::holds_alternative<std::nullptr_t>(value); }
    [[nodiscard]] bool is_bool() const noexcept { return std::holds_alternative<bool>(value); }
    [[nodiscard]] bool is_number() const noexcept { return std::holds_alternative<double>(value); }
    [[nodiscard]] bool is_string() const noexcept { return std::holds_alternative<std::string>(value); }
    [[nodiscard]] bool is_array() const noexcept { return std::holds_alternative<JsonArray>(value); }
    [[nodiscard]] bool is_object() const noexcept { return std::holds_alternative<JsonObject>(value); }

    [[nodiscard]] bool as_bool(bool fallback = false) const noexcept;
    [[nodiscard]] double as_number(double fallback = 0.0) const noexcept;
    [[nodiscard]] std::int64_t as_int(std::int64_t fallback = 0) const noexcept;
    [[nodiscard]] const std::string& as_string() const;
    [[nodiscard]] const JsonArray& as_array() const;
    [[nodiscard]] const JsonObject& as_object() const;

    [[nodiscard]] const JsonValue* find(std::string_view key) const noexcept;
};

[[nodiscard]] JsonValue parse(std::string_view input);
[[nodiscard]] std::string escape_string(std::string_view input);

}  // namespace b2::json
