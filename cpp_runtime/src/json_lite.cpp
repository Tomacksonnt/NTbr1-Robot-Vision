#include "b2/util/json_lite.hpp"

#include <charconv>
#include <cmath>
#include <cstdio>
#include <stdexcept>

namespace b2::json {

namespace {

constexpr int kMaxParseDepth = 64;
constexpr std::size_t kMaxJsonBytes = 16u * 1024u * 1024u;

class Parser {
public:
    explicit Parser(std::string_view src) : src_(src) {}

    JsonValue parse_root() {
        skip_ws();
        JsonValue val = parse_value(0);
        skip_ws();
        if (pos_ != src_.size()) {
            throw std::runtime_error("JSON parse error: trailing characters");
        }
        return val;
    }

private:
    std::string_view src_;
    std::size_t pos_{0};

    void skip_ws() noexcept {
        while (pos_ < src_.size()) {
            const char c = src_[pos_];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
                ++pos_;
            } else {
                break;
            }
        }
    }

    char peek() const {
        if (pos_ >= src_.size()) {
            throw std::runtime_error("JSON parse error: unexpected end of input");
        }
        return src_[pos_];
    }

    JsonValue parse_value(int depth) {
        if (depth > kMaxParseDepth) {
            throw std::runtime_error("JSON parse error: nesting depth exceeded");
        }
        skip_ws();
        const char c = peek();
        if (c == '{') return parse_object(depth + 1);
        if (c == '[') return parse_array(depth + 1);
        if (c == '"') return JsonValue(parse_string());
        if (c == 't') return parse_literal("true", JsonValue(true));
        if (c == 'f') return parse_literal("false", JsonValue(false));
        if (c == 'n') return parse_literal("null", JsonValue(nullptr));
        if (c == '-' || (c >= '0' && c <= '9')) return parse_number();
        throw std::runtime_error("JSON parse error: unexpected character");
    }

    JsonValue parse_literal(std::string_view lit, JsonValue val) {
        if (src_.substr(pos_, lit.size()) != lit) {
            throw std::runtime_error("JSON parse error: invalid literal");
        }
        pos_ += lit.size();
        return val;
    }

    static void append_utf8(std::string& out, std::uint32_t cp) {
        if (cp <= 0x7Fu) {
            out.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FFu) {
            out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0xFFFFu) {
            out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0x10FFFFu) {
            out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
    }

    std::uint32_t parse_hex4() {
        if (pos_ + 4 > src_.size()) {
            throw std::runtime_error("JSON parse error: truncated \\u escape");
        }
        std::uint32_t val = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = src_[pos_++];
            val <<= 4;
            if (c >= '0' && c <= '9') val |= static_cast<std::uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') val |= static_cast<std::uint32_t>(10 + c - 'a');
            else if (c >= 'A' && c <= 'F') val |= static_cast<std::uint32_t>(10 + c - 'A');
            else throw std::runtime_error("JSON parse error: invalid hex digit");
        }
        return val;
    }

    std::string parse_string() {
        if (peek() != '"') throw std::runtime_error("JSON parse error: expected '\"'");
        ++pos_;
        std::string out;
        while (pos_ < src_.size()) {
            const char c = src_[pos_++];
            if (c == '"') return out;
            if (c == '\\') {
                if (pos_ >= src_.size()) throw std::runtime_error("JSON parse error: trailing escape");
                const char esc = src_[pos_++];
                switch (esc) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        std::uint32_t cp = parse_hex4();
                        if (cp >= 0xD800u && cp <= 0xDBFFu && pos_ + 2 <= src_.size() &&
                            src_[pos_] == '\\' && src_[pos_ + 1] == 'u') {
                            pos_ += 2;
                            const std::uint32_t low = parse_hex4();
                            if (low >= 0xDC00u && low <= 0xDFFFu) {
                                cp = 0x10000u + (((cp - 0xD800u) << 10) | (low - 0xDC00u));
                            }
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default:
                        throw std::runtime_error("JSON parse error: invalid escape sequence");
                }
            } else if (static_cast<unsigned char>(c) < 0x20u) {
                throw std::runtime_error("JSON parse error: unescaped control character");
            } else {
                out.push_back(c);
            }
        }
        throw std::runtime_error("JSON parse error: unterminated string");
    }

    JsonValue parse_number() {
        const std::size_t start = pos_;
        if (pos_ < src_.size() && src_[pos_] == '-') ++pos_;
        if (pos_ >= src_.size() || src_[pos_] < '0' || src_[pos_] > '9') {
            throw std::runtime_error("JSON parse error: invalid number");
        }
        while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') ++pos_;
        if (pos_ < src_.size() && src_[pos_] == '.') {
            ++pos_;
            if (pos_ >= src_.size() || src_[pos_] < '0' || src_[pos_] > '9') {
                throw std::runtime_error("JSON parse error: invalid fraction");
            }
            while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') ++pos_;
        }
        if (pos_ < src_.size() && (src_[pos_] == 'e' || src_[pos_] == 'E')) {
            ++pos_;
            if (pos_ < src_.size() && (src_[pos_] == '+' || src_[pos_] == '-')) ++pos_;
            if (pos_ >= src_.size() || src_[pos_] < '0' || src_[pos_] > '9') {
                throw std::runtime_error("JSON parse error: invalid exponent");
            }
            while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') ++pos_;
        }
        const std::string token(src_.substr(start, pos_ - start));
        std::size_t consumed = 0;
        const double num = std::stod(token, &consumed);
        if (consumed != token.size() || !std::isfinite(num)) {
            throw std::runtime_error("JSON parse error: non-finite number");
        }
        return JsonValue(num);
    }

    JsonValue parse_array(int depth) {
        ++pos_;  // '['
        JsonArray arr;
        skip_ws();
        if (peek() == ']') {
            ++pos_;
            return JsonValue(std::move(arr));
        }
        while (true) {
            arr.push_back(parse_value(depth));
            skip_ws();
            const char c = peek();
            if (c == ']') {
                ++pos_;
                return JsonValue(std::move(arr));
            }
            if (c != ',') throw std::runtime_error("JSON parse error: expected ',' or ']'");
            ++pos_;
        }
    }

    JsonValue parse_object(int depth) {
        ++pos_;  // '{'
        JsonObject obj;
        skip_ws();
        if (peek() == '}') {
            ++pos_;
            return JsonValue(std::move(obj));
        }
        while (true) {
            skip_ws();
            std::string key = parse_string();
            skip_ws();
            if (peek() != ':') throw std::runtime_error("JSON parse error: expected ':'");
            ++pos_;
            JsonValue val = parse_value(depth);
            obj.insert_or_assign(std::move(key), std::move(val));
            skip_ws();
            const char c = peek();
            if (c == '}') {
                ++pos_;
                return JsonValue(std::move(obj));
            }
            if (c != ',') throw std::runtime_error("JSON parse error: expected ',' or '}'");
            ++pos_;
        }
    }
};

}  // namespace

bool JsonValue::as_bool(bool fallback) const noexcept {
    if (const auto* p = std::get_if<bool>(&value)) return *p;
    return fallback;
}

double JsonValue::as_number(double fallback) const noexcept {
    if (const auto* p = std::get_if<double>(&value)) return *p;
    return fallback;
}

std::int64_t JsonValue::as_int(std::int64_t fallback) const noexcept {
    if (const auto* p = std::get_if<double>(&value)) {
        if (!std::isfinite(*p) || *p < -9.0e18 || *p > 9.0e18) {
            return fallback;
        }
        return static_cast<std::int64_t>(std::llround(*p));
    }
    return fallback;
}

const std::string& JsonValue::as_string() const {
    if (const auto* p = std::get_if<std::string>(&value)) return *p;
    throw std::runtime_error("JSON type error: expected string");
}

const JsonArray& JsonValue::as_array() const {
    if (const auto* p = std::get_if<JsonArray>(&value)) return *p;
    throw std::runtime_error("JSON type error: expected array");
}

const JsonObject& JsonValue::as_object() const {
    if (const auto* p = std::get_if<JsonObject>(&value)) return *p;
    throw std::runtime_error("JSON type error: expected object");
}

const JsonValue* JsonValue::find(std::string_view key) const noexcept {
    const auto* obj = std::get_if<JsonObject>(&value);
    if (!obj) return nullptr;
    const auto it = obj->find(key);
    return it == obj->end() ? nullptr : &it->second;
}

JsonValue parse(std::string_view input) {
    if (input.size() > kMaxJsonBytes) {
        throw std::runtime_error("JSON parse error: input exceeds maximum allowed size");
    }
    Parser parser(input);
    return parser.parse_root();
}

std::string escape_string(std::string_view input) {
    std::string out;
    out.reserve(input.size() + 2);
    out.push_back('"');
    for (unsigned char c : input) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned int>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    out.push_back('"');
    return out;
}

}  // namespace b2::json
