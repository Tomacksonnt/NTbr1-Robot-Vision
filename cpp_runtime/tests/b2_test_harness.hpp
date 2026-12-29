#pragma once

#include <cmath>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace b2test {

struct TestCase {
    std::string name;
    std::function<void()> fn;
};

inline std::vector<TestCase>& registry() {
    static std::vector<TestCase> cases;
    return cases;
}

inline int& failure_count() {
    static int count = 0;
    return count;
}

struct Registrar {
    Registrar(const char* suite, const char* name, std::function<void()> fn) {
        registry().push_back(TestCase{std::string(suite) + "." + name, std::move(fn)});
    }
};

inline void fail(const char* file, int line, const std::string& msg) {
    ++failure_count();
    std::cerr << "  [FAIL] " << file << ":" << line << ": " << msg << "\n";
}

inline int run_all() {
    int passed = 0;
    int failed = 0;
    for (const auto& tc : registry()) {
        const int before = failure_count();
        try {
            tc.fn();
        } catch (const std::exception& exc) {
            fail(__FILE__, __LINE__, std::string("Uncaught exception: ") + exc.what());
        } catch (...) {
            fail(__FILE__, __LINE__, "Uncaught unknown exception");
        }
        if (failure_count() == before) {
            ++passed;
            std::cout << "[PASS] " << tc.name << "\n";
        } else {
            ++failed;
            std::cout << "[FAIL] " << tc.name << "\n";
        }
    }
    std::cout << "Summary: " << passed << " passed, " << failed << " failed\n";
    return failed == 0 ? 0 : 1;
}

}  // namespace b2test

#define TEST(suite, name)                                                              \
    static void b2test_fn_##suite##_##name();                                          \
    static ::b2test::Registrar b2test_reg_##suite##_##name(#suite, #name, b2test_fn_##suite##_##name); \
    static void b2test_fn_##suite##_##name()

#define EXPECT_TRUE(cond)                                                              \
    do {                                                                               \
        if (!(cond)) ::b2test::fail(__FILE__, __LINE__, "EXPECT_TRUE failed: " #cond); \
    } while (0)

#define EXPECT_FALSE(cond)                                                             \
    do {                                                                               \
        if (cond) ::b2test::fail(__FILE__, __LINE__, "EXPECT_FALSE failed: " #cond);   \
    } while (0)

#define EXPECT_EQ(a, b)                                                                \
    do {                                                                               \
        if (!((a) == (b))) {                                                           \
            std::ostringstream b2_oss_;                                                \
            b2_oss_ << "EXPECT_EQ failed: " #a " (" << (a) << ") != " #b " (" << (b) << ")"; \
            ::b2test::fail(__FILE__, __LINE__, b2_oss_.str());                         \
        }                                                                              \
    } while (0)

#define EXPECT_NEAR(a, b, tol)                                                         \
    do {                                                                               \
        if (std::fabs(static_cast<double>(a) - static_cast<double>(b)) > (tol)) {      \
            std::ostringstream b2_oss_;                                                \
            b2_oss_ << "EXPECT_NEAR failed: |" << (a) << " - " << (b) << "| > " << (tol); \
            ::b2test::fail(__FILE__, __LINE__, b2_oss_.str());                         \
        }                                                                              \
    } while (0)

#define EXPECT_LE(a, b)                                                                \
    do {                                                                               \
        if (!((a) <= (b))) {                                                           \
            std::ostringstream b2_oss_;                                                \
            b2_oss_ << "EXPECT_LE failed: " << (a) << " > " << (b);                    \
            ::b2test::fail(__FILE__, __LINE__, b2_oss_.str());                         \
        }                                                                              \
    } while (0)

#define EXPECT_GE(a, b)                                                                \
    do {                                                                               \
        if (!((a) >= (b))) {                                                           \
            std::ostringstream b2_oss_;                                                \
            b2_oss_ << "EXPECT_GE failed: " << (a) << " < " << (b);                    \
            ::b2test::fail(__FILE__, __LINE__, b2_oss_.str());                         \
        }                                                                              \
    } while (0)
