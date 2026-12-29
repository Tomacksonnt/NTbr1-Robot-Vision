set(B2_CORE_SOURCES
    src/version.cpp
    src/json_lite.cpp
    src/image_io.cpp
    src/opencv_sources.cpp
    src/mock_rgbd_source.cpp
    src/realsense_source.cpp
    src/preprocessor.cpp
    src/nms_filter.cpp
    src/grasp_pose.cpp
    src/temporal_tracker.cpp
    src/ort_detector.cpp
    src/visualizer.cpp
    src/json_serializer.cpp
    src/udp_publisher.cpp
)

add_library(b2_detector STATIC ${B2_CORE_SOURCES})

target_include_directories(b2_detector
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
)

target_compile_features(b2_detector PUBLIC cxx_std_20)

if(MSVC)
    target_compile_options(b2_detector PRIVATE /W4 /permissive-)
else()
    target_compile_options(b2_detector PRIVATE -Wall -Wextra -Wpedantic)
endif()

# Optional OpenCV C++ SDK
find_package(OpenCV QUIET)
if(OpenCV_FOUND)
    target_compile_definitions(b2_detector PUBLIC B2_HAS_OPENCV=1)
    target_include_directories(b2_detector PUBLIC ${OpenCV_INCLUDE_DIRS})
    target_link_libraries(b2_detector PUBLIC ${OpenCV_LIBS})
else()
    message(STATUS "[B2] OpenCV C++ SDK not found - using built-in BMP/PPM/PGM I/O & rasterizer")
endif()

# Optional ONNX Runtime C++ SDK (auto-detects build/_deps/onnxruntime if present)
set(ONNXRUNTIME_ROOT "" CACHE PATH "Path to ONNX Runtime C++ SDK root")
set(_B2_ORT_HINTS
    "${ONNXRUNTIME_ROOT}"
    "$ENV{ONNXRUNTIME_ROOT}"
    "${CMAKE_BINARY_DIR}/_deps/onnxruntime"
)
find_path(ONNXRUNTIME_INCLUDE_DIR
    NAMES onnxruntime_cxx_api.h
    PATH_SUFFIXES include
    HINTS ${_B2_ORT_HINTS}
)
find_library(ONNXRUNTIME_LIBRARY
    NAMES onnxruntime
    PATH_SUFFIXES lib
    HINTS ${_B2_ORT_HINTS}
)
if(ONNXRUNTIME_INCLUDE_DIR AND ONNXRUNTIME_LIBRARY)
    message(STATUS "[B2] Found ONNX Runtime C++ SDK: ${ONNXRUNTIME_INCLUDE_DIR}")
    target_compile_definitions(b2_detector PUBLIC B2_HAS_ONNXRUNTIME=1)
    target_include_directories(b2_detector PUBLIC "${ONNXRUNTIME_INCLUDE_DIR}")
    target_link_libraries(b2_detector PUBLIC "${ONNXRUNTIME_LIBRARY}")
    get_filename_component(ONNXRUNTIME_LIB_DIR "${ONNXRUNTIME_LIBRARY}" DIRECTORY)
    if(WIN32 AND EXISTS "${ONNXRUNTIME_LIB_DIR}/onnxruntime.dll")
        set(B2_ORT_DLL "${ONNXRUNTIME_LIB_DIR}/onnxruntime.dll")
        if(EXISTS "${ONNXRUNTIME_LIB_DIR}/onnxruntime_providers_shared.dll")
            set(B2_ORT_SHARED_DLL "${ONNXRUNTIME_LIB_DIR}/onnxruntime_providers_shared.dll")
        endif()
    endif()
else()
    message(STATUS "[B2] ONNXRuntime C++ SDK not found - building callback/standalone core")
endif()

# Optional camera SDKs and execution providers
if(B2_WITH_REALSENSE)
    find_package(realsense2 REQUIRED)
    target_compile_definitions(b2_detector PUBLIC B2_WITH_REALSENSE=1)
    target_link_libraries(b2_detector PUBLIC realsense2::realsense2)
endif()

if(B2_WITH_ORBBEC)
    target_compile_definitions(b2_detector PUBLIC B2_WITH_ORBBEC=1)
endif()

if(B2_WITH_CUDA)
    target_compile_definitions(b2_detector PUBLIC B2_WITH_CUDA=1)
endif()

if(B2_WITH_TENSORRT)
    target_compile_definitions(b2_detector PUBLIC B2_WITH_TENSORRT=1)
endif()

if(B2_WITH_OPENVINO)
    target_compile_definitions(b2_detector PUBLIC B2_WITH_OPENVINO=1)
endif()

if(B2_WITH_XNNPACK)
    target_compile_definitions(b2_detector PUBLIC B2_WITH_XNNPACK=1)
endif()

# Optional UDP JSON publisher
if(B2_WITH_UDP)
    target_compile_definitions(b2_detector PUBLIC B2_WITH_UDP=1)
    if(WIN32)
        target_link_libraries(b2_detector PUBLIC ws2_32)
    endif()
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/apps/b2_detect_cli.cpp")
    add_executable(b2_detect_cli apps/b2_detect_cli.cpp)
    target_link_libraries(b2_detect_cli PRIVATE b2_detector)
    if(MSVC)
        target_compile_options(b2_detect_cli PRIVATE /W4 /permissive-)
    else()
        target_compile_options(b2_detect_cli PRIVATE -Wall -Wextra -Wpedantic)
    endif()
    if(DEFINED B2_ORT_DLL)
        add_custom_command(TARGET b2_detect_cli POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different "${B2_ORT_DLL}" "$<TARGET_FILE_DIR:b2_detect_cli>"
        )
    endif()
    if(DEFINED B2_ORT_SHARED_DLL)
        add_custom_command(TARGET b2_detect_cli POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different "${B2_ORT_SHARED_DLL}" "$<TARGET_FILE_DIR:b2_detect_cli>"
        )
    endif()
endif()

if(B2_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/CMakeLists.txt")
    enable_testing()
    add_subdirectory(tests)
endif()
