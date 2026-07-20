cmake_minimum_required(VERSION 3.14)
project(YoloDetectorCPP)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Find OpenCV
find_package(OpenCV REQUIRED)

include(FetchContent)

# Fetch ONNX Runtime Linux x64
FetchContent_Declare(
    onnxruntime
    URL https://github.com/microsoft/onnxruntime/releases/download/v1.18.0/onnxruntime-linux-x64-1.18.0.tgz
)
FetchContent_MakeAvailable(onnxruntime)

# Fetch Asio (required by Crow)
FetchContent_Declare(
    asio
    GIT_REPOSITORY https://github.com/chriskohlhoff/asio.git
    GIT_TAG asio-1-28-0
)
FetchContent_MakeAvailable(asio)

# Set ASIO_INCLUDE_DIR so Crow's Findasio.cmake works
set(ASIO_INCLUDE_DIR ${asio_SOURCE_DIR}/asio/include CACHE PATH "" FORCE)

# Fetch Crow
set(CROW_FEATURES "" CACHE STRING "" FORCE)
set(CROW_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(CROW_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
FetchContent_Declare(
    Crow
    GIT_REPOSITORY https://github.com/CrowCpp/Crow.git
    GIT_TAG v1.2.0
)
FetchContent_MakeAvailable(Crow)

# Fetch nlohmann/json
FetchContent_Declare(
    nlohmann_json
    GIT_REPOSITORY https://github.com/nlohmann/json.git
    GIT_TAG v3.11.3
)
FetchContent_MakeAvailable(nlohmann_json)

# Include directories
include_directories(include)
include_directories(${onnxruntime_SOURCE_DIR}/include)
include_directories(${OpenCV_INCLUDE_DIRS})
include_directories(${asio_SOURCE_DIR}/asio/include)

# Source files
set(SOURCES
    src/camera_reader.cpp
    src/detector.cpp
    src/inference_scheduler.cpp
    src/vision_runtime.cpp
    src/websocket_server.cpp
    src/zone_reasoner.cpp
    app/main_vision_server.cpp
)

# We will create empty src files temporarily to make CMake happy if user tries to build early
add_executable(main_vision_server ${SOURCES})

# Find Asio (required by Crow)
find_package(Threads REQUIRED)

# Link libraries
target_link_libraries(main_vision_server
    PRIVATE
    ${OpenCV_LIBS}
    ${onnxruntime_SOURCE_DIR}/lib/libonnxruntime.so
    Crow::Crow
    nlohmann_json::nlohmann_json
    Threads::Threads
)
