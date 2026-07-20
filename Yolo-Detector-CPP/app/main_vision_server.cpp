#include "vision_runtime.hpp"
#include <iostream>
#include <csignal>
#include <filesystem>

VisionRuntime* g_runtime = nullptr;

void signal_handler(int signal) {
    std::cout << "\nCaught signal " << signal << ". Shutting down..." << std::endl;
    if (g_runtime) {
        g_runtime->stop();
    }
}

int main(int argc, char** argv) {
    std::signal(SIGINT, signal_handler);
    std::signal(SIGTERM, signal_handler);

    // Assume current directory is HAMAS25018 root when running this app
    std::string project_root = std::filesystem::current_path().string();
    if (argc > 1) {
        project_root = argv[1];
    }

    std::cout << "Starting C++ Vision Server..." << std::endl;
    std::cout << "Project Root: " << project_root << std::endl;

    try {
        VisionRuntime runtime(project_root);
        g_runtime = &runtime;
        runtime.run_loop();
    } catch (const std::exception& e) {
        std::cerr << "Fatal error: " << e.what() << std::endl;
        return 1;
    }

    return 0;
}
