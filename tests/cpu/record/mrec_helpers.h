#pragma once

#include <unistd.h>

#include <filesystem>
#include <string>
#include <system_error>

namespace atv_test {

inline void remove_store(const std::string& path) {
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
}

/// Concurrent test runs share the temporary directory. Each writer replaces
/// its store on first append, so only clean up this process's own path.
inline std::string fresh_tmp_store(const char* name) {
    const auto path = (std::filesystem::temp_directory_path()
                       / (std::to_string(::getpid()) + "_" + name))
                          .string();
    remove_store(path);
    return path;
}

} // namespace atv_test
