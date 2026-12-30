/// @file benchmarks/perf/core/build_info.h
/// @brief Build fingerprint of atv_perf: build_info.cpp is configured from the
///        CMake cache; git_info.cpp is rewritten by git_info.cmake on every
///        build when the commit or the dirty state changed.
#pragma once

namespace atv_perf::build_info
{
extern const char* const kGitSha;            ///< "" when git is unavailable
extern const bool kGitDirtyKnown;            ///< false when git is unavailable
extern const bool kGitDirty;                 ///< tracked files differ from HEAD
extern const char* const kBuildType;         ///< CMAKE_BUILD_TYPE
extern const char* const kCudaArchitectures; ///< "" on CPU-only builds
extern const char* const kCudaPrecMode;      ///< "" on CPU-only builds
extern const char* const kRealStorage;
extern const char* const kRealWork;
extern const char* const kIdSize;
extern const bool kMpi;
extern const char* const kDomainsJson; ///< "\"MD\":true,..." (object body)
extern const char* const kCxx;         ///< compiler id and version
extern const char* const kNvcc;        ///< "" on CPU-only builds
extern const char* const kSourceDir;   ///< PROJECT_SOURCE_DIR at configure
/// Interpreter for embedded Python cases.
extern const char* const kPythonExecutable;
} // namespace atv_perf::build_info
