/// @file tests/support/data_path.h
/// @brief Where the reference files of the unit tests are.
#pragma once

#include <filesystem>
#include <string_view>

namespace atv_test
{

/// @brief Locate a reference file. `__FILE__` cannot do this: a shared
///        compiler cache makes it relative to the build tree.
/// @param name Path below `tests/data/`.
/// @return Absolute path.
[[nodiscard]] std::filesystem::path data_path(std::string_view name);

} // namespace atv_test
