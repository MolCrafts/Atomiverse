/// @file tests/support/data_path.cpp
/// @brief The one source that is compiled with the absolute path of the tree.
#include "support/data_path.h"

namespace atv_test
{

std::filesystem::path data_path(std::string_view name) { return std::filesystem::path(ATV_TEST_DATA_DIR) / name; }

} // namespace atv_test
