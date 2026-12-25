#include <gtest/gtest.h>

#include <limits>
#include <stdexcept>

#include "atomiverse/cuda/scf/internal/point_charges.cuh"

namespace ATV::cuda::scf::internal {
TEST(PointCharges, PrepareRejectsNonfiniteInput) {
    PointCharges sites;
    SCFWorkspace ws;
    const auto bad = std::numeric_limits<double>::infinity();
    EXPECT_THROW(sites.prepare(ws, {{0, 0, bad, 0}}, false, nullptr),
                 std::invalid_argument);
    EXPECT_THROW(sites.prepare(ws, {{0, 0, 0, bad}}, false, nullptr),
                 std::invalid_argument);
}
} // namespace ATV::cuda::scf::internal
