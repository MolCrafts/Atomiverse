/// @file tests/cpu/semiempirical/test_mio_sk_block.cpp
#include <numbers>

#include <gtest/gtest.h>

#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/semiempirical/internal/mio_sk_block.h"
#include "atomiverse/cpu/semiempirical/internal/mio_sk_table.h"

namespace
{
using namespace ATV;
using namespace ATV::cpu::semiempirical;

TEST(MioSkTable, DChannelRejectsAbsentOrbitals)
{
    const cpu::semiempirical::internal::MioSkTable ch(6, 1);
    const cpu::semiempirical::internal::MioSkTable ph(15, 1);
    EXPECT_THROW((void)ch.d_channel<false>(0, 0, 1.), std::invalid_argument);
    EXPECT_THROW((void)ph.d_channel<true>(1, 0, 1.), std::invalid_argument);
}

// mio-1-1 v1.1.0 P-S.skf and S-P.skf, radial row 200 (4 Bohr).
// Along +z the Slater-Koster projections select individual grid entries.
// A transverse displacement rotates sd sigma into dxz with slope sqrt(3)/r.
TEST(MioSketchPair, AddBlockDistinguishesOrderedChannelsOnAxis)
{
    const auto& [p, s] = basis_data::kMioSpdElements;
    const cpu::semiempirical::internal::MioSketchPair pair(p, s);
    constexpr double r = 4. * units::kBohrInAngstrom;
    cpu::linalg::RealMatrix h = xt::zeros<double>({9, 9});
    auto overlap = h;
    pair.add_block(0., 0., r, r, h, overlap, 0, 0);
    constexpr double ha = units::kHartreeInEv;
    EXPECT_NEAR(h(0, 6), -.1492973982744 * ha, 1e-12);
    EXPECT_NEAR(h(6, 0), -.1928691176299 * ha, 1e-12);
    EXPECT_NEAR(h(3, 6), -.07495472669087 * ha, 1e-12);
    EXPECT_NEAR(h(6, 3), .09905558116468 * ha, 1e-12);
    EXPECT_NEAR(h(1, 7), .08277180987399 * ha, 1e-12);
    EXPECT_NEAR(h(7, 1), -.09442354506503 * ha, 1e-12);
    EXPECT_NEAR(overlap(6, 6), .1238790864481, 1e-13);
    EXPECT_NEAR(overlap(7, 7), -.3225445042764, 1e-13);
    EXPECT_NEAR(overlap(4, 4), .1166184351921, 1e-13);
    cpu::linalg::RealMatrix dh[3]{h, h, h};
    cpu::linalg::RealMatrix ds[3]{overlap, overlap, overlap};
    pair.set_block_derivative(0., 0., r, r, dh, ds, 0, 0);
    EXPECT_NEAR(dh[0](0, 7), -std::numbers::sqrt3 * .1492973982744 * ha / r, 1e-12);
    EXPECT_NEAR(ds[0](7, 0), std::numbers::sqrt3 * .2806107522480 / r, 1e-13);
}
} // namespace
