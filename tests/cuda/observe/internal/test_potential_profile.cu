#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/frame/transfer.h"
#include "atomiverse/cuda/frame/transfer.cuh"
#include "atomiverse/cuda/observe/internal/potential_profile.cuh"
#include <gtest/gtest.h>

using namespace ATV;

TEST(PotentialProfile, LaunchIntegratesHalfOpenSlabsAcrossScanBlocks) {
    constexpr int bins = 8193;
    constexpr double h = 0.5, lo = 1, hi = lo + bins * h;
    constexpr double z[] = {0.75, lo, 1.25, 1.5, hi - h, hi};
    constexpr double q[] = {7, 2, -1, -1, 2, -8};
    cpu::Frame host(6);
    host.box = cpu::Box::orthorhombic(2, 4, hi + 1);
    for (int i = 0; i < 6; ++i) {
        host.span(kAtom_tag)[i] = i + 1;
        host.span(kAtom_mass)[i] = 1;
        host.span(kAtom_z)[i] = z[i];
        host.span(kAtom_charge)[i] = q[i];
    }
    auto frame = cpu::to_cuda(host);
    ATV::cuda::Context runtime;
    cpu::PotentialProfile result(bins, lo, hi);
    ATV::cuda::md::internal::PotentialProfile sampler(result);
    sampler.build({runtime, frame});
    sampler.launch({runtime, frame, 0, 0});
    sampler.on_retrieve({runtime, frame});
    sampler.publish(host);
    // The first two slabs form a neutral capacitor, then the last
    // slab adds twice the field jump of one unit sheet.
    constexpr double g = units::pi / 2;
    EXPECT_DOUBLE_EQ(result.rho()[0], 0.25);
    EXPECT_DOUBLE_EQ(result.rho()[1], -0.25);
    EXPECT_DOUBLE_EQ(result.rho().back(), 0.5);
    EXPECT_DOUBLE_EQ(result.field()[2], 0);
    EXPECT_DOUBLE_EQ(result.field().back(), g);
    EXPECT_NEAR(result.psi()[bins - 2], -g * h, 1e-12);
    EXPECT_NEAR(result.psi().back(), -1.25 * g * h, 1e-12);
    EXPECT_NEAR(host.meta.get(kPotentialDrop), -2 * g * h, 1e-12);

    // An empty owned range must clear even the previous final bin.
    frame.n_local_ = 0;
    sampler.launch({runtime, frame, 0, 1});
    sampler.on_retrieve({runtime, frame});
    sampler.publish(host);
    EXPECT_DOUBLE_EQ(result.rho().back(), 0);
    EXPECT_DOUBLE_EQ(result.field().back(), 0);
    EXPECT_DOUBLE_EQ(result.psi().back(), 0);
    EXPECT_DOUBLE_EQ(host.meta.get(kPotentialDrop), 0);
    sampler.destroy({runtime, frame});
    ATV::cuda::destroy(frame);
}
