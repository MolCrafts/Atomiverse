#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/transfer.h"
#include "atomiverse/cuda/frame/transfer.cuh"
#include "atomiverse/cuda/observe/internal/potential_profile.cuh"
#include <gtest/gtest.h>

namespace ATV
{

TEST(PotentialProfile, LaunchIntegratesHalfOpenSlabsAcrossScanBlocks)
{
    constexpr int bins = 8193;
    constexpr double h = 0.5;
    constexpr double lo = 1;
    constexpr double hi = lo + bins * h;
    constexpr double z[] = {0.75, lo, 1.25, 1.5, hi - h, hi};
    constexpr double q[] = {7, 2, -1, -1, 2, -8};
    cpu::Frame host(6);
    host.box = cpu::Box::orthorhombic(2, 4, hi + 1);
    for (int i = 0; i < 6; ++i)
    {
        host.span(kAtom_tag)[i] = i + 1;
        host.span(kAtom_mass)[i] = 1;
        host.span(kAtom_z)[i] = z[i];
        host.span(kAtom_charge)[i] = q[i];
    }
    auto frame = cpu::to_cuda(host);
    ATV::cuda::Context runtime;
    const ATV::cuda::geom_t cell[] = {2, 0, 0, 0, 4, 0, 0, 0, hi + 1};
    runtime.host_box.assign_cell(cell);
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

    cpu::Context cpu_runtime;
    cpu::PotentialProfile reference(bins, lo, hi);
    reference.launch({cpu_runtime, host, 0, 0});
    EXPECT_EQ(result.rho(), reference.rho());
    EXPECT_EQ(result.field(), reference.field());
    for (int i = 0; i < bins; ++i)
        EXPECT_NEAR(result.psi()[i], reference.psi()[i], 1e-12);
    EXPECT_NEAR(result.potential_drop(), reference.potential_drop(), 1e-12);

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

TEST(PotentialProfile, OnRetrieveRemembersInvalidResidentAreaUntilRetrieval)
{
    cpu::Frame host(1);
    host.box = cpu::Box::cubic(2);
    host.span(kAtom_mass)[0] = 1;
    host.span(kAtom_tag)[0] = 1;
    auto frame = cpu::to_cuda(host);
    ATV::cuda::Context runtime;
    const ATV::cuda::geom_t cell[] = {2, 0, 0, 0, 2, 0, 0, 0, 2};
    runtime.host_box.assign_cell(cell);
    cpu::PotentialProfile result(1, 0, 2);
    ATV::cuda::md::internal::PotentialProfile sampler(result);
    sampler.build({runtime, frame});
    sampler.on_retrieve({runtime, frame});
    sampler.publish(host);
    EXPECT_FALSE(host.meta.contains(kPotentialDrop.key));

    ATV::cuda::Box invalid = runtime.host_box;
    invalid.cell[4] = 0;
    thrust::device_vector<ATV::cuda::Box> resident(1, invalid);
    runtime.host_box.resident = resident.data().get();
    sampler.launch({runtime, frame, 0, 0});
    runtime.host_box.resident = nullptr;
    sampler.launch({runtime, frame, 0, 1});
    EXPECT_THROW(sampler.on_retrieve({runtime, frame}), std::invalid_argument);
    sampler.launch({runtime, frame, 0, 2});
    sampler.on_retrieve({runtime, frame});
    sampler.publish(host);
    EXPECT_DOUBLE_EQ(host.meta.get(kPotentialDrop), 0);
    sampler.destroy({runtime, frame});
    ATV::cuda::destroy(frame);
}

} // namespace ATV
