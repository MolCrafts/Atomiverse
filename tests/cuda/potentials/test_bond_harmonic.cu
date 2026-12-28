/// @file tests/cuda/potentials/test_bond_harmonic.cu
/// @brief Unit tests of `cuda::BondHarmonic` (cuda/potentials/bond_harmonic.cuh):
///        per-type coefficient upload against analytic forces, the bond
///        energy term against the same-settings CPU style, and the
///        energy request gate.
#include <cmath>
#include <gtest/gtest.h>
#include <type_traits>
#include <vector>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/frame/transfer.h"
#include "atomiverse/cpu/potentials/bond_harmonic.h"
#include "atomiverse/cuda/component/context.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/frame/transfer.cuh"
#include "atomiverse/cuda/potentials/bond_harmonic.cuh"
#include "cuda/potentials/energy_term_helpers.h"
#include "cuda/precision_helpers.h"

using namespace ATV;

namespace
{

// The force slope is at most 2 k, applied to a displacement rounded within the
// 20 Å box.
constexpr double kTolerance = atv_test::tolerance<ATV::cuda::force_t>(1e-11, 2 * 4.5 * 20);

const std::vector<double> kBondK = {12.0, 7.5};
const std::vector<double> kBondR0 = {1.0, 1.3};

void initialize(cpu::Frame& frame)
{
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        frame.span(kAtom_tag)[i] = i;
        frame.span(kAtom_mass)[i] = 1;
    }
    frame.box = cpu::Box::cubic(20.0);
    frame.rebuild_tag_index(0, frame.nlocal());
}

// Component-author test harness: no Driver, MD step, or force-field solve.
struct DeviceInput
{
    ATV::cuda::Frame frame;
    ATV::cuda::Context context;
    explicit DeviceInput(const cpu::Frame& source) : frame(cpu::to_cuda(source))
    {
        for (int d = 0; d < 3; ++d)
        {
            context.host_box.cell[4 * d] = 20;
            context.host_box.inv_l[d] = 1.0 / 20.0;
            context.host_box.half_l[d] = 10;
        }
    }
    ~DeviceInput() { ATV::cuda::destroy(frame); }
    DeviceInput(const DeviceInput&) = delete;
    DeviceInput& operator=(const DeviceInput&) = delete;
};

} // namespace

TEST(BondHarmonic, BuildUploadsEveryTypeInWorkPrecision)
{
    cpu::Frame host(4);
    initialize(host);
    const double x[] = {1.0, 2.25, 5.0, 7.0};
    for (int i = 0; i < 4; ++i)
        host.span(kAtom_x)[i] = x[i];
    host.add_bond(0, 1, 0);
    host.add_bond(2, 3, 1);
    DeviceInput input(host);
    ATV::cuda::BondHarmonic bond({1.75, 4.5}, {0.9, 1.1});
    ATV::cuda::BuildContext build{input.context, input.frame};
    bond.build(build);
    bond.launch({input.context, input.frame, 0, 0});
    ATV::cuda::to_cpu(input.frame, host);
    bond.destroy({input.context, input.frame});

    const double d0 = 1.25 - 0.9;
    const double d1 = 2.0 - 1.1;
    EXPECT_NEAR(host.meta.get(kEnergy), 1.75 * d0 * d0 + 4.5 * d1 * d1, kTolerance);
    const double expected[] = {2 * 1.75 * d0, -2 * 1.75 * d0, 2 * 4.5 * d1, -2 * 4.5 * d1};
    for (int i = 0; i < 4; ++i)
    {
        EXPECT_NEAR(host.span(kAtom_fx)[i], expected[i], kTolerance);
        EXPECT_NEAR(host.span(kAtom_fy)[i], 0.0, kTolerance);
        EXPECT_NEAR(host.span(kAtom_fz)[i], 0.0, kTolerance);
    }
}

TEST(BondHarmonic, LaunchKeepsCoincidentEnergyWithoutAffectingAdjacentBond)
{
    for (int type : {0, 1})
    {
        for (bool adjacent : {false, true})
        {
            cpu::Frame host(adjacent ? 3 : 2);
            initialize(host);
            host.add_bond(0, 1, type);
            if (adjacent)
            {
                host.span(kAtom_x)[2] = 0.75;
                host.span(kAtom_y)[2] = 0.5;
                host.span(kAtom_z)[2] = 0.25;
                host.add_bond(1, 2, 1 - type);
            }
            DeviceInput input(host);
            cuda::BondHarmonic bond({3, 4}, {0, 1.2});
            cuda::BuildContext build{input.context, input.frame};
            bond.build(build);
            bond.launch({input.context, input.frame, 0, 0});
            cuda::to_cpu(input.frame, host);
            bond.destroy({input.context, input.frame});

            const double r = std::sqrt(0.875);
            const double dr = r - (type ? 0 : 1.2);
            const double k = adjacent ? (type ? 3 : 4) : 0;
            const double energy = (type ? 4 * 1.2 * 1.2 : 0) + k * dr * dr;
            EXPECT_NEAR(host.meta.get(kEnergy), energy, energy ? kTolerance : 0);
            EXPECT_NEAR(host.meta.get(kEnergyBond), energy, energy ? kTolerance : 0);
            const double a = 2 * k * dr / r;
            for (int i = 0; i < host.nlocal(); ++i)
            {
                const double scale = i == 0 ? 0 : (i == 1 ? a : -a);
                const double tol = (scale != 0.0) ? kTolerance : 0;
                EXPECT_NEAR(host.span(kAtom_fx)[i], scale * 0.75, tol);
                EXPECT_NEAR(host.span(kAtom_fy)[i], scale * 0.5, tol);
                EXPECT_NEAR(host.span(kAtom_fz)[i], scale * 0.25, tol);
            }
            const double products[] = {9, 4, 1, 6, 3, 2};
            for (int c = 0; c < 6; ++c)
                EXPECT_NEAR(host.meta.get(kStress)[c], -a * products[c] / 16, adjacent ? kTolerance : 0);
        }
    }
}

TEST(BondHarmonic, LaunchReportsEnergyInBondTermLikeCpu)
{
    atv_test::potentials::expect_bonded_term(cpu::BondHarmonic(kBondK, kBondR0), cuda::BondHarmonic(kBondK, kBondR0),
                                             kEnergyBond);
}

// A step without eflag leaves the total and every term untouched.
TEST(BondHarmonic, LaunchWithoutEnergyRequestLeavesEveryTermAtZero)
{
    using atv_test::potentials::ChainsDeviceInput;
    using atv_test::potentials::kTerms;
    using atv_test::potentials::TermKey;
    cpu::Frame host = atv_test::potentials::chains_frame();
    ChainsDeviceInput input(host);
    cuda::BondHarmonic bond(kBondK, kBondR0);
    cuda::BuildContext build{input.context, input.frame};
    bond.build(build);
    cuda::LaunchContext ctx{input.context, input.frame, 0, 0};
    ctx.energy_requested = false;
    bond.launch(ctx);
    ATV_CUDA_CHECK(cudaDeviceSynchronize());
    cuda::to_cpu(input.frame, host);
    bond.destroy({input.context, input.frame});
    EXPECT_EQ(host.meta.get(kEnergy), 0.0);
    for (const TermKey& t : kTerms)
        EXPECT_EQ(host.meta.get(*t.key), 0.0) << t.name;
}

TEST(BondHarmonic, ProfileCategoryIsBond)
{
    EXPECT_EQ(cuda::BondHarmonic({1.75}, {0.9}).profile_category(), ProfileCategory::bond);
}

TEST(BondHarmonic, LaunchCoincidentBondsRetainEnergyWithoutForce)
{
    cpu::Frame host(3);
    initialize(host);
    host.add_bond(0, 1, 0);
    host.add_bond(1, 2, 1);
    DeviceInput input(host);
    ATV::cuda::BondHarmonic bond({2, 3}, {0, 1});
    bond.build({input.context, input.frame});
    bond.launch({input.context, input.frame, 0, 0});
    ATV::cuda::to_cpu(input.frame, host);
    bond.destroy({input.context, input.frame});
    EXPECT_DOUBLE_EQ(host.meta.get(kEnergy), 3);
    for (int i = 0; i < 3; ++i)
    {
        EXPECT_EQ(host.span(kAtom_fx)[i], 0);
        EXPECT_EQ(host.span(kAtom_fy)[i], 0);
        EXPECT_EQ(host.span(kAtom_fz)[i], 0);
    }
}
