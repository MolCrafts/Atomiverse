#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/potentials/bond_harmonic.h"
#include "atomiverse/cpu/vibration/hessian.h"
#include "atomiverse/cpu/vibration/nist_constants.h"
#include "atomiverse/cuda/device/compat/thrust/device_vector.h"
#include "atomiverse/cuda/frame/types.cuh"
#include "atomiverse/cuda/potentials/bond_fene.cuh"
#include "atomiverse/cuda/potentials/bond_harmonic.cuh"
#include "atomiverse/cuda/vibration/hessian.cuh"
#include "atomiverse/cuda/vibration/internal/hessian.cuh"
#ifdef ATV_HAS_NEIGHBOR
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/potentials/pair_lj_cut.cuh"
#endif
#include <gtest/gtest.h>

namespace
{
namespace ATV
{
TEST(Hessian, BuildRejectsUnsupportedForcesAndEarlyEvaluation)
{
    ATV::cuda::vib::Hessian unsupported;
    unsupported.set_evaluator(ATV::cuda::BondFene{{1}, {2}});
    EXPECT_THROW(unsupported.build(), std::invalid_argument);

    ATV::cuda::vib::Hessian early;
    early.on(vib::Phase::force).add(ATV::cuda::BondHarmonic{{1}, {2}}, -999);
    EXPECT_THROW(early.build(), std::invalid_argument);
}

TEST(Hessian, RunFromCartesianProjectsRigidModesWithoutAForcePlan)
{
    ATV::cuda::vib::Hessian driver;
    for (int atoms : {1, 2, 3})
    {
        cpu::Frame frame(atoms);
        for (int i = 0; i < atoms; ++i)
        {
            frame.span(kAtom_atomic_number)[i] = 1;
            frame.span(kAtom_x)[i] = static_cast<double>(i == 1);
            frame.span(kAtom_y)[i] = static_cast<double>(i == 2);
            frame.span(kAtom_z)[i] = 0;
        }
        const int n = 3 * atoms;
        xt::xtensor<double, 2> h = xt::zeros<double>({n, n});
        for (int i = 0; i < n; ++i)
            h(i, i) = -1;
        const auto result = driver.run_from_cartesian(frame, h);
        const int count = atoms == 1 ? 0 : atoms == 2 ? 1 : 3;
        EXPECT_EQ(result.n_imaginary, count);
        EXPECT_EQ(result.is_linear, atoms == 2);
        EXPECT_EQ(result.normal_modes.shape(0), n);
        EXPECT_EQ(result.normal_modes.shape(1), count);
        EXPECT_EQ(result.frequencies.size(), count);
        EXPECT_TRUE(result.hessian == h);
        EXPECT_DOUBLE_EQ(frame.span(kAtom_x)[atoms - 1], atoms == 2 ? 1 : 0);
        EXPECT_EQ(result.zpe, 0);
        EXPECT_EQ(result.g_thermal, 0);
        EXPECT_EQ(result.s_tot, 0);
    }
}

TEST(Hessian, RunFromCartesianRejectsWrongShapeWithoutReplacingResult)
{
    ATV::cuda::vib::Hessian driver;
    cpu::Frame frame(1);
    frame.span(kAtom_atomic_number)[0] = 2;
    driver.run_from_cartesian(frame, xt::zeros<double>({3, 3}));
    EXPECT_THROW(driver.run_from_cartesian(frame, xt::zeros<double>({3, 4})), std::invalid_argument);
    EXPECT_EQ(driver.last_result().n_atoms, 1);
}

TEST(Hessian, RunMatchesCpuForUnstableStretch)
{
    cpu::Frame frame(2);
    frame.box = cpu::Box::cubic(50);
    for (int i = 0; i < 2; ++i)
    {
        frame.span(kAtom_tag)[i] = 2 - i;
        frame.span(kAtom_atomic_number)[i] = i ? 8 : 1;
        frame.span(kAtom_mass)[i] = 10;
    }
    frame.span(kAtom_z)[1] = 1;
    frame.clear_tag_index();
    frame.rebuild_tag_index(0, 2);
    frame.add_bond(2, 1, 0);
    frame.build_special_list();
    cpu::vib::Hessian host(298.15, 1.01325, 1, 1, "", "");
    host.on(vib::Phase::force).add(cpu::BondHarmonic{{-2}, {0}});
    host.build();
    auto expected = host.run(frame);
    ATV::cuda::vib::Hessian device;
    // FP32 primary coordinates at 1 Å lose up to one ulp per 0.001 Å step.
    constexpr double rel = sizeof(ATV::cuda::force_t) == 8 ? 1e-9 : 2e-4;
    // Run without an explicit build, then change the force plan.
    device.set_evaluator(ATV::cuda::BondHarmonic{{-1}, {0}});
    auto first = device.run(frame);
    ASSERT_EQ(first.frequencies.size(), 1u);
    EXPECT_NEAR(first.hessian(2, 2), -2.0, 2 * rel);
    device.set_evaluator(ATV::cuda::BondHarmonic{{-1}, {0}});
    auto actual = device.run(frame);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_z)[1], 1);
    EXPECT_TRUE(actual.is_linear);
    EXPECT_EQ(actual.n_imaginary, 1);
    EXPECT_EQ(actual.zpe, 0);
    EXPECT_EQ(actual.s_vib, 0);
    EXPECT_NEAR(actual.g_thermal, expected.g_thermal, 1e-9 * std::abs(expected.g_thermal));
    ASSERT_EQ(actual.frequencies.size(), 1u);
    EXPECT_NEAR(actual.frequencies(0), expected.frequencies(0), rel * std::abs(expected.frequencies(0)));
    for (int i = 0; i < 6; ++i)
    {
        for (int j = 0; j < 6; ++j)
        {
            EXPECT_NEAR(actual.hessian(i, j), expected.hessian(i, j), 1e-12 + rel * std::abs(expected.hessian(i, j)));
            EXPECT_NEAR(actual.normal_modes(i, 0) * actual.normal_modes(j, 0),
                        expected.normal_modes(i, 0) * expected.normal_modes(j, 0), 1e-9);
        }
    }
}

TEST(Hessian, RefineSoftModesResolvesCurvatureAcrossRowBlocks)
{
    using thrust::raw_pointer_cast;
    namespace nist = cpu::vib::nist;
    constexpr int n = 36;
    constexpr double k = 0x1p-32;
    constexpr double unit = nist::EV_PER_ANG2_TO_HARTREE_PER_BOHR2;
    // Each 2x2 block has diagonal 1 + delta and off-diagonal -1.
    // Equal displacements cancel the stiff term across two row blocks.
    thrust::device_vector<double> h(n * n);
    thrust::device_vector<double> modes(3 * n);
    thrust::device_vector<double> inv(n / 3, 0.5);
    thrust::device_vector<double> values(3);
    thrust::device_vector<double> scratch(n * n);
    for (int i = 0; i < 2; ++i)
    {
        const int j = n - 3 + i;
        const double delta = (i + 1) * k;
        h[i * n + i] = h[j * n + j] = 1 + delta;
        h[i * n + j] = h[j * n + i] = -1;
        modes[i * n + i] = modes[i * n + j] = 1;
        values[i] = delta * unit * 0.26;
    }
    modes[2 * n] = 1;
    modes[2 * n + n - 3] = -1;
    // A stiff estimate must be left untouched, even with a small offset.
    const double stiff = (2 + 2 * k) * unit / 4;
    values[2] = stiff;

    ATV::cuda::vib::internal::refine_soft_modes(raw_pointer_cast(h.data()), raw_pointer_cast(modes.data()),
                                                raw_pointer_cast(inv.data()), raw_pointer_cast(values.data()), n, 3,
                                                raw_pointer_cast(scratch.data()), nullptr);
    for (int i = 0; i < 2; ++i)
    {
        const double expected = nist::au2wavenumber() * std::sqrt((i + 1) * k * unit / 4);
        const double actual = values[i];
        ASSERT_GT(actual, 0);
        EXPECT_NEAR(nist::au2wavenumber() * std::sqrt(actual), expected, 1e-9 * expected);
    }
    EXPECT_EQ(static_cast<double>(values[2]), stiff);
}

TEST(Hessian, RunMatchesCpuThermalCorrectionsForTripletOxygen)
{
    cpu::Frame frame(2);
    frame.box = cpu::Box::cubic(50);
    for (int i = 0; i < 2; ++i)
    {
        frame.span(kAtom_tag)[i] = i + 1;
        frame.span(kAtom_atomic_number)[i] = 8;
        frame.span(kAtom_mass)[i] = 16;
    }
    frame.span(kAtom_z)[1] = 1;
    frame.clear_tag_index();
    frame.rebuild_tag_index(0, 2);
    frame.add_bond(1, 2, 0);
    frame.build_special_list();

    cpu::vib::Hessian host(350, 2.5, 3, 2, "", "");
    host.on(vib::Phase::force).add(cpu::BondHarmonic{{2}, {0}});
    host.build();
    auto expected = host.run(frame);
    ATV::cuda::vib::Hessian device(350, 2.5, 3, 2);
    device.set_evaluator(ATV::cuda::BondHarmonic{{2}, {0}});
    auto actual = device.run(frame);
    using Result = cpu::vib::HessianResult;
    constexpr double rel = sizeof(ATV::cuda::force_t) == 8 ? 1e-9 : 2e-4;
    for (auto field : {&Result::zpe, &Result::u_tot, &Result::h_tot, &Result::s_elec, &Result::s_trans, &Result::s_rot,
                       &Result::s_vib, &Result::s_tot, &Result::g_tot, &Result::g_thermal})
        EXPECT_NEAR(actual.*field, expected.*field, rel * std::abs(expected.*field));
}

#ifdef ATV_HAS_NEIGHBOR
TEST(Hessian, BuildRejectsMissingOrUndersizedNeighborList)
{
    ATV::cuda::vib::Hessian missing;
    missing.set_evaluator(ATV::cuda::PairLJCut{0.03, 1.85, 6});
    EXPECT_THROW(missing.build(), std::runtime_error);

    // The list must cover the largest cutoff even when it is added first.
    ATV::cuda::vib::Hessian short_list;
    short_list.set_evaluator(ATV::cuda::PairLJCut{0.02, 1.85, 7});
    short_list.set_neighbor(ATV::cuda::NeighborList{6, 0.0005});
    short_list.set_evaluator(ATV::cuda::PairLJCut{0.03, 1.85, 6});
    EXPECT_THROW(short_list.build(), std::invalid_argument);
}
#endif
} // namespace ATV

} // namespace
