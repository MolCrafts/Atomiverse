/// @brief CUDA LINCS construction and one-step projection.
#include <gtest/gtest.h>

#include "cuda/dynamics/md_parity_helpers.h"

TEST(FixLincs, ConstructorRejectsNonpositiveOrder) {
    EXPECT_THROW(ATV::cuda::md::FixLincs(1., 1.e-4, 500, 0),
                 std::invalid_argument);
}

TEST(FixLincs, LaunchMatchesCpuAfterOneMdStep) {
    atv_test::dynamics::expect_one_step_matches_cpu("LincsXH");
}

namespace {
using namespace ATV;

// A zigzag chain spans multiple blocks. The short, collinear case starts
// at rest with a stretched end bond, so the initial reaction is exactly zero.
template <class Driver, class Neighbor, class Pair, class Verlet, class Fix>
double project_cluster(int n, bool star) {
    cpu::Frame f(n);
    f.box = cpu::Box::cubic(32.);
    const bool stretched = n == 3;
    constexpr double dt = .25;
    for (int i = 0; i < n; ++i) {
        f.span(kAtom_tag)[i] = i + 1;
        f.span(kAtom_type)[i] = 0;
        f.span(kAtom_mass)[i] = 1;
        f.span(kAtom_x)[i] = stretched ? 2. + i + (i ? .4 : 0.) : 2. + i / 16.;
        f.span(kAtom_y)[i] = 4. + (stretched ? 0. : (i % 2) / 16.);
        f.span(kAtom_z)[i] = 4.;
        // Stretch only the first edge along its axis. Its neighbour is
        // perpendicular, so the projection cancels this drift exactly.
        const double velocity =
            stretched || i > 1 ? 0. : (i ? .03125 : -.03125);
        f.span(kAtom_vx)[i] = f.span(kAtom_vy)[i] = velocity;
        f.span(kAtom_vz)[i] = 0.;
    }
    if (star) {
        // A heavy centre keeps the expansion weakly coupled even when
        // the central endpoint spans several reduction tiles.
        f.span(kAtom_mass)[0] = 4096.;
        for (int i = 0; i < n; ++i) {
            double phi = 2.399963229728653 * i;
            double z = i ? (2. * i - n) / (n - 1) : 0.;
            double r = i ? std::sqrt(1. - z * z) : 0.;
            double x = r * std::cos(phi), y = r * std::sin(phi);
            f.span(kAtom_x)[i] = 8. + 4. * x;
            f.span(kAtom_y)[i] = 8. + 4. * y;
            f.span(kAtom_z)[i] = 8. + 4. * z;
            f.span(kAtom_vx)[i] = x / 8.;
            f.span(kAtom_vy)[i] = y / 8.;
            f.span(kAtom_vz)[i] = z / 8.;
        }
    }
    f.clear_tag_index();
    f.rebuild_tag_index(0, n);
    for (int i = 1; i < n; ++i)
        f.add_bond(star ? 1 : i, i + 1, 0);
    f.build_special_list();
    Fix fix{dt, ATV::cuda::md::FixLincs::default_tolerance(),
            stretched ? 1 : 500, 1};
    fix.constrain_bond(0, star ? 4. : stretched ? 1. : std::sqrt(2.) / 16.);
    Driver sim;
    sim.set_units("lj");
    sim.set_neighbor(Neighbor{2.5, .3});
    sim.set_evaluator(Pair{0., 1., 2.5});
    sim.set_integrator(Verlet{dt});
    sim.set_observer(std::move(fix));
    sim.set_thermo(1, {"pe", "press"});
    sim.build();
    EXPECT_EQ(sim.run(f, 1), 1);
    return f.meta.get(kStress)[0];
}
constexpr auto cpu_cluster =
    project_cluster<cpu::md::MD, cpu::md::NeighborList<>, cpu::PairLJCut,
                    cpu::md::VelocityVerlet, cpu::md::FixLincs>;
constexpr auto gpu_cluster =
    project_cluster<ATV::cuda::md::MD, ATV::cuda::NeighborList,
                    ATV::cuda::PairLJCut, ATV::cuda::md::VelocityVerlet,
                    ATV::cuda::md::FixLincs>;
} // namespace

TEST(FixLincs, LaunchProjectsConnectedChainAcrossBlocks) {
    const double expected = cpu_cluster(300, false);
    ASSERT_LT(expected, 0.);
    EXPECT_NEAR(gpu_cluster(300, false), expected,
                -expected * (sizeof(ATV::cuda::mixed_t) == 4 ? .002 : 1.e-9));
}

TEST(FixLincs, LaunchGathersHighDegreeEndpointAcrossBlocks) {
    const double expected = cpu_cluster(301, true);
    ASSERT_LT(expected, 0.);
    EXPECT_NEAR(gpu_cluster(301, true), expected,
                -expected * (sizeof(ATV::cuda::mixed_t) == 4 ? .002 : 1.e-9));
}

TEST(FixLincs, LaunchRaisesConstraintFaultOnPositionExhaustion) {
    for (auto run : {cpu_cluster, gpu_cluster}) {
        try {
            run(3, false);
            FAIL() << "One order-one correction converged a stretched chain";
        } catch (const std::runtime_error& e) {
            EXPECT_NE(std::string(e.what()).find(
                          run == cpu_cluster ? "position stage" : "constraint"),
                      std::string::npos)
                << e.what();
        }
    }
}
