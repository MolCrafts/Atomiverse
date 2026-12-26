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
double project_chain(int n) {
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
    f.clear_tag_index();
    f.rebuild_tag_index(0, n);
    for (int i = 1; i < n; ++i)
        f.add_bond(i, i + 1, 0);
    f.build_special_list();
    Fix fix{dt, ATV::cuda::md::FixLincs::default_tolerance(),
            stretched ? 1 : 500, 1};
    fix.constrain_bond(0, stretched ? 1. : std::sqrt(2.) / 16.);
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
constexpr auto cpu_chain =
    project_chain<cpu::md::MD, cpu::md::NeighborList<>, cpu::PairLJCut,
                  cpu::md::VelocityVerlet, cpu::md::FixLincs>;
constexpr auto gpu_chain =
    project_chain<ATV::cuda::md::MD, ATV::cuda::NeighborList,
                  ATV::cuda::PairLJCut, ATV::cuda::md::VelocityVerlet,
                  ATV::cuda::md::FixLincs>;
} // namespace

TEST(FixLincs, LaunchProjectsConnectedChainAcrossBlocks) {
    const double expected = cpu_chain(300);
    ASSERT_LT(expected, 0.);
    EXPECT_NEAR(gpu_chain(300), expected,
                -expected * (sizeof(ATV::cuda::mixed_t) == 4 ? .002 : 1.e-9));
}

TEST(FixLincs, LaunchRaisesConstraintFaultOnPositionExhaustion) {
    for (auto run : {cpu_chain, gpu_chain}) {
        try {
            run(3);
            FAIL() << "One order-one correction converged a stretched chain";
        } catch (const std::runtime_error& e) {
            EXPECT_NE(std::string(e.what()).find(
                          run == cpu_chain ? "position stage" : "constraint"),
                      std::string::npos)
                << e.what();
        }
    }
}
