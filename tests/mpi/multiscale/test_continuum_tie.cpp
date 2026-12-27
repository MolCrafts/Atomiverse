/// @file tests/mpi/multiscale/test_continuum_tie.cpp
/// @brief `cpu::ContinuumTie` and `cpu::ElasticSolid` under spatial
///        decomposition: every rank must carry the solid through the motion it
///        has in one piece.

#include <gtest/gtest.h>
#include <mpi.h>

#include <array>
#include <cmath>
#include <memory>
#include <vector>

#include "../../cpu/multiscale/solid_helpers.h"
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/nose_hoover_nh.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"

using namespace ATV;
using namespace solid_test;

namespace {

/// A solid cube across the middle of the box, where the ranks meet, with atoms
/// tied on both sides of the plane x = 12, so that some cross it.
cpu::Frame straddling_cube() {
    const cpu::fem::QuadraticTetrahedron element;
    auto frame = fem_test::cube(element, cpu::fem::Elasticity::kUnknowns, 1);
    for (int d = 0; d < 3; ++d)
        for (double& x :
             std::span(frame.span(cpu::fem::kNodePosition[d]).data(),
                       frame.block("nodes").rows()))
            x = 9 + 6 * x;
    std::vector<Vec3> at;
    for (int c = 0; c < 8; ++c)
        at.emplace_back(c & 1 ? 12.2 : 11.7, c & 2 ? 14.2 : 9.4,
                        c & 4 ? 14.4 : 9.6);
    add_tied_atoms(frame, element, at);
    frame.box = cpu::Box::cubic(24);
    for (int i = 0; i < 8; ++i) {
        frame.span(kAtom_type)[i] = 0;
        frame.span(kAtom_x)[i] += 0.02 * (i + 1); // off its point
        frame.span(kAtom_vx)[i] = 0.5 - 0.1 * i;
        frame.span(kAtom_vz)[i] = 0.2 * i;
    }
    return frame;
}

struct Outcome {
    std::vector<double> nodes; ///< displacements and velocities
    double energy = 0, uptake = 0;
    double edge = 0; ///< of the box
    int crossed = 0; ///< owned atoms that ended beyond x = 12
    std::array<double, 6> stress{};
};

/// Run on the ranks of MPI_COMM_WORLD, or on this rank alone.
Outcome outcome(bool alone, int steps, bool barostat = false) {
    auto frame = straddling_cube();
    cpu::ElasticSolid solid(0.05);
    solid.set_element(std::make_shared<cpu::fem::QuadraticTetrahedron>());
    solid.set_weak_form(std::make_shared<cpu::fem::Elasticity>(4, 0.25));
    cpu::ContinuumTie tie(3);
    cpu::md::MD sim;
    if (alone)
        sim.set_serial_on_replica();
    sim.set_units("lj");
    sim.set_neighbor(cpu::md::NeighborList<>{3, 0.5});
    sim.set_evaluator(cpu::PairLJCut{{0.0}, {1.0}, 3});
    if (barostat)
        sim.set_integrator(cpu::md::NoseHooverNH{/*T=*/0.5, /*tau_T=*/1,
                                                 /*P=*/0.01,
                                                 /*tau_P=*/5, /*dt=*/0.02});
    else
        sim.set_integrator(cpu::md::VelocityVerlet{0.02});
    sim.set_observer_ref(solid);
    sim.set_observer_ref(tie);
    sim.build();
    sim.run(frame, steps);
    Outcome out;
    for (int d = 0; d < 3; ++d)
        for (int n = 0; n < frame.block("nodes").rows(); ++n) {
            out.nodes.push_back(
                frame.span(cpu::fem::Elasticity::kUnknowns[d].value)[n]);
            out.nodes.push_back(frame.span(cpu::kNodeVelocity[d])[n]);
        }
    // Tags run against the rows, so the odd ones started below the plane.
    for (int i = 0; i < frame.nlocal(); ++i)
        out.crossed += (frame.span(kAtom_x)[i] > 12)
                       == (frame.span(kAtom_tag)[i] % 2 == 1);
    out.edge = frame.box.cell()(0, 0);
    out.energy = frame.meta.get(kEnergy);
    out.uptake = tie.last_energy();
    for (int k = 0; k < 6; ++k)
        out.stress[k] = frame.meta.get(kStress)[k];
    return out;
}

void expect_same(const Outcome& got, const Outcome& want) {
    for (std::size_t i = 0; i < want.nodes.size(); ++i)
        EXPECT_NEAR(got.nodes[i], want.nodes[i], 1e-12) << i;
    EXPECT_NEAR(got.edge, want.edge, 1e-11);
    EXPECT_NEAR(got.energy, want.energy, 1e-11);
    EXPECT_NEAR(got.uptake, want.uptake, 1e-11);
    for (int k = 0; k < 6; ++k)
        EXPECT_NEAR(got.stress[k], want.stress[k], 1e-10) << k;
}

} // namespace

TEST(ContinuumTieMpi, LaunchGivesTheForcesOfOneRank) {
    const auto want = outcome(true, 0);
    EXPECT_GT(want.uptake, 0.01);
    expect_same(outcome(false, 0), want);
}

TEST(ContinuumTieMpi, LaunchCarriesTheSolidAsOnOneRank) {
    const auto want = outcome(true, 200);
    EXPECT_GT(want.uptake, 0.01);
    EXPECT_GT(want.crossed, 0); // tied atoms changed ranks
    expect_same(outcome(false, 200), want);
}

TEST(ContinuumTieMpi, LaunchFollowsABarostatAsOnOneRank) {
    const auto want = outcome(true, 100, true);
    EXPECT_GT(std::abs(want.edge - 24), 0.01);
    expect_same(outcome(false, 100, true), want);
}

TEST(ContinuumTieMpi, BuildRejectsAnAtomThatNoRankHas) {
    auto frame = straddling_cube();
    frame.span(cpu::kTieAtom)[2] = 99;
    cpu::ContinuumTie tie(3);
    cpu::md::MD sim;
    sim.set_units("lj");
    sim.set_neighbor(cpu::md::NeighborList<>{3, 0.5});
    sim.set_evaluator(cpu::PairLJCut{{0.0}, {1.0}, 3});
    sim.set_integrator(cpu::md::VelocityVerlet{0.02});
    sim.set_observer_ref(tie);
    sim.build();
    EXPECT_THROW(sim.run(frame, 0), std::invalid_argument);
}
