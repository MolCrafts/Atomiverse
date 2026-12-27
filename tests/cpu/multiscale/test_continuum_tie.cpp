/// @file tests/cpu/multiscale/test_continuum_tie.cpp
/// @brief Unit tests of `cpu::ContinuumTie` and `cpu::add_ties`
///        (cpu/multiscale/continuum_tie.h): forces against the gradient of the
///        energy, balance, and refused input.

#include <gtest/gtest.h>

#include <array>
#include <stdexcept>

#include "solid_helpers.h"

using namespace ATV;
using namespace solid_test;
using cpu::ContinuumTie;

namespace {

constexpr double kSpring = 3;

double energy(ContinuumTie& tie, cpu::Context& context, cpu::Frame& frame) {
    launch(tie, context, frame, Phase::force);
    return tie.last_energy();
}

/// -dU/dq by a central difference; exact but for rounding, U is quadratic.
template <typename Real>
double slope(ContinuumTie& tie, cpu::Context& context, cpu::Frame& frame,
             Real& q) {
    constexpr double h = 1e-4;
    const Real start = q;
    q = start + h;
    const double up = energy(tie, context, frame);
    q = start - h;
    const double down = energy(tie, context, frame);
    q = start;
    return -(up - down) / (2 * h);
}

const ColKey<StorageReal> kPosition[3] = {kAtom_x, kAtom_y, kAtom_z};
const ColKey<AccReal> kForce[3] = {kAtom_fx, kAtom_fy, kAtom_fz};

} // namespace

TEST(ContinuumTie, ConstructorRejectsNonPositiveStiffness) {
    EXPECT_THROW(ContinuumTie(0), std::invalid_argument);
}

TEST(ContinuumTie, LaunchTiesEachAtomToItsOwnPoint) {
    // The rows run against the tags, and every atom starts at its point.
    auto frame = cube_with_atoms();
    for (const auto& unknown : cpu::fem::Elasticity::kUnknowns)
        for (int n = 0; n < frame.block("nodes").rows(); ++n)
            frame.span(unknown.value)[n] = 0;
    frame.span(kAtom_x)[0] -= 0.03;
    frame.span(kAtom_y)[1] += 0.05;
    ContinuumTie tie(kSpring);
    cpu::Context context;
    tie.build({context, frame});
    EXPECT_NEAR(energy(tie, context, frame), 0, 1e-28);
}

TEST(ContinuumTie, LaunchForcesAreMinusEnergyGradient) {
    auto frame = cube_with_atoms();
    ContinuumTie tie(kSpring);
    cpu::Context context;
    tie.build({context, frame});
    launch(tie, context, frame, Phase::force);
    cpu::Frame at_start = frame;
    for (int d = 0; d < 3; ++d) {
        for (int i = 0; i < 2; ++i)
            EXPECT_NEAR(at_start.span(kForce[d])[i],
                        slope(tie, context, frame, frame.span(kPosition[d])[i]),
                        1e-9);
        const auto u = frame.span(cpu::fem::Elasticity::kUnknowns[d].value);
        for (int n = 0; n < frame.block("nodes").rows(); ++n)
            EXPECT_NEAR(at_start.span(cpu::kNodeTieForce[d])[n],
                        slope(tie, context, frame, u[n]), 1e-9);
    }
}

TEST(ContinuumTie, LaunchStressIsMinusTheStrainDerivative) {
    // The box, the atoms and the nodes are strained together.
    const auto start = cube_with_atoms();
    ContinuumTie tie(kSpring);
    cpu::Context context;
    auto frame = start;
    tie.build({context, frame});
    launch(tie, context, frame, Phase::force);
    const auto stress = frame.meta.get(kStress);
    const auto strained = [&](int k, double size) {
        auto moved = start;
        const Mat3 map = strain(k, size);
        moved.box.set_cell(map * start.box.cell());
        for (int i = 0; i < 2; ++i) {
            const Vec3 at =
                map
                * Vec3(start.span(kAtom_x)[i], start.span(kAtom_y)[i],
                       start.span(kAtom_z)[i]);
            for (int d = 0; d < 3; ++d)
                moved.span(kPosition[d])[i] = at[d];
        }
        for (int n = 0; n < start.block("nodes").rows(); ++n) {
            Vec3 at;
            for (int d = 0; d < 3; ++d)
                at[d] =
                    start.span(cpu::fem::kNodePosition[d])[n]
                    + start.span(cpu::fem::Elasticity::kUnknowns[d].value)[n];
            at = map * at;
            for (int d = 0; d < 3; ++d)
                moved.span(cpu::fem::Elasticity::kUnknowns[d].value)[n] =
                    at[d] - start.span(cpu::fem::kNodePosition[d])[n];
        }
        return energy(tie, context, moved);
    };
    constexpr double h = 1e-4;
    for (int k = 0; k < 6; ++k)
        EXPECT_NEAR(stress[k], -(strained(k, h) - strained(k, -h)) / (2 * h),
                    1e-9)
            << k;
}

TEST(ContinuumTie, LaunchBalancesForceAndTorque) {
    auto frame = cube_with_atoms();
    ContinuumTie tie(kSpring);
    cpu::Context context;
    tie.build({context, frame});
    launch(tie, context, frame, Phase::force);
    launch(tie, context, frame, Phase::force); // forces do not pile up
    Vec3 on_nodes, on_atoms, torque;
    for (int n = 0; n < frame.block("nodes").rows(); ++n) {
        Vec3 at, f;
        for (int d = 0; d < 3; ++d) {
            at[d] = frame.span(cpu::fem::kNodePosition[d])[n]
                    + frame.span(cpu::fem::Elasticity::kUnknowns[d].value)[n];
            f[d] = frame.span(cpu::kNodeTieForce[d])[n];
        }
        on_nodes = on_nodes + f;
        torque = torque + at.cross(f);
    }
    for (int i = 0; i < 2; ++i) {
        // The driver zeroes the forces on the atoms between evaluations.
        Vec3 at, f;
        for (int d = 0; d < 3; ++d) {
            at[d] = frame.span(kPosition[d])[i];
            f[d] = frame.span(kForce[d])[i] / 2;
        }
        on_atoms = on_atoms + f;
        torque = torque + at.cross(f);
    }
    EXPECT_GT(on_atoms.norm(), 0.1);
    EXPECT_LT((on_nodes + on_atoms).norm(), 1e-13);
    EXPECT_LT(torque.norm(), 1e-13);
}

TEST(ContinuumTie, LaunchUsesWeightsThatNoElementGave) {
    // Two thirds of node 1 (x = 2) and a third of node 0 (x = 0), padded with
    // a node of weight zero. No elements are needed.
    auto frame = bar_with_atom();
    frame.blocks.erase("elements");
    auto& ties = frame.block("ties");
    ties.erase("nodes");
    ties.erase("weights");
    ties.insert("nodes", {.dtype = ColDType::Int, .cols = 3});
    ties.insert("weights", {.dtype = ColDType::Acc, .cols = 3});
    frame.span(cpu::kTieNodes)(0, 0) = 1;
    frame.span(cpu::kTieWeights)(0, 0) = 2.0 / 3;
    frame.span(cpu::kTieWeights)(0, 1) = 1.0 / 3;
    frame.span(kAtom_x)[0] = 1;
    ContinuumTie tie(kSpring);
    cpu::Context context;
    tie.build({context, frame});
    EXPECT_NEAR(energy(tie, context, frame), 0.5 * 3 / 9.0, 1e-15);
    EXPECT_NEAR(frame.span(kAtom_fx)[0], 1, 1e-15);
    EXPECT_NEAR(frame.span(cpu::kNodeTieForce[0])[0], -1.0 / 3, 1e-15);
    EXPECT_NEAR(frame.span(cpu::kNodeTieForce[0])[1], -2.0 / 3, 1e-15);
}

TEST(ContinuumTie, LaunchTakesMissingDisplacementsAsZero) {
    auto frame = bar_with_atom(); // the nodes have `ux` alone
    frame.span(kAtom_x)[0] = 0.1;
    frame.span(kAtom_y)[0] = 0.2;
    ContinuumTie tie(kSpring);
    cpu::Context context;
    tie.build({context, frame});
    EXPECT_NEAR(energy(tie, context, frame), 0.5 * 3 * (0.01 + 0.04), 1e-15);
    EXPECT_NEAR(frame.span(kAtom_fy)[0], -0.6, 1e-15);
    EXPECT_NEAR(frame.span(cpu::kNodeTieForce[0])[0], 0.3, 1e-15);
    EXPECT_EQ(frame.span(cpu::kNodeTieForce[1])[0], 0);
}

TEST(ContinuumTie, LaunchSeesTheNearestImageOfAnAtom) {
    auto frame = bar_with_atom();
    frame.span(kAtom_x)[0] = 50 - 0.1;
    ContinuumTie tie(kSpring);
    cpu::Context context;
    tie.build({context, frame});
    EXPECT_NEAR(energy(tie, context, frame), 0.5 * 3 * 0.01, 1e-13);
}

TEST(ContinuumTie, BuildRejectsUnusableTies) {
    ContinuumTie tie(kSpring);
    auto frame = bar_with_atom();
    frame.span(cpu::kTieAtom)[0] = 7;
    expect_rejects<std::invalid_argument>("names atom 7", tie, frame);
    frame = bar_with_atom();
    frame.span(cpu::kTieNodes)(0, 1) = 2;
    expect_rejects<std::invalid_argument>("names node 2", tie, frame);
    frame = bar_with_atom();
    frame.span(cpu::kTieWeights)(0, 1) = 0.1;
    expect_rejects<std::invalid_argument>("instead of 1", tie, frame);
    frame.span(cpu::kTieWeights)(0, 1) = std::nan("");
    expect_rejects<std::invalid_argument>("instead of 1", tie, frame);
    frame.block("ties").set_rows(0);
    expect_rejects<std::invalid_argument>("is empty", tie, frame);
}

TEST(AddTies, WeighsOnlyTheElementAroundThePoint) {
    // Any element reproduces the point, by extrapolation; only the one around
    // it does so with weights between zero and one.
    const cpu::fem::LinearTetrahedron element;
    auto frame = fem_test::cube(element, cpu::fem::Elasticity::kUnknowns, 2);
    const std::array points{Vec3(0.9, 0.8, 0.7), Vec3(0.1, 0.6, 1)};
    const std::array<TagInt, 2> atoms{0, 1};
    cpu::add_ties(frame, element, atoms, points);
    for (int t = 0; t < 2; ++t) {
        Vec3 at;
        for (int a = 0; a < 4; ++a) {
            const double w = frame.span(cpu::kTieWeights)(t, a);
            EXPECT_GE(w, -1e-9);
            EXPECT_LE(w, 1 + 1e-9);
            for (int d = 0; d < 3; ++d)
                at[d] += w
                         * frame.span(cpu::fem::kNodePosition[d])[frame.span(
                             cpu::kTieNodes)(t, a)];
        }
        EXPECT_LT((at - points[t]).norm(), 1e-14);
    }
}

TEST(AddTies, RejectsUnusableInput) {
    const cpu::fem::LinearSegment element;
    const std::array<TagInt, 1> atom{0};
    auto frame = bar_with_atom();
    EXPECT_THROW(cpu::add_ties(frame, element, atom, std::array{Vec3{}}),
                 std::invalid_argument); // has ties already
    frame.blocks.erase("ties");
    EXPECT_THROW(cpu::add_ties(frame, element, atom, {}),
                 std::invalid_argument);
    EXPECT_THROW(
        cpu::add_ties(frame, element, atom, std::array{Vec3(-0.5, 0, 0)}),
        std::invalid_argument);
    // A refused call leaves no ties behind.
    EXPECT_NO_THROW(cpu::add_ties(frame, element, atom, std::array{Vec3{}}));
}
