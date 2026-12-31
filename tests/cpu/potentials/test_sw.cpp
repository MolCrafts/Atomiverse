/// @file tests/cpu/potentials/test_sw.cpp
/// @brief Unit tests of cpu/potentials/sw.h: `cpu::SWPotential` (lookup, the
///        two-body and angular terms) and `cpu::StillingerWeber` (requests,
///        thread buffers and triclinic self-images).

#include <array>
#include <cmath>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include "../neighbor/periodic_neighbor_fixture.h"
#include <gtest/gtest.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#include "atomiverse/core/mat3.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/sw.h"

using namespace ATV;

namespace
{

/// Diamond-cubic silicon, optionally distorted — several call sites below.
cpu::Frame silicon(double a0, int n_cell, double jitter)
{
    const double b[8][3] = {{0, 0, 0},     {0.25, 0.25, 0.25}, {0.5, 0.5, 0}, {0.75, 0.75, 0.25},
                            {0.5, 0, 0.5}, {0.75, 0.25, 0.75}, {0, 0.5, 0.5}, {0.25, 0.75, 0.75}};
    const int n = 8 * n_cell * n_cell * n_cell;
    cpu::Frame f(n);
    int idx = 0;
    for (int ix = 0; ix < n_cell; ++ix)
    {
        for (int iy = 0; iy < n_cell; ++iy)
        {
            for (int iz = 0; iz < n_cell; ++iz)
            {
                for (const auto& k : b)
                {
                    const double j = jitter * std::sin(static_cast<double>(11 * idx + 5));
                    f.span(ATV::kAtom_x)[idx] = (static_cast<double>(ix) + k[0]) * a0 + j;
                    f.span(ATV::kAtom_y)[idx] = (static_cast<double>(iy) + k[1]) * a0 - 0.6 * j;
                    f.span(ATV::kAtom_z)[idx] = (static_cast<double>(iz) + k[2]) * a0 + 0.4 * j;
                    f.span(ATV::kAtom_mass)[idx] = 28.0855;
                    f.span(ATV::kAtom_type)[idx] = 14;
                    ++idx;
                }
            }
        }
    }
    f.box = ATV::cpu::Box::cubic(a0 * n_cell);
    return f;
}

} // namespace

TEST(SWPotential, ConstructorThrowsOnUnsupportedElementOrParameterization)
{
    EXPECT_NO_THROW(cpu::SWPotential(molrs::Element::Si, "stillinger-weber"));
    EXPECT_THROW(cpu::SWPotential(molrs::Element::Si, "nope"), std::out_of_range);
    EXPECT_THROW(cpu::SWPotential(molrs::Element::Cu, "stillinger-weber"), std::out_of_range);
}

/// Both terms vanish identically at the cutoff a*sigma — SW has no discontinuity
/// to shift away, unlike a power-law potential.
TEST(SWPotential, Phi2AndGVanishAtCutoff)
{
    const cpu::SWPotential p(molrs::Element::Si, "stillinger-weber");
    const double rc = p.cutoff();
    EXPECT_NEAR(rc, 1.80 * 2.0951, 1e-12);
    EXPECT_EQ(p.phi2(rc), 0.0);
    EXPECT_EQ(p.dphi2(rc), 0.0);
    EXPECT_EQ(p.g(rc), 0.0);
    // Approaching from inside, the exponential drives them smoothly to zero.
    EXPECT_LT(std::fabs(p.phi2(rc - 1e-3)), 1e-6);
    EXPECT_LT(std::fabs(p.g(rc - 1e-3)), 1e-6);
}

TEST(SWPotential, Dphi2AndDgMatchFiniteDifference)
{
    const cpu::SWPotential p(molrs::Element::Si, "stillinger-weber");
    const double h = 1e-7;
    for (double r : {2.0, 2.35, 2.8, 3.2, 3.6})
    {
        const double fd = (p.phi2(r + h) - p.phi2(r - h)) / (2 * h);
        EXPECT_NEAR(p.dphi2(r), fd, 1e-5 * std::fabs(fd) + 1e-7) << "r=" << r;
        const double gfd = (p.g(r + h) - p.g(r - h)) / (2 * h);
        EXPECT_NEAR(p.dg(r), gfd, 1e-5 * std::fabs(gfd) + 1e-9) << "r=" << r;
    }
}

/// The angular term is minimized at the tetrahedral angle — this is the physics
/// SW was built to encode, and it is what makes silicon prefer the diamond
/// structure over a close-packed one.
TEST(SWPotential, CosTheta0IsTetrahedral)
{
    const cpu::SWPotential p(molrs::Element::Si, "stillinger-weber");
    const double cos0 = p.cos_theta0();
    EXPECT_EQ(cos0, -0.333333333333); // LAMMPS 22 Jul 2025 Si.sw
    EXPECT_NEAR(cos0, -1.0 / 3.0, 1e-12);
    const double theta0 = std::acos(cos0) * 180.0 / M_PI;
    EXPECT_NEAR(theta0, 109.47, 0.01); // the tetrahedral angle

    // (cos(theta) - cos0)^2 is zero at theta0 and positive on either side.
    auto ang = [&](double deg) {
        const double c = std::cos(deg * M_PI / 180.0);
        return (c - cos0) * (c - cos0);
    };
    EXPECT_NEAR(ang(109.47), 0.0, 1e-6);
    EXPECT_GT(ang(90.0), 1e-3);
    EXPECT_GT(ang(120.0), 1e-3);
}

TEST(StillingerWeber, LaunchHonoursRequestsWithFullListPairOwnership)
{
    const cpu::SWPotential p{molrs::Element::Si, "stillinger-weber"};
    constexpr double r = 2.35;
    constexpr double h = 1e-6;
    const double derivative = (p.phi2(r + h) - p.phi2(r - h)) / (2 * h);
    const TagInt top = std::numeric_limits<TagInt>::max();
    // Exercise both parity branches, both tag orders, and tags whose sum
    // would overflow. A two-atom full list has no angular contribution.
    for (const auto tags : {std::array<TagInt, 2>{top - 1, top}, std::array<TagInt, 2>{top, top - 1},
                            std::array<TagInt, 2>{top - 2, top}, std::array<TagInt, 2>{top, top - 2}})
    {
        for (bool forces : {false, true})
        {
            for (bool stress : {false, true})
            {
                SCOPED_TRACE(::testing::Message()
                             << "tags=" << tags[0] << ',' << tags[1] << " forces=" << forces << " stress=" << stress);
                cpu::Frame frame(2);
                frame.box = cpu::Box::cubic(20.0);
                frame.span(kAtom_x)[0] = 1.0;
                frame.span(kAtom_x)[1] = 1.0 + r;
                for (int i = 0; i < 2; ++i)
                {
                    frame.span(kAtom_tag)[i] = tags[i];
                    frame.span(kAtom_fx)[i] = 7.0;
                    frame.span(kAtom_fy)[i] = 8.0;
                    frame.span(kAtom_fz)[i] = 9.0;
                }
                for (int d = 0; d < 6; ++d)
                    frame.meta.get(kStress)[d] = 10.0 + d;
                ATV::test::PeriodicNeighborFixture fixture(frame, p.cutoff() + 0.3);
                auto& context = fixture.context;
                context.units = units::from_style("metal");
                cpu::NeighborList<> neighbors{p.cutoff(), 0.3, 1, 0, true};
                neighbors.configure_lists(false, true);
                neighbors.build({context, frame});
                neighbors.launch({context, frame, 0, 0});
                cpu::StillingerWeber potential{p};
                potential.build({context, frame});
                potential.launch({context, frame, 0, 0, forces, stress});
                EXPECT_NEAR(frame.meta.get(kEnergy), p.phi2(r), 1e-12);
                EXPECT_NEAR(frame.span(kAtom_fx)[0], 7.0 + (forces ? derivative : 0.0), 1e-8);
                EXPECT_NEAR(frame.span(kAtom_fx)[1], 7.0 - (forces ? derivative : 0.0), 1e-8);
                for (int i = 0; i < 2; ++i)
                {
                    EXPECT_DOUBLE_EQ(frame.span(kAtom_fy)[i], 8.0);
                    EXPECT_DOUBLE_EQ(frame.span(kAtom_fz)[i], 9.0);
                }
                EXPECT_NEAR(frame.meta.get(kStress)[0], 10.0 - (stress ? r * derivative : 0.0), 1e-8);
                for (int d = 1; d < 6; ++d)
                    EXPECT_DOUBLE_EQ(frame.meta.get(kStress)[d], 10.0 + d);
                potential.destroy({context, frame});
                neighbors.destroy({context, frame});
            }
        }
    }
}

#ifdef _OPENMP
TEST(StillingerWeber, LaunchInSerializedNestedTeamDoesNotReuseStaleThreadBuffers)
{
    const int previous_threads = omp_get_max_threads();
    const int previous_dynamic = omp_get_dynamic();
    const int previous_levels = omp_get_max_active_levels();
    omp_set_dynamic(0);
    omp_set_num_threads(4);
    omp_set_max_active_levels(1);
    cpu::Frame frame = silicon(5.431, 2, 0.15);
    const double cutoff = 3.77118;
    ATV::test::PeriodicNeighborFixture fixture(frame, cutoff + 0.3);
    auto& context = fixture.context;
    context.units = units::from_style("metal");
    cpu::NeighborList<> neighbors{cutoff, 0.3, 1, 0, true};
    neighbors.configure_lists(false, true);
    neighbors.build({context, frame});
    neighbors.launch({context, frame, 0, 0});
    auto potential = cpu::StillingerWeber{cpu::SWPotential{molrs::Element::Si, "stillinger-weber"}};
    potential.build({context, frame});
    potential.launch({context, frame, 0, 0, true, true});
    // Direct launches outside a slot walk land the shared
    // per-thread accumulators themselves, as the Runtime does.
    context.md.chunk_forces->flush();
    context.md.comm->reverse_comm({context, frame, 0, 0});
    const cpu::Frame expected = frame;
    for (const auto column : {kAtom_fx, kAtom_fy, kAtom_fz})
        std::fill_n(frame.span(column).data(), frame.n_total(), 0.0);
    frame.meta.get(kEnergy) = frame.meta.get(kEnergyPair) = 0.0;
    for (int d = 0; d < 6; ++d)
        frame.meta.get(kStress)[d] = 0.0;
#pragma omp parallel num_threads(2)
    {
#pragma omp single
        // NOLINTNEXTLINE(openmp-exception-escape): an exception here has to end the test program
        {
            potential.launch({context, frame, 0, 0, true, true});
            // Direct launches outside a slot walk land the shared
            // per-thread accumulators themselves, as the Runtime does.
            context.md.chunk_forces->flush();
            context.md.comm->reverse_comm({context, frame, 0, 0});
        }
    }
    EXPECT_NEAR(frame.meta.get(kEnergy), expected.meta.get(kEnergy), 1e-10);
    for (const auto column : {kAtom_fx, kAtom_fy, kAtom_fz})
    {
        for (int i = 0; i < frame.nlocal(); ++i)
            EXPECT_NEAR(frame.span(column)[i], expected.span(column)[i], 1e-10);
    }
    for (int d = 0; d < 6; ++d)
        EXPECT_NEAR(frame.meta.get(kStress)[d], expected.meta.get(kStress)[d], 1e-9);
    const cpu::Frame before_energy = frame;
    frame.meta.get(kEnergy) = frame.meta.get(kEnergyPair) = 0.0;
    potential.launch({context, frame, 0, 0, false, false});
    // Direct launches outside a slot walk land the shared
    // per-thread accumulators themselves, as the Runtime does.
    context.md.chunk_forces->flush();
    EXPECT_NEAR(frame.meta.get(kEnergy), expected.meta.get(kEnergy), 1e-10);
    for (const auto column : {kAtom_fx, kAtom_fy, kAtom_fz})
    {
        for (int i = 0; i < frame.nlocal(); ++i)
            EXPECT_DOUBLE_EQ(frame.span(column)[i], before_energy.span(column)[i]);
    }
    for (int d = 0; d < 6; ++d)
        EXPECT_DOUBLE_EQ(frame.meta.get(kStress)[d], before_energy.meta.get(kStress)[d]);
    // The angular derivatives are also needed for stress-only requests, while
    // force-only requests must preserve an already populated stress tensor.
    for (bool forces : {false, true})
    {
        frame = before_energy;
        frame.meta.get(kEnergy) = frame.meta.get(kEnergyPair) = 0.0;
        if (forces)
        {
            for (const auto column : {kAtom_fx, kAtom_fy, kAtom_fz})
                std::fill_n(frame.span(column).data() + frame.nlocal(), frame.nghost(), 0.0);
        }
        potential.launch({context, frame, 0, 0, forces, !forces});
        context.md.chunk_forces->flush();
        if (forces)
            context.md.comm->reverse_comm({context, frame, 0, 0});
        EXPECT_NEAR(frame.meta.get(kEnergy), expected.meta.get(kEnergy), 1e-10);
        for (const auto column : {kAtom_fx, kAtom_fy, kAtom_fz})
        {
            for (int i = 0; i < frame.nlocal(); ++i)
            {
                EXPECT_NEAR(frame.span(column)[i],
                            before_energy.span(column)[i] + (forces ? expected.span(column)[i] : 0.0), 1e-10);
            }
        }
        for (int d = 0; d < 6; ++d)
        {
            EXPECT_NEAR(frame.meta.get(kStress)[d],
                        before_energy.meta.get(kStress)[d] + (forces ? 0.0 : expected.meta.get(kStress)[d]), 1e-9);
        }
    }
    potential.destroy({context, frame});
    neighbors.destroy({context, frame});
    omp_set_max_active_levels(previous_levels);
    omp_set_num_threads(previous_threads);
    omp_set_dynamic(previous_dynamic);
}
#endif

TEST(StillingerWeber, LaunchKeepsAngularLegsAndVirialOfTriclinicSelfImages)
{
    const cpu::SWPotential potential(molrs::Element::Si, "stillinger-weber");
    Mat3 cell = Mat3::diagonal(3.2, 3.3, 3.4);
    cell(0, 1) = 0.4;
    cell(1, 2) = 0.2;
    cell(2, 0) = 0.1;
    auto oracle = [&](const Mat3& matrix) {
        const cpu::Box box(matrix);
        std::vector<Vec3> legs;
        double energy = 0.0;
        for (int x = -2; x <= 2; ++x)
        {
            for (int y = -2; y <= 2; ++y)
            {
                for (int z = -2; z <= 2; ++z)
                {
                    if (x == 0 && y == 0 && z == 0)
                        continue;
                    const Vec3 leg =
                        box.to_cartesian(Vec3{static_cast<double>(x), static_cast<double>(y), static_cast<double>(z)});
                    if (leg.norm() >= potential.cutoff())
                        continue;
                    energy += 0.5 * potential.phi2(leg.norm());
                    legs.push_back(leg);
                }
            }
        }
        for (std::size_t j = 0; j < legs.size(); ++j)
        {
            for (std::size_t k = j + 1; k < legs.size(); ++k)
            {
                const double rj = legs[j].norm();
                const double rk = legs[k].norm();
                const double cosine = legs[j].dot(legs[k]) / (rj * rk);
                const double delta = cosine - potential.cos_theta0();
                energy += potential.lambda_eps() * potential.g(rj) * potential.g(rk) * delta * delta;
            }
        }
        return energy;
    };
    cpu::Frame frame(1);
    frame.box = cpu::Box(cell);
    const Vec3 position = frame.box.to_cartesian(Vec3{0.3, 0.4, 0.2});
    frame.span(kAtom_x)[0] = position[0];
    frame.span(kAtom_y)[0] = position[1];
    frame.span(kAtom_z)[0] = position[2];
    frame.span(kAtom_tag)[0] = 7;
    ATV::test::PeriodicNeighborFixture fixture(frame, potential.cutoff() + 0.2);
    auto& context = fixture.context;
    context.units = units::from_style("metal");
    cpu::CellList cells(potential.cutoff(), 0.2);
    cells.init_extended(frame, potential.cutoff() + 0.2, context.md.dd, frame.capacity());
    cells.build(frame);
    auto pairs = cells.build_full(frame);
    ASSERT_GT(pairs.total_pairs, 2);
    context.md.full_pair_list = &pairs;
    cpu::StillingerWeber sw(potential);
    sw.build({context, frame});
    sw.launch({context, frame, 0, 0, true, true});
    context.md.comm->reverse_comm({context, frame, 0, 0});
    EXPECT_NEAR(frame.meta.get(kEnergy), oracle(cell), 1e-11);
    EXPECT_NEAR(frame.span(kAtom_fx)[0], 0.0, 1e-11);
    EXPECT_NEAR(frame.span(kAtom_fy)[0], 0.0, 1e-11);
    EXPECT_NEAR(frame.span(kAtom_fz)[0], 0.0, 1e-11);
    constexpr int first[] = {0, 1, 2, 0, 0, 1};
    constexpr int second[] = {0, 1, 2, 1, 2, 2};
    constexpr double h = 1e-6;
    for (int k = 0; k < 6; ++k)
    {
        Mat3 plus = cell;
        Mat3 minus = cell;
        for (int col = 0; col < 3; ++col)
        {
            plus(first[k], col) += h * cell(second[k], col);
            minus(first[k], col) -= h * cell(second[k], col);
        }
        const double expected = -(oracle(plus) - oracle(minus)) / (2 * h);
        EXPECT_NEAR(frame.meta.get(kStress)[k], expected, 1e-6) << "component " << k;
    }
    sw.destroy({context, frame});
}

TEST(StillingerWeber, ConstructorSelectsBinaryCutoffAndSpeciesContract)
{
    cpu::StillingerWeber sw{"GaN"};
    EXPECT_DOUBLE_EQ(sw.neighbor_cutoff(), 3.36);
    EXPECT_EQ(sw.declare_ghosts().size(), 2u);
    EXPECT_THROW(cpu::StillingerWeber{"GaAs"}, std::out_of_range);
}

TEST(StillingerWeber, LaunchUsesDistinctGaAndNLegsAtBoundary)
{
    // The two neighbors are outside each other's cutoff. Only Ga at
    // (0.5,4,4) contributes an angle, with one leg crossing the x face.
    cpu::Frame frame(3);
    frame.box = cpu::Box::cubic(12);
    for (int i = 0; i < 3; ++i)
    {
        frame.span(kAtom_tag)[i] = i;
        frame.span(kAtom_atomic_number)[i] = i == 2 ? 7 : 31;
        frame.span(kAtom_x)[i] = i == 1 ? 9.9 : i == 2 ? 1.7 : .5;
        frame.span(kAtom_y)[i] = i == 2 ? 5.6 : 4;
        frame.span(kAtom_z)[i] = 4;
    }
    double angular = 0;
    for (bool full : {true, false})
    {
        cpu::Evaluate eval;
        eval.set_units("metal");
        cpu::StillingerWeber sw{"GaN", full};
        eval.set_neighbor(cpu::NeighborList<>{sw.neighbor_cutoff(), .3});
        eval.set_evaluator_ref(sw);
        eval.build();
        eval.run(frame);
        angular += (full ? 1 : -1) * frame.meta.get(kEnergy);
    }
    const double delta = -.6 + .333333333333;
    const double expected =
        32.5 * 1.6136914 * delta * delta * std::exp(1.2 * (2.1 / (2.6 - 3.36) + 1.695 / (2 - 3.051)));
    EXPECT_NEAR(angular, expected, 1e-13);
}

TEST(StillingerWeber, LaunchRejectsUnknownSpecies)
{
    cpu::Frame frame(1);
    frame.box = cpu::Box::cubic(12);
    frame.span(kAtom_atomic_number)[0] = 14;
    cpu::PairList empty;
    ATV::test::PeriodicNeighborFixture fixture(frame, 3.66);
    auto& ctx = fixture.context;
    ctx.units = units::from_style("metal");
    ctx.md.full_pair_list = &empty;
    cpu::StillingerWeber sw{"GaN"};
    EXPECT_THROW(sw.launch({ctx, frame, 0, 0}), std::invalid_argument);
}

TEST(StillingerWeber, LaunchCountsAnglesAcrossLongRowBatches)
{
    // Synthetic single-center CSR. Odd tags give every pair to its other
    // endpoint. Parallel legs all have the same known angular energy.
    constexpr int n = 131;
    cpu::Frame frame(n + 1);
    frame.box = cpu::Box::cubic(20);
    cpu::PairList pairs;
    pairs.inum = 1;
    pairs.ilist = {0};
    pairs.firstneigh = {0};
    pairs.numneigh = {n};
    for (int i = 0; i <= n; ++i)
    {
        frame.span(kAtom_tag)[i] = i ? 2 * i - 1 : 0;
        frame.span(kAtom_x)[i] = i ? 12 : 10;
        frame.span(kAtom_y)[i] = frame.span(kAtom_z)[i] = 10;
        if (i)
            pairs.neighbors.push_back(i);
    }
    cpu::SWPotential p{molrs::Element::Si, "stillinger-weber"};
    cpu::StillingerWeber sw{p};
    ATV::test::PeriodicNeighborFixture fixture(frame, 4, sw.declare_ghosts());
    auto& ctx = fixture.context;
    ctx.units = units::from_style("metal");
    ctx.md.full_pair_list = &pairs;
    sw.build({ctx, frame});
    sw.launch({ctx, frame, 0, 0, false, false});
    const double leg = p.g(2) * (1 - p.cos_theta0());
    const double expected = 0.5 * n * (n - 1) * p.lambda_eps() * leg * leg;
    EXPECT_NEAR(frame.meta.get(kEnergy), expected, 1e-12 * expected);

    // U = 2 eV. Every leg occurs in n-1 angles. At the pole only the
    // radial derivative remains, F_jx = -2 (n-1) g'(2) g(2).
    cpu::StillingerWeber::AngleTables tables;
    tables[{"Si", "Si", "Si"}] = {{0, 180}, {2, 2}, {0, 0}, 3, "spline", std::nullopt};
    cpu::StillingerWeber tabulated{p, true, tables};
    tabulated.build({ctx, frame});
    const double fj = -2 * (n - 1) * p.dg(2) * p.g(2);
    for (const bool force : {false, true})
    {
        frame.meta.get(kEnergy) = 0;
        frame.meta.get(kStress).fill(0);
        for (int i = 0; i <= n; ++i)
            frame.span(kAtom_fx)[i] = 0;
        tabulated.launch({ctx, frame, 0, 0, force, !force});
        EXPECT_NEAR(frame.meta.get(kEnergy), n * (n - 1) * p.g(2) * p.g(2), 1e-9);
        EXPECT_NEAR(frame.meta.get(kStress)[0], force ? 0 : 2 * n * fj, 1e-9);
        EXPECT_NEAR(frame.span(kAtom_fx)[0], force ? -n * fj : 0, 1e-9);
        for (int i = 1; i <= n; ++i)
            EXPECT_NEAR(frame.span(kAtom_fx)[i], force ? fj : 0, 1e-12);
    }
}

TEST(StillingerWeber, LaunchMatchesOrderedGaNAngleTables)
{
    // LAMMPS 22 Jul 2025 update 4, metal, pair_style sw/angle/table, Ga=A and N=B,
    // atom_modify sort 0 0, neighbor 0.3 nsq, newton on, run 0. Rows I J K have
    // (epsilon,sigma,a) = (1.2,2.1,1.6) AA, (1.2,1.3,1.8) BB or (2.17,1.695,1.8)
    // AB/BA, then 32.5 1.2 -0.333333333333 7.917 0.72 4 0 0 and the tables below.
    // pe, gather_atoms("f"), compute pressure NULL pair * vol / 1602176.5.
    struct Row
    {
        std::string mode; // "zero" has linear tables of zeros and leaves the pair term.
        std::array<int, 3> species;
        double energy;
        std::array<double, 9> force;
        std::array<double, 6> stress;
    };
    const std::vector<Row> rows{
        {"linear",
         {0, 0, 1},
         -2.2605354543009817,
         {-3.2940164437102974, 1.3692546806902064, -1.0033546535409326, 0.6128888470290432, 0.18952319462460016,
          0.07740871794242142, 2.681127596681254, -1.5587778753148067, 0.9259459355985112},
         {-3.6730194750993292, -1.564080492726493, -0.5717050449385929, 3.281737778044052, -1.5504416731781603,
          1.048789102750118}},
        {"linear",
         {0, 1, 0},
         -2.3544210810227044,
         {3.2430240905108785, 0.6479268440363553, 0.4968920688213933, -2.895990928901365, -0.8602366484084535,
          -0.3744472543526219, -0.3470331616095135, 0.21230980437209823, -0.12244481446877144},
         {-5.439569601715267, -0.31265449977545945, -0.02273607741519401, -2.199270099746134, -0.5598163273732788,
          -0.368142169868425}},
        {"spline",
         {0, 0, 1},
         -2.260698773036288,
         {-3.2941684801747395, 1.3693702336400395, -1.0034138407847446, 0.6125639301585527, 0.18954766019830321,
          0.0773369505276525, 2.681604550016187, -1.5589178938383428, 0.9260768902570922},
         {-3.6745841641969847, -1.5642162994204796, -0.5718082331220717, 3.2820481900173704, -1.5508346508675501,
          1.048885320310081}},
        {"spline",
         {0, 1, 0},
         -2.354865488869933,
         {3.2434087846294974, 0.6481204394553767, 0.4969222986574944, -2.897285541380127, -0.8602850143724675,
          -0.37469733493908874, -0.3461232432493706, 0.21216457491709084, -0.12222496371840563},
         {-5.443971636886932, -0.31284181814419654, -0.02294430365377409, -2.1991029937787996, -0.5607482204930362,
          -0.3680622818275039}},
        {"zero",
         {0, 0, 1},
         -2.2685393082322163,
         {-3.2982413150185956, 1.395377939681224, -1.010634843668476, 0.599786808446373, 0.17993604253391185,
          0.07711544680024783, 2.6984545065722227, -1.5753139822151359, 0.9335193968682282},
         {-3.732588539421227, -1.5879793939959832, -0.5766312433595981, 3.2921965564192157, -1.5650684459257014,
          1.0567836801018426}},
        {"zero",
         {0, 1, 0},
         -2.366988965940714,
         {3.258944131142493, 0.68537180193059, 0.4909037121268148, -2.928194186670021, -0.8784582560010061,
          -0.3764821097147164, -0.33074994447247197, 0.1930864540704161, -0.11442160241209837},
         {-5.537320394732971, -0.3448953308845839, -0.02842034407923044, -2.2019722776323825, -0.5789324659385225,
          -0.36075905972533723}},
    };
    const std::array<std::string, 2> labels{"Ga", "N"};
    const double position[3][3] = {{0.5, 6, 7}, {2.6, 6.63, 7.27}, {10.65, 7.08, 6.36}};
    for (const auto& row : rows)
    {
        // Every ordered triple has its own scale and grid, so a wrong row shows.
        cpu::StillingerWeber::AngleTables tables;
        for (int m = 0; m < 8; ++m)
        {
            const double scale = row.mode == "zero" ? 0 : m + 1;
            std::vector<double> energies{1.7, 0.91, 0.18, 0.44, 1.31};
            std::vector<double> torques{0, 0.023, 0.004, -0.012, 0};
            for (int k = 0; k < 5; ++k)
            {
                energies[k] *= scale;
                torques[k] *= scale;
            }
            const bool spline = row.mode == "spline";
            tables[{labels[m / 4], labels[m / 2 % 2], labels[m % 2]}] = {
                {0, 31, 88, 134, 180},
                energies,
                torques,
                12 + m,
                spline ? "spline" : "linear",
                spline ? std::optional(std::array{0.0006, 0.0004}) : std::nullopt};
        }
        for (const auto& order : {std::array{0, 1, 2}, std::array{2, 0, 1}})
        {
            SCOPED_TRACE(row.mode + " storage starts with " + std::to_string(order[0]));
            cpu::Frame frame(3);
            frame.box = cpu::Box::orthorhombic(12, 13, 14);
            for (int i = 0; i < 3; ++i)
            {
                const int atom = order[i];
                frame.span(kAtom_tag)[i] = atom + 1;
                frame.span(kAtom_type)[i] = row.species[atom];
                frame.span(kAtom_atomic_number)[i] = row.species[atom] ? 7 : 31;
                frame.span(kAtom_mass)[i] = 28.0855;
                frame.span(kAtom_x)[i] = position[atom][0];
                frame.span(kAtom_y)[i] = position[atom][1];
                frame.span(kAtom_z)[i] = position[atom][2];
            }
            cpu::StillingerWeber sw{"GaN", true, tables};
            cpu::Evaluate evaluate;
            evaluate.set_units("metal");
            evaluate.set_neighbor(cpu::NeighborList<>{sw.neighbor_cutoff(), 0.3});
            evaluate.set_evaluator_ref(sw);
            evaluate.build();
            evaluate.run(frame);
            EXPECT_NEAR(frame.meta.get(kEnergyPair), row.energy, 1e-8 * std::abs(row.energy));
            for (int i = 0; i < 3; ++i)
            {
                // The run sorts the atoms.
                const auto* want = &row.force[3 * (frame.span(kAtom_tag)[i] - 1)];
                EXPECT_NEAR(frame.span(kAtom_fx)[i], want[0], 1e-8 * std::abs(want[0]));
                EXPECT_NEAR(frame.span(kAtom_fy)[i], want[1], 1e-8 * std::abs(want[1]));
                EXPECT_NEAR(frame.span(kAtom_fz)[i], want[2], 1e-8 * std::abs(want[2]));
            }
            for (int k = 0; k < 6; ++k)
                EXPECT_NEAR(frame.meta.get(kStress)[k], row.stress[k], 1e-8 * std::abs(row.stress[k]));
        }
    }
}

TEST(StillingerWeber, BuildRejectsUnitsOtherThanMetal)
{
    cpu::Frame frame(0);
    cpu::Context context;
    context.units = units::from_style("real");
    cpu::StillingerWeber sw{"GaN"};
    EXPECT_THROW(sw.build({context, frame}), std::invalid_argument);
}
