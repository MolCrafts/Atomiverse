/// @file tests/cpu/potentials/test_eam.cpp
/// @brief Unit tests of `cpu::EAM` (cpu/potentials/eam.h), Sutton-Chen: the FD
///        force oracle, Newton's third law, the shared half neighbor list, the
///        cutoff validation, explicit image rows and thread-buffer reuse.
///        `cpu::EAMPotential` has its own test (test_eam_potential.cpp).
///
/// The FD oracle is the hard gate. Energy-only tests cannot see a force that is
/// the gradient of a DIFFERENT functional than the one the energy evaluates —
/// that exact bug hid in the GPW path for 17 commits. Every force this engine
/// grows gets differenced against its own energy.

#include <cmath>
#include <limits>
#include <vector>

#include "../neighbor/periodic_neighbor_fixture.h"
#include <gtest/gtest.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#include "atomiverse/core/mat3.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/eam.h"
#include "atomiverse/cpu/potentials/eam_potential.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"

#include "cpu/potentials/periodic_image_helpers.h"

using namespace ATV;

namespace pot_test = atv_test::potentials;

namespace {

/// Distorted fcc copper — several call sites below.
cpu::Frame copper(double a0, int n_cell, double jitter) {
    const int n = 4 * n_cell * n_cell * n_cell;
    cpu::Frame f(n);
    const double b[4][3] = {
        {0, 0, 0}, {0.5, 0.5, 0}, {0.5, 0, 0.5}, {0, 0.5, 0.5}};
    int idx = 0;
    for (int ix = 0; ix < n_cell; ++ix)
        for (int iy = 0; iy < n_cell; ++iy)
            for (int iz = 0; iz < n_cell; ++iz)
                for (int k = 0; k < 4; ++k) {
                    const double j = jitter * std::sin(double(13 * idx + 3));
                    f.span(ATV::kAtom_x)[idx] = (double(ix) + b[k][0]) * a0 + j;
                    f.span(ATV::kAtom_y)[idx] =
                        (double(iy) + b[k][1]) * a0 - 0.7 * j;
                    f.span(ATV::kAtom_z)[idx] =
                        (double(iz) + b[k][2]) * a0 + 0.3 * j;
                    f.span(ATV::kAtom_mass)[idx] = 63.546;
                    f.span(ATV::kAtom_type)[idx] = 29;
                    ++idx;
                }
    f.box = ATV::cpu::Box::cubic(a0 * n_cell);
    return f;
}

/// Single-point energy through the public Evaluate driver — called once per FD
/// displacement, i.e. many times.
double energy_of(cpu::Frame& f, double cutoff) {
    cpu::Evaluate eval;
    eval.set_neighbor(cpu::md::NeighborList<>{cutoff, 0.3, 1, 0, true});
    eval.on(evaluate::Phase::evaluate)
        .add(cpu::EAM{cpu::EAMPotential{molrs::Element::Cu, "sutton-chen"},
                      cutoff});
    eval.build();
    eval.run(f);
    return f.meta.get(ATV::kEnergy);
}

} // namespace

/// THE GATE: the analytic many-body force is the gradient of the energy the
/// component actually reports.
TEST(EAM, LaunchForceMatchesFiniteDifference) {
    const double cutoff = 7.0;
    cpu::Frame f = copper(3.61, 2, /*jitter=*/0.12); // 32 atoms, distorted
    const int n = f.nlocal();

    // Analytic forces.
    cpu::Evaluate eval;
    eval.set_neighbor(cpu::md::NeighborList<>{cutoff, 0.3, 1, 0, true});
    eval.on(evaluate::Phase::evaluate)
        .add(cpu::EAM{cpu::EAMPotential{molrs::Element::Cu, "sutton-chen"},
                      cutoff});
    eval.build();
    eval.run(f);

    std::vector<double> fx(n), fy(n), fz(n);
    for (int i = 0; i < n; ++i) {
        fx[i] = f.span(ATV::kAtom_fx)[i];
        fy[i] = f.span(ATV::kAtom_fy)[i];
        fz[i] = f.span(ATV::kAtom_fz)[i];
    }

    // Central-difference the energy for a handful of atoms (all 3N would be slow
    // and buys nothing — a sign or factor error shows up on the first atom).
    const double h = 1.0e-5;
    const double force_tol = 1.0e-6;
    double worst = 0.0;
    for (int i : {0, 5, 17, 31}) {
        for (int d = 0; d < 3; ++d) {
            auto coord = (d == 0)   ? f.span(ATV::kAtom_x)
                         : (d == 1) ? f.span(ATV::kAtom_y)
                                    : f.span(ATV::kAtom_z);
            const double x0 = coord[i];

            coord[i] = x0 + h;
            cpu::Frame plus = f;
            const double e_plus = energy_of(plus, cutoff);

            coord[i] = x0 - h;
            cpu::Frame minus = f;
            const double e_minus = energy_of(minus, cutoff);

            coord[i] = x0;

            const double f_fd = -(e_plus - e_minus) / (2 * h);
            const double f_an = (d == 0) ? fx[i] : (d == 1) ? fy[i] : fz[i];
            worst = std::max(worst, std::fabs(f_an - f_fd));
            EXPECT_NEAR(f_an, f_fd, force_tol)
                << "atom " << i << " dim " << d << ": analytic " << f_an
                << " vs FD " << f_fd;
        }
    }
    EXPECT_LT(worst, force_tol);
}

/// Newton's third law: the many-body forces still sum to zero.
TEST(EAM, LaunchForcesSumToZero) {
    const double cutoff = 7.0;
    cpu::Frame f = copper(3.61, 2, 0.12);
    cpu::Evaluate eval;
    eval.set_neighbor(cpu::md::NeighborList<>{cutoff, 0.3, 1, 0, true});
    eval.on(evaluate::Phase::evaluate)
        .add(cpu::EAM{cpu::EAMPotential{molrs::Element::Cu, "sutton-chen"},
                      cutoff});
    eval.build();
    eval.run(f);

    double sx = 0, sy = 0, sz = 0;
    for (int i = 0; i < f.nlocal(); ++i) {
        sx += f.span(ATV::kAtom_fx)[i];
        sy += f.span(ATV::kAtom_fy)[i];
        sz += f.span(ATV::kAtom_fz)[i];
    }
    EXPECT_NEAR(sx, 0.0, 1e-9);
    EXPECT_NEAR(sy, 0.0, 1e-9);
    EXPECT_NEAR(sz, 0.0, 1e-9);
}

TEST(EAM, BuildKeepsSharedHalfNeighborListForPairLJCut) {
    cpu::Frame frame(2);
    frame.box = cpu::Box::cubic(20.0);
    for (int i = 0; i < 2; ++i) {
        frame.span(kAtom_x)[i] = 1.0 + 3.0 * i;
        frame.span(kAtom_y)[i] = 1.0;
        frame.span(kAtom_z)[i] = 1.0;
        frame.span(kAtom_mass)[i] = 63.546;
        frame.span(kAtom_type)[i] = 29;
    }
    cpu::md::NeighborList<> neighbors(5.0, 0.3);
    cpu::EAM eam(cpu::EAMPotential{molrs::Element::Cu, "sutton-chen"}, 5.0);
    cpu::PairLJCut lj(1.0, 2.0, 5.0);
    PlanBuilder<cpu::Component> builder;
    builder.add({0, 0, &neighbors});
    builder.add({0, 1, &eam});
    builder.add({0, 2, &lj});
    const auto plan = builder.build(1);
    cpu::Runtime runtime;
    runtime.init();
    runtime.load(plan);
    runtime.set_frame(frame);
    runtime.build_components();
    runtime.context().md.comm->setup({runtime.context(), frame, 0, 0});
    runtime.context().md.comm->borders({runtime.context(), frame, 0, 0});
    neighbors.launch({runtime.context(), frame, 0, 0});
    frame.meta.get(kEnergy) = 0.0;
    lj.launch({runtime.context(), frame, 0, 0});
    const double s6 = std::pow(2.0 / 3.0, 6);
    const double c6 = std::pow(2.0 / 5.0, 6);
    EXPECT_NEAR(frame.meta.get(kEnergy), 4.0 * (s6 * s6 - s6 - c6 * c6 + c6),
                1e-13);
    runtime.destroy_components();
}

TEST(EAM, ConstructorRejectsNonfiniteOrNonpositiveCutoff) {
    const cpu::EAMPotential pot{molrs::Element::Cu, "sutton-chen"};
    for (double cutoff : {0.0, -1.0, std::numeric_limits<double>::infinity(),
                          std::numeric_limits<double>::quiet_NaN()})
        EXPECT_THROW((cpu::EAM{pot, cutoff}), std::invalid_argument);
}

TEST(EAM, LaunchKeepsResolvedSkinImagesOutsideCutoff) {
    // Only the first partner is within rc; the far rows must not fold into
    // range (periodic_image_helpers.h).
    constexpr double r = pot_test::kSkinR, cutoff = pot_test::kSkinCutoff;
    constexpr int count = pot_test::kSkinCount;
    const cpu::EAMPotential pot{molrs::Element::Cu, "sutton-chen"};
    const double eam_energy =
        pot.phi(r) - pot.phi(cutoff) + 2 * pot.F(pot.f(r));
    const double eam_derivative =
        pot.dphi(r) + 2 * pot.dF(pot.f(r)) * pot.df(r);
#ifdef _OPENMP
    const int previous_threads = omp_get_max_threads();
#endif
    for (int threads : {1, 2}) {
#ifdef _OPENMP
        omp_set_num_threads(threads);
#endif
        SCOPED_TRACE(::testing::Message() << "threads=" << threads);
        cpu::Frame frame = pot_test::skin_image_frame();
        cpu::md::PairList pairs = pot_test::skin_image_pairs();
        cpu::Context context;
        context.md.pair_list = &pairs;
        cpu::EAM eam{pot, cutoff};
        eam.build({context, frame});
        eam.launch({context, frame, 0, 0, true, true});
        EXPECT_NEAR(frame.meta.get(kEnergy), eam_energy, 1e-11);
        EXPECT_NEAR(frame.span(kAtom_fx)[0], eam_derivative, 1e-11);
        EXPECT_NEAR(frame.meta.get(kStress)[0], -r * eam_derivative, 1e-10);
        for (int i = 2; i < count; ++i)
            EXPECT_DOUBLE_EQ(frame.span(kAtom_fx)[i], 0.0);
        eam.destroy({context, frame});
    }
#ifdef _OPENMP
    omp_set_num_threads(previous_threads);
#endif
}

#ifdef _OPENMP
TEST(EAM, LaunchInSerializedNestedTeamDoesNotReuseStaleThreadBuffers) {
    const int previous_threads = omp_get_max_threads();
    const int previous_dynamic = omp_get_dynamic();
    const int previous_levels = omp_get_max_active_levels();
    omp_set_dynamic(0);
    omp_set_num_threads(4);
    omp_set_max_active_levels(1);
    cpu::Frame frame = copper(3.61, 2, 0.12);
    const double cutoff = 5.5;
    ATV::test::PeriodicNeighborFixture fixture(frame, cutoff + 0.3);
    auto& context = fixture.context;
    cpu::md::NeighborList<> neighbors{cutoff, 0.3, 1, 0, true};
    neighbors.build({context, frame});
    neighbors.launch({context, frame, 0, 0});
    auto potential =
        cpu::EAM{cpu::EAMPotential{molrs::Element::Cu, "sutton-chen"}, cutoff};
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
        for (int i = 0; i < frame.nlocal(); ++i)
            EXPECT_NEAR(frame.span(column)[i], expected.span(column)[i], 1e-10);
    for (int d = 0; d < 6; ++d)
        EXPECT_NEAR(frame.meta.get(kStress)[d], expected.meta.get(kStress)[d],
                    1e-9);
    const cpu::Frame before_energy = frame;
    frame.meta.get(kEnergy) = frame.meta.get(kEnergyPair) = 0.0;
    potential.launch({context, frame, 0, 0, false, false});
    // Direct launches outside a slot walk land the shared
    // per-thread accumulators themselves, as the Runtime does.
    context.md.chunk_forces->flush();
    EXPECT_NEAR(frame.meta.get(kEnergy), expected.meta.get(kEnergy), 1e-10);
    for (const auto column : {kAtom_fx, kAtom_fy, kAtom_fz})
        for (int i = 0; i < frame.nlocal(); ++i)
            EXPECT_DOUBLE_EQ(frame.span(column)[i],
                             before_energy.span(column)[i]);
    for (int d = 0; d < 6; ++d)
        EXPECT_DOUBLE_EQ(frame.meta.get(kStress)[d],
                         before_energy.meta.get(kStress)[d]);
    potential.destroy({context, frame});
    neighbors.destroy({context, frame});
    omp_set_max_active_levels(previous_levels);
    omp_set_num_threads(previous_threads);
    omp_set_dynamic(previous_dynamic);
}
#endif

TEST(EAM, LaunchMatchesExplicitTriclinicImageEnergyForceVirial) {
    constexpr double cutoff = 3.9;
    const cpu::Frame source = pot_test::triclinic_pair_cell();
    const cpu::EAMPotential ep(molrs::Element::Cu, "sutton-chen");
    const auto images = pot_test::periodic_images(source, cutoff);
    double rho[2]{};
    for (const auto& image : images)
        rho[image.i] += ep.f(image.r);
    pot_test::ExpectedEnergyForceVirial expected;
    expected.energy = ep.F(rho[0]) + ep.F(rho[1]);
    for (const auto& image : images) {
        const double r = image.r;
        const double energy = ep.phi(r) - ep.phi(cutoff);
        const double scalar =
            -(ep.dphi(r)
              + (ep.dF(rho[image.i]) + ep.dF(rho[image.j])) * ep.df(r))
            / r;
        pot_test::add_image(expected, image, energy, scalar);
    }
    pot_test::expect_cell_list_half_matches_explicit_images(
        source, cutoff, [&] { return cpu::EAM(ep, cutoff); }, expected);
}

// LAMMPS 22 Jul 2025 (pip 2025.7.22.4.0), units metal, run 0, on the same 32
// atoms: pair_style eam/alloy with a setfl table of 40001 knots of
//   F = -eps c sqrt(rho), rho = (a/r)^6, r (phi(r) - phi(7.0)),
//   eps = 0.012382, c = 39.432, a = 3.61, n = 9, drho = 200/40000,
//   dr = 7/40000. A 20001-knot table gives the same numbers to 1e-9.
// Virial: compute pressure NULL virial, times the volume.
TEST(EAM, LaunchMatchesLammpsEnergyForceVirial) {
    cpu::Frame f = copper(3.61, 2, 0.12);
    energy_of(f, 7.0);
    EXPECT_NEAR(f.meta.get(kEnergy), -109.732774795354, 1e-9);
    const double virial[6] = {6.29229546087,  6.76734395452,  4.57225377027,
                              -3.37558241954, 0.252165609163, -0.629994679301};
    for (int d = 0; d < 6; ++d)
        EXPECT_NEAR(f.meta.get(kStress)[d], virial[d], 2e-9) << d;
    const struct {
        int atom;
        double f[3];
    } rows[] = {{0, {-0.262691411167, 0.0114155025381, 0.0577011635861}},
                {5, {0.807773211339, -1.01226800003, 0.255821395504}},
                {17, {0.819508886719, -0.694720512382, 0.0797175862945}},
                {31, {0.547103259739, -0.0592014742908, 0.251663500399}}};
    for (const auto& row : rows) {
        EXPECT_NEAR(f.span(kAtom_fx)[row.atom], row.f[0], 1e-9) << row.atom;
        EXPECT_NEAR(f.span(kAtom_fy)[row.atom], row.f[1], 1e-9) << row.atom;
        EXPECT_NEAR(f.span(kAtom_fz)[row.atom], row.f[2], 1e-9) << row.atom;
    }
}
