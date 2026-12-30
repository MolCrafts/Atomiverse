/// @file tests/cpu/planewave/internal/test_davidson.cpp
/// @brief Unit tests of cpu/planewave/internal/davidson.h: one fixed Fourier
///        Hamiltonian eigensolve by `DavidsonSolver::step` (no SCF loop), and
///        the Hamiltonian application `pw_apply_h` against independent dense
///        and analytic KB operators.
#include "atomiverse/cpu/planewave/internal/davidson.h"

#include "atomiverse/cpu/linalg/eigensolve.h"
#include "atomiverse/cpu/planewave/internal/pw_setup.h"

#include "cpu/planewave/internal/pw_test_helpers.h"
#include "cpu/planewave/nc_gauge_fixture.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <gtest/gtest.h>
#include <memory>
#include <span>
#include <stdexcept>
#include <vector>
#include <xtensor/generators/xbuilder.hpp>

using ATV::cpu::device::FftBuffer;
using namespace ATV;
using namespace ATV::cpu::pw::internal;

namespace
{
namespace pwt = atv_test::planewave;
using Complex = std::complex<AccReal>;

/// Sixteen 1D plane waves at k=.17 in V(x)=-0.2+0.3*cos(x)+0.4*sin(x).
/// Fills `ws`/`modes` and returns the independent dense Hamiltonian.
cpu::linalg::CplxMatrix cosine_problem(PWWorkspace& ws, GVectorList& modes)
{
    constexpr int ng = 16;
    constexpr int nx = 32;
    ws.n_g = ng;
    ws.nr = ws.fft_nx = nx;
    ws.fft_ny = ws.fft_nz = 1;
    ws.omega = 2 * std::acos(-1.0);
    ws.fft = std::make_unique<FFTPlan3D>(nx, 1, 1);
    ws.gvec = &modes;
    modes.ekin.resize(ng);
    ws.V_eff_r = xt::zeros<AccReal>({nx});
    cpu::linalg::CplxMatrix exact = xt::zeros<std::complex<double>>({ng, ng});
    for (int i = 0; i < ng; ++i)
    {
        const int h = i - ng / 2;
        modes.h.push_back(h);
        modes.k.push_back(0);
        modes.l.push_back(0);
        modes.g.emplace_back(static_cast<double>(h), 0, 0);
        modes.ekin[i] = 0.5 * (h + 0.17) * (h + 0.17);
        exact(i, i) = modes.ekin[i] - 0.2;
        if (i > 0)
        {
            // V(x)=-0.2+0.3*cos(x)+0.4*sin(x); V(+G)=0.15-0.2i.
            exact(i, i - 1) = {0.15, -0.2};
            exact(i - 1, i) = {0.15, 0.2};
        }
    }
    for (int x = 0; x < nx; ++x)
    {
        const double angle = 2 * std::acos(-1.0) * x / nx;
        ws.V_eff_r[x] = -0.2 + 0.3 * std::cos(angle) + 0.4 * std::sin(angle);
    }
    return exact;
}
} // namespace

TEST(DavidsonSolver, SolveFrozenRejectsAnIncompleteRitzBlock)
{
    GVectorList modes;
    PWWorkspace ws;
    const auto exact = cosine_problem(ws, modes);
    std::vector<double> reference;
    cpu::linalg::CplxMatrix eigenvectors;
    cpu::linalg::eigh_hermitian(exact, reference, eigenvectors);
    // A single expansion cannot converge the two requested states.
    DavidsonSolver solver(2, 1e-11, 1);
    solver.prepare(ws);
    EXPECT_THROW(solver.solve_frozen(ws), std::runtime_error);
    DavidsonSolver full(2, 1e-11, 1, true);
    full.prepare(ws);
    full.solve_frozen(ws);
    EXPECT_NEAR(ws.eigenvalues[0], reference[0], 1e-11);
    EXPECT_NEAR(ws.eigenvalues[1], reference[1], 1e-11);
}

TEST(DavidsonSolver, PrepareSeedsCachesBothMembersOfSplitKineticPair)
{
    PWWorkspace ws;
    GVectorList modes{};
    ws.gvec = &modes;
    ws.n_g = 5;
    ws.nr = ws.fft_nx = 8;
    ws.fft_ny = ws.fft_nz = 1;
    for (int h = -2; h <= 2; ++h)
    {
        modes.h.push_back(h);
        modes.k.push_back(0);
        modes.l.push_back(0);
        modes.g.emplace_back(static_cast<double>(h), 0, 0);
        modes.ekin.push_back(0.5 * h * h);
    }
    DavidsonSolver solver(1, 1e-10);
    std::vector<Complex> seeds;
    solver.prepare_seeds(ws, seeds);
    ASSERT_EQ(seeds.size(), 25u);
    for (int j = 0; j < 5; ++j)
        EXPECT_EQ(seeds[5 * static_cast<std::size_t>(j)], std::conj(seeds[5 * static_cast<std::size_t>(j) + 4]));
}

TEST(DavidsonSolver, StepMatchesDenseSpectrumAndResidualAtTolerance)
{
    constexpr int ng = 16;
    constexpr int bands = 2;
    GVectorList modes;
    PWWorkspace ws;
    const auto exact = cosine_problem(ws, modes);
    std::vector<double> reference;
    cpu::linalg::CplxMatrix eigenvectors;
    cpu::linalg::eigh_hermitian(exact, reference, eigenvectors);
    DavidsonSolver solver(bands, 1e-3, 40);
    solver.prepare(ws);
    for (double tolerance : {1e-3, 1e-8})
    {
        SCOPED_TRACE(tolerance);
        solver.set_tolerance(tolerance);
        solver.step(ws);
        for (int band = 0; band < bands; ++band)
        {
            EXPECT_NEAR(ws.eigenvalues[band], reference[band], tolerance);
            double residual2 = 0;
            Complex norm{};
            for (int i = 0; i < ng; ++i)
            {
                Complex value{};
                for (int j = 0; j < ng; ++j)
                    value += exact(i, j) * ws.wfc(band, j);
                residual2 += std::norm(value - ws.eigenvalues[band] * ws.wfc(band, i));
                norm += std::conj(ws.wfc(band, i)) * ws.wfc(band, i);
            }
            EXPECT_NEAR(norm.real(), 1.0, 1e-12);
            EXPECT_LE(std::sqrt(residual2), tolerance);
        }
        Complex overlap{};
        for (int i = 0; i < ng; ++i)
            overlap += std::conj(ws.wfc(0, i)) * ws.wfc(1, i);
        EXPECT_LT(std::abs(overlap), 1e-12);
    }
}

TEST(DavidsonSolver, StepRebindsEqualSizeSpheresOnSkewFrequencyLine)
{
    GVectorList modes;
    PWWorkspace ws;
    cosine_problem(ws, modes);
    ws.fft_nx = 17;
    ws.fft_ny = 5;
    ws.fft_nz = 3;
    ws.nr = ws.fft_nx * ws.fft_ny * ws.fft_nz;
    ws.fft = std::make_unique<FFTPlan3D>(ws.fft_nx, ws.fft_ny, ws.fft_nz);
    ws.V_eff_r = xt::zeros<AccReal>({ws.nr});
    for (int index = 0; index < ws.nr; ++index)
    {
        const int plane = index / 85;
        const double phase =
            static_cast<double>(index % 17) / 17 - static_cast<double>(index / 17 % 5) / 5 + plane / 3.0;
        ws.V_eff_r[index] = 0.4 * std::cos(2 * std::acos(-1.0) * phase);
    }
    DavidsonSolver solver(2, 1e-9, 40);
    solver.prepare(ws);
    solver.step(ws);
    const double uncoupled = modes.ekin[8];
    EXPECT_NEAR(ws.eigenvalues[0], uncoupled, 1e-10);
    for (int mode = 0; mode < ws.n_g; ++mode)
    {
        modes.k[mode] = -modes.h[mode];
        modes.l[mode] = modes.h[mode];
    }
    solver.step(ws);
    EXPECT_LT(ws.eigenvalues[0], uncoupled - 0.01);
    std::vector<Complex> image(ws.n_g);
    pw_apply_h(ws, ws.wfc.data(), image.data());
    for (int mode = 0; mode < ws.n_g; ++mode)
        EXPECT_NEAR(std::abs(image[mode] - ws.eigenvalues[0] * ws.wfc(0, mode)), 0, 1e-9);
}

TEST(DavidsonSolver, StepPreservesDegeneratePairWithDependentWarmColumns)
{
    constexpr int grid = 2048;
    GVectorList modes;
    PWWorkspace ws;
    cosine_problem(ws, modes);
    ws.nr = ws.fft_nx = grid;
    ws.fft = std::make_unique<FFTPlan3D>(grid, 1, 1);
    ws.V_eff_r = xt::ones<AccReal>({grid}) * 0.25;
    for (int mode = 0; mode < ws.n_g; ++mode)
        modes.ekin[mode] = 0.5 * modes.h[mode] * modes.h[mode];
    ws.wfc = xt::zeros<Complex>({3, ws.n_g});
    for (int band = 0; band < 3; ++band)
        ws.wfc(band, 8) = 1;
    DavidsonSolver solver(3, 1e-10, 40);
    solver.prepare(ws);
    solver.step(ws);
    EXPECT_NEAR(ws.eigenvalues[0], 0.25, 1e-12);
    EXPECT_NEAR(ws.eigenvalues[1], 0.75, 1e-12);
    EXPECT_NEAR(ws.eigenvalues[2], 0.75, 1e-12);
    for (int row = 0; row < ws.n_g; ++row)
    {
        for (int col = 0; col < ws.n_g; ++col)
        {
            Complex projector{};
            for (int band : {1, 2})
                projector += ws.wfc(band, row) * std::conj(ws.wfc(band, col));
            const auto expected = static_cast<double>(row == col && std::abs(modes.h[row]) == 1);
            EXPECT_LT(std::abs(projector - expected), 1e-12);
        }
    }
}

TEST(DavidsonSolver, StepRebindsTranslatedAndWideFourierSupports)
{
    constexpr int nx = 8;
    constexpr int ny = 12;
    constexpr int nz = 5;
    GVectorList modes;
    modes.h = {-2, 1};
    modes.l = {1, -1};
    modes.ekin = {1, 2};
    PWWorkspace ws;
    ws.n_g = 2;
    ws.gvec = &modes;
    ws.fft_nx = nx;
    ws.fft_ny = ny;
    ws.fft_nz = nz;
    ws.nr = nx * ny * nz;
    ws.fft = std::make_unique<FFTPlan3D>(nx, ny, nz);
    ws.V_eff_r = xt::zeros<AccReal>({ws.nr});
    DavidsonSolver solver(1, 1e-12, 4);
    solver.prepare(ws);
    // Only the middle sphere exceeds the pruned y bandwidth. The same
    // harmonic in V couples each pair with <1|V|0> = -i/2.
    for (int dy : {2, 7, 5})
    {
        SCOPED_TRACE(dy);
        modes.k = {-3, dy - 3};
        modes.g = {{-2, -3, 1}, {1, static_cast<double>(dy - 3), -1}};
        for (int z = 0; z < nz; ++z)
        {
            for (int y = 0; y < ny; ++y)
            {
                for (int x = 0; x < nx; ++x)
                {
                    const double phase = 3.0 * x / nx + static_cast<double>(dy * y) / ny - 2.0 * z / nz;
                    ws.V_eff_r[x + nx * (y + ny * z)] = std::sin(2 * std::acos(-1.) * phase);
                }
            }
        }
        solver.step(ws);
        const double energy = 1.5 - std::sqrt(.5);
        EXPECT_NEAR(ws.eigenvalues[0], energy, 1e-12);
        EXPECT_LT(std::abs((1 - energy) * ws.wfc(0, 0) + Complex(0, .5) * ws.wfc(0, 1)), 1e-12);
    }
}

namespace
{
/// c(-G) = conj(c(G)) on a sphere whose reflection reverses the mode order.
void expect_bloch_real(std::span<const Complex> column)
{
    for (std::size_t i = 0; i < column.size(); ++i)
        EXPECT_LT(std::abs(column[i] - std::conj(column[column.size() - 1 - i])), 1e-12);
}

/// Residual of one band in V = amplitude sin(2πx/L) with the first mode
/// raised by @p shift.
void expect_eigenvector_of_sine(const PWWorkspace& ws, int band, double shift, double amplitude)
{
    const int ng = ws.n_g;
    const auto* v = ws.wfc.data() + static_cast<std::ptrdiff_t>(band) * ng;
    for (int i = 0; i < ng; ++i)
    {
        Complex r = (ws.gvec->ekin[i] + (i == 0 ? shift : 0.) - ws.eigenvalues[band]) * v[i];
        if (i > 0)
            r -= Complex(0, amplitude / 2) * v[i - 1];
        if (i + 1 < ng)
            r += Complex(0, amplitude / 2) * v[i + 1];
        EXPECT_LT(std::abs(r), 1e-11);
    }
}
} // namespace

TEST(DavidsonSolver, StepPairsRealBlochBandsAndKeepsComplexProjectors)
{
    // Three s seeds exercise a paired transform and an odd tail. At Γ
    // there is also a self-conjugate coefficient. At k=1/2 the partner
    // of h is -1-h, and the free-electron ground state is twofold.
    for (double k : {0., .5})
    {
        SCOPED_TRACE(k);
        GVectorList modes;
        modes.kvec = {k, 0, 0};
        for (int h = k == 0 ? -1 : -2; h <= 1; ++h)
        {
            modes.h.push_back(h);
            modes.k.push_back(0);
            modes.l.push_back(0);
            modes.g.emplace_back(static_cast<double>(h), 0, 0);
            modes.ekin.push_back(.5 * (h + k) * (h + k));
        }
        const int ng = modes.count();
        PWWorkspace ws;
        ws.nr = ws.fft_nx = 8;
        ws.fft_ny = ws.fft_nz = 1;
        ws.fft = std::make_unique<FFTPlan3D>(8, 1, 1);
        ws.V_eff_r = xt::zeros<AccReal>({8});
        std::vector<Vec3> positions{{0, 0, 0}, {1, 0, 0}, {3, 0, 0}};
        ws.atom_pos_bohr = positions;
        AtomicOrbitals orbitals(3);
        for (auto& atom : orbitals)
            atom.push_back({0, xt::ones<AccReal>({ng})});
        KBProjectors projectors(2);
        projectors[0].push_back({0, .4, {}, xt::zeros<Complex>({1, ng})});
        projectors[1].push_back({0, -.1, {}, xt::zeros<Complex>({1, ng})});
        ws.bind({modes, projectors, orbitals});
        DavidsonSolver solver(3, 1e-11, 8);
        solver.prepare(ws);
        for (int variant = 0; variant < 3; ++variant)
        {
            SCOPED_TRACE(variant);
            // The final variant singles out one of a conjugate pair.
            // It breaks time reversal even though the sphere is closed.
            const double shift = variant == 2 ? .3 : 0.;
            for (auto& atom : projectors)
                atom[0].beta_G(0, 0) = variant == 2 ? 1. : 0.;
            const double amplitude = variant == 0 ? 0. : .4;
            for (int x = 0; x < 8; ++x)
                ws.V_eff_r[x] = amplitude * std::sin(2 * std::acos(-1.) * x / 8);
            ws.wfc = xt::xarray<Complex>{};
            std::vector<Complex> seeds;
            // Force multiple tiles for both real and complex columns.
            ProjectorPanel panel;
            panel.prepare(ws.point(), 1);
            std::ranges::fill(panel.overlaps, NAN);
            const auto* scratch = panel.overlaps.data();
            solver.step(ws, &seeds, false, &panel);
            EXPECT_EQ(panel.overlaps.data(), scratch);
            EXPECT_EQ(panel.overlaps.size(), 4u);
            EXPECT_TRUE(std::isfinite(panel.overlaps.front()));
            ASSERT_EQ(seeds.size(), 3u * ng);
            for (int b = 0; b < 3; ++b)
            {
                if (variant != 2)
                    expect_bloch_real(std::span<const Complex>(seeds).subspan(static_cast<std::size_t>(b) * ng, ng));
                expect_eigenvector_of_sine(ws, b, shift, amplitude);
            }
            // An orthonormal restart and a trial with duplicate columns
            // must both recover the same Fourier eigenproblem.
            solver.step(ws, &seeds, true, &panel);
            for (int b = 0; b < 3; ++b)
                expect_eigenvector_of_sine(ws, b, shift, amplitude);
            std::copy_n(ws.wfc.data(), ng, ws.wfc.data() + ng);
            solver.step(ws, &seeds, true, &panel);
            for (int b = 0; b < 3; ++b)
                expect_eigenvector_of_sine(ws, b, shift, amplitude);
            if (k == .5 && variant == 0)
            {
                EXPECT_NEAR(ws.eigenvalues[0], .125, 1e-12);
                EXPECT_NEAR(ws.eigenvalues[1], .125, 1e-12);
            }
        }
    }
}

TEST(DavidsonSolver, StepExpandsSelfModeThroughImaginaryProjectorPair)
{
    GVectorList modes;
    modes.h = {-1, 0, 1};
    modes.k = modes.l = {0, 0, 0};
    modes.g = {{-1, 0, 0}, {0, 0, 0}, {1, 0, 0}};
    modes.ekin = {.5, 0, .5};
    PWWorkspace ws;
    ws.nr = ws.fft_nx = 8;
    ws.fft_ny = ws.fft_nz = 1;
    ws.fft = std::make_unique<FFTPlan3D>(8, 1, 1);
    ws.V_eff_r = xt::zeros<AccReal>({8});
    KBProjectors projectors(1);
    projectors[0].push_back({0, -.25, {}, xt::zeros<Complex>({1, 3})});
    auto& beta = projectors[0][0].beta_G;
    beta(0, 0) = Complex(0, 1);
    beta(0, 1) = 1;
    beta(0, 2) = Complex(0, -1);
    AtomicOrbitals orbitals;
    ws.bind({modes, projectors, orbitals});

    // Starting from G=0 requires one correction. T - ββ†/4 has the
    // ground state (i,2,-i)/sqrt(6), with eigenvalue -1/2 Ha.
    std::vector<Complex> seeds{0., 1., 0.};
    DavidsonSolver solver(1, 1e-12, 2);
    solver.prepare(ws);
    solver.step(ws, &seeds);
    EXPECT_NEAR(ws.eigenvalues[0], -.5, 1e-12);
    EXPECT_NEAR(std::norm(ws.wfc(0, 1)), 2. / 3., 1e-12);
    for (int i : {0, 2})
        EXPECT_LT(std::abs(ws.wfc(0, i) - .5 * beta(0, i) * ws.wfc(0, 1)), 1e-12);
}

TEST(DavidsonSolver, StepReusesOnlyGeometrySeedsWhenLocalPotentialChanges)
{
    GVectorList modes;
    PWWorkspace ws;
    cosine_problem(ws, modes);
    DavidsonSolver solver(2, 1e-9, 40);
    solver.prepare(ws);
    std::vector<Complex> seeds;
    solver.step(ws, &seeds);
    ASSERT_EQ(seeds.size(), 8u * ws.n_g);
    const auto initial = seeds;
    const auto previous = ws.eigenvalues;
    ws.V_eff_r += .375;
    solver.step(ws, &seeds);
    EXPECT_EQ(seeds, initial);
    for (int band = 0; band < 2; ++band)
        EXPECT_NEAR(ws.eigenvalues[band], previous[band] + .375, 1e-9);
}

TEST(DavidsonSolver, StepUpdatesTrialImagesWithOnlyThePotentialDifference)
{
    GVectorList modes;
    PWWorkspace ws;
    auto exact = cosine_problem(ws, modes);
    // Add a rank-one KB term 0.1 |G=0><G=0| to the analytic Fourier matrix.
    KBProjectors projectors(1);
    projectors[0].push_back({0, .1, {}, xt::zeros<Complex>({1, 16})});
    projectors[0][0].beta_G(0, 8) = 1;
    exact(8, 8) += .1;
    AtomicOrbitals orbitals;
    ws.bind({modes, projectors, orbitals});
    DavidsonSolver solver(2, 1e-10, 40);
    solver.prepare(ws);
    TrialImage image;
    std::vector<Complex> seeds;
    solver.step(ws, &seeds, true, nullptr, DavidsonSolver::TrialRefinement::warm_only, {}, &image);
    ASSERT_EQ(image.applied.size(), ws.wfc.size());
    // A cosine perturbation changes both nearest off-diagonals by half its amplitude.
    for (int x = 0; x < ws.nr; ++x)
        ws.V_eff_r[x] += .002 * std::cos(2 * std::acos(-1.) * x / ws.nr);
    for (int i = 1; i < ws.n_g; ++i)
    {
        exact(i, i - 1) += .001;
        exact(i - 1, i) += .001;
    }
    const auto potential = ws.V_eff_r;
    solver.step(ws, &seeds, true, nullptr, DavidsonSolver::TrialRefinement::warm_only, {}, &image);
    ASSERT_EQ(image.applied.size(), ws.wfc.size());
    EXPECT_EQ(ws.V_eff_r, potential);
    for (int b = 0; b < 2; ++b)
    {
        for (int i = 0; i < ws.n_g; ++i)
        {
            Complex expected{};
            for (int j = 0; j < ws.n_g; ++j)
                expected += exact(i, j) * ws.wfc(b, j);
            EXPECT_LT(std::abs(image.applied[b * ws.n_g + i] - expected), 1e-12);
        }
    }
}

TEST(DavidsonSolver, StepEnrichesDeficientAndHighResidualPredictors)
{
    GVectorList modes;
    PWWorkspace ws;
    cosine_problem(ws, modes);
    DavidsonSolver solver(2, 1e-9, 1);
    solver.prepare(ws);
    std::vector<Complex> seeds;
    solver.step(ws, &seeds);
    const auto reference = ws.eigenvalues;

    // Both guesses lie inside the kinetic seed span. One sweep with
    // enrichment must recover the same Ritz values as the cold solve.
    for (int second : {8, 9})
    {
        ws.wfc.fill(Complex{});
        ws.wfc(0, 8) = 1;
        ws.wfc(1, second) = 1;
        solver.step(ws, &seeds, true);
        for (int band = 0; band < 2; ++band)
            EXPECT_NEAR(ws.eigenvalues[band], reference[band], 1e-12);
    }
}

TEST(DavidsonSolver, StepPredictsFirstDensityFromIndependentSeeds)
{
    GVectorList modes;
    PWWorkspace ws;
    const auto exact = cosine_problem(ws, modes);
    DavidsonSolver solver(1, 1e-11, 40);
    solver.prepare(ws);
    // For the h=0 seed the two Fourier couplings have magnitude 1/4.
    // The first trial should reduce that residual without solving the
    // initial Hamiltonian to the acceptance tolerance.
    std::vector<Complex> seeds(ws.n_g);
    seeds[8] = 1;
    const auto residual = [&] {
        double norm2 = 0;
        for (int i = 0; i < ws.n_g; ++i)
        {
            Complex value{};
            for (int j = 0; j < ws.n_g; ++j)
                value += exact(i, j) * ws.wfc(0, j);
            norm2 += std::norm(value - ws.eigenvalues[0] * ws.wfc(0, i));
        }
        return std::sqrt(norm2);
    };
    solver.step(ws, &seeds, true);
    EXPECT_LT(residual(), std::sqrt(2.) / 4);
    EXPECT_GT(residual(), 1e-11);
    solver.step(ws, &seeds);
    EXPECT_LE(residual(), 1e-11);
}

TEST(DavidsonSolver, StepBoundsSeededTrialBeforeIndependentAcceptance)
{
    GVectorList modes;
    PWWorkspace ws;
    const auto exact = cosine_problem(ws, modes);
    DavidsonSolver solver(1, 1e-11, 40);
    solver.prepare(ws);
    std::vector<Complex> seeds;
    solver.prepare_seeds(ws, seeds);
    // Evaluate the residual with the analytic tridiagonal Fourier operator.
    const auto residual = [&] {
        double norm2 = 0;
        for (int i = 0; i < ws.n_g; ++i)
        {
            Complex image{};
            for (int j = 0; j < ws.n_g; ++j)
                image += exact(i, j) * ws.wfc(0, j);
            norm2 += std::norm(image - ws.eigenvalues[0] * ws.wfc(0, i));
        }
        return std::sqrt(norm2);
    };
    solver.step(ws, &seeds, true, nullptr, DavidsonSolver::TrialRefinement::include_seeds);
    EXPECT_LE(residual(), 0.01);
    EXPECT_GT(residual(), 1e-11);
    solver.step(ws, &seeds);
    EXPECT_LE(residual(), 1e-11);
}

TEST(DavidsonSolver, StepRefinesTrialBeforeIndependentAcceptance)
{
    GVectorList modes;
    PWWorkspace ws;
    cosine_problem(ws, modes);
    DavidsonSolver solver(1, 1e-11, 40);
    solver.prepare(ws);
    std::vector<Complex> seeds;
    solver.step(ws, &seeds);
    // Perturb a converged orbital without triggering a cold restart.
    ws.wfc(0, 10) += 1e-3;
    const auto residual = [&] {
        std::vector<Complex> image(ws.n_g);
        pw_apply_h(ws, ws.wfc.data(), image.data());
        double norm2 = 0;
        for (int i = 0; i < ws.n_g; ++i)
            norm2 += std::norm(image[i] - ws.eigenvalues[0] * ws.wfc(0, i));
        return std::sqrt(norm2);
    };
    const auto initial = residual();
    solver.step(ws, &seeds, true);
    const auto predicted = residual();
    EXPECT_LT(predicted, initial);
    EXPECT_GT(predicted, 1e-11);
    solver.step(ws, &seeds);
    EXPECT_LE(residual(), 1e-11);
    ws.wfc(0, 10) += 1e-3;
    solver.step(ws, &seeds, true, nullptr, DavidsonSolver::TrialRefinement::full);
    EXPECT_LE(residual(), 1e-11);

    // Fixed occupations can keep a useful subspace even when the
    // initial residual exceeds the restart guard of 0.01 Ha.
    ws.wfc(0, 10) += 1e-2;
    EXPECT_GT(residual(), 1e-2);
    solver.step(ws, &seeds, true, nullptr, DavidsonSolver::TrialRefinement::fixed_warm);
    EXPECT_LT(residual(), 1e-2);
    EXPECT_GT(residual(), 1e-11);
}

TEST(DavidsonSolver, StepPredictsSmearedDensityBeforeIndependentAcceptance)
{
    // Free electron on the Fourier line at k = 0.17. Mix h = 0 with
    // h = 1 and give an empty band a small h = -2 admixture.
    // The trial energy is the initial Rayleigh quotient. Only the
    // independent solve must return both exact kinetic energies.
    GVectorList modes;
    PWWorkspace ws;
    cosine_problem(ws, modes);
    ws.V_eff_r.fill(0.);
    DavidsonSolver solver(2, 1e-11, 40);
    solver.prepare(ws);
    std::vector<Complex> seeds;
    solver.prepare_seeds(ws, seeds);
    ws.wfc = xt::zeros<Complex>({2, 16});
    ws.wfc(0, 8) = 1;
    ws.wfc(0, 9) = Complex(0, 1e-3);
    ws.wfc(1, 7) = 1;
    ws.wfc(1, 6) = .003;
    const AccReal occupations[] = {2, 0};
    solver.step(ws, &seeds, true, nullptr, DavidsonSolver::TrialRefinement::warm_only, occupations);
    constexpr double ground = .5 * .17 * .17;
    EXPECT_NEAR(ws.eigenvalues[0], (ground + 1e-6 * .5 * 1.17 * 1.17) / (1 + 1e-6), 1e-13);
    EXPECT_LT(std::abs(ws.wfc(0, 9)), 1e-3);
    EXPECT_NEAR(std::norm(ws.wfc(0, 8)) + std::norm(ws.wfc(0, 9)), 1., 1e-13);
    solver.step(ws, &seeds);
    EXPECT_NEAR(ws.eigenvalues[0], ground, 1e-13);
    EXPECT_NEAR(ws.eigenvalues[1], .5 * .83 * .83, 1e-13);
}

TEST(DavidsonSolver, StepRefinesSmearedTrialBeforeCachingItsImage)
{
    // A free electron at k = 0.17 with a small h = 1 admixture.
    // One Davidson correction spans both Fourier modes exactly.
    GVectorList modes;
    PWWorkspace ws;
    cosine_problem(ws, modes);
    ws.V_eff_r.fill(0.);
    DavidsonSolver solver(1, 1e-11, 40);
    solver.prepare(ws);
    std::vector<Complex> seeds;
    solver.prepare_seeds(ws, seeds);
    ws.wfc = xt::zeros<Complex>({1, 16});
    ws.wfc(0, 8) = 1;
    ws.wfc(0, 9) = Complex(0, 1e-3);
    TrialImage image;
    const AccReal occupations[] = {1.5};
    solver.step(ws, &seeds, true, nullptr, DavidsonSolver::TrialRefinement::warm_only, occupations, &image);
    constexpr double ground = .5 * .17 * .17;
    EXPECT_NEAR(ws.eigenvalues[0], ground, 1e-13);
    ASSERT_EQ(image.applied.size(), ws.wfc.size());
    EXPECT_NEAR(std::abs(image.applied[8]), ground, 1e-13);
}

TEST(DavidsonSolver, StepRetainsSmallIndependentPreconditionedResidual)
{
    GVectorList modes;
    PWWorkspace ws;
    cosine_problem(ws, modes);
    for (int point = 0; point < ws.nr; ++point)
        ws.V_eff_r[point] = 4e-12 * std::cos(2 * std::acos(-1.) * 5 * point / ws.nr);
    DavidsonSolver solver(1, 1e-13, 10);
    solver.prepare(ws);
    solver.step(ws);
    const auto center = ws.wfc(0, 8);
    for (int side : {3, 13})
    {
        const auto residual = (modes.ekin[side] - ws.eigenvalues[0]) * ws.wfc(0, side) + 2e-12 * center;
        EXPECT_LE(std::abs(residual), 1e-13);
    }
}

TEST(DavidsonSolver, StepReturnsRitzApproximationWhenIterationBudgetIsSpent)
{
    // A one-sweep budget returns its Ritz approximation without silently
    // doing the converged solve. The same independent H measures its residual.
    constexpr int ng = 16;
    constexpr int bands = 2;
    GVectorList modes;
    PWWorkspace ws;
    const auto exact = cosine_problem(ws, modes);
    ws.wfc = xt::xarray<Complex>{};
    DavidsonSolver limited(bands, 1e-8, 1);
    limited.prepare(ws);
    limited.step(ws);
    double largest_residual2 = 0;
    for (int band = 0; band < bands; ++band)
    {
        double residual2 = 0;
        for (int i = 0; i < ng; ++i)
        {
            Complex value{};
            for (int j = 0; j < ng; ++j)
                value += exact(i, j) * ws.wfc(band, j);
            residual2 += std::norm(value - ws.eigenvalues[band] * ws.wfc(band, i));
        }
        largest_residual2 = std::max(largest_residual2, residual2);
    }
    EXPECT_GT(std::sqrt(largest_residual2), 1e-8);
}

TEST(DavidsonSolver, StepRetainsAdjacentRootWhenCorrectionBlockShrinks)
{
    // V = 0.4 sin(9x) leaves h=0 isolated on [-8,8]. Only the second
    // requested root needs a correction after the kinetic seed solve.
    // Its two plane waves h=-1,8 form a Hermitian block with |V_9|=0.2.
    GVectorList modes;
    PWWorkspace ws;
    cosine_problem(ws, modes);
    modes.h.push_back(8);
    modes.k.push_back(0);
    modes.l.push_back(0);
    modes.g.emplace_back(8, 0, 0);
    modes.ekin.push_back(.5 * 8.17 * 8.17);
    ++ws.n_g;
    for (int x = 0; x < ws.nr; ++x)
        ws.V_eff_r[x] = .4 * std::sin(9 * 2 * std::acos(-1.) * x / ws.nr);
    DavidsonSolver solver(2, 1e-11, 2);
    solver.prepare(ws);
    solver.step(ws);
    const double a = modes.ekin[7];
    const double b = modes.ekin[16];
    EXPECT_NEAR(ws.eigenvalues[0], modes.ekin[8], 1e-12);
    EXPECT_NEAR(ws.eigenvalues[1], .5 * (a + b - std::hypot(a - b, .4)), 1e-12);
    EXPECT_NEAR(std::abs((a - ws.eigenvalues[1]) * ws.wfc(1, 7) + Complex(0, .2) * ws.wfc(1, 16)), 0., 1e-11);
}

TEST(DavidsonSolver, StepRefreshesConvergedPrefixAfterRootCrossing)
{
    GVectorList modes;
    PWWorkspace ws;
    cosine_problem(ws, modes);
    ws.V_eff_r.fill(0.);
    // The kinetic pool contains h=0 and -1 but not -8. Its lowest
    // root h=0 is exact. Adding -8 in the first correction moves the
    // lower root of diag(T_-1,T_-8) - 0.2 (1,10)^T (1,10) below it.
    KBProjectors projectors(1);
    projectors[0].push_back({0, -.2, {}, xt::zeros<Complex>({1, ws.n_g})});
    auto& beta = projectors[0][0].beta_G;
    beta(0, 7) = 1.;
    beta(0, 0) = 10.;
    ws.bind({modes, projectors, {}});
    DavidsonSolver solver(2, 1e-11, 4);
    solver.prepare(ws);
    solver.step(ws);
    const double a = modes.ekin[7] - .2;
    const double b = modes.ekin[0] - 20.;
    const double lower = .5 * (a + b - std::hypot(a - b, 4.));
    EXPECT_NEAR(ws.eigenvalues[0], lower, 1e-12);
    EXPECT_NEAR(ws.eigenvalues[1], modes.ekin[8], 1e-12);
    EXPECT_NEAR(std::abs(ws.wfc(1, 8)), 1., 1e-12);
    EXPECT_NEAR(std::abs((a - lower) * ws.wfc(0, 7) - 2. * ws.wfc(0, 0)), 0., 1e-11);
}

TEST(DavidsonSolver, StepRetainsComplexRitzPairAcrossCapacityRestart)
{
    GVectorList modes;
    PWWorkspace ws;
    const auto exact = cosine_problem(ws, modes);
    DavidsonSolver limited(1, 1e-10, 6);
    limited.step(ws);
    const double before = ws.eigenvalues[0];
    double seed_residual2 = 0;
    for (int row = 6; row <= 9; ++row)
    {
        Complex image{};
        for (int col = 0; col < ws.n_g; ++col)
            image += exact(row, col) * ws.wfc(0, col);
        seed_residual2 += std::norm(image - before * ws.wfc(0, row));
    }
    EXPECT_GT(std::sqrt(seed_residual2), 1e-12);
    ws.wfc = xt::xarray<Complex>{};
    DavidsonSolver restarted(1, 1e-10, 40);
    restarted.step(ws);
    // The restart must reach the lowest eigenvalue; the capacity-6 seed may or
    // may not have converged already, depending on the platform's arithmetic.
    std::vector<double> reference;
    cpu::linalg::CplxMatrix eigenvectors;
    cpu::linalg::eigh_hermitian(exact, reference, eigenvectors);
    EXPECT_LE(ws.eigenvalues[0], before + 1e-12);
    EXPECT_NEAR(ws.eigenvalues[0], reference[0], 1e-10);
    double residual2 = 0;
    double norm2 = 0;
    for (int row = 0; row < ws.n_g; ++row)
    {
        Complex image{};
        for (int col = 0; col < ws.n_g; ++col)
            image += exact(row, col) * ws.wfc(0, col);
        residual2 += std::norm(image - ws.eigenvalues[0] * ws.wfc(0, row));
        norm2 += std::norm(ws.wfc(0, row));
    }
    EXPECT_NEAR(norm2, 1, 1e-12);
    EXPECT_LE(std::sqrt(residual2), 1e-10);
}

TEST(DavidsonSolver, StepResolvesClusterWithinFrozenSweepBudget)
{
    GVectorList modes;
    PWWorkspace ws;
    auto exact = cosine_problem(ws, modes);
    // Flatten the dispersion so the lowest cosine modes cluster above
    // a large constant potential, as in an almost vacant spin channel.
    ws.V_eff_r += 60.;
    for (int i = 0; i < ws.n_g; ++i)
    {
        modes.ekin[i] *= .001;
        exact(i, i) = 59.8 + modes.ekin[i];
    }
    std::vector<double> reference;
    cpu::linalg::CplxMatrix vectors;
    cpu::linalg::eigh_hermitian(exact, reference, vectors);
    DavidsonSolver solver(1, 5e-11, 16, true);
    solver.step(ws);
    EXPECT_NEAR(ws.eigenvalues[0], reference[0], 1e-10);
    double residual2 = 0;
    for (int i = 0; i < ws.n_g; ++i)
    {
        Complex image{};
        for (int j = 0; j < ws.n_g; ++j)
            image += exact(i, j) * ws.wfc(0, j);
        residual2 += std::norm(image - reference[0] * ws.wfc(0, i));
    }
    EXPECT_LE(std::sqrt(residual2), 1e-10);
}

TEST(DavidsonSolver, StepReseedsOutsideWarmSubspaceWhenHamiltonianChanges)
{
    constexpr int ng = 3;
    constexpr int nx = 8;
    GVectorList modes;
    PWWorkspace ws;
    ws.n_g = ng;
    ws.nr = ws.fft_nx = nx;
    ws.fft_ny = ws.fft_nz = 1;
    ws.omega = 2 * std::acos(-1.0);
    ws.fft = std::make_unique<FFTPlan3D>(nx, 1, 1);
    ws.gvec = &modes;
    modes.ekin.resize(ng);
    ws.V_eff_r = xt::zeros<AccReal>({nx});
    for (int h = -1; h <= 1; ++h)
    {
        modes.h.push_back(h);
        modes.k.push_back(0);
        modes.l.push_back(0);
        modes.g.emplace_back(static_cast<double>(h), 0, 0);
        modes.ekin[h + 1] = h * h;
    }
    DavidsonSolver solver(1, 1e-10, 10);
    solver.prepare(ws);
    solver.step(ws);
    EXPECT_NEAR(ws.eigenvalues[0], 0.0, 1e-12);
    EXPECT_NEAR(std::abs(ws.wfc(0, 1)), 1.0, 1e-12); // old lowest: G=0

    // Same coefficient shape, but a shifted free-electron dispersion makes
    // G=-1 the lowest state. The old G=0 vector is still an exact eigenvector
    // (energy 1, residual 0); a warm-only initial subspace would return it.
    modes.kvec = {1, 0, 0};
    modes.ekin[0] = 0;
    modes.ekin[1] = 1;
    modes.ekin[2] = 4;
    solver.step(ws);
    EXPECT_NEAR(ws.eigenvalues[0], 0.0, 1e-12);
    EXPECT_NEAR(std::abs(ws.wfc(0, 0)), 1.0, 1e-12);
    double residual2 = 0;
    for (int ig = 0; ig < ng; ++ig)
        residual2 += std::norm((modes.ekin[ig] - ws.eigenvalues[0]) * ws.wfc(0, ig));
    EXPECT_LE(std::sqrt(residual2), 1e-10);
}

TEST(DavidsonSolver, StepExpandsToLastIndependentFourierDirection)
{
    constexpr int ng = 5;
    constexpr int nx = 16;
    GVectorList modes;
    PWWorkspace ws;
    ws.n_g = ng;
    ws.nr = ws.fft_nx = nx;
    ws.fft_ny = ws.fft_nz = 1;
    ws.omega = 2 * std::acos(-1.0);
    ws.fft = std::make_unique<FFTPlan3D>(nx, 1, 1);
    ws.gvec = &modes;
    modes.ekin.resize(ng);
    ws.V_eff_r = xt::zeros<AccReal>({nx});
    cpu::linalg::CplxMatrix exact = xt::zeros<Complex>({ng, ng});
    for (int h = 0; h < ng; ++h)
    {
        modes.h.push_back(h);
        modes.k.push_back(0);
        modes.l.push_back(0);
        modes.g.emplace_back(static_cast<double>(h), 0, 0);
        modes.ekin[h] = 0.5 * h * h;
        exact(h, h) = modes.ekin[h];
        if (h > 0)
        {
            exact(h, h - 1) = {0.15, -0.2};
            exact(h - 1, h) = {0.15, 0.2};
        }
    }
    for (int x = 0; x < nx; ++x)
    {
        const double angle = 2 * std::acos(-1.0) * x / nx;
        ws.V_eff_r[x] = 0.3 * std::cos(angle) + 0.4 * std::sin(angle);
    }
    std::vector<double> reference;
    cpu::linalg::CplxMatrix eigenvectors;
    cpu::linalg::eigh_hermitian(exact, reference, eigenvectors);
    // One occupied band starts from four kinetic plane waves. The coupled
    // fifth direction is essential: the four-dimensional Ritz residual is
    // nonzero, so ng-1 must still be allowed to expand to the full space.
    DavidsonSolver solver(1, 1e-10, 10);
    solver.prepare(ws);
    solver.step(ws);
    EXPECT_NEAR(ws.eigenvalues[0], reference[0], 1e-10);
    double residual2 = 0;
    for (int i = 0; i < ng; ++i)
    {
        Complex value{};
        for (int j = 0; j < ng; ++j)
            value += exact(i, j) * ws.wfc(0, j);
        residual2 += std::norm(value - ws.eigenvalues[0] * ws.wfc(0, i));
    }
    EXPECT_LE(std::sqrt(residual2), 1e-10);
}

namespace
{
/// Independent dense H(G,H) = T + Σ D β(G) conj(β(H));
/// checks the complex BLAS conjugation/layout at roundoff scale.
void expect_dense_action(const PWWorkspace& ws, const std::vector<Complex>& psi, const std::vector<Complex>& result)
{
    for (int g = 0; g < 4; ++g)
    {
        Complex dense_action{};
        for (int h = 0; h < 4; ++h)
        {
            Complex matrix_element = g == h ? Complex(ws.gvec->ekin[g], 0) : Complex{};
            for (const auto& atom : ws.kb_proj)
            {
                for (const auto& projector : atom)
                {
                    for (int m = 0; m < 2 * projector.l + 1; ++m)
                    {
                        matrix_element += projector.d * projector.beta_G(m, g) * std::conj(projector.beta_G(m, h));
                    }
                }
            }
            dense_action += matrix_element * psi[h];
        }
        EXPECT_NEAR(result[g].real(), dense_action.real(), 1e-12);
        EXPECT_NEAR(result[g].imag(), dense_action.imag(), 1e-12);
    }
}

/// Plane-wave action of a separable Gaussian projector from the addition
/// theorem.
void expect_gaussian_action(const PWWorkspace& ws, int l, double alpha, double strength,
                            const std::vector<Complex>& psi, const std::vector<Complex>& result)
{
    const auto& modes = *ws.gvec;
    for (int g = 0; g < 4; ++g)
    {
        const Vec3 q = modes.g[g] + modes.kvec;
        Complex expected = modes.ekin[g] * psi[g];
        for (int h = 0; h < 4; ++h)
        {
            const Vec3 p = modes.g[h] + modes.kvec;
            const double cosine = (q[0] * p[0] + q[1] * p[1] + q[2] * p[2]) / (q.norm() * p.norm());
            const double legendre = l == 0   ? 1
                                    : l == 1 ? cosine
                                    : l == 2 ? .5 * (3 * cosine * cosine - 1)
                                             : .5 * cosine * (5 * cosine * cosine - 3);
            const double radial = strength * 4 * M_PI / ws.omega * (2 * l + 1) * legendre *
                                  pwt::gaussian_radial(l, alpha, q.norm()) * pwt::gaussian_radial(l, alpha, p.norm());
            for (const auto& position : ws.atom_pos_bohr)
            {
                const Vec3 delta = q - p;
                const double phase = delta[0] * position[0] + delta[1] * position[1] + delta[2] * position[2];
                expected += radial * Complex(std::cos(phase), -std::sin(phase)) * psi[h];
            }
        }
        EXPECT_NEAR(result[g].real(), expected.real(), 2e-6);
        EXPECT_NEAR(result[g].imag(), expected.imag(), 2e-6);
    }
}
} // namespace

TEST(Davidson, PwApplyHMatchesAnalyticGaussianKbHamiltonian)
{
    using Cx = std::complex<AccReal>;
    const auto original = pwt::gaussian_kb();
    for (int l = 0; l <= 3; ++l)
    {
        auto data = original.upf;
        data.kb.resize(1);
        data.kb[0].l = l;
        constexpr double alpha = 0.6;
        constexpr double strength = -0.7;
        for (std::size_t ir = 0; ir < data.r.size(); ++ir)
            data.kb[0].beta[ir] = std::pow(data.r[ir], l + 1) * std::exp(-alpha * data.r[ir] * data.r[ir]);
        data.d_ij = {strength};
        GVectorList modes;
        std::vector<Vec3> positions;
        KBProjectors projectors;
        PWWorkspace ws;
        ws.n_g = 4;
        ws.nr = 64;
        ws.fft_nx = ws.fft_ny = 8;
        ws.fft_nz = 1;
        ws.fft = std::make_unique<FFTPlan3D>(8, 8, 1);
        ws.gvec = &modes;
        modes.h = {0, 1, -1, 0};
        modes.k = {0, 0, 0, 1};
        modes.l = {0, 0, 0, 0};
        ws.V_eff_r = xt::zeros<AccReal>({64});
        modes.ekin.resize(4);
        const std::vector<Cx> psi{{.3, -.2}, {.4, .1}, {-.1, .7}, {.2, -.3}};
        std::vector<Cx> result(4);
        FftBuffer<fftw_complex> work(ws.nr);
        // Same shapes, different cell metric, Bloch k and atomic geometry.
        for (int geometry = 0; geometry < 2; ++geometry)
        {
            SCOPED_TRACE(l);
            SCOPED_TRACE(geometry);
            ws.omega = geometry == 0 ? 64 : 125;
            const double scale = geometry == 0 ? 1 : .8;
            modes.g = {{0, 0, 0}, {scale, 0, 0}, {-scale, 0, 0}, {0, scale, 0}};
            modes.kvec = geometry == 0 ? Vec3{.17, -.1, .07} : Vec3{-.11, .23, .13};
            positions = geometry == 0 ? std::vector<Vec3>{{.2, -.4, .7}, {1.3, .6, -.2}}
                                      : std::vector<Vec3>{{-.5, .3, 1.1}, {.8, -1.2, .4}};
            for (int g = 0; g < 4; ++g)
                modes.ekin[g] = .5 * (modes.g[g] + modes.kvec).norm_squared();
            setup_kb_projectors(projectors, modes, data, positions, ws.omega);
            ws.atom_pos_bohr = positions;
            ws.kb_proj = projectors;
            for (const auto& atom : ws.kb_proj)
            {
                ASSERT_EQ(atom[0].beta_G.dimension(), 2u);
                EXPECT_EQ(atom[0].beta_G.shape()[0], std::size_t(2 * l + 1));
                EXPECT_EQ(atom[0].beta_G.shape()[1], 4u);
            }
            pw_apply_h(ws, psi.data(), result.data(), work.data());
            expect_dense_action(ws, psi, result);
            expect_gaussian_action(ws, l, alpha, strength, psi, result);
            projectors[0][0].beta_G = xt::xarray<Cx>{};
            EXPECT_THROW(pw_apply_h(ws, psi.data(), result.data(), work.data()), std::invalid_argument);
        }
    }
}

TEST(Davidson, PwApplyHIsInvariantUnderProjectorNormalizationScale)
{
    using namespace nc_gauge_test;
    for (bool nonzero_k : {false, true})
    {
        const auto g = modes(nonzero_k);
        const auto c = wave(g);
        const auto original = potential(1, nonzero_k, 3);
        PWSetup ref;
        PWWorkspace ref_ws;
        prepare(ref, ref_ws, original, g, c);
        const auto expected = full_d_h(original, ref, c);
        AccReal nonlocal_norm = 0;
        for (std::size_t i = 0; i < c.size(); ++i)
            nonlocal_norm += std::norm(expected[i] - g.ekin[i % g.count()] * c[i]);
        ASSERT_GT(nonlocal_norm,
                  1e-4); // The old screens must be distinguishable.
        for (AccReal scale : {static_cast<AccReal>(1), static_cast<AccReal>(1e9), static_cast<AccReal>(1e-35)})
        {
            SCOPED_TRACE(::testing::Message() << "k=" << nonzero_k << " scale=" << scale);
            const auto d = potential(scale, nonzero_k, 3);
            PWSetup p;
            PWWorkspace p_ws;
            prepare(p, p_ws, d, g, c);
            std::vector<C> actual(c.size());
            for (int b = 0; b < 3; ++b)
            {
                const auto first = static_cast<std::ptrdiff_t>(b) * g.count();
                pw_apply_h(p_ws, c.data() + first, actual.data() + first);
            }
            FftBuffer<fftw_complex> work(p_ws.nr);
            std::vector<C> batch(c.size());
            pw_apply_h(p_ws, c.data(), batch.data(), work.data(), 3);
            for (std::size_t i = 0; i < c.size(); ++i)
            {
                const AccReal gate = 1e-8 + 1e-7 * std::abs(expected[i]);
                EXPECT_LE(std::abs(actual[i] - expected[i]), gate) << "component " << i;
                EXPECT_LE(std::abs(batch[i] - expected[i]), gate) << "batch component " << i;
            }
        }
    }
}

TEST(DavidsonSolver, StepSolvesGeneralizedSingleBandWithZeroBareCoupling)
{
    // B=e0, T=diag(0,1), D=-3, q=2. The exact lowest pair is
    // epsilon=-1, psi=e0/sqrt(3), psi^H S psi=1.
    GVectorList modes;
    modes.h = {0, 1};
    modes.k = modes.l = {0, 0};
    modes.g = {{0, 0, 0}, {1, 0, 0}};
    modes.ekin = {0, 1};
    PWWorkspace ws;
    ws.nr = ws.fft_nx = 8;
    ws.fft_ny = ws.fft_nz = 1;
    ws.fft = std::make_unique<FFTPlan3D>(8, 1, 1);
    ws.V_eff_r = xt::zeros<AccReal>({8});
    KBProjectors projectors(1);
    projectors[0].push_back({0, 0, {}, xt::zeros<Complex>({1, 2})});
    projectors[0][0].beta_G(0, 0) = 1;
    AtomicOrbitals orbitals;
    ws.bind({modes, projectors, orbitals});
    const std::array<PawBlock, 1> blocks{{{1, {-3.}, {2.}}}};
    ProjectorPanel panel;
    panel.prepare(ws.point(), 1, blocks);
    DavidsonSolver solver(1, 1e-12);
    solver.prepare(ws, nullptr, true);
    // Two columns can coexist in this sphere even with just one band.
    EXPECT_GE(panel.weighted.capacity(), 2u);
    EXPECT_GE(panel.coefficients.capacity(), 2u);
    EXPECT_GE(panel.overlaps.capacity(), 2u);
    std::vector<Complex> seeds{std::sqrt(.5), std::sqrt(.5)};
    solver.step(ws, &seeds, false, &panel);
    EXPECT_NEAR(ws.eigenvalues[0], -1, 1e-12);
    EXPECT_NEAR(3 * std::norm(ws.wfc(0, 0)), 1, 1e-12);
    EXPECT_LT(std::abs(ws.wfc(0, 1)), 1e-12);
}
