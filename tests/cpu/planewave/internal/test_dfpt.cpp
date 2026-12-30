/// @file tests/cpu/planewave/internal/test_dfpt.cpp
/// @brief Unit tests of the free functions of cpu/planewave/internal/dfpt.h:
///        the projected Sternheimer solver `sternheimer_cg` and the ionic
///        (Ewald) dynamical matrices `ewald_dynamical_matrix` and
///        `ewald_dynamical_matrix_q`, and the parameter check of
///        `dfpt_q_force_constants`. The only SCF is H2 at 6 Ry.
#include "atomiverse/cpu/planewave/internal/dfpt.h"

#include "atomiverse/core/units.h"
#include "atomiverse/core/vec3.h"
#include "atomiverse/cpu/frame/box.h"
#include "atomiverse/cpu/planewave/internal/davidson.h"
#include "atomiverse/cpu/planewave/internal/ewald.h"
#include "atomiverse/cpu/planewave/internal/pw_setup.h"
#include "atomiverse/cpu/planewave/norm_conserving_potential.h"

#include "cpu/planewave/nc_gauge_fixture.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <gtest/gtest.h>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>
#include <xtensor/generators/xbuilder.hpp>

using ATV::cpu::device::FftBuffer;
using namespace ATV;
using namespace ATV::cpu::pw::internal;

TEST(Dfpt, GammaTranslationsPreserveSpeciesGridAndDensity)
{
    cpu::Box box;
    box.set_cell(Mat3::cubic(6));
    PWIons ions;
    // Two interleaved sublattices. Translation by a/3 cycles each species
    // separately, even when one site is in the neighbouring cell.
    ions.positions = {{0, 0, 0}, {1, 0, 0}, {2, 0, 0}, {3, 0, 0}, {-2, 0, 0}, {5, 0, 0}};
    ions.atom_species = {0, 1, 0, 1, 0, 1};
    GVectorList modes;
    modes.nx = modes.ny = modes.nz = 12;
    modes.g = {Vec3::zeros(), box.recip_cell() * Vec3(1, 0, 0)};
    modes.h = {0, 1};
    modes.k = modes.l = {0, 0};
    std::vector<std::complex<AccReal>> rho = {1, 0};
    const std::vector<std::vector<int>> expected{{2, 3, 4, 5, 0, 1}, {4, 5, 0, 1, 2, 3}};
    EXPECT_EQ(gamma_translations(box, ions, modes, false, rho, 1e-10), expected);
    // A density component at G = 2π/a breaks both fractional translations.
    rho[1] = 1e-5;
    EXPECT_TRUE(gamma_translations(box, ions, modes, false, rho, 1e-10).empty());
    rho[1] = 0;
    modes.nx = 10;
    EXPECT_TRUE(gamma_translations(box, ions, modes, false, rho, 1e-10).empty());
    modes.nx = 12;
    ions.atom_species.back() = 0;
    EXPECT_TRUE(gamma_translations(box, ions, modes, false, rho, 1e-10).empty());
}

TEST(Dfpt, SternheimerCgAcceptsAlreadySolvedProjectedInitialGuess)
{
    using Cx = std::complex<AccReal>;
    GVectorList modes;
    PWWorkspace ws;
    ws.n_g = 3;
    ws.nr = ws.fft_nx = 8;
    ws.fft_ny = ws.fft_nz = 1;
    ws.fft = std::make_unique<FFTPlan3D>(8, 1, 1);
    ws.gvec = &modes;
    modes.h = {0, 1, -1};
    modes.k = modes.l = {0, 0, 0};
    modes.ekin = {0., 1., 2.};
    ws.V_eff_r = xt::zeros<AccReal>({8});
    const Cx occupied[] = {{1, 0}, {0, 0}, {0, 0}};
    const Cx rhs[] = {{7, 3}, {.5, -.25}, {-1, .75}};
    Cx solution[] = {{9, 2}, {.5, -.25}, {-.5, .375}};
    FftBuffer<fftw_complex> work(ws.nr);
    EXPECT_EQ(sternheimer_cg(ws, occupied, 1, 0, rhs, solution, 1e-12, 10, work.data()), 0);
    EXPECT_EQ(solution[0], Cx(0, 0));
    EXPECT_EQ(solution[1], Cx(.5, -.25));
    EXPECT_EQ(solution[2], Cx(-.5, .375));
}

TEST(Dfpt, SternheimerCgResolvesSmallComplementOfInBandPerturbation)
{
    using Cx = std::complex<AccReal>;
    GVectorList modes;
    PWWorkspace ws;
    ws.n_g = 3;
    ws.nr = ws.fft_nx = 8;
    ws.fft_ny = ws.fft_nz = 1;
    ws.fft = std::make_unique<FFTPlan3D>(8, 1, 1);
    ws.gvec = &modes;
    modes.h = {0, 1, -1};
    modes.k = modes.l = {0, 0, 0};
    modes.ekin = {0., 1., 1.};
    ws.V_eff_r = xt::zeros<AccReal>({8});
    // The symmetric combination of ±G is occupied. Only the small
    // constant survives projection, with kinetic energy minus eps = 2.
    const double a = std::sqrt(.5);
    const Cx occupied[] = {0, a, a};
    const Cx rhs[] = {1e-8, 1, 1};
    Cx solution[3]{};
    FftBuffer<fftw_complex> work(ws.nr);
    EXPECT_LE(sternheimer_cg(ws, occupied, 1, -2, rhs, solution, 1e-12, 10, work.data()), 10);
    EXPECT_NEAR(std::abs(solution[0] - 5e-9), 0, 1e-20);
    EXPECT_NEAR(std::abs(solution[1]), 0, 1e-20);
    EXPECT_NEAR(std::abs(solution[2]), 0, 1e-20);
}

TEST(Dfpt, SternheimerCgReportsIndefiniteOperatorAsFailure)
{
    using Cx = std::complex<AccReal>;
    GVectorList modes;
    PWWorkspace ws;
    ws.n_g = ws.nr = ws.fft_nx = ws.fft_ny = ws.fft_nz = 1;
    ws.fft = std::make_unique<FFTPlan3D>(1, 1, 1);
    ws.gvec = &modes;
    modes.h = modes.k = modes.l = {0};
    modes.ekin = {0.};
    ws.V_eff_r = xt::zeros<AccReal>({1});
    const Cx rhs = 1;
    Cx solution = 0;
    FftBuffer<fftw_complex> work(ws.nr);
    EXPECT_GT(sternheimer_cg(ws, nullptr, 0, 1, &rhs, &solution, 1e-12, 10, work.data()), 10);
}

// Solve a nontrivial projected response with known solution and an independent
// full-D RHS. This checks the public internal DFPT linear solver without a
// ground-state or response SCF. Private finite-q ionic perturbations are
// separately qualified by the opt-in gauge diagnostic.
TEST(Dfpt, SternheimerCgIsInvariantUnderProjectorNormalizationScale)
{
    using namespace nc_gauge_test;
    const auto g = modes(true);
    const auto c = wave(g);
    const int ng = g.count();
    const C* occupied = c.data() + ng;
    const auto project = [&](std::span<C> x) {
        C overlap{};
        for (int i = 0; i < ng; ++i)
            overlap += std::conj(occupied[i]) * x[i];
        for (int i = 0; i < ng; ++i)
            x[i] -= occupied[i] * overlap;
    };
    std::vector<C> expected(c.begin(), c.begin() + ng);
    project(expected);
    std::vector<C> all(3 * static_cast<std::size_t>(ng));
    std::ranges::copy(expected, all.begin());
    const auto original = potential(1, true);
    PWSetup ref;
    PWWorkspace ref_ws;
    prepare(ref, ref_ws, original, g, c);
    auto rhs = full_d_h(original, ref, all);
    rhs.resize(ng);
    constexpr AccReal eigenvalue = -2;
    for (int i = 0; i < ng; ++i)
        rhs[i] -= eigenvalue * expected[i];
    project(rhs);
    for (AccReal scale : {static_cast<AccReal>(1), static_cast<AccReal>(1e9), static_cast<AccReal>(1e-35)})
    {
        SCOPED_TRACE(::testing::Message() << "scale=" << scale);
        const auto d = potential(scale, true);
        PWSetup p;
        PWWorkspace p_ws;
        prepare(p, p_ws, d, g, c);
        std::vector<C> response(ng);
        std::vector<C> residual(ng);
        auto* scratch = static_cast<fftw_complex*>(fftw_malloc(sizeof(fftw_complex) * p_ws.nr));
        ASSERT_NE(scratch, nullptr);
        std::unique_ptr<fftw_complex, decltype(&fftw_free)> work(scratch, fftw_free);
        const int iterations =
            sternheimer_cg(p_ws, occupied, 1, eigenvalue, rhs.data(), response.data(), 1e-11, 80, work.get());
        ASSERT_LE(iterations, 80);
        pw_apply_h(p_ws, response.data(), residual.data(), work.get());
        for (int i = 0; i < ng; ++i)
            residual[i] -= eigenvalue * response[i];
        project(residual);
        AccReal equation_error = 0;
        AccReal rhs_norm = 0;
        for (int i = 0; i < ng; ++i)
        {
            EXPECT_LE(std::abs(response[i] - expected[i]), 1e-8 + 1e-7 * std::abs(expected[i]));
            equation_error += std::norm(residual[i] - rhs[i]);
            rhs_norm += std::norm(rhs[i]);
        }
        EXPECT_LT(std::sqrt(equation_error / rhs_norm), 2e-11);
    }
}

TEST(Dfpt, EwaldDynamicalMatrixDifferentiatesTheSamePrecisionForce)
{
    const cpu::Box box = cpu::Box::cubic(8);
    const std::vector<Vec3> pos{{.2, .3, .4}, {1.5, .2, -.1}};
    const std::vector<AccReal> charges{1, -.7};
    const auto hessian = ewald_dynamical_matrix(pos, charges, box);
    constexpr auto step = static_cast<AccReal>(1e-4); // Angstrom.
    constexpr auto a2b = static_cast<AccReal>(units::kAngstromInBohr);
    auto plus = pos;
    auto minus = pos;
    plus[1][0] += step;
    minus[1][0] -= step;
    const EwaldSummation ep(plus, charges, box);
    const EwaldSummation em(minus, charges, box);
    for (int atom = 0; atom < 2; ++atom)
    {
        for (int d = 0; d < 3; ++d)
        {
            const AccReal derivative =
                -(ep.forces_bohr()[atom][d] - em.forces_bohr()[atom][d]) / (static_cast<AccReal>(2) * step * a2b);
            EXPECT_NEAR(hessian[(3 * atom + d) * 6 + 3], derivative, 1e-8);
        }
    }
}

TEST(Dfpt, EwaldDynamicalMatrixIsInvariantUnderLatticeImageShift)
{
    Mat3 h = Mat3::diagonal(4, 5, 6);
    h(0, 1) = 1.5;
    h(1, 2) = .8;
    const cpu::Box box(h);
    const std::vector<Vec3> pos{h * Vec3{.11, .22, .33}, h * Vec3{.41, .72, .63}};
    const std::vector<AccReal> charges{1, -.7};
    const auto hessian = ewald_dynamical_matrix(pos, charges, box);
    const Vec3 shift = h * Vec3{13, -9, 17};
    for (bool shift_both : {false, true})
    {
        auto translated = pos;
        translated[1] = translated[1] + shift;
        if (shift_both)
            translated[0] = translated[0] + shift;
        const auto translated_hessian = ewald_dynamical_matrix(translated, charges, box);
        for (std::size_t i = 0; i < hessian.size(); ++i)
            EXPECT_NEAR(translated_hessian[i], hessian[i], 1e-11);
    }
}

// Kohn sum rule for a one-component Coulomb crystal in a uniform background.
// At nonzero q the trace is the squared plasma frequency times the ion mass.
TEST(Dfpt, EwaldDynamicalMatrixQHasPlasmaTrace)
{
    const auto box = cpu::Box::cubic(5);
    const auto c = ewald_dynamical_matrix_q({{0, 0, 0}}, {2}, box, {.13, .21, -.07});
    const double side = 5 * units::kAngstromInBohr;
    EXPECT_NEAR((c[0] + c[4] + c[8]).real(), 16 * units::pi / (side * side * side), 1e-10);
}

TEST(Dfpt, EwaldDynamicalMatrixQHasRawAtomicImageGaugeCovariance)
{
    const cpu::Box box = cpu::Box::cubic(5);
    const std::vector<Vec3> pos{{.4, .5, .6}, {1.3, 2.1, 1.4}};
    const std::vector<AccReal> charges{1, -.7};
    const Vec3 q{.13, .07, -.11};
    const Vec3 image{13, -9, 17};
    const auto reference = ewald_dynamical_matrix_q(pos, charges, box, q);
    auto translated = pos;
    translated[1] = translated[1] + box.cell() * image;
    const auto shifted = ewald_dynamical_matrix_q(translated, charges, box, q);
    const AccReal angle = static_cast<AccReal>(2) * units::pi * (q[0] * image[0] + q[1] * image[1] + q[2] * image[2]);
    const std::complex<AccReal> phase[2] = {{1, 0}, {std::cos(angle), std::sin(angle)}};
    for (int row = 0; row < 6; ++row)
    {
        for (int column = 0; column < 6; ++column)
        {
            const auto expected = phase[row / 3] * std::conj(phase[column / 3]) * reference[row * 6 + column];
            EXPECT_NEAR(std::abs(shifted[row * 6 + column] - expected), 0, 1e-11);
        }
    }
}

// The mesh of two points ±b/4 folds to one, which stands for both only when
// the perturbation is real.
TEST(Dfpt, ForceConstantsDoNotDependOnTheFoldingOfTheMesh)
{
    cpu::Frame frame(2);
    frame.span(kAtom_atomic_number)[0] = frame.span(kAtom_atomic_number)[1] = 1;
    frame.span(kAtom_x)[1] = .8;
    frame.span(kAtom_y)[1] = .1;
    frame.box = cpu::Box::cubic(2.6);
    cpu::pw::PW method{{std::make_shared<cpu::pw::GthPseudopotential>(molrs::Element::H, "GTH-PBE-q1")}, 6.};
    method.set_convergence(1e-9);
    method.set_max_iter(100);
    const auto expect_equal = [](const auto& folded, const auto& full) {
        ASSERT_TRUE(folded.scf_converged && folded.response_converged);
        ASSERT_TRUE(full.scf_converged && full.response_converged);
        double largest = 0;
        for (std::size_t i = 0; i < full.force_constants.size(); ++i)
        {
            largest = std::max(largest, static_cast<double>(std::abs(full.force_constants[i])));
            EXPECT_NEAR(std::abs(folded.force_constants[i] - full.force_constants[i]), 0, 1e-6) << i;
        }
        EXPECT_GT(largest, .01);
    };
    const auto at_gamma = [&](bool folded) {
        method.set_k_points({{2, 1, 1}, false, folded});
        return dfpt_gamma_force_constants(frame, method, 1e-7, 60, 1e-10, 200, .5);
    };
    const auto at_q = [&](bool folded) {
        method.set_k_points({{2, 1, 1}, false, folded});
        return dfpt_q_force_constants(frame, method, {.13, .21, .05}, 1e-7, 60, 1e-10, 200, .5);
    };
    expect_equal(at_gamma(true), at_gamma(false));
    expect_equal(at_q(true), at_q(false));
}

TEST(Dfpt, ForceConstantsAtQCheckTheResponseParametersForEverySpin)
{
    for (bool spin : {false, true})
    {
        SCOPED_TRACE(spin);
        cpu::pw::PW method{
            {std::make_shared<cpu::pw::GthPseudopotential>(molrs::Element::H, "GTH-PBE-q1")}, 6., cpu::xc::XCType::PBE};
        method.set_spin(spin);
        try
        {
            // The empty frame proves that the check precedes the ground state.
            (void)dfpt_q_force_constants(cpu::Frame{}, method, {.13, .21, .05}, 1e-6, 20, 0, 100, .5);
            ADD_FAILURE() << "a zero CG tolerance was admitted";
        }
        catch (const std::invalid_argument& error)
        {
            EXPECT_NE(std::string(error.what()).find("invalid response/CG parameters"), std::string::npos);
        }
    }
}
