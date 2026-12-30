/// @file tests/cpu/gpw/test_berry_polarization.cpp
/// @brief Frozen polarization and compute guards of `BerryPolarization`
///        (cpu/gpw/berry_polarization.h). No SCF.

#include <array>
#include <cmath>
#include <numbers>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>

#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/gpw/berry_polarization.h"
#include "atomiverse/cpu/gpw/gaussian_basis.h"
#include "atomiverse/cpu/gpw/gpw.h"
#include "atomiverse/cpu/gpw/gth_potential.h"
#include "atomiverse/cpu/gpw/internal/berry_polarization.h"
#include "atomiverse/cpu/gpw/internal/gpw_geometry.h"
#include "atomiverse/molpy.hpp"
#include "support/reference.h"

using namespace ATV;
using namespace ATV::cpu::gpw;

namespace
{
constexpr double kA2B = ATV::units::kAngstromInBohr;

/// @brief One Si atom in a tetragonal cell (positions and box in Å).
ATV::cpu::Frame si_frame()
{
    const double a = 5.43 * kA2B;
    const double b2a = ATV::units::kBohrInAngstrom;
    ATV::cpu::Frame atoms(1);
    atoms.span(ATV::kAtom_atomic_number)[0] = 14;
    atoms.span(ATV::kAtom_x)[0] = 0.0;
    atoms.span(ATV::kAtom_y)[0] = 0.0;
    atoms.span(ATV::kAtom_z)[0] = 0.0;
    atoms.box = ATV::cpu::Box::orthorhombic(a / std::numbers::sqrt2 * b2a, a / std::numbers::sqrt2 * b2a, a * b2a);
    return atoms;
}

/// @brief The Si kind list used by the compute-guard tests.
std::vector<Kind> si_kinds()
{
    return {Kind{molrs::Element::Si, GaussianBasis(molrs::Element::Si, "DZVP-MOLOPT-GTH"),
                 GthPotential(molrs::Element::Si, "GTH-PBE-q4")}};
}

/// @brief A one-string request along x.
BerryPolarization x_string_request()
{
    BerryPolarization berry;
    berry.set_strings(1, 2);
    berry.set_directions({true, false, false});
    return berry;
}
} // namespace

TEST(BerryPolarization, SetStringsRejectsShortStrings)
{
    BerryPolarization berry;
    EXPECT_THROW(berry.set_strings(0, 4), std::invalid_argument);
    EXPECT_THROW(berry.set_strings(2, 1), std::invalid_argument);
    EXPECT_EQ(berry.k_perp(), 2);
    EXPECT_EQ(berry.k_string(), 4);
}

TEST(BerryPolarization, ComputeRejectsUnbuiltMethod)
{
    ATV::cpu::Frame atoms = si_frame();
    GpwDft method{si_kinds(), /*cutoff_ry=*/50.0, ATV::cpu::xc::XCType::PADE};
    EXPECT_THROW((void)x_string_request().compute(method, atoms), std::logic_error);
}

TEST(BerryPolarization, ComputeRejectsSmearing)
{
    ATV::cpu::Frame atoms = si_frame();
    GpwDft method{si_kinds(), /*cutoff_ry=*/50.0, ATV::cpu::xc::XCType::PADE};
    method.build(atoms);
    method.set_smearing(ATV::electronic::Smearing::fermi_dirac);
    EXPECT_THROW((void)x_string_request().compute(method, atoms), std::invalid_argument);
}

TEST(BerryPolarization, SetDirectionsRejectsEmptySelection)
{
    auto berry = x_string_request();
    EXPECT_THROW(berry.set_directions({false, false, false}), std::invalid_argument);
    EXPECT_EQ(berry.directions(), (std::array{true, false, false}));
}

TEST(BerryPolarization, ComputeRejectsChargedFilling)
{
    auto atoms = si_frame();
    GpwDft method{si_kinds(), 50.0, ATV::cpu::xc::XCType::PADE};
    method.build(atoms);
    method.set_spin(2, 1);
    EXPECT_THROW((void)x_string_request().compute(method, atoms), std::invalid_argument);
}

TEST(BerryPolarization, ComputeRejectsOpenAxis)
{
    auto atoms = si_frame();
    GpwDft method{si_kinds(), 50.0, ATV::cpu::xc::XCType::PADE};
    method.build(atoms);
    atoms.box = ATV::cpu::Box(atoms.box.cell(), {true, true, false});
    EXPECT_THROW((void)x_string_request().compute(method, atoms), std::invalid_argument);
}

// Frozen inputs only, from 70a54a1b0c, PBE with one 240 Ry grid, relative cutoff
// 40 Ry, local potential on grid, eps_default 1e-12, lindep 1e-8 and SCF 1e-10.
// Each record stores sites (Z,x,y,z in bohr), transverse count, string length,
// mesh axis and each spin's occupied count and complex AO coefficients [k,AO,band].
// Only the independent phases and dipoles below are expected values.
namespace
{
BerryPolarizationResult frozen_polarization(atv_test::Reference& input)
{
    namespace gi = ATV::cpu::gpw::internal;
    constexpr double bohr = units::kBohrInAngstrom;
    constexpr auto h = molrs::Element::H;
    constexpr auto o = molrs::Element::O;
    constexpr auto si = molrs::Element::Si;
    GpwDft method{{{h, GaussianBasis(h, "DZV-GTH-PADE"), GthPotential(h, "GTH-PBE-q1")},
                   {o, GaussianBasis(o, "SZV-GTH-PADE"), GthPotential(o, "GTH-PBE-q6")},
                   {si, GaussianBasis(si, "DZVP-MOLOPT-GTH"), GthPotential(si, "GTH-PBE-q4")}},
                  240,
                  ATV::cpu::xc::XCType::PBE};
    method.set_eps_default(1e-12);
    std::vector<std::array<double, 4>> sites;
    input(sites);
    ATV::cpu::Frame frame(static_cast<int>(sites.size()));
    frame.box = ATV::cpu::Box::cubic(8 * bohr);
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        const auto& [number, x, y, z] = sites[i];
        frame.span(kAtom_atomic_number)[i] = static_cast<int>(number);
        frame.span(kAtom_x)[i] = static_cast<StorageReal>(x * bohr);
        frame.span(kAtom_y)[i] = static_cast<StorageReal>(y * bohr);
        frame.span(kAtom_z)[i] = static_cast<StorageReal>(z * bohr);
    }
    int perp{};
    int length{};
    int axis{};
    input(perp, length, axis);
    BerryPolarization berry;
    berry.set_strings(perp, length);
    GpwResult res;
    res.k_frac = berry.string_kpoints(axis);
    res.n_kpts = static_cast<int>(res.k_frac.size());
    const gi::GpwGeometry geometry(gi::GpwDftAccess::atoms_from_frame(method, frame), gi::cell_from_box(frame.box), 240,
                                   method.eps_default(), true, gi::GpwGridTables::none);
    const auto read_channel = [&](auto& matrices) {
        int count{};
        input(count);
        if (count > 0)
        {
            for (int k = 0; k < res.n_kpts; ++k)
            {
                auto& c = matrices.emplace_back(ATV::cpu::linalg::CplxMatrix::from_shape(
                    {static_cast<std::size_t>(geometry.ao.nb()), static_cast<std::size_t>(count)}));
                for (int i = 0; i < geometry.ao.nb(); ++i)
                {
                    for (int j = 0; j < count; ++j)
                    {
                        double re{};
                        double im{};
                        input(re, im);
                        c(i, j) = {re, im};
                    }
                }
            }
        }
        return count;
    };
    const int up = read_channel(res.C_k);
    const int down = read_channel(res.C_k_beta);
    if (down > 0)
        method.set_spin(up, down);
    method.build(frame);
    BerryPolarizationResult result;
    gi::berry_ions(result, method, frame);
    for (int dir = 0; dir < 3; ++dir)
    {
        if (dir == axis || perp == length)
            gi::berry_direction(result, berry, dir, axis, method, geometry, res);
    }
    return result;
}
} // namespace

TEST(BerryPolarization, BerryDirectionMatchesPeriodicMomentsAndSpinPhases)
{
    // CP2K 2026.2 Quickstep, settings and kinds above, CORE_PPL GRID,
    // EPS_EIGVAL 1e-8, EPS_SCF 1e-10. Gamma 8 x 8 x (8 J) supercell
    // of J copies, multiplicity 1+J for H3. MOMENTS PERIODIC Z / [Z]
    // in Debye. Project exp(-2 pi i z / (8 J)) into occupied MO_CUBES
    // STRIDE 1 (40 x 40 x 40J), removing (-1)^((J-1)*n_occ) per spin.
    // The second row of each molecule displaces site 2 by +0.04 bohr in z.
    atv_test::Reference input("gpw_berry_orbitals");
    constexpr double tau = 2 * std::numbers::pi;
    const auto moment = [&](double alpha, double beta, double dipole, double period, double quantum) {
        const auto p = frozen_polarization(input);
        EXPECT_EQ(p.quantum, quantum);
        EXPECT_GT(p.p_frac[2], -quantum / 2);
        EXPECT_LE(p.p_frac[2], quantum / 2);
        EXPECT_NEAR(std::remainder(p.phase_alpha[2] - alpha, tau) / tau, 0, 1e-5);
        EXPECT_NEAR(std::remainder(p.phase_beta[2] - beta, tau) / tau, 0, 1e-5);
        EXPECT_DOUBLE_EQ(p.phase_el[2], (p.phase_alpha[2] + p.phase_beta[2]) / 2);
        EXPECT_NEAR(std::remainder(p.p_frac[2] - dipole / period, quantum) / quantum, 0, 1e-5);
        EXPECT_NEAR(p.dipole_e_ang[2], p.p_frac[2] * 8 * units::kBohrInAngstrom, 1e-12);
        const double branch = (p.p_ion_frac[2] + p.p_el_frac[2] - p.p_frac[2]) / quantum;
        EXPECT_NEAR(branch, std::round(branch), 1e-12);
    };
    // H3 (3,3,3), (4.5,3.3,3.4), (3.6,5.7,4.8), UKS (2,1). J=2,2,3.
    moment(0.000335275374, -2.598609328361, -0.5501611, 40.66793966, 1);
    moment(-0.012405521163, -2.617062243138, -0.5487219, 40.66793966, 1);
    moment(0.000143918073, -2.600423556400, -0.8447166, 61.00190949, 1);
    // Water O (5,5,5), H (6.7,5,5.6), H (4.2,6.5,5.6), J=2.
    moment(2.897097348843, 2.897097348843, 2.935192, 40.66793966, 1);
    moment(2.887105852694, 2.887105852694, 3.009200, 40.66793966, 1);
    // Si (5,5,4), O (5.6,5.3,6.8), J=2.
    moment(1.921907132786, 1.921907132786, -11.72205, 40.66793966, 2);
    moment(1.802922834747, 1.802922834747, -12.04226, 40.66793966, 2);

    // CP2K 2026.2, H3 repeated 2x2x2, multiplicity 9. Apply (1 ± T1)(1 ± T2)/4
    // in 80^3 MO_CUBES (T translates by 8 bohr), average four unwrapped phases.
    const auto p = frozen_polarization(input);
    constexpr std::array alpha{0.537920527132, -0.670017645366, 0.003945027932};
    constexpr std::array beta{-2.970016138630, -2.575894524970, -2.586290382485};
    for (int d = 0; d < 3; ++d)
    {
        EXPECT_NEAR(std::remainder(p.phase_alpha[d] - alpha[d], tau) / tau, 0, 1e-5);
        EXPECT_NEAR(std::remainder(p.phase_beta[d] - beta[d], tau) / tau, 0, 1e-5);
    }

    // H2 (3,3,3), (3,3,4.4): inversion fixes the bond centre.
    // RKS then UKS (1,1), separate axial meshes followed by the shared mesh.
    constexpr std::array centre{3., 3., 3.7};
    for (int spin = 0; spin < 2; ++spin)
    {
        for (int mesh = 0; mesh < 4; ++mesh)
        {
            const auto bond = frozen_polarization(input);
            for (int d = 0; d < 3; ++d)
            {
                if (mesh != 3 && mesh != d)
                    continue;
                ASSERT_TRUE(bond.computed[d]);
                for (double phase : {bond.phase_alpha[d], bond.phase_beta[d], bond.phase_el[d]})
                    EXPECT_NEAR(phase, -tau * centre[d] / 8, 1e-5);
                EXPECT_NEAR(bond.p_frac[d], 0, 1e-5);
            }
        }
    }
}
