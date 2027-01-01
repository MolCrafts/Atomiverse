/// @file tests/cpu/semiempirical/internal/test_dftb3_density_workspace.cpp
/// @brief Reuse of the molecular 3ob density workspace after displacements.

#include <algorithm>
#include <array>

#include <gtest/gtest.h>

#include "cpu/semiempirical/internal/dftb3_density_helpers.h"

using namespace ATV;
using namespace ATV::cpu::semiempirical;
using namespace atv_test::semiempirical::dftb3;

namespace qm = atv_test::semiempirical;

TEST(Dftb3Density, PublishRefreshesTheSameWorkspaceOnDisplacedWater)
{
    // DFTB+ 26.1, 3ob-3-1 ThirdOrderFull, H(s), O(sp), HubbardDerivs -0.1857,
    // -0.1575 Ha, damping 4, 0 K, SCCTolerance 1e-10 e. VelocityVerlet from rest,
    // step 0.1 fs, O 15.9994 amu, H 1.00794 amu. Input in Bohr from positions
    // (5,5,5), (5.98,5.02,4.97), (4.74,5.96,5.12) in angstroms.
    // Snapshots 2 and 4: geo_end.gen and results.tag extrapolated0_energy
    // (potential only), gross_atomic_charges, forces in atomic units.
    auto frame = qm::make_water();
    units::annotate(frame, "metal");
    DFTB3 method{DftbSkSet::ThreeOb};
    cpu::semiempirical::internal::Dftb3Density density(frame, method, true);
    const auto check = [&](const std::array<std::array<double, 3>, 3>& xyz, DensityResult expected) {
        // Undo the writer's angstrom per Bohr before converting to run units.
        constexpr double scale = units::kBohrInAngstrom / 0.529177249;
        for (int i = 0; i < 3; ++i)
        {
            frame.span(kAtom_x)[i] = xyz[i][0] * scale;
            frame.span(kAtom_y)[i] = xyz[i][1] * scale;
            frame.span(kAtom_z)[i] = xyz[i][2] * scale;
        }
        expected.energy *= units::kHartreeInEv;
        for (auto& atom : expected.forces)
        {
            for (auto& component : atom)
                component *= units::kHartreeInEv * units::kAngstromInBohr;
        }
        for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
            std::fill_n(frame.span(key).data(), 3, 0.);
        apply_density_map(frame, method, density, expected, true, true, nullptr);
        expected.expect_energy_and_charges(frame);
        expected.expect_forces(frame);
    };
    check({{{5.000009389, 5.000026591, 5.000003107},
            {5.979824299, 5.019935612, 4.969998651},
            {4.740033145, 5.959648798, 5.119958474}}},
          {-4.06899876678418,
           {-0.703529881503282, 0.353570439608368, 0.349959441894914},
           {{0.0144943210383399, 0.0420657734700780, 0.00440443865900199},
            {-0.0177691972587001, -0.00657144924518548, -0.000176687361614084},
            {0.00327487622036016, -0.0354943242248925, -0.00422775129738791}}});
    check({{{5.000036386, 5.000104961, 5.000011312},
            {5.979298640, 5.019741489, 4.969993457},
            {4.740130269, 5.958598928, 5.119833414}}},
          {-4.06909682621164,
           {-0.703732003174976, 0.353619225783697, 0.350112777391279},
           {{0.0142748057067828, 0.0412814708568902, 0.00432064632461435},
            {-0.0173533242380737, -0.00655223622151650, -0.000188173247264259},
            {0.00307851853129083, -0.0347292346353738, -0.00413247307735009}}});
}
