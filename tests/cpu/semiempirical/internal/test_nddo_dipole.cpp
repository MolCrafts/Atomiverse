/// @file tests/cpu/semiempirical/internal/test_nddo_dipole.cpp
/// @brief NDDO molecular dipoles from independent, fixed densities.
#include <array>
#include <vector>

#include <gtest/gtest.h>

#include "../qm_molecule_helpers.h"
#include "atomiverse/cpu/semiempirical/internal/nddo_dipole.h"
#include "nddo_dipole_helpers.h"

namespace
{
using namespace ATV;
using namespace ATV::cpu::semiempirical;
using namespace atv_test::semiempirical::dipole;

TEST(NddoDipole, NddoDipoleReproducesPointChargesAndTotalFromPackedDensity)
{
    for (const auto& pin : records())
    {
        SCOPED_TRACE(ATV::semiempirical::nddo_method_name(pin.method));
        SCOPED_TRACE(pin.sites.size());
        cpu::Frame frame(static_cast<int>(pin.sites.size()));
        auto x = frame.span(kAtom_x);
        auto y = frame.span(kAtom_y);
        auto z = frame.span(kAtom_z);
        for (std::size_t a = 0; a < pin.sites.size(); ++a)
        {
            const auto& site = pin.sites[a];
            frame.span(kAtom_atomic_number)[a] = site.number;
            x[a] = site.x;
            y[a] = site.y;
            z[a] = site.z;
        }
        const NDDOSystem system(frame, 0, 1, pin.method);
        const int n = system.n_orbitals;
        ASSERT_EQ(pin.diagonal.size(), static_cast<std::size_t>(n));
        std::vector<double> density(n * (n + 1) / 2);
        for (int i = 0; i < n; ++i)
            density[packed_index(i, i)] = pin.diagonal[i];
        std::vector<double> charges(pin.sites.size());
        atomic_charges_from_packed_density(system, density, charges);
        // Negative control: leave only the s-p entries out.
        const auto point = cpu::semiempirical::internal::nddo_dipole(system, density, charges, x, y, z);
        std::size_t k = 0;
        for (const auto& atom : system.atoms)
        {
            for (int p = atom.first_ao + 1; p <= atom.last_ao; ++p)
                density[packed_index(p, atom.first_ao)] = pin.sp.at(k++);
        }
        ASSERT_EQ(k, pin.sp.size());
        ATV::semiempirical::NDDOResult result;
        result.dipole_debye = cpu::semiempirical::internal::nddo_dipole(system, density, charges, x, y, z);
        // OUT prints 0.001 D steps. AUX retains the unrounded norm.
        for (int j = 0; j < 3; ++j)
        {
            EXPECT_NEAR(point[j], pin.point[j], 6e-4);
            EXPECT_NEAR((*result.dipole_debye)[j], pin.sum[j], 6e-4);
        }
        const auto norm = result.dipole_norm_debye();
        ASSERT_TRUE(norm.has_value());
        EXPECT_NEAR(*norm, pin.norm, 1e-5);
        EXPECT_GT(std::hypot(point[0] - pin.sum[0], point[1] - pin.sum[1], point[2] - pin.sum[2]), .75);
    }
}

TEST(NddoDipole, NddoDipoleDistinguishesNeutralHydrogenPairFromMissingResult)
{
    auto frame = atv_test::semiempirical::make_h2();
    const NDDOSystem system(frame, 0, 1);
    const std::vector<double> density{1, 1, 1};
    std::array<double, 2> charges{};
    atomic_charges_from_packed_density(system, density, charges);
    ATV::semiempirical::NDDOResult result;
    EXPECT_FALSE(result.dipole_norm_debye());
    result.dipole_debye = cpu::semiempirical::internal::nddo_dipole(system, density, charges, frame.span(kAtom_x),
                                                                    frame.span(kAtom_y), frame.span(kAtom_z));
    EXPECT_EQ(result.dipole_debye.value(), Moment{});
    EXPECT_EQ(result.dipole_norm_debye(), 0.);
}
} // namespace
