/// @file tests/cpu/semiempirical/internal/test_dftb3_density.cpp
/// @brief Periodic 3ob density and forces for different k-point quadratures.
/// See test_dftb3_density_ions.cpp for molecular charges, test_dftb3_density_stress.cpp
/// for cell stress and test_dftb3_density_third_order.cpp for the cubic energy.

#include <cmath>
#include <string_view>

#include <gtest/gtest.h>

#include "cpu/semiempirical/internal/dftb3_density_helpers.h"

using namespace ATV;
using namespace ATV::cpu::semiempirical;
using namespace atv_test::semiempirical::dftb3;

TEST(Dftb3Density, PopulationsMatchPeriodicKPointQuadratures)
{
    const auto check_cell = [](const cpu::Frame& cell, const KMeshPins& pins) {
        SCOPED_TRACE(cell.nlocal());
        const auto check = [&](std::string_view name, const DFTB3::Sampling& sampling, const DensityResult& expected) {
            SCOPED_TRACE(name);
            auto frame = cell;
            update_density(frame, sampling, expected);
            expected.expect_energy_and_charges(frame);
            expected.expect_forces(frame);
            if (name != "gamma")
            {
                EXPECT_GT(std::abs(frame.meta.get(kEnergy) - pins.gamma.energy), 1e-3);
            }
        };
        check("gamma", electronic::KPointList{{{0, 0, 0}}, {7}}, pins.gamma);
        check("full", electronic::MonkhorstPack{{3, 1, 1}, false, false}, pins.full);
        check("folded", electronic::MonkhorstPack{{3, 1, 1}}, pins.full);
        check("even", electronic::MonkhorstPack{{2, 1, 1}, false, false}, pins.even);
        check("weighted", electronic::KPointList{{{0, 0, 0}, {.25, 0, 0}}, {1, 3}}, pins.weighted);
    };
    check_cell(periodic_water(), kmesh_pins()[0]);
    check_cell(distorted_diamond(), kmesh_pins()[1]);
}
