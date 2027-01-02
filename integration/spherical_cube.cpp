/// @file integration/spherical_cube.cpp
/// @brief A doubly occupied molecular orbital accounts for both electrons of H2.
#include <gtest/gtest.h>

#include <cmath>
#include <filesystem>
#include <numeric>

#include "atomiverse/core/stage.h"
#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/record/density_cube_writer.h"
#include "atomiverse/cpu/record/orbital_cube_writer.h"
#include "atomiverse/cpu/scf/methods.h"
#include "cpu/record/cube_writer_test_helpers.h"
#include "cpu/record/mrec_helpers.h"

namespace
{
using namespace ATV;

TEST(SphericalCube, HydrogenDensityAndOccupiedOrbitalCarryTwoElectrons)
{
    // H2 at 1.6 Bohr. def2-TZVPPD includes a pure d shell on each H.
    constexpr double half_bond = 0.8;
    auto frame = atv_test::record::make_h2(2 * half_bond * units::kBohrInAngstrom);
    cpu::scf::RHF rhf{cpu::scf::BasisSet::Def2TZVPPD};
    rhf.set_compute_force(false);
    const auto handle = rhf.result_handle();
    const auto rho_path = atv_test::fresh_tmp_store("h2_density.cube");
    const auto mo_path = atv_test::fresh_tmp_store("h2_orbital.cube");

    // Midpoints in one octant about the bond centre. Reflections recover
    // the full grid. Resolve the 34 Bohr^-2 primitive and include the
    // diffuse 0.096 Bohr^-2 tail out to at least 8 Bohr from each nucleus.
    constexpr double h = 0.125;
    const cpu::recorder::CubeGrid grid{{half_bond + h / 2, h / 2, h / 2}, {72, 64, 64}, {h, h, h}};
    cpu::Evaluate eval;
    eval.set_units("metal");
    eval.on(evaluate::Phase::evaluate).add(std::move(rhf));
    eval.on(evaluate::Phase::finalize).add(cpu::recorder::DensityCubeWriter{handle, rho_path, grid});
    eval.on(evaluate::Phase::finalize)
        .add(cpu::recorder::OrbitalCubeWriter{handle, mo_path, 0, cpu::recorder::OrbitalSpin::Alpha, grid});
    eval.build();
    eval.run(frame);

    ASSERT_TRUE(*handle.ready);
    ASSERT_GT(handle.c2s->shape()[0], handle.c2s->shape()[1]);
    const auto rho = atv_test::record::parse_cube(rho_path);
    const auto mo = atv_test::record::parse_cube(mo_path);
    std::filesystem::remove(rho_path);
    std::filesystem::remove(mo_path);
    ASSERT_EQ(rho.values.size(), static_cast<std::size_t>(grid.n_points()));
    ASSERT_EQ(mo.values.size(), rho.values.size());
    const double charge = 8 * grid.voxel() * std::accumulate(rho.values.begin(), rho.values.end(), 0.);
    const double norm =
        8 * grid.voxel() * std::inner_product(mo.values.begin(), mo.values.end(), mo.values.begin(), 0.);
    EXPECT_NEAR(charge, 2., 1e-6);
    EXPECT_NEAR(norm, 1., 1e-6);
    // Each field is printed to six significant figures. Squaring the
    // orbital doubles its rounding error before comparison with density.
    for (std::size_t i = 0; i < rho.values.size(); ++i)
        ASSERT_NEAR(rho.values[i], 2 * mo.values[i] * mo.values[i], std::max(1e-10, 1.5e-5 * rho.values[i])) << i;
}
} // namespace
