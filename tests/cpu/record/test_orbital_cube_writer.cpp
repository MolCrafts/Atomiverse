/// @file tests/cpu/record/test_orbital_cube_writer.cpp
/// @brief Unit tests of `cpu::recorder::OrbitalCubeWriter`
///        (cpu/record/orbital_cube_writer.h): the constructor guard, the
///        samples and phase gauge of a synthetic orbital, and the output steps of a
///        loop (setup is step 0, iteration i ends at step i + 1).

#include <gtest/gtest.h>

#include <filesystem>
#include <limits>
#include <stdexcept>
#include <string>

#include <unistd.h>

#include "atomiverse/cpu/record/orbital_cube_writer.h"
#include "atomiverse/cpu/scf/mean_field_method.h"

#include "cpu/record/cube_writer_test_helpers.h"

using namespace ATV;

namespace cube_test = atv_test::record;

namespace
{

constexpr cpu::recorder::CubeGrid kLobeGrid{{0, 0, 0}, {5, 2, 6}, {0.25, 0.25, 0.25}};

std::string fresh_tmp(const std::string& stem)
{
    const auto path = std::filesystem::temp_directory_path() / (stem + std::to_string(::getpid()) + ".cube");
    std::filesystem::remove(path);
    return path.string();
}

} // namespace

TEST(OrbitalCubeWriter, ConstructorRejectsNullHandle)
{
    cpu::scf::MeanFieldOutputs empty{};
    EXPECT_THROW(cpu::recorder::OrbitalCubeWriter(empty, "/tmp/x.cube", 0, cpu::recorder::OrbitalSpin::Alpha),
                 std::invalid_argument);
}

TEST(OrbitalCubeWriter, ConstructorRejectsEmptyExplicitGrid)
{
    const cube_test::TwoGaussians gaussians;
    const cpu::recorder::CubeGrid grid{{}, {0, 1, 1}, {1, 1, 1}};
    EXPECT_THROW(
        cpu::recorder::OrbitalCubeWriter(gaussians.outputs(), "empty.cube", 0, cpu::recorder::OrbitalSpin::Alpha, grid),
        std::invalid_argument);
}

TEST(OrbitalCubeWriter, SetupOutputRejectsNonfiniteSamplesAndAllowsRetry)
{
    cube_test::TwoGaussians gaussians;
    const auto path = fresh_tmp("atv_mo_retry_");
    const cpu::recorder::CubeGrid grid{{}, {1, 1, 1}, {1, 1, 1}};
    cpu::recorder::OrbitalCubeWriter writer{gaussians.outputs(), path, 0, cpu::recorder::OrbitalSpin::Alpha, grid};
    const double coeff = gaussians.coeff;
    gaussians.coeff = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(cube_test::drive_output(writer, 0, false), std::invalid_argument);
    EXPECT_FALSE(std::filesystem::exists(path));
    EXPECT_EQ(writer.last_step_written(), -1);
    EXPECT_EQ(writer.n_writes(), 0);
    gaussians.coeff = coeff;
    cube_test::drive_output(writer, 0, false);
    EXPECT_EQ(writer.last_step_written(), 0);
    EXPECT_EQ(writer.n_writes(), 1);
    EXPECT_TRUE(std::filesystem::remove(path));
}

// The coefficient of MO 1 is negative. The largest lobe is written positive, so
// viewers that draw only the positive isosurface show it.
TEST(OrbitalCubeWriter, LaunchWritesOrbitalWithPositiveLargestLobe)
{
    const cube_test::TwoGaussians gaussians;
    for (int mo : {0, 1})
    {
        SCOPED_TRACE(mo);
        const auto path = fresh_tmp("atv_mo_");
        cpu::recorder::OrbitalCubeWriter writer{gaussians.outputs(), path, mo, cpu::recorder::OrbitalSpin::Alpha,
                                                /*padding=*/3.0,
                                                /*spacing=*/0.25};
        cube_test::drive_output(writer, 1, false);
        cube_test::expect_samples(cube_test::parse_cube(path),
                                  [&](double x, double y, double z) { return gaussians.value(mo, x, y, z); });
        std::filesystem::remove(path);
    }
}

// Budget exhausted at stride 2 over 3 iterations: 0 and 2 only.
TEST(OrbitalCubeWriter, LaunchWritesOnStrideOnly)
{
    const cube_test::TwoGaussians gaussians;
    const auto path = fresh_tmp("atv_mo_steps_");
    cpu::recorder::OrbitalCubeWriter writer{gaussians.outputs(), path, 0, cpu::recorder::OrbitalSpin::Alpha,
                                            /*padding=*/1.0,
                                            /*spacing=*/0.5,
                                            /*stride=*/2};
    cube_test::drive_output(writer, 3, /*early_stop=*/false);
    EXPECT_EQ(writer.n_writes(), 2);
    EXPECT_EQ(writer.last_step_written(), 2);
    cube_test::expect_state_of_step(path, 2);
    std::filesystem::remove(path);
}

TEST(OrbitalCubeWriter, LaunchSelectsPureDSpinAndFlipsOnlyNegativePeak)
{
    using cpu::recorder::OrbitalSpin;
    using cube_test::PureD;
    // The largest |alpha| sample is on the z axis. The largest |beta|
    // sample is on the x axis, where the supplied beta orbital is negative.
    for (const auto spin : {OrbitalSpin::Alpha, OrbitalSpin::Beta})
    {
        SCOPED_TRACE(spin == OrbitalSpin::Alpha ? "alpha" : "beta");
        const auto path = fresh_tmp("atv_mo_d_");
        cpu::recorder::OrbitalCubeWriter writer{PureD::outputs(true), path, 0, spin, kLobeGrid};
        cube_test::drive_output(writer, 1, false);
        cube_test::expect_samples(
            cube_test::parse_cube(path),
            [spin](double x, double y, double z) {
                return spin == OrbitalSpin::Alpha ? PureD::alpha(x, y, z) : -PureD::beta(x, y, z);
            },
            1e-10);
        std::filesystem::remove(path);
    }
}

TEST(OrbitalCubeWriter, SetupOutputRejectsIncompatibleBasisBeforeWriting)
{
    const auto path = fresh_tmp("atv_mo_bad_");
    for (const auto& handle : cube_test::incompatible_bases())
    {
        cpu::recorder::OrbitalCubeWriter writer{handle, path, 0};
        EXPECT_THROW(cube_test::drive_output(writer, 0, false), std::invalid_argument);
        EXPECT_FALSE(std::filesystem::exists(path));
        EXPECT_EQ(writer.n_writes(), 0);
        EXPECT_EQ(writer.last_step_written(), -1);
    }
}

// A real spinor stores both components in one column. The beta rows
// start after the five spherical AOs, for the six Cartesian d functions.
TEST(OrbitalCubeWriter, LaunchProjectsBetaComponentOfSphericalSpinor)
{
    using namespace cpu::scf;
    auto handle = cube_test::PureD::outputs();
    const RealMatrix spinor{{0.6}, {0.}, {0.}, {0.}, {0.}, {0.}, {0.}, {0.}, {0.}, {-0.8}};
    handle.result = std::make_shared<SlaterDeterminant>(SlaterDeterminant::Generalized{}, spinor, RealVector{-0.5},
                                                        RealVector{1.}, 1);
    const auto path = fresh_tmp("atv_mo_spinor_");
    cpu::recorder::OrbitalCubeWriter writer{handle, path, 0, cpu::recorder::OrbitalSpin::Beta, kLobeGrid};
    cube_test::drive_output(writer, 1, false);
    cube_test::expect_samples(
        cube_test::parse_cube(path),
        [](double x, double y, double z) { return -0.8 * cube_test::PureD::beta(x, y, z); }, 1e-10);
    std::filesystem::remove(path);
}
