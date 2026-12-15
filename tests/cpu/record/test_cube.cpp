/// @file tests/cpu/record/test_cube.cpp
/// @brief Unit tests of the cube-file helpers in `cpu/record/cube.h`: the
///        `DensityGrid` overload of `write_cube` keeps the half-open sample
///        grid of `eval_density_grid`, writes a full-precision header, and
///        rejects an invalid grid before creating the file.

#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <system_error>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/observe/density.h"
#include "atomiverse/cpu/record/cube.h"
#include "atomiverse/cpu/units/frame.h"

using namespace ATV;

namespace {

/// @brief Temporary cube path removed on scope exit.
struct CubeFile {
    std::filesystem::path path;
    explicit CubeFile(const char* stem)
        : path(std::filesystem::temp_directory_path()
               / (std::string(stem) + ".cube")) {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
    ~CubeFile() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
};

/// @brief 2x3x4 grid with an origin that needs more than 6 decimals.
cpu::DensityGrid density_grid() {
    cpu::DensityGrid grid;
    grid.nx = 2;
    grid.ny = 3;
    grid.nz = 4;
    grid.ox = 100.00000001;
    grid.oy = -2.25;
    grid.oz = 0.125;
    grid.lx = 4.0;
    grid.ly = 9.0;
    grid.lz = 2.0;
    for (int i = 0; i < 24; ++i)
        grid.rho.push_back(0.125 * (i + 1));
    return grid;
}

/// @brief One hydrogen at the grid origin, positions in Angstrom.
cpu::Frame hydrogen() {
    cpu::Frame frame(1);
    frame.span(kAtom_atomic_number)[0] = 1;
    frame.span(kAtom_x)[0] = 100.00000001;
    frame.span(kAtom_y)[0] = -2.25;
    frame.span(kAtom_z)[0] = 0.125;
    units::annotate(frame, "metal");
    return frame;
}

} // namespace

TEST(Cube, WriteCubeDensityGridKeepsHalfOpenSamplesAtFullPrecision) {
    const auto frame = hydrogen();
    const auto grid = density_grid();
    CubeFile output("atv_test_cube_density_grid");
    cpu::recorder::write_cube(output.path.string(), "density", "samples",
                              frame, grid);

    std::ifstream input(output.path);
    ASSERT_TRUE(input.good());
    std::string line;
    std::getline(input, line);
    EXPECT_EQ(line, "density");
    std::getline(input, line);
    EXPECT_EQ(line, "samples");
    constexpr double bohr = units::kAngstromInBohr;
    int count = 0;
    double x = 0, y = 0, z = 0;
    ASSERT_TRUE(bool(input >> count >> x >> y >> z));
    EXPECT_EQ(count, 1);
    EXPECT_NEAR(x, grid.ox * bohr, 1e-12);
    EXPECT_NEAR(y, grid.oy * bohr, 1e-14);
    EXPECT_NEAR(z, grid.oz * bohr, 1e-14);
    const int dims[] = {2, 3, 4};
    const double spacing[] = {2.0, 3.0, 0.5}; // extent / N [Angstrom]
    for (int axis = 0; axis < 3; ++axis) {
        ASSERT_TRUE(bool(input >> count >> x >> y >> z));
        EXPECT_EQ(count, dims[axis]);
        EXPECT_NEAR(x, axis == 0 ? spacing[0] * bohr : 0.0, 1e-14);
        EXPECT_NEAR(y, axis == 1 ? spacing[1] * bohr : 0.0, 1e-14);
        EXPECT_NEAR(z, axis == 2 ? spacing[2] * bohr : 0.0, 1e-14);
    }
    double charge = 0;
    ASSERT_TRUE(bool(input >> count >> charge >> x >> y >> z));
    EXPECT_EQ(count, 1);
    EXPECT_NEAR(x, grid.ox * bohr, 1e-12);
    for (double expected : grid.rho) {
        double value = 0;
        ASSERT_TRUE(bool(input >> value));
        EXPECT_DOUBLE_EQ(value, expected);
    }
    double extra = 0;
    EXPECT_FALSE(bool(input >> extra));
}

TEST(Cube, WriteCubeDensityGridRejectsInvalidGridBeforeCreatingFile) {
    const auto frame = hydrogen();
    CubeFile output("atv_test_cube_invalid_grid");
    auto grid = density_grid();
    grid.nx = 0;
    EXPECT_THROW(cpu::recorder::write_cube(output.path.string(), "d", "s",
                                           frame, grid),
                 std::invalid_argument);
    grid = density_grid();
    grid.lx = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(cpu::recorder::write_cube(output.path.string(), "d", "s",
                                           frame, grid),
                 std::invalid_argument);
    grid = density_grid();
    grid.rho.pop_back();
    EXPECT_THROW(cpu::recorder::write_cube(output.path.string(), "d", "s",
                                           frame, grid),
                 std::invalid_argument);
    EXPECT_FALSE(std::filesystem::exists(output.path));
}

TEST(Cube, WriteCubeThrowsWhenTheFileCannotBeOpened) {
    const auto frame = hydrogen();
    const auto grid = density_grid();
    const auto path = std::filesystem::temp_directory_path()
                      / "atv_test_cube_missing_dir" / "out.cube";
    EXPECT_THROW(cpu::recorder::write_cube(path.string(), "d", "s", frame,
                                           grid),
                 std::runtime_error);
}
