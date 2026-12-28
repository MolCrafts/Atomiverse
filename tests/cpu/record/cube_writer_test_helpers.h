/// @file tests/cpu/record/cube_writer_test_helpers.h
/// @brief Synthetic determinant, cube-file parser and output-step driver shared
///        by test_density_cube_writer.cpp and test_orbital_cube_writer.cpp.
#pragma once

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <fstream>
#include <memory>
#include <numbers>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/scf/mean_field_method.h"

namespace atv_test {
namespace record {

/// @brief Two normalized s Gaussians of exponent 1 on the x axis with one
///        orbital on each: MO 0 is \(+g_0\) (doubly occupied), MO 1 is
///        \(-g_1\) (empty).
struct TwoGaussians {
    static constexpr double kSeparation = 1.4; ///< [Bohr]
    double alpha = 1.0;                        ///< [1/Bohr²]
    double coeff = std::pow(2.0 / std::numbers::pi, 0.75);
    std::shared_ptr<bool> ready = std::make_shared<bool>(true);

    /// @brief Gaussian `centre` at a point [Bohr^-3/2].
    double value(int centre, double x, double y, double z) const {
        const double dx = x - centre * kSeparation;
        return coeff * std::exp(-alpha * (dx * dx + y * y + z * z));
    }

    /// @brief Handle of the determinant; borrows this object.
    ATV::cpu::scf::MeanFieldOutputs outputs() const {
        using namespace ATV::cpu::scf;
        ATV::cpu::scf::MeanFieldOutputs out;
        out.result = std::make_shared<SlaterDeterminant>(
            RealMatrix{{1.0, 0.0}, {0.0, -1.0}}, RealVector{-0.5, 0.5},
            RealVector{1.0, 0.0}, 1);
        out.shells = std::make_shared<std::vector<native::Shell>>(
            std::vector<native::Shell>{
                {1, &alpha, &coeff, {0, 0, 0}, 0, 0},
                {1, &alpha, &coeff, {kSeparation, 0, 0}, 0, 0}});
        out.ready = ready;
        return out;
    }
};

/// @brief H2 with its second atom at `x` [Å].
inline ATV::cpu::Frame make_h2(double x) {
    ATV::cpu::Frame f(2);
    f.span(ATV::kAtom_x)[1] = x;
    f.span(ATV::kAtom_atomic_number)[0] = 1;
    f.span(ATV::kAtom_atomic_number)[1] = 1;
    f.box = ATV::cpu::Box::cubic(100.0);
    return f;
}

/// @brief Contents of a cube file with diagonal axes, lengths in Bohr.
struct ParsedCube {
    std::vector<std::array<double, 3>> atoms;
    std::array<double, 3> origin;
    std::array<int, 3> dims;
    std::array<double, 3> spacing;
    std::vector<double> values;
};

inline ParsedCube parse_cube(const std::string& path) {
    std::ifstream is(path);
    if (!is)
        throw std::runtime_error("parse_cube: cannot open " + path);
    std::string line;
    std::getline(is, line); // title1
    std::getline(is, line); // title2
    ParsedCube c;
    int n_atoms = 0;
    is >> n_atoms >> c.origin[0] >> c.origin[1] >> c.origin[2];
    for (int axis = 0; axis < 3; ++axis) {
        std::array<double, 3> step{};
        is >> c.dims[axis] >> step[0] >> step[1] >> step[2];
        c.spacing[axis] = step[axis];
    }
    for (int a = 0; a < n_atoms; ++a) {
        int z = 0;
        double q = 0;
        std::array<double, 3> p{};
        is >> z >> q >> p[0] >> p[1] >> p[2];
        c.atoms.push_back(p);
    }
    for (double v; is >> v;)
        c.values.push_back(v);
    return c;
}

/// @brief Every sample equals `expected(x, y, z)` at the file's five decimals
///        (primitives below 1e-15 are screened).
inline void expect_samples(const ParsedCube& c, auto expected) {
    ASSERT_EQ(c.values.size(), std::size_t(c.dims[0]) * c.dims[1] * c.dims[2]);
    std::size_t i = 0;
    for (int ix = 0; ix < c.dims[0]; ++ix)
        for (int iy = 0; iy < c.dims[1]; ++iy)
            for (int iz = 0; iz < c.dims[2]; ++iz, ++i) {
                const double want = expected(c.origin[0] + ix * c.spacing[0],
                                             c.origin[1] + iy * c.spacing[1],
                                             c.origin[2] + iz * c.spacing[2]);
                ASSERT_NEAR(c.values[i], want, 2e-5 * std::abs(want) + 1e-15)
                    << ix << " " << iy << " " << iz;
            }
}

/// @brief Drive `writer` as a loop does: setup at step 0, `iterations`
///        completed iterations, then the forced output of an early stop. Atom 1
///        is at `1 + step` Å.
inline void drive_output(auto& writer, int iterations, bool early_stop) {
    ATV::cpu::Context ctx;
    auto frame = make_h2(1.0);
    writer.setup_output({ctx, frame, 0, 0});
    for (int step = 0; step < iterations; ++step) {
        frame.span(ATV::kAtom_x)[1] = 2.0 + step;
        writer.launch({ctx, frame, 0, step});
    }
    if (early_stop)
        writer.final_output({ctx, frame, 0, iterations});
}

/// @brief The file holds the state of completed iteration `step`.
inline void expect_state_of_step(const std::string& path, int step) {
    const auto cube = parse_cube(path);
    ASSERT_EQ(cube.atoms.size(), 2u);
    EXPECT_NEAR(cube.atoms[1][0], (1.0 + step) * ATV::units::kAngstromInBohr,
                2e-6);
}

} // namespace record
} // namespace atv_test
