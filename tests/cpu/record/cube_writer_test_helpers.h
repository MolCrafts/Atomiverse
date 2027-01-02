/// @file tests/cpu/record/cube_writer_test_helpers.h
/// @brief Synthetic determinant, cube-file parser and output-step driver shared
///        by test_density_cube_writer.cpp and test_orbital_cube_writer.cpp.
#pragma once

#include <gtest/gtest.h>

#include <algorithm>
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

namespace atv_test::record
{

/// @brief Two normalized s Gaussians of exponent 1 on the x axis with one
///        orbital on each: MO 0 is \(+g_0\) (doubly occupied), MO 1 is
///        \(-g_1\) (empty).
struct TwoGaussians
{
    static constexpr double kSeparation = 1.4; ///< [Bohr]
    double alpha = 1.0;                        ///< [1/Bohr²]
    double coeff = std::pow(2.0 / std::numbers::pi, 0.75);
    std::shared_ptr<bool> ready = std::make_shared<bool>(true);

    /// @brief Gaussian `centre` at a point [Bohr^-3/2].
    [[nodiscard]] double value(int centre, double x, double y, double z) const
    {
        const double dx = x - centre * kSeparation;
        return coeff * std::exp(-alpha * (dx * dx + y * y + z * z));
    }

    /// @brief Handle of the determinant; borrows this object.
    [[nodiscard]] ATV::cpu::scf::MeanFieldOutputs outputs() const
    {
        using namespace ATV::cpu::scf;
        ATV::cpu::scf::MeanFieldOutputs out;
        out.result = std::make_shared<SlaterDeterminant>(RealMatrix{{1.0, 0.0}, {0.0, -1.0}}, RealVector{-0.5, 0.5},
                                                         RealVector{1.0, 0.0}, 1);
        out.shells = std::make_shared<std::vector<native::Shell>>(std::vector<native::Shell>{
            {1, &alpha, &coeff, {0, 0, 0}, 0, 0}, {1, &alpha, &coeff, {kSeparation, 0, 0}, 0, 0}});
        out.ready = ready;
        return out;
    }
};

/// @brief Normalized d primitives of exponent 1 Bohr^-2. Cartesian rows are
/// xx, xy, xz, yy, yz, zz. Pure columns are xy, yz, z2, xz, x2-y2.
struct PureD
{
    static constexpr double exponent = 1.;
    static inline const double mixed = 4 * std::pow(2. / std::numbers::pi, 0.75);
    static inline const double diagonal = mixed / std::numbers::sqrt3;

    static ATV::cpu::scf::MeanFieldOutputs outputs(bool unrestricted = false)
    {
        using namespace ATV::cpu::scf;
        auto shells = std::make_shared<std::vector<native::Shell>>();
        for (int i = 0; i < 6; ++i)
        {
            const double* norm = i == 0 || i == 3 || i == 5 ? &diagonal : &mixed;
            shells->push_back({1, &exponent, norm, {0, 0, 0}, 2, i});
        }
        const double h = std::numbers::sqrt3 / 2;
        const xt::xtensor<double, 2> transform{{0, 0, -0.5, 0, h},  {1, 0, 0, 0, 0}, {0, 0, 0, 1, 0},
                                               {0, 0, -0.5, 0, -h}, {0, 1, 0, 0, 0}, {0, 0, 1, 0, 0}};
        MeanFieldOutputs out;
        out.shells = shells;
        out.c2s = std::make_shared<xt::xtensor<double, 2>>(transform);
        out.ready = std::make_shared<bool>(true);
        const RealMatrix a{{0.6}, {0.}, {0.8}, {0.}, {0.}};
        if (unrestricted)
        {
            const RealMatrix b{{0.}, {0.}, {0.}, {0.}, {-1.}};
            out.result = std::make_shared<SlaterDeterminant>(a, RealVector{-0.5}, RealVector{1.}, 1, b,
                                                             RealVector{-0.4}, RealVector{1.}, 1);
        }
        else
        {
            out.result = std::make_shared<SlaterDeterminant>(a, RealVector{-0.5}, RealVector{1.}, 1);
        }
        return out;
    }

    // Independent real solid harmonics. In the normalized exp(-2 r^2)
    // measure, <x^2> = 1/4, <x^4> = 3/16 and <x^2 y^2> = 1/16.
    static double alpha(double x, double y, double z)
    {
        const double g = std::pow(2. / std::numbers::pi, 0.75) * std::exp(-x * x - y * y - z * z);
        return g * (0.6 * 4 * x * y + 0.8 * 2 / std::numbers::sqrt3 * (2 * z * z - x * x - y * y));
    }

    static double beta(double x, double y, double z)
    {
        const double g = std::pow(2. / std::numbers::pi, 0.75) * std::exp(-x * x - y * y - z * z);
        return -2 * (x * x - y * y) * g;
    }
};

/// @brief Six Cartesian functions and five AO rows with a missing
/// transform, a wrong Cartesian count, or a wrong determinant count.
inline auto incompatible_bases()
{
    using Transform = xt::xtensor<double, 2>;
    std::array<ATV::cpu::scf::MeanFieldOutputs, 3> cases;
    cases.fill(PureD::outputs());
    cases[0].c2s.reset();
    cases[1].c2s = std::make_shared<Transform>(Transform::from_shape({5, 5}));
    cases[2].c2s = std::make_shared<Transform>(Transform::from_shape({6, 6}));
    return cases;
}

/// @brief H2 with its second atom at `x` [Å].
inline ATV::cpu::Frame make_h2(double x)
{
    ATV::cpu::Frame f(2);
    f.span(ATV::kAtom_x)[1] = x;
    f.span(ATV::kAtom_atomic_number)[0] = 1;
    f.span(ATV::kAtom_atomic_number)[1] = 1;
    f.box = ATV::cpu::Box::cubic(100.0);
    return f;
}

/// @brief Contents of a cube file with diagonal axes, lengths in Bohr.
struct ParsedCube
{
    std::vector<std::array<double, 3>> atoms;
    std::array<double, 3> origin{};
    std::array<int, 3> dims{};
    std::array<double, 3> spacing{};
    std::vector<double> values;
};

inline ParsedCube parse_cube(const std::string& path)
{
    std::ifstream is(path);
    if (!is)
        throw std::runtime_error("parse_cube: cannot open " + path);
    std::string line;
    std::getline(is, line); // title1
    std::getline(is, line); // title2
    ParsedCube c;
    int n_atoms = 0;
    is >> n_atoms >> c.origin[0] >> c.origin[1] >> c.origin[2];
    for (int axis = 0; axis < 3; ++axis)
    {
        std::array<double, 3> step{};
        is >> c.dims[axis] >> step[0] >> step[1] >> step[2];
        c.spacing[axis] = step[axis];
    }
    for (int a = 0; a < n_atoms; ++a)
    {
        int z = 0;
        double q = 0;
        std::array<double, 3> p{};
        is >> z >> q >> p[0] >> p[1] >> p[2];
        c.atoms.push_back(p);
    }
    for (double v = 0; is >> v;)
        c.values.push_back(v);
    return c;
}

/// @brief Every sample equals `expected(x, y, z)` at the file's five decimals
///        (primitives below 1e-15 are screened).
inline void expect_samples(const ParsedCube& c, auto expected, double floor = 1e-15)
{
    ASSERT_EQ(c.values.size(), std::size_t(c.dims[0]) * c.dims[1] * c.dims[2]);
    std::size_t i = 0;
    for (int ix = 0; ix < c.dims[0]; ++ix)
    {
        for (int iy = 0; iy < c.dims[1]; ++iy)
        {
            for (int iz = 0; iz < c.dims[2]; ++iz, ++i)
            {
                const double want = expected(c.origin[0] + ix * c.spacing[0], c.origin[1] + iy * c.spacing[1],
                                             c.origin[2] + iz * c.spacing[2]);
                ASSERT_NEAR(c.values[i], want, std::max(6e-6 * std::abs(want), floor)) << ix << " " << iy << " " << iz;
            }
        }
    }
}

/// @brief Drive `writer` as a loop does: setup at step 0, `iterations`
///        completed iterations, then the forced output of an early stop. Atom 1
///        is at `1 + step` Å.
inline void drive_output(auto& writer, int iterations, bool early_stop)
{
    ATV::cpu::Context ctx;
    auto frame = make_h2(1.0);
    writer.setup_output({ctx, frame, 0, 0});
    for (int step = 0; step < iterations; ++step)
    {
        frame.span(ATV::kAtom_x)[1] = 2.0 + step;
        writer.launch({ctx, frame, 0, step});
    }
    if (early_stop)
        writer.final_output({ctx, frame, 0, iterations});
}

/// @brief The file holds the state of completed iteration `step`.
inline void expect_state_of_step(const std::string& path, int step)
{
    const auto cube = parse_cube(path);
    ASSERT_EQ(cube.atoms.size(), 2u);
    EXPECT_NEAR(cube.atoms[1][0], (1.0 + step) * ATV::units::kAngstromInBohr, 2e-6);
}

} // namespace atv_test::record
