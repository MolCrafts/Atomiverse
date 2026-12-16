/// @file tests/cpu/planewave/internal/test_core_correction.cpp
/// @brief Unit tests of cpu/planewave/internal/core_correction.h: NLCC core
///        form factors, cell sums and the core strain term.
#include "atomiverse/cpu/planewave/internal/core_correction.h"

#include <cmath>
#include <complex>
#include <gtest/gtest.h>
#include <memory>
#include <stdexcept>
#include <vector>

using namespace ATV;
using namespace ATV::cpu::pw::internal;

namespace {
// Three-point mesh: Simpson weights (1, 4, 1)/3 and r²ρ_c = (0, .75, 0) make
// ∫ r² ρ_c j₀(qr) dr = j₀(q), so f(q) = 4π j₀(q)/Ω exactly at every node.
std::shared_ptr<NcPotentialData> three_point_core() {
    auto radial = std::make_shared<NcPotentialData>();
    radial->r = {0, 1, 2};
    radial->rab = {1, 1, 1};
    radial->rho_core = {0, .75, 0};
    return radial;
}

GVectorList axis_modes(double q) {
    GVectorList modes;
    modes.g = {{0, 0, 0}, {q, 0, 0}, {-q, 0, 0}};
    return modes;
}
} // namespace

TEST(CoreCorrection, PrepareInterpolatesTheCoreTransformAndItsSlope) {
    const auto radial = three_point_core();
    const std::vector<std::shared_ptr<const NcPotentialData>> species{radial};
    constexpr double volume = 8, q = 1.005;
    CoreCorrection core;
    core.prepare(axis_modes(q), species, volume);
    ASSERT_FALSE(core.empty());
    const auto& f = core.form_factors().front();
    EXPECT_NEAR(f[0] * volume, 4 * M_PI, 1e-12);
    // Four-point Lagrange error ≤ dq⁴ max|j₀⁽⁴⁾|/24 ≤ 1e-8 / 24 (|j₀⁽⁴⁾| ≤ 1/5).
    const double sinc = std::sin(q) / q;
    EXPECT_NEAR(f[1] * volume / (4 * M_PI), sinc, 1e-9);
    EXPECT_EQ(f[1], f[2]);
    // No atoms added yet: the cell sums are zero.
    for (const auto value : core.density())
        EXPECT_EQ(value, std::complex<AccReal>(0));
    core.add(0, 1, {2, 0});
    // slope(G)/phase = f'(q)/q with f' = 4π j₀'(q)/Ω = 4π (cos q − j₀)/(qΩ).
    EXPECT_NEAR(core.slope_over_g()[1].real() * volume / (4 * M_PI),
                2 * (std::cos(q) - sinc) / (q * q), 1e-6);
    EXPECT_EQ(core.density()[1], std::complex<AccReal>(2 * f[1]));
}

TEST(CoreCorrection, PrepareStaysEmptyWithoutCoreDensity) {
    auto radial = three_point_core();
    radial->rho_core.clear();
    const std::vector<std::shared_ptr<const NcPotentialData>> species{radial};
    CoreCorrection core;
    core.prepare(axis_modes(1), species, 8);
    EXPECT_TRUE(core.empty());
    EXPECT_TRUE(core.form_factors().empty());
    core.add(0, 1, {1, 0}); // no-op
    std::array<AccReal, 6> virial{1, 2, 3, 4, 5, 6};
    core.add_virial(axis_modes(1), 8, {}, virial);
    EXPECT_EQ(virial, (std::array<AccReal, 6>{1, 2, 3, 4, 5, 6}));
}

TEST(CoreCorrection, PrepareRejectsInvalidVolumeAndMesh) {
    auto radial = three_point_core();
    const std::vector<std::shared_ptr<const NcPotentialData>> species{radial};
    CoreCorrection core;
    EXPECT_THROW(core.prepare(axis_modes(1), species, 0),
                 std::invalid_argument);
    EXPECT_THROW(core.prepare(GVectorList{}, species, 8),
                 std::invalid_argument);
    radial->rho_core = {0, 1};
    EXPECT_THROW(core.prepare(axis_modes(1), species, 8),
                 std::invalid_argument);
}

TEST(CoreCorrection, PrepareDropsSamplesBeyondTheQeCutoffRadius) {
    // QE msh: the prefix through the first point beyond 10 Bohr, made odd.
    auto radial = std::make_shared<NcPotentialData>();
    for (int i = 0; i < 15; ++i) {
        radial->r.push_back(i);
        radial->rab.push_back(1);
        radial->rho_core.push_back(i > 10 ? 1e6 : 0);
    }
    radial->rho_core[1] = 1;
    const std::vector<std::shared_ptr<const NcPotentialData>> species{radial};
    CoreCorrection core;
    core.prepare(axis_modes(1), species, 1);
    // Prefix is 11 points (r ≤ 10); only r = 1 contributes, Simpson weight 4/3.
    EXPECT_NEAR(core.form_factors()[0][0], 4 * M_PI * 4. / 3, 1e-12);
}

TEST(CoreCorrection, AddVirialContractsPotentialWithRadialSlope) {
    const auto radial = three_point_core();
    const std::vector<std::shared_ptr<const NcPotentialData>> species{radial};
    GVectorList modes;
    modes.g = {{0, 0, 0}, {1, -2, 3}};
    CoreCorrection core;
    core.prepare(modes, species, 2);
    core.add(0, 1, {1, 2});
    const auto s = core.slope_over_g()[1];
    const std::vector<std::complex<AccReal>> potential{12, {3, -1}};
    std::array<AccReal, 6> virial{1, 1, 1, 0, 0, 0};
    core.add_virial(modes, 2, potential, virial);
    const double scale = 2 * std::real(std::conj(potential[1]) * s);
    const std::array<AccReal, 6> expected{1 + scale,     1 + 4 * scale,
                                          1 + 9 * scale, -2 * scale,
                                          3 * scale,     -6 * scale};
    for (int lane = 0; lane < 6; ++lane)
        EXPECT_NEAR(virial[lane], expected[lane], 1e-12);
    EXPECT_THROW(core.add_virial(modes, 2, {potential.data(), 1}, virial),
                 std::invalid_argument);
}
