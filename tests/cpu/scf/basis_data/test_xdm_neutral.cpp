#include "atomiverse/cpu/scf/basis_data/xdm_neutral.h"
#include "support/reference.h"
#include <gtest/gtest.h>

#include <numbers>

namespace
{
using ATV::cpu::scf::internal::xdm_density;
using ATV::cpu::scf::internal::xdm_neutral;

// postg 1c227da0fa5490e44e3b2a5b0c9156d5aaf22cc5, atomicdata.f90:27-68,531-614
// ftot(:,1/8), param.f90:57-79,267-269 frepol and frevol_pbe. Offline export
// with tools/postg_oracle/export_atoms.f90 at b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7.
// Each record contains Z, V0, alpha0 [Bohr³], interior r²rho [1/Bohr], the
// same quantity at every interval midpoint from tools_math.f90 SPLINE, and
// radial moments of orders 0..3 [e Bohr^k] summed over the original knots.
struct RadialPin
{
    int z;
    double volume, alpha;
    std::vector<double> knots, midpoints;
    std::array<double, 4> moments;

    void read(atv_test::Reference& input) { input(z, volume, alpha, knots, midpoints, moments); }
};

TEST(XDMNeutral, DensityMatchesNeutralKnotsAndMidpoints)
{
    const auto pins = atv_test::Reference::load<std::array<RadialPin, 2>>("xdm_neutral");
    const auto refs = xdm_neutral();
    ASSERT_EQ(refs->size(), pins.size());
    for (std::size_t j = 0; j < pins.size(); ++j)
    {
        const auto& pin = pins[j];
        const auto& ref = refs->at(j);
        ASSERT_EQ(ref.z, pin.z);
        EXPECT_DOUBLE_EQ(ref.volume, pin.volume);
        EXPECT_DOUBLE_EQ(ref.alpha, pin.alpha);
        ASSERT_EQ(ref.spline.size(), pin.knots.size() + 1);
        ASSERT_EQ(ref.spline.size(), pin.midpoints.size());
        const double s = 1 / std::cbrt(pin.z);
        const double h = 1.0 / ref.spline.size();
        std::array<double, 4> moments{};
        for (std::size_t i = 0; i < pin.midpoints.size(); ++i)
        {
            const double q = (i + 0.5) * h;
            const double r = s * q / (1 - q);
            const double expected = std::abs(pin.midpoints[i]);
            EXPECT_NEAR(r * r * xdm_density(ref, s, r), expected, 1e-10 * expected);
        }
        for (std::size_t i = 0; i < pin.knots.size(); ++i)
        {
            const double q = (i + 1) * h;
            const double r = s * q / (1 - q);
            const double f = r * r * xdm_density(ref, s, r);
            EXPECT_NEAR(f, pin.knots[i], 1e-10 * pin.knots[i]);
            double w = 4 * std::numbers::pi * h * s * f / ((1 - q) * (1 - q));
            for (auto& moment : moments)
            {
                moment += w;
                w *= r;
            }
        }
        EXPECT_NEAR(moments[0], pin.z, 1e-6 * pin.z);
        for (std::size_t i = 0; i < moments.size(); ++i)
            EXPECT_NEAR(moments[i], pin.moments[i], 1e-12 * pin.moments[i]);
    }
}
} // namespace
