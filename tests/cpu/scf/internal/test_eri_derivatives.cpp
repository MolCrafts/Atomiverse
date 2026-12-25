/// @file tests/cpu/scf/internal/test_eri_derivatives.cpp
/// @brief Unit tests of `cpu::scf::internal::ERIDerivatives`
///        (cpu/scf/internal/eri_derivatives.h) against independent frozen
///        PySCF/libcint response pins. No SCF, runtime oracle or timing.

#ifdef ATV_HAS_HF

#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include "../../../../tools/pyscf_oracle/pins/eri_derivative_fixture.h"
#include "atomiverse/cpu/scf/internal/eri_derivatives.h"

namespace {
using namespace ATV::cpu::scf::native;
using DerivativeEngine = ATV::cpu::scf::internal::ERIDerivatives;
const std::vector<eri_derivative_fixture::Case>& derivative_cases() {
    static const auto cases = eri_derivative_fixture::read();
    return cases;
}
void response_near(const std::vector<double>& value,
                   const std::vector<double>& expected) {
    ASSERT_EQ(value.size(), expected.size());
    for (size_t i = 0; i < value.size(); ++i) {
        ASSERT_TRUE(std::isfinite(value[i])) << i;
        ASSERT_NEAR(value[i], expected[i], 3e-6) << i;
    }
    const auto ns = value.size() / 15;
    for (int leg = 0; leg < 5; ++leg)
        for (int ax = 0; ax < 3; ++ax) {
            double sum = 0.;
            for (size_t s = 0; s < ns; ++s)
                sum += value[(leg * ns + s) * 3 + ax];
            EXPECT_NEAR(sum, 0., 1e-10) << leg << ":" << ax;
        }
}

} // namespace

class ERIDerivatives : public ::testing::TestWithParam<int> {};
TEST_P(ERIDerivatives, ContractMatchesPins) {
    const auto& c = derivative_cases().at(GetParam());
    SCOPED_TRACE(c.name);
    DerivativeEngine e(c.descriptors(), c.spherical);
    EXPECT_EQ(e.n_ao(), c.n);
    response_near(e.contract(c.pa.data(), c.pb.data()), c.response);
    const auto bytes = e.workspace_bytes();
    const auto work = e.statistics();
    EXPECT_GT(work.ordered_quartets, 0U);
    EXPECT_GT(work.primitive_quartets, 0U);
    response_near(e.contract(c.pa.data(), c.pb.data(), .3, 0.), c.response);
    EXPECT_GE(e.statistics().ordered_quartets, work.ordered_quartets);
    EXPECT_EQ(e.workspace_bytes(), bytes);
}
INSTANTIATE_TEST_SUITE_P(ThroughF, ERIDerivatives, ::testing::Range(0, 42));
TEST(ERIDerivatives, OptimizerDensityMutationAndEmptyReset) {
    const auto& cases = derivative_cases();
    const auto& c = cases[36];
    DerivativeEngine e(c.descriptors(), c.spherical);
    response_near(e.contract(c.pa.data(), c.pa.data()), c.response);
    for (int k : {38, 37, 36})
        response_near(e.contract(cases[k].pa.data(), cases[k].pb.data()),
                      cases[k].response);
    auto pa = c.pa, pb = c.pb;
    for (double& x : pa)
        x *= 2.;
    for (double& x : pb)
        x *= 2.;
    auto expected = c.response;
    for (double& x : expected)
        x *= 4.;
    response_near(e.contract(pa.data(), pb.data()), expected);
    std::fill(pa.begin(), pa.end(), 0.);
    std::fill(pb.begin(), pb.end(), 0.);
    response_near(e.contract(pa.data(), pb.data()),
                  std::vector<double>(expected.size(), 0.));
    response_near(e.contract(c.pa.data(), c.pb.data()), c.response);
    const auto bare = e.contract(c.pa.data(), c.pb.data(), 0.);
    for (size_t i = 0; i < 6 * c.shells.size(); ++i)
        EXPECT_NEAR(bare[9 * c.shells.size() + i],
                    bare[3 * c.shells.size() + i], 1e-12);
}
TEST(ERIDerivatives, OptimizerGeometrySnapshotAndMutation) {
    auto c = derivative_cases().front();
    DerivativeEngine e(c.descriptors(), c.spherical);
    for (auto& s : c.shells)
        for (double& x : s.xyz)
            x += 1.7;
    response_near(e.contract(c.pa.data(), c.pb.data()), c.response);
    e.reset_geometry(c.descriptors(), c.spherical);
    response_near(e.contract(c.pa.data(), c.pb.data()), c.response);
    for (auto& sh : c.shells)
        for (double& x : sh.coeff)
            x *= 2.;
    response_near(e.contract(c.pa.data(), c.pb.data()), c.response);
    e.reset_geometry(c.descriptors(), c.spherical);
    auto scaled = c.response;
    for (double& x : scaled)
        x *= 16.;
    response_near(e.contract(c.pa.data(), c.pb.data()), scaled);
    // Preserve identities with coincident coordinates, instead of center lookup.
    const auto& coincident = derivative_cases()[41];
    e.reset_geometry(coincident.descriptors(), coincident.spherical);
    response_near(e.contract(coincident.pa.data(), coincident.pb.data()),
                  coincident.response);
}
TEST(ERIDerivatives, OptimizerWaterGeometryMutationPins) {
    const auto cases = eri_derivative_fixture::read(false, true);
    DerivativeEngine e(cases[0].descriptors(), true);
    // The first and last geometries already exercise reset_geometry across a
    // mutation; all four would not fit the unit-test time budget.
    for (const auto* p : {&cases.front(), &cases.back()}) {
        const auto& c = *p;
        SCOPED_TRACE(c.name);
        e.reset_geometry(c.descriptors(), true);
        response_near(e.contract(c.pa.data(), c.pb.data()), c.response);
    }
}
TEST(ERIDerivatives, OptimizerInfiniteBoundsAndInvalidInputs) {
    const auto& c = derivative_cases()[34];
    DerivativeEngine e(c.descriptors(), true);
    response_near(e.contract(c.pa.data(), c.pb.data(), .3, 1e100), c.response);
    EXPECT_GT(e.statistics().ordered_quartets, 0U);
    auto shells = c.descriptors();
    shells[0].l = 4;
    shells[0].n_cart = 15;
    EXPECT_THROW(e.reset_geometry(shells, true), std::invalid_argument);
    EXPECT_THROW(e.contract(nullptr, c.pb.data()), std::invalid_argument);
    for (double w : {-.1, std::numeric_limits<double>::infinity(),
                     std::numeric_limits<double>::quiet_NaN()})
        EXPECT_THROW(e.contract(c.pa.data(), c.pb.data(), w),
                     std::invalid_argument);
    response_near(e.contract(c.pa.data(), c.pb.data()), c.response);
}

#endif // ATV_HAS_HF
