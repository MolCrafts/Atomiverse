/// @file tests/cpu/semiempirical/test_dftb2_charge_derivatives.cpp
#include "atomiverse/cpu/semiempirical/dftb2.h"
#include "cpu/semiempirical/dftb2_predictor_probe.h"
#include "cpu/semiempirical/qm_molecule_helpers.h"
#include "support/reference.h"

#include <algorithm>
#include <array>
#include <gtest/gtest.h>
#include <vector>

namespace
{
using namespace ATV;
using namespace ATV::cpu::semiempirical;

struct ReferenceResponse
{
    std::vector<double> charges;
    std::vector<double> derivatives;
    void read(atv_test::Reference& in) { in(charges, derivatives); }
};

// DFTB+ 26.1 nompi 101, parser 12, mio-1-1 then 3ob-3-1. Neutral singlets,
// H=s, C/N/O=p, atomic SCC to 1e-11 e at 0 K. Coordinates [Å] below
// passed to dftbp_set_coords with 1.8897261245650618 Bohr/Å. After get_energy,
// get_gross_charges [e] seeds a single iteration. dftbp_get_charge_dxatom
// [e/Bohr] times the same factor gives dQ[charge]/dR[atom,axis] in e/Å.
TEST(DFTB2, ChargeDerivativesMatchWaterAndFormamide)
{
    const auto pins = atv_test::Reference::load<std::array<ReferenceResponse, 4>>("dftb2_charge_derivatives");
    std::size_t index = 0;
    for (auto sk : {DftbSkSet::MioSketch, DftbSkSet::ThreeOb})
    {
        auto check = [&](const std::vector<int>& numbers, const std::vector<std::array<double, 3>>& xyz) {
            SCOPED_TRACE(index);
            const auto& pin = pins.at(index++);
            const auto n = numbers.size();
            cpu::Frame frame(static_cast<int>(n));
            frame.box = cpu::Box::cubic(20.);
            for (std::size_t a = 0; a < n; ++a)
            {
                frame.span(kAtom_atomic_number)[a] = numbers[a];
                frame.span(kAtom_x)[a] = xyz[a][0];
                frame.span(kAtom_y)[a] = xyz[a][1];
                frame.span(kAtom_z)[a] = xyz[a][2];
            }
            DFTB2 method(sk, DftbBoundary::cluster);
            method.set_convergence(1e-11);
            method.set_predictor(0);
            method.set_max_iter(1);
            internal::Dftb2PredictorProbe::seed(method, frame, pin.charges);
            method.calc_forces(frame);
            const double energy = method.last_energy();
            const double residual = method.last_scc_residual();
            const auto saved = method.last_charges();
            const std::vector<double> charges(saved.begin(), saved.end());
            frame.span(kAtom_x)[0] += 1.;
            const auto all = method.charge_derivatives();
            ASSERT_EQ(all.size(), 3 * n * n);
            ASSERT_EQ(all.size(), pin.derivatives.size());
            for (std::size_t i = 0; i < all.size(); ++i)
                EXPECT_NEAR(all[i], pin.derivatives[i], 1e-5) << i;

            for (std::size_t k = 0; k < 3; ++k)
            {
                for (std::size_t a = 0; a < n; ++a)
                {
                    double charge = 0.;
                    double translation = 0.;
                    for (std::size_t b = 0; b < n; ++b)
                    {
                        charge += all[(3 * a + k) * n + b];
                        translation += all[(3 * b + k) * n + a];
                    }
                    EXPECT_NEAR(charge, 0., 1e-6);
                    EXPECT_NEAR(translation, 0., 1e-6);
                }
            }
            const std::array selected{static_cast<int>(n) - 1, 0};
            const auto part = method.charge_derivatives(selected);
            ASSERT_EQ(part.size(), 6 * n);
            for (std::size_t row = 0; row < selected.size(); ++row)
            {
                for (std::size_t i = 0; i < 3 * n; ++i)
                    EXPECT_NEAR(part[3 * n * row + i], all[3 * n * selected[row] + i], 1e-6);
            }
            EXPECT_THROW((void)method.charge_derivatives(std::array{0, 0}), std::invalid_argument);
            EXPECT_EQ(method.last_energy(), energy);
            EXPECT_EQ(method.last_scc_iterations(), 1);
            EXPECT_EQ(method.last_scc_residual(), residual);
            EXPECT_TRUE(std::ranges::equal(method.last_charges(), charges));
        };
        check({8, 1, 1}, {{0, 0, 0}, {.757, 0, .586}, {-.742, .062, .612}});
        check({6, 8, 7, 1, 1, 1}, {{0, 0, 0},
                                   {1.22, .03, -.02},
                                   {-.67, 1.17, .04},
                                   {-.54, -.96, .05},
                                   {-1.68, 1.16, -.05},
                                   {-.18, 2.05, .1}});
    }
}

TEST(DFTB2, ChargeDerivativesRequireAnAcceptedCluster)
{
    auto frame = atv_test::semiempirical::make_h2();
    DFTB2 lattice(DftbSkSet::MioSketch);
    lattice.set_max_iter(1);
    lattice.calc_energy(frame);
    EXPECT_THROW((void)lattice.charge_derivatives(), std::logic_error);
    DFTB2 cluster(DftbSkSet::MioSketch, DftbBoundary::cluster);
    EXPECT_THROW((void)cluster.charge_derivatives(), std::logic_error);
    cluster.set_max_iter(1);
    cluster.calc_energy(frame);
    EXPECT_THROW((void)cluster.charge_derivatives(std::span<const int>{}), std::invalid_argument);
    EXPECT_THROW((void)cluster.charge_derivatives(std::array{-1}), std::invalid_argument);
    EXPECT_THROW((void)cluster.charge_derivatives(std::array{2}), std::invalid_argument);
    cluster.set_convergence(1e-11);
    EXPECT_THROW((void)cluster.charge_derivatives(), std::logic_error);
}
} // namespace
