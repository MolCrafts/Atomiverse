#include "../oracle/wb97m_xc_exact.h"
#include "../oracle/wb97m_xc_pins.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <gtest/gtest.h>
#include <utility>

#include "atomiverse/cpu/scf/rks.h"
#include "atomiverse/cpu/scf/roks.h"
#include "atomiverse/cpu/scf/tdhf.h"
#include "atomiverse/cpu/scf/xc_grid_engine.h"

namespace {
using namespace ATV::electronic;
using namespace ATV::cpu::scf;
using namespace ATV::cpu::xc;

// 1e-12, relative once a component exceeds 1: the tau and gradient
// derivatives reach 1e15-1e19 at tiny densities.
double xc_tolerance(double reference) {
    return 1e-12 * std::max(1.0, std::abs(reference));
}

std::array<double, 8> evaluate_point(const BuiltinXc& functional,
                                     bool restricted, const double* input,
                                     XcOrder order) {
    const auto in = [&](int i) { return std::span(input + i, 1); };
    const XcBatch batch{restricted ? XcSpin::Restricted : XcSpin::Collinear,
                        in(0),
                        in(1),
                        in(2),
                        in(3),
                        in(4),
                        in(5),
                        in(6)};
    std::array<double, 8> actual{};
    const auto out = [&](int i) { return std::span(actual.data() + i, 1); };
    XcOutput values{out(0), out(1), out(2), out(3),
                    out(4), out(5), out(6), out(7)};
    functional.evaluate(batch, order, values);
    return actual;
}

// (point, component) pairs where libxc's own binary64 evaluation has lost
// digits against the exact (binary128) value of its formula: vtau with tau at
// its floor (points 2, 15, 24; the quotient rule cancels as tau -> 0), spin-b
// potentials with that density at its floor (11, 20; the opposite-spin
// correlation cancels as |zeta| -> 1) and vsigma at tiny densities (12, 21).
constexpr std::array<std::pair<int, int>, 14> kLibxcLostDigits{{{2, 6},
                                                                {2, 7},
                                                                {11, 2},
                                                                {11, 5},
                                                                {11, 7},
                                                                {12, 3},
                                                                {15, 6},
                                                                {15, 7},
                                                                {20, 1},
                                                                {20, 3},
                                                                {20, 6},
                                                                {21, 5},
                                                                {24, 6},
                                                                {24, 7}}};

TEST(Wb97mXc, LibxcEnergyAndFirstDerivatives) {
    const BuiltinXc functional(XCType::WB97M);
    static_assert(std::size(wb97m_oracle::points)
                  == std::size(wb97m_exact::points));
    for (std::size_t p = 0; p < std::size(wb97m_oracle::points); ++p) {
        SCOPED_TRACE(p);
        const auto& pin = wb97m_oracle::points[p];
        const auto& exact = wb97m_exact::points[p];
        const auto actual = evaluate_point(functional, pin.restricted,
                                           pin.input, XcOrder::First);
        for (int i = 0; i < 8; ++i) {
            // Every component matches the exact value of the libxc formula.
            EXPECT_NEAR(actual[i], exact[i], xc_tolerance(exact[i]))
                << "component " << i;
            const bool lost =
                std::find(kLibxcLostDigits.begin(), kLibxcLostDigits.end(),
                          std::pair{int(p), i})
                != kLibxcLostDigits.end();
            if (lost) // Keep the list honest: libxc really is off here.
                EXPECT_GT(std::abs(pin.output[i] - exact[i]),
                          xc_tolerance(exact[i]))
                    << "component " << i;
            else // And libxc itself wherever its binary64 value is exact.
                EXPECT_NEAR(actual[i], pin.output[i],
                            xc_tolerance(pin.output[i]))
                    << "component " << i;
        }
        const auto energy = evaluate_point(functional, pin.restricted,
                                           pin.input, XcOrder::Energy);
        EXPECT_NEAR(energy[0], pin.output[0], xc_tolerance(pin.output[0]));
    }
}

TEST(Wb97mXc, ExactAcrossTheDoubleDoubleSpinThreshold) {
    // n_b/n_a from 1e-2 to 1e-9, both spin orders: binary64 above
    // 1 - |zeta| = 1e-3, double-double below.
    const BuiltinXc functional(XCType::WB97M);
    for (const auto& point : wb97m_exact::sweep) {
        SCOPED_TRACE(point.input[1] / point.input[0]);
        const auto actual = evaluate_point(functional, point.restricted,
                                           point.input, XcOrder::First);
        for (int i = 0; i < 8; ++i)
            EXPECT_NEAR(actual[i], point.output[i],
                        xc_tolerance(point.output[i]))
                << "component " << i;
        const auto energy = evaluate_point(functional, point.restricted,
                                           point.input, XcOrder::Energy);
        EXPECT_NEAR(energy[0], point.output[0], xc_tolerance(point.output[0]));
    }
}

class LinearTau final : public XcFunctional {
  public:
    XcIngredients ingredients() const noexcept override {
        return XcIngredients::Rho | XcIngredients::Tau;
    }
    bool supports(XcSpin, XcOrder order) const noexcept override {
        return order == XcOrder::First;
    }

  protected:
    void evaluate_batch(const XcBatch& in, XcOrder,
                        XcOutput& out) const override {
        for (std::size_t i = 0; i < in.rho_alpha.size(); ++i) {
            out.energy_density[i] = 3 * in.tau_alpha[i] - in.tau_beta[i];
            out.vrho_alpha[i] = out.vrho_beta[i] = 0;
            out.vtau_alpha[i] = 3;
            out.vtau_beta[i] = -1;
        }
    }
};

TEST(Wb97mXc, TauContractionKeepsEmptySpinPotential) {
    XCGridBasis basis;
    basis.n_basis = 2;
    basis.gga = true;
    auto& block = basis.blocks.emplace_back();
    block.ng = 1;
    block.ao = {0, 1};
    block.phi = {{1, 2}};
    block.dx = {{1, 2}};
    block.dy = {{3, -1}};
    block.dz = {{0, 1}};

    MolecularGrid grid;
    grid.points.push_back({0, 0, 0, 0.25, 0});
    const xt::xtensor<double, 2> pa{{2, 1}, {1, 3}}, pb = {{0, 0}, {0, 0}};
    const auto r = evaluate_xc_batched(basis, grid, pa, pb, LinearTau{});
    // Gradient Gram matrix [[10,-1],[-1,6]] contracts to 36 with Pa.
    EXPECT_DOUBLE_EQ(r.E_xc, 13.5);
    EXPECT_DOUBLE_EQ(r.n_beta_integrated, 0.0);
    const double gram[2][2] = {{10, -1}, {-1, 6}};
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j) {
            EXPECT_DOUBLE_EQ(r.Vxc_alpha(i, j), 0.375 * gram[i][j]);
            EXPECT_DOUBLE_EQ(r.Vxc_beta(i, j), -0.125 * gram[i][j]);
        }
}

TEST(Wb97mXc, HybridWeightsAndUnsupportedEntries) {
    const auto rsh = rsh_exchange_params(XCType::WB97M);
    EXPECT_DOUBLE_EQ(rsh.alpha, 0.15);
    EXPECT_DOUBLE_EQ(rsh.beta, 0.85);
    EXPECT_DOUBLE_EQ(rsh.mu, 0.3);
    RKS method(BasisSet::STO3G, XCType::WB97M);
    EXPECT_THROW((ROKS(BasisSet::STO3G, 1, 0, XCType::WB97M)),
                 std::invalid_argument);
    EXPECT_THROW((TDA<RKS>{method}.solve(1)), std::invalid_argument);
    EXPECT_THROW(evaluate_xc(XCType::WB97M, 1.0, 1.0), std::invalid_argument);
}
} // namespace
