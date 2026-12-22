#include "../oracle/wb97m_xc_pins.h"

#include <array>
#include <gtest/gtest.h>

#include "atomiverse/cpu/scf/rks.h"
#include "atomiverse/cpu/scf/roks.h"
#include "atomiverse/cpu/scf/tdhf.h"
#include "atomiverse/cpu/scf/xc_grid_engine.h"

namespace {
using namespace ATV::electronic;
using namespace ATV::cpu::scf;
using namespace ATV::cpu::xc;

TEST(Wb97mXc, LibxcEnergyAndFirstDerivatives) {
    const BuiltinXc functional(XCType::WB97M);
    for (const auto& pin : wb97m_oracle::points) {
        SCOPED_TRACE(&pin - wb97m_oracle::points);
        const auto in = [&](int i) { return std::span(pin.input + i, 1); };
        const XcBatch batch{pin.restricted ? XcSpin::Restricted
                                           : XcSpin::Collinear,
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
        functional.evaluate(batch, XcOrder::First, values);
        // libxc agreement to 1e-12, relative once a component exceeds 1:
        // the tau and gradient derivatives reach 1e15 at tiny densities.
        const auto tolerance = [](double reference) {
            return 1e-12 * std::max(1.0, std::abs(reference));
        };
        for (std::size_t i = 0; i < actual.size(); ++i)
            EXPECT_NEAR(actual[i], pin.output[i], tolerance(pin.output[i]))
                << "component " << i;
        functional.evaluate(batch, XcOrder::Energy, values);
        EXPECT_NEAR(actual[0], pin.output[0], tolerance(pin.output[0]));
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
    EXPECT_THROW((TDA<RKS>{method}.run(1)), std::invalid_argument);
    EXPECT_THROW(evaluate_xc(XCType::WB97M, 1.0, 1.0), std::invalid_argument);
}
} // namespace
